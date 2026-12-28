//! Experiments on decoding QAOA correlations, kept out of the library until one pays off.
//!
//! `conditional` rounds one vertex at a time on exact conditional expectations, `recursive`
//! contracts the most correlated edge and compiles the smaller graph again, `regions` asks
//! which causal cones carry the information that spectral rounding uses, and `families` looks
//! for graphs on which that information helps at all. Every row goes to stdout as one JSON
//! object.
//!
//! ```text
//! cargo run -p prism-q-tools --release --bin maxcut_frontier -- [experiment]
//! ```

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::time::Instant;

use prism_q::engines::chronos::{ChronosOptions, CompiledChronos};
use prism_q::graphs::Graph;
use prism_q::optimization::{
    CutAssignment, SearchSchedule, SpectralOptions, improve_cuts, random_starts, spectral_starts,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

type Outcome<T = ()> = Result<T, Box<dyn Error>>;
type Experiment = (&'static str, fn() -> Outcome);

const BETA: [f64; 5] = [0.52, 0.42, 0.29, 0.17, 0.11];
const GAMMA: [f64; 5] = [0.38, 0.58, 0.76, 0.89, 0.98];

fn main() -> Outcome {
    let only = std::env::args().nth(1);
    let experiments: [Experiment; 4] = [
        ("conditional", conditional),
        ("recursive", recursive),
        ("regions", regions),
        ("families", families),
    ];
    for (name, run) in experiments {
        if only.as_deref().is_none_or(|filter| name.contains(filter)) {
            run()?;
        }
    }
    Ok(())
}

/// Gradient ascent on the expected cut with a step that shrinks until it helps.
fn tune(
    compiled: &CompiledChronos,
    angles: &mut (Vec<f64>, Vec<f64>),
    steps: usize,
) -> Outcome<f64> {
    let (beta, gamma) = angles;
    let (mut value, mut by_beta, mut by_gamma) = compiled.expected_cut_and_gradient(beta, gamma)?;
    let norm = |b: &[f64], g: &[f64]| b.iter().chain(g).map(|x| x * x).sum::<f64>().sqrt();
    let mut step = 0.05 / norm(&by_beta, &by_gamma).max(1e-12);
    for _ in 0..steps {
        let moved = |x: &[f64], d: &[f64]| -> Vec<f64> {
            x.iter().zip(d).map(|(x, d)| x + step * d).collect()
        };
        let trial = (moved(beta, &by_beta), moved(gamma, &by_gamma));
        let next = compiled.expected_cut_and_gradient(&trial.0, &trial.1)?;
        if next.0 > value {
            (*beta, *gamma) = trial;
            (value, by_beta, by_gamma) = next;
            step *= 1.5;
        } else {
            step *= 0.3;
        }
    }
    Ok(value)
}

fn exhaustive(n: usize, edges: &[(u32, u32)], weights: Option<&[f64]>) -> (f64, u64) {
    let cut = |sides: u64| -> f64 {
        edges
            .iter()
            .enumerate()
            .filter(|&(_, &(u, v))| (sides >> u ^ sides >> v) & 1 == 1)
            .map(|(e, _)| weights.map_or(1.0, |w| w[e]))
            .sum()
    };
    (0..1u64 << n.saturating_sub(1))
        .map(|sides| (cut(sides), sides))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("at least one assignment")
}

fn sides_of(bits: u64, n: usize) -> Outcome<CutAssignment> {
    Ok(CutAssignment::new(
        (0..n).map(|v| (bits >> v & 1) as u8).collect(),
    )?)
}

/// `E[C | z_0..z_k]` from the joint parities of the fixed vertices, never from products of
/// pairwise marginals. The number of parities doubles with each vertex, which confines this
/// to small graphs. Picking the better side at each vertex cannot end below `E[C]`.
fn conditional() -> Outcome {
    for (n, depth) in [(10, 1), (10, 2), (12, 1), (12, 2), (12, 3)] {
        for seed in 0..4 {
            let graph = Graph::random_regular(n, 3, seed)?;
            let clock = Instant::now();
            // Odd parities vanish: flipping every vertex leaves the state unchanged.
            let sets: Vec<u64> = (1..1u64 << n).filter(|s| s.count_ones() % 2 == 0).collect();
            let members = |set: u64| (0..n).filter(|v| set >> v & 1 == 1).collect::<Vec<_>>();
            let lists: Vec<Vec<usize>> = sets.iter().map(|&s| members(s)).collect();
            let compiled = CompiledChronos::compile_parities(
                &graph,
                &lists,
                depth,
                &ChronosOptions::default(),
            )?;
            let values = compiled.evaluate(&BETA[..depth], &GAMMA[..depth])?.zz;
            let mut parity = vec![0.0; 1 << n];
            parity[0] = 1.0;
            for (&set, value) in sets.iter().zip(values) {
                parity[set as usize] = value;
            }
            let edges = graph.edges();
            let expected: f64 = edges
                .iter()
                .map(|&(u, v)| (1.0 - parity[1 << u | 1 << v]) / 2.0)
                .sum();

            // Probability of the prefix and the cut weighted by it, both exact.
            let joint = |fixed: usize, sides: u64| -> (f64, f64) {
                let (mut mass, mut cut) = (0.0, 0.0);
                for t in 0..1usize << fixed {
                    let sign = 1.0 - 2.0 * ((t as u64 & sides).count_ones() % 2) as f64;
                    mass += sign * parity[t];
                    for &(u, v) in edges {
                        let set = t ^ (1 << u | 1 << v);
                        cut += sign * (parity[t] - parity[set]) / 2.0;
                    }
                }
                let scale = 0.5f64.powi(fixed as i32);
                (mass * scale, cut * scale)
            };
            let (mut sides, mut value) = (0u64, expected);
            let mut lowest_step = f64::INFINITY;
            for k in 0..n {
                let options = [sides, sides | 1 << k].map(|s| {
                    let (mass, cut) = joint(k + 1, s);
                    (
                        if mass > 1e-12 {
                            cut / mass
                        } else {
                            f64::NEG_INFINITY
                        },
                        s,
                    )
                });
                let best = if options[1].0 > options[0].0 {
                    options[1]
                } else {
                    options[0]
                };
                lowest_step = lowest_step.min(best.0 - value);
                (value, sides) = best;
            }
            let cut = sides_of(sides, n)?.cut_size(&graph);
            let (maximum, _) = exhaustive(n, edges, None);
            println!(
                "{{\"row\":\"conditional\",\"vertices\":{n},\"depth\":{depth},\"graph_seed\":{seed},\
                 \"expected_cut\":{expected:?},\"decoded_cut\":{cut},\"final_conditional\":{value:?},\
                 \"smallest_step\":{lowest_step:?},\"maximum\":{maximum},\"holds\":{},\"ms\":{:?}}}",
                cut as f64 >= expected - 1e-9 && lowest_step > -1e-9,
                clock.elapsed().as_secs_f64() * 1e3
            );
        }
    }
    Ok(())
}

/// Problem left after some vertices were tied to others, with the exact cut it stands for:
/// a cut of `graph` plus `offset` is the cut of the original graph.
struct Contracted {
    graph: Graph,
    offset: f64,
}

/// Union-find over GF(2): the root of a vertex and the parity of their sides.
struct Ties(Vec<(u32, u8)>);

impl Ties {
    fn root(&self, mut v: u32) -> (u32, u8) {
        let mut parity = 0;
        while self.0[v as usize].0 != v {
            parity ^= self.0[v as usize].1;
            v = self.0[v as usize].0;
        }
        (v, parity)
    }

    /// Tie `u` and `v`, `None` when they already are and with the other parity.
    fn tie(&mut self, u: u32, v: u32, parity: u8) -> Option<bool> {
        let ((a, pa), (b, pb)) = (self.root(u), self.root(v));
        if a == b {
            return (pa ^ pb == parity).then_some(false);
        }
        self.0[b as usize] = (a, pa ^ pb ^ parity);
        Some(true)
    }
}

/// Replace each vertex by its root. An edge between roots of opposite parity counts when the
/// roots agree, so its weight changes sign and the offset takes the difference.
fn contract(original: &Graph, ties: &Ties) -> Outcome<(Contracted, Vec<u32>)> {
    let mut slot = vec![u32::MAX; original.num_vertices()];
    let mut roots = Vec::new();
    for v in 0..original.num_vertices() as u32 {
        if ties.root(v).0 == v {
            slot[v as usize] = roots.len() as u32;
            roots.push(v);
        }
    }
    let mut merged: HashMap<(u32, u32), i64> = HashMap::new();
    let mut offset = 0i64;
    for &(u, v) in original.edges() {
        let ((a, pa), (b, pb)) = (ties.root(u), ties.root(v));
        let opposite = i64::from(pa ^ pb);
        offset += opposite;
        if a != b {
            let (a, b) = (slot[a as usize], slot[b as usize]);
            *merged.entry((a.min(b), a.max(b))).or_default() += 1 - 2 * opposite;
        }
    }
    let mut edges: Vec<_> = merged.into_iter().filter(|&(_, w)| w != 0).collect();
    edges.sort_unstable();
    let graph = Graph::new(
        roots.len(),
        edges.iter().map(|&((u, v), _)| (u as usize, v as usize)),
    )?
    .with_weights(edges.iter().map(|&(_, w)| w as f64).collect())?;
    let offset = offset as f64;
    Ok((Contracted { graph, offset }, roots))
}

/// Recursive QAOA. `batch` edges are tied per round, largest correlation first, skipping an
/// edge that touches one already tied in the round: its correlation is stale by then.
fn recurse(
    original: &Graph,
    depth: usize,
    batch: usize,
    stop: usize,
) -> Outcome<(CutAssignment, usize, bool)> {
    let n = original.num_vertices();
    let mut ties = Ties((0..n as u32).map(|v| (v, 0)).collect());
    let (mut problem, mut roots) = contract(original, &ties)?;
    let mut angles = (BETA[..depth].to_vec(), GAMMA[..depth].to_vec());
    let options = ChronosOptions::default().with_max_message_bits(20);
    let mut compiled: Option<CompiledChronos> = None;
    let (mut rounds, mut refused) = (0, false);
    while problem.graph.num_vertices() > stop && problem.graph.num_edges() > 0 {
        let next = match &compiled {
            Some(previous) => previous.recompile(&problem.graph),
            None => CompiledChronos::compile(&problem.graph, depth, &options),
        };
        let Ok(next) = next else {
            refused = true;
            break;
        };
        tune(&next, &mut angles, if rounds == 0 { 30 } else { 4 })?;
        let zz = next.evaluate(&angles.0, &angles.1)?.zz;
        compiled = Some(next);
        let mut order: Vec<usize> = (0..zz.len()).collect();
        order.sort_by(|&a, &b| zz[b].abs().total_cmp(&zz[a].abs()).then(a.cmp(&b)));
        let mut touched = vec![false; roots.len()];
        let mut tied = 0;
        for e in order {
            let (u, v) = problem.graph.edges()[e];
            if tied == batch || touched[u as usize] || touched[v as usize] {
                continue;
            }
            (touched[u as usize], touched[v as usize]) = (true, true);
            let parity = u8::from(zz[e] < 0.0);
            let merged = ties.tie(roots[u as usize], roots[v as usize], parity);
            assert_eq!(merged, Some(true), "roots are never tied already");
            tied += 1;
        }
        (problem, roots) = contract(original, &ties)?;
        rounds += 1;
    }
    let left = problem.graph.num_vertices();
    let (value, bits) = if left <= 20 {
        exhaustive(left, problem.graph.edges(), problem.graph.weights())
    } else {
        (f64::NAN, 0)
    };
    let mut side_of_root = vec![0u8; n];
    for (i, &root) in roots.iter().enumerate() {
        side_of_root[root as usize] = if i < 64 { (bits >> i & 1) as u8 } else { 0 };
    }
    let sides = (0..n as u32)
        .map(|v| {
            let (root, parity) = ties.root(v);
            side_of_root[root as usize] ^ parity
        })
        .collect();
    let assignment = CutAssignment::new(sides)?;
    if left <= 20 {
        let cut = assignment.cut_size(original) as f64;
        assert_eq!(
            cut,
            value + problem.offset,
            "a contraction lost the exact offset"
        );
    }
    Ok((assignment, rounds, refused))
}

fn recursive() -> Outcome {
    let greedy = SearchSchedule {
        sweeps: 0,
        forest_updates: 0,
        finalists: 0,
        ..SearchSchedule::default()
    };
    for (n, depth, batch) in [
        (16, 1, 1),
        (16, 2, 1),
        (200, 1, 1),
        (200, 2, 4),
        (1000, 1, 10),
        (1000, 2, 25),
    ] {
        for seed in 0..3 {
            let graph = Graph::random_regular(n, 3, seed)?;
            let clock = Instant::now();
            let (cut, rounds, refused) = recurse(&graph, depth, batch, 12)?;
            let ms = clock.elapsed().as_secs_f64() * 1e3;
            let polished_recursive =
                improve_cuts(&graph, std::slice::from_ref(&cut), &greedy)?.cut_size;
            let recursive = improve_cuts(
                &graph,
                std::slice::from_ref(&cut),
                &SearchSchedule::default(),
            )?;
            let options = SpectralOptions {
                eigenvectors: 1,
                combinations: 0,
                ..SpectralOptions::default()
            };
            let guide = vec![-1.0; graph.num_edges()];
            let spectral = spectral_starts(&graph, &guide, &options)?.assignments;
            let polished = improve_cuts(&graph, &spectral, &greedy)?.cut_size;
            let spectral = improve_cuts(&graph, &spectral, &SearchSchedule::default())?;
            let maximum = (n <= 20).then(|| exhaustive(n, graph.edges(), None).0);
            println!(
                "{{\"row\":\"recursive\",\"vertices\":{n},\"depth\":{depth},\"batch\":{batch},\
                 \"graph_seed\":{seed},\"rounds\":{rounds},\"refused\":{refused},\
                 \"recursive_cut\":{},\"recursive_then_greedy\":{polished_recursive},\
                 \"recursive_then_search\":{},\"spectral_then_greedy\":{polished},\
                 \"spectral_then_search\":{},\"maximum\":{},\"ms\":{ms:?}}}",
                cut.cut_size(&graph),
                recursive.cut_size,
                spectral.cut_size,
                maximum.map_or("null".into(), |m| m.to_string()),
            );
        }
    }
    Ok(())
}

/// Independent cycles among the interactions of the cone of each edge.
fn cycle_ranks(graph: &Graph, depth: usize) -> Vec<usize> {
    let mut dist = vec![usize::MAX; graph.num_vertices()];
    graph
        .edges()
        .iter()
        .map(|&(u, v)| {
            let mut ball = vec![u, v];
            (dist[u as usize], dist[v as usize]) = (0, 0);
            let (mut at, mut edges) = (0, 0);
            while at < ball.len() {
                let x = ball[at];
                at += 1;
                let d = dist[x as usize];
                if d == depth {
                    continue;
                }
                for &y in graph.neighbors(x as usize) {
                    if dist[y as usize] == usize::MAX {
                        dist[y as usize] = d + 1;
                        ball.push(y);
                    }
                    let far = dist[y as usize];
                    edges += if far == depth { 2 } else { 1 };
                }
            }
            for &x in &ball {
                dist[x as usize] = usize::MAX;
            }
            edges / 2 + 1 - ball.len()
        })
        .collect()
}

/// Rounding quality when only some cones keep their correlation and the others get the mean
/// of their kind, so the variants differ in nothing but the information removed.
fn regions() -> Outcome {
    const DEPTH: usize = 5;
    let schedule = SearchSchedule {
        sweeps: 0,
        forest_updates: 0,
        finalists: 0,
        ..SearchSchedule::default()
    };
    for seed in 0..5 {
        let graph = Graph::random_regular(4000, 3, seed)?;
        let compiled = CompiledChronos::compile(&graph, DEPTH, &ChronosOptions::default())?;
        let zz = compiled.evaluate(&BETA, &GAMMA)?.zz;
        let ranks = cycle_ranks(&graph, DEPTH);
        let mean_where = |keep: &dyn Fn(usize) -> bool| {
            let picked: Vec<f64> = (0..zz.len())
                .filter(|&e| keep(ranks[e]))
                .map(|e| zz[e])
                .collect();
            picked.iter().sum::<f64>() / picked.len().max(1) as f64
        };
        let flattened = |flat: &dyn Fn(usize) -> bool| -> Vec<f64> {
            let mean = mean_where(flat);
            zz.iter()
                .zip(&ranks)
                .map(|(&zz, &rank)| if flat(rank) { mean } else { zz })
                .collect()
        };
        let guides = [
            ("every correlation", zz.clone()),
            ("single cycles flattened", flattened(&|r| r == 1)),
            ("two or more cycles flattened", flattened(&|r| r > 1)),
            ("every cycle flattened to one mean", flattened(&|r| r > 0)),
            ("no correlation", vec![-1.0; zz.len()]),
        ];
        let options = SpectralOptions::default();
        for (name, guide) in &guides {
            let starts = spectral_starts(&graph, guide, &options)?.assignments;
            let found = improve_cuts(&graph, &starts, &schedule)?;
            let mean = |pick: fn(&prism_q::optimization::CandidateHistory) -> u64| {
                found.candidates.iter().map(|c| pick(c) as f64).sum::<f64>()
                    / found.candidates.len() as f64
            };
            println!(
                "{{\"row\":\"regions\",\"graph_seed\":{seed},\"guide\":{name:?},\
                 \"mean_rounded_cut\":{:?},\"mean_greedy_cut\":{:?},\"best_greedy_cut\":{}}}",
                mean(|c| c.initial),
                mean(|c| c.greedy),
                found.cut_size
            );
        }
        let random = random_starts(graph.num_vertices(), 32, seed);
        let random = improve_cuts(&graph, &random, &schedule)?;
        println!(
            "{{\"row\":\"regions\",\"graph_seed\":{seed},\"guide\":\"random start\",\
             \"best_greedy_cut\":{}}}",
            random.cut_size
        );
        // Whether an edge the correlations call likely to be cut is cut more often.
        let starts = spectral_starts(&graph, &zz, &options)?.assignments;
        let best = improve_cuts(&graph, &starts, &SearchSchedule::default())?.best;
        for (kind, low, high) in [
            ("tree", 0, 0),
            ("one cycle", 1, 1),
            ("more cycles", 2, usize::MAX),
        ] {
            let edges: Vec<usize> = (0..zz.len())
                .filter(|&e| (low..=high).contains(&ranks[e]))
                .collect();
            let cut = edges
                .iter()
                .filter(|&&e| {
                    let (u, v) = graph.edges()[e];
                    best.sides()[u as usize] != best.sides()[v as usize]
                })
                .count();
            let predicted = edges.iter().map(|&e| (1.0 - zz[e]) / 2.0).sum::<f64>();
            println!(
                "{{\"row\":\"cone_kind\",\"graph_seed\":{seed},\"kind\":{kind:?},\"edges\":{},\
                 \"mean_cut_probability\":{:?},\"cut_fraction_after_search\":{:?}}}",
                edges.len(),
                predicted / edges.len().max(1) as f64,
                cut as f64 / edges.len().max(1) as f64
            );
        }
    }
    Ok(())
}

/// Each edge present with probability `mean_degree / (n - 1)`, drawn by edge count.
fn sparse_random(n: usize, mean_degree: usize, seed: u64) -> Outcome<Graph> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges = HashSet::new();
    while edges.len() < n * mean_degree / 2 {
        let (u, v) = (rng.random_range(0..n), rng.random_range(0..n));
        if u != v {
            edges.insert((u.min(v), u.max(v)));
        }
    }
    let mut edges: Vec<_> = edges.into_iter().collect();
    edges.sort_unstable();
    Ok(Graph::new(n, edges)?)
}

/// Cubic graph with a triangle in place of every vertex of a random cubic graph.
fn triangles(n: usize, seed: u64) -> Outcome<Graph> {
    let base = Graph::random_regular(n / 3, 3, seed)?;
    let mut ports = vec![0; base.num_vertices()];
    let mut port = |v: u32| {
        ports[v as usize] += 1;
        3 * v as usize + ports[v as usize] - 1
    };
    let mut edges: Vec<_> = base
        .edges()
        .iter()
        .map(|&(u, v)| (port(u), port(v)))
        .collect();
    for v in 0..base.num_vertices() {
        edges.extend([
            (3 * v, 3 * v + 1),
            (3 * v + 1, 3 * v + 2),
            (3 * v, 3 * v + 2),
        ]);
    }
    Ok(Graph::new(3 * base.num_vertices(), edges)?)
}

/// QAOA correlations against two classical guides at equal work. Dividing by the degrees
/// keeps eigenvectors from settling on the few vertices of highest degree, so that guide is
/// the fair opponent on irregular graphs.
fn families() -> Outcome {
    type Family = (&'static str, usize, fn(u64) -> Outcome<Graph>);
    let families: [Family; 4] = [
        ("cubic", 3, |seed| Ok(Graph::random_regular(3000, 3, seed)?)),
        ("cubic of triangles", 3, |seed| triangles(3000, seed)),
        ("5-regular", 2, |seed| {
            Ok(Graph::random_regular(3000, 5, seed)?)
        }),
        ("sparse random, mean degree 4", 2, |seed| {
            sparse_random(3000, 4, seed)
        }),
    ];
    for (family, depth, build) in families {
        for seed in 0..5 {
            let graph = build(seed)?;
            let compiled = CompiledChronos::compile(&graph, depth, &ChronosOptions::default())?;
            // Good angles shrink with the degree, so every graph is tuned from the same start.
            let degree = 2.0 * graph.num_edges() as f64 / graph.num_vertices() as f64;
            let scale = (2.0 / (degree - 1.0)).sqrt();
            let mut angles = (
                BETA[..depth].to_vec(),
                GAMMA[..depth].iter().map(|g| g * scale).collect(),
            );
            let expected = tune(&compiled, &mut angles, 40)?;
            let zz = compiled.evaluate(&angles.0, &angles.1)?.zz;
            let normalized = graph
                .edges()
                .iter()
                .map(|&(u, v)| {
                    let product = graph.degree(u as usize) * graph.degree(v as usize);
                    -1.0 / (product as f64).sqrt()
                })
                .collect();
            let guides = [
                ("qaoa", zz),
                ("adjacency", vec![-1.0; graph.num_edges()]),
                ("normalized adjacency", normalized),
            ];
            for (guide, weights) in guides {
                let options = SpectralOptions::default();
                let starts = spectral_starts(&graph, &weights, &options)?;
                let found = improve_cuts(&graph, &starts.assignments, &SearchSchedule::default())?;
                let count = found.candidates.len() as f64;
                let rounded = found.candidates.iter().map(|c| c.initial).sum::<u64>() as f64;
                let best_greedy = found.candidates.iter().map(|c| c.greedy).max();
                println!(
                    "{{\"row\":\"families\",\"family\":{family:?},\"depth\":{depth},\
                     \"graph_seed\":{seed},\"edges\":{},\"evaluations\":{},\
                     \"qaoa_expected_cut\":{expected:?},\"guide\":{guide:?},\"converged\":{},\
                     \"mean_rounded_cut\":{:?},\"best_greedy_cut\":{},\"cut\":{}}}",
                    graph.num_edges(),
                    compiled.report().evaluations,
                    starts.eigenpairs.converged,
                    rounded / count,
                    best_greedy.unwrap_or(0),
                    found.cut_size
                );
            }
        }
    }
    Ok(())
}
