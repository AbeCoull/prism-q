use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::spaces::{Algebra, Space};
use super::system::{Affine, Angle, Factor, Scopes, System};
use super::tree::{self, Shape};
use super::{Contraction, ParityLimits, ParityPlan, ParityRefusal, ParityStats, ParityWorkspace};
use crate::circuit::Circuit;
use crate::gates::Gate;
use crate::test_support::statevector;

const SEED: u64 = 42;

#[derive(Clone)]
struct Cone {
    vertices: usize,
    edges: Vec<(u32, u32, u32)>,
    roots: (u32, u32),
    dist: Vec<u32>,
}

/// Vertices within `depth` of the roots, without the edges between two of the last shell.
fn cone(vertices: usize, edges: &[(u32, u32)], roots: (u32, u32), depth: usize) -> Cone {
    let mut dist = vec![u32::MAX; vertices];
    dist[roots.0 as usize] = 0;
    dist[roots.1 as usize] = 0;
    for step in 0..depth as u32 {
        for &(u, v) in edges {
            for (u, v) in [(u as usize, v as usize), (v as usize, u as usize)] {
                if dist[u] == step && dist[v] == u32::MAX {
                    dist[v] = step + 1;
                }
            }
        }
    }
    let mut local = vec![u32::MAX; vertices];
    let mut near = Vec::new();
    for (v, &d) in dist.iter().enumerate().filter(|(_, d)| **d != u32::MAX) {
        local[v] = near.len() as u32;
        near.push(d);
    }
    let edges = edges
        .iter()
        .filter(|&&(u, v)| dist[u as usize].min(dist[v as usize]) < depth as u32)
        .map(|&(u, v)| (local[u as usize], local[v as usize], 0))
        .collect();
    Cone {
        vertices: near.len(),
        edges,
        roots: (local[roots.0 as usize], local[roots.1 as usize]),
        dist: near,
    }
}

impl Cone {
    fn compile(&self, depth: usize, limits: &ParityLimits) -> Result<ParityPlan, ParityRefusal> {
        ParityPlan::compile(
            self.vertices,
            &self.edges,
            self.roots,
            &self.dist,
            depth,
            limits,
        )
    }

    fn plan(&self, depth: usize) -> ParityPlan {
        self.compile(depth, &ParityLimits::default()).unwrap()
    }
}

/// Coupling map of the 127-qubit heavy-hex processors.
fn heavy_hex() -> Vec<(u32, u32)> {
    let rows = [
        (0, 13),
        (18, 32),
        (37, 51),
        (56, 70),
        (75, 89),
        (94, 108),
        (113, 126),
    ];
    let bridges = [
        (14, 0, 18),
        (33, 20, 39),
        (52, 37, 56),
        (71, 58, 77),
        (90, 75, 94),
        (109, 96, 114),
    ];
    let mut edges: Vec<(u32, u32)> = rows
        .iter()
        .flat_map(|&(first, last)| (first..last).map(|i| (i, i + 1)))
        .collect();
    for (bridge, above, below) in bridges {
        for k in 0..4 {
            edges.push((above + 4 * k, bridge + k));
            edges.push((bridge + k, below + 4 * k));
        }
    }
    edges
}

/// Tree around an edge of a cubic graph without short cycles.
fn cubic_tree(depth: usize) -> (usize, Vec<(u32, u32)>) {
    let mut edges = vec![(0, 1)];
    let mut shell = vec![0u32, 1];
    let mut vertices = 2;
    for _ in 0..depth {
        let mut next = Vec::new();
        for v in shell {
            for _ in 0..2 {
                edges.push((v, vertices));
                next.push(vertices);
                vertices += 1;
            }
        }
        shell = next;
    }
    (vertices as usize, edges)
}

fn heavy_hex_cone(depth: usize) -> Cone {
    cone(127, &heavy_hex(), (62, 63), depth)
}

fn dense(
    vertices: usize,
    edges: &[(u32, u32, u32)],
    roots: (u32, u32),
    beta: &[f64],
    gamma: &[f64],
    weights: &[f64],
) -> f64 {
    let mut circuit = Circuit::new(vertices, 0);
    for v in 0..vertices {
        circuit.add_gate(Gate::H, &[v]);
    }
    for (b, g) in beta.iter().zip(gamma) {
        for &(u, v, w) in edges {
            circuit.add_gate(
                Gate::Rzz(-g * weights[w as usize]),
                &[u as usize, v as usize],
            );
        }
        for v in 0..vertices {
            circuit.add_gate(Gate::Rx(2.0 * b), &[v]);
        }
    }
    statevector(&circuit)
        .iter()
        .enumerate()
        .map(|(x, a)| match (x >> roots.0 ^ x >> roots.1) & 1 {
            0 => a.norm_sqr(),
            _ => -a.norm_sqr(),
        })
        .sum()
}

struct Instance {
    vertices: usize,
    edges: Vec<(u32, u32, u32)>,
    weights: Vec<f64>,
    depth: usize,
}

fn random_graph(rng: &mut ChaCha8Rng, density: f64) -> Instance {
    let vertices = rng.random_range(2..8usize);
    let weights = (0..rng.random_range(1..5))
        .map(|_| rng.random_range(-1.5..2.0))
        .collect::<Vec<f64>>();
    let mut edges = Vec::new();
    for v in 0..vertices as u32 {
        for u in 0..v {
            if rng.random::<f64>() < density {
                edges.push((u, v, rng.random_range(0..weights.len() as u32)));
            }
        }
    }
    Instance {
        vertices,
        edges,
        weights,
        depth: rng.random_range(1..4),
    }
}

/// Compare every pair of an instance with the dense state, and return the largest number
/// of free bits seen.
#[track_caller]
fn check(instance: &Instance, beta: &[f64], gamma: &[f64], ws: &mut ParityWorkspace) -> usize {
    let Instance {
        vertices,
        edges,
        weights,
        depth,
    } = instance;
    let pairs: Vec<(u32, u32)> = edges.iter().map(|e| (e.0, e.1)).collect();
    let mut free = 0;
    for roots in [(0, 1), (0, *vertices as u32 - 1)] {
        let mut dist = cone_distances(*vertices, &pairs, roots);
        for loose in [false, true] {
            if loose {
                dist.fill(0);
            }
            let plan = ParityPlan::compile(
                *vertices,
                edges,
                roots,
                &dist,
                *depth,
                &ParityLimits::default(),
            )
            .unwrap();
            let got = plan.eval(beta, gamma, weights, ws);
            let want = dense(*vertices, edges, roots, beta, gamma, weights);
            assert!(
                (got - want).abs() < 1e-11 && ws.residual().abs() < 1e-11,
                "{edges:?} {roots:?} p={depth}: {got} + {}i, want {want}",
                ws.residual()
            );
            free = free.max(plan.report().free_bits);
        }
    }
    free
}

fn cone_distances(vertices: usize, edges: &[(u32, u32)], roots: (u32, u32)) -> Vec<u32> {
    let mut dist = vec![u32::MAX; vertices];
    dist[roots.0 as usize] = 0;
    dist[roots.1 as usize] = 0;
    for _ in 0..vertices {
        for &(u, v) in edges {
            let (u, v) = (u as usize, v as usize);
            let near = dist[u].min(dist[v]).saturating_add(1);
            dist[u] = dist[u].min(near);
            dist[v] = dist[v].min(near);
        }
    }
    dist
}

#[test]
fn random_weighted_graphs_match_the_statevector() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut ws = ParityWorkspace::default();
    let mut widest = 0;
    for case in 0..120 {
        let instance = random_graph(&mut rng, [0.25, 0.45, 0.7][case % 3]);
        let mut angles = || -> Vec<f64> {
            (0..instance.depth)
                .map(|_| rng.random_range(-3.0..3.0))
                .collect()
        };
        let (beta, gamma) = (angles(), angles());
        widest = widest.max(check(&instance, &beta, &gamma, &mut ws));
    }
    assert!(
        widest >= 20,
        "the instances stay trivial: {widest} free bits"
    );
}

#[test]
fn clifford_and_nearly_clifford_angles_match_the_statevector() {
    use std::f64::consts::PI;
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut ws = ParityWorkspace::default();
    for case in 0..60 {
        let mut instance = random_graph(&mut rng, 0.5);
        instance.weights = vec![1.0, -1.0, 2.0, 0.0];
        let shift = [0.0, 1e-9, -1e-5][case % 3];
        let mut angles = |unit: f64| -> Vec<f64> {
            (0..instance.depth)
                .map(|_| f64::from(rng.random_range(-3..4)) * unit + shift)
                .collect()
        };
        let (beta, gamma) = (angles(PI / 4.0), angles(PI / 2.0));
        check(&instance, &beta, &gamma, &mut ws);
    }
}

#[test]
fn odd_cycles_and_isolated_vertices_match_the_statevector() {
    let mut ws = ParityWorkspace::default();
    for cycle in [3u32, 5, 7] {
        let edges = (0..cycle).map(|v| (v, (v + 1) % cycle, v % 2)).collect();
        for isolated in [0, 1] {
            let instance = Instance {
                vertices: cycle as usize + isolated,
                edges: Vec::clone(&edges),
                weights: vec![1.0, -0.6],
                depth: 3,
            };
            check(&instance, &[0.3, 0.9, 0.2], &[0.8, -0.4, 1.1], &mut ws);
        }
    }
}

#[test]
fn unreachable_strings_are_exactly_zero() {
    let mut ws = ParityWorkspace::default();
    let limits = ParityLimits::default();
    let bare = ParityPlan::compile(3, &[], (0, 2), &[0, 9, 0], 4, &limits).unwrap();
    assert_eq!(bare.eval(&[0.3; 4], &[0.7; 4], &[], &mut ws), 0.0);
    assert_eq!(bare.report(), ParityStats::default());
    // The roots sit in two components, so the Z mask of each keeps odd weight.
    let edges = [(0, 1, 0), (2, 3, 0)];
    let split = ParityPlan::compile(4, &edges, (0, 2), &[0, 1, 0, 1], 2, &limits).unwrap();
    assert_eq!(split.eval(&[0.3; 2], &[0.7; 2], &[1.0], &mut ws), 0.0);
    let none = ParityPlan::compile(2, &[(0, 1, 0)], (0, 1), &[0, 0], 0, &limits).unwrap();
    assert_eq!(none.eval(&[], &[], &[1.0], &mut ws), 0.0);
    let same = ParityPlan::compile(2, &[(0, 1, 0)], (1, 1), &[1, 0], 2, &limits).unwrap();
    assert_eq!(same.eval(&[0.3; 2], &[0.7; 2], &[1.0], &mut ws), 1.0);
}

struct Affines {
    free: usize,
    factors: Vec<Factor>,
    trig: Vec<(f64, f64)>,
}

impl Affines {
    fn random(rng: &mut ChaCha8Rng) -> Self {
        let free = rng.random_range(0..11usize);
        let count = rng.random_range(0..14u32);
        // A mask short of some columns leaves free bits that no factor reads.
        let mask = rng.random_range(0..1u64 << free) | rng.random_range(0..1u64 << free);
        let factors = (0..count)
            .map(|layer| {
                let mut form = || Affine {
                    form: vec![rng.random::<u64>() & rng.random::<u64>() & mask],
                    constant: rng.random(),
                };
                Factor {
                    angle: Angle::Mixer { layer },
                    activation: form(),
                    branch: form(),
                }
            })
            .collect();
        let trig = (0..count).map(|_| {
            let theta: f64 = rng.random_range(-3.0..3.0);
            (theta.cos(), theta.sin())
        });
        Self {
            free,
            factors,
            trig: trig.collect(),
        }
    }

    fn scopes(&self) -> Scopes {
        let factors = self.factors.iter().map(|f| {
            let both = f.activation.form[0] | f.branch.form[0];
            (0..64).filter(|v| both >> v & 1 == 1).collect()
        });
        Scopes {
            vars: self.free,
            factors: factors.collect(),
            extra: Vec::new(),
        }
    }

    fn enumerate(&self) -> Complex64 {
        let value = |a: &Affine, y: u64| (a.form[0] & y).count_ones() % 2 == 1;
        (0..1u64 << self.free)
            .map(|y| {
                self.factors
                    .iter()
                    .zip(&self.trig)
                    .map(|(f, &(cos, sin))| {
                        let active = value(&f.activation, y) ^ f.activation.constant;
                        let branch = value(&f.branch, y) ^ f.branch.constant;
                        match (active, branch) {
                            (false, false) => Complex64::ONE,
                            (false, true) => Complex64::ZERO,
                            (true, false) => cos.into(),
                            (true, true) => Complex64::new(0.0, sin),
                        }
                    })
                    .product::<Complex64>()
            })
            .sum()
    }
}

fn slot(factor: &Factor) -> usize {
    match factor.angle {
        Angle::Mixer { layer } => layer as usize,
        Angle::Cost { .. } => unreachable!("the random systems use mixers only"),
    }
}

#[test]
fn random_affine_systems_match_enumeration() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut ws = ParityWorkspace::default();
    let (mut unread, mut transformed) = (0, 0);
    for _ in 0..400 {
        let system = Affines::random(&mut rng);
        let (contraction, stats) = Contraction::compile(
            system.free,
            &system.factors,
            &[&system.scopes()],
            slot,
            &ParityLimits::default(),
        )
        .unwrap();
        let (re, im) = contraction.eval(&system.trig, &mut ws);
        let want = system.enumerate();
        let got = Complex64::new(re, im);
        assert!(
            (got - want).norm() < 1e-11 * (1.0 + want.norm()),
            "{got} {want}"
        );
        unread += usize::from(contraction.unread > 0);
        transformed += usize::from(stats.product_bits < stats.join_bits);
    }
    assert!(unread > 20 && transformed > 20, "{unread} {transformed}");
}

/// Every vector of a span, as a set of packed values.
fn vectors(forms: &[u64]) -> std::collections::BTreeSet<u64> {
    let mut all = std::collections::BTreeSet::from([0]);
    for f in forms {
        let shifted: Vec<u64> = all.iter().map(|v| v ^ f).collect();
        all.extend(shifted);
    }
    all
}

#[test]
fn interfaces_and_join_ranks_match_counted_dimensions() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let log = |set: &std::collections::BTreeSet<u64>| set.len().trailing_zeros() as usize;
    let mut checked = 0;
    for _ in 0..80 {
        let system = Affines::random(&mut rng);
        if system.factors.is_empty() {
            continue;
        }
        let mut algebra = Algebra::new(system.free);
        let spans: Vec<Space> = system
            .factors
            .iter()
            .map(|f| {
                let mut forms = Space::empty(1);
                forms.push(&f.activation.form);
                forms.push(&f.branch.form);
                algebra.complement(&[&Space::empty(1)], &forms)
            })
            .collect();
        let limits = ParityLimits::default();
        let found = tree::search(&spans, &[&system.scopes()], &limits, &mut algebra);
        let ranked = found.ranked;
        let nodes = ranked.exposed.len();
        let mut inside = vec![vec![false; spans.len()]; nodes];
        for &node in ranked.tree.top_down().iter().rev() {
            match ranked.tree.kids(node) {
                None => inside[node][node] = true,
                Some([a, b]) => {
                    let both = inside[a].iter().zip(&inside[b]);
                    inside[node] = both
                        .map(|(&x, &y)| {
                            assert!(!(x && y));
                            x || y
                        })
                        .collect();
                }
            }
        }
        assert!(inside[ranked.tree.root].iter().all(|&i| i));
        let forms = |node: usize, side: bool| -> Vec<u64> {
            (0..spans.len())
                .filter(|&leaf| inside[node][leaf] == side)
                .flat_map(|leaf| spans[leaf].rows().map(|r| r[0]).collect::<Vec<_>>())
                .collect()
        };
        let exposed = |node: usize| {
            vectors(
                &ranked.exposed[node]
                    .rows()
                    .map(|r| r[0])
                    .collect::<Vec<_>>(),
            )
        };
        for node in 0..nodes {
            let own = vectors(&forms(node, true));
            let rest = vectors(&forms(node, false));
            let all = vectors(&[forms(node, true), forms(node, false)].concat());
            let shared: std::collections::BTreeSet<u64> =
                own.intersection(&rest).copied().collect();
            assert_eq!(exposed(node), shared);
            assert_eq!(
                ranked.exposed[node].dim(),
                log(&own) + log(&rest) - log(&all)
            );
            if let Some([a, b]) = ranked.tree.kids(node) {
                let (left, right) = (exposed(a), exposed(b));
                let union: Vec<u64> = left.iter().chain(&right).copied().collect();
                let common: Vec<u64> = left.intersection(&right).copied().collect();
                let kept: Vec<u64> = shared.iter().copied().chain(common).collect();
                let shape = Shape::of(
                    &ranked.exposed[a],
                    &ranked.exposed[b],
                    &ranked.exposed[node],
                    &mut algebra,
                );
                assert_eq!(shape.join, log(&vectors(&union)));
                assert_eq!(shape.product, log(&vectors(&kept)));
                checked += 1;
            }
        }
    }
    assert!(checked > 200);
}

#[test]
fn heavy_hex_matches_recorded_values() {
    let edges = heavy_hex();
    assert_eq!(edges.len(), 144);
    let recorded = [
        -0.34164720985578934,
        -0.2883502867703793,
        -0.23557376508442512,
        -0.3341905536033607,
        -0.4156114920967003,
        -0.2751248370345146,
    ];
    let mut ws = ParityWorkspace::default();
    for (i, want) in recorded.into_iter().enumerate() {
        let depth = i + 1;
        let plan = heavy_hex_cone(depth).plan(depth);
        let got = plan.eval(&vec![0.24; depth], &vec![0.83; depth], &[1.0], &mut ws);
        assert!((got - want).abs() < 1e-12, "p={depth}: {got}, want {want}");
        assert!(ws.residual().abs() < 1e-12);
        if depth >= 5 {
            assert!(plan.report().decisions > 128);
        }
    }
}

#[test]
fn cubic_trees_match_the_statevector() {
    let mut ws = ParityWorkspace::default();
    let (beta, gamma) = ([0.52, 0.42], [0.38, 0.58]);
    for depth in [1, 2] {
        let (vertices, edges) = cubic_tree(depth);
        let cone = cone(vertices, &edges, (0, 1), depth);
        let (b, g) = (&beta[..depth], &gamma[..depth]);
        let got = cone.plan(depth).eval(b, g, &[1.3], &mut ws);
        let want = dense(vertices, &cone.edges, (0, 1), b, g, &[1.3]);
        assert!((got - want).abs() < 1e-11, "p={depth}: {got}, want {want}");
    }
}

#[test]
fn caps_refuse_with_the_exceeded_size() {
    let cone = heavy_hex_cone(5);
    let base = ParityLimits::default();
    let stats = cone.plan(5).report();
    let refusal = |limits| cone.compile(5, &limits).err();
    let max_product_bits = stats.product_bits - 1;
    assert_eq!(
        refusal(ParityLimits {
            max_product_bits,
            ..base
        }),
        Some(ParityRefusal::ProductBits {
            required: stats.product_bits,
            limit: max_product_bits
        })
    );
    let max_work = stats.work - 1;
    assert_eq!(
        refusal(ParityLimits { max_work, ..base }),
        Some(ParityRefusal::Work {
            required: stats.work,
            limit: max_work
        })
    );
    assert!(matches!(
        refusal(ParityLimits {
            max_bytes: 1000,
            ..base
        }),
        Some(ParityRefusal::SearchBytes { limit: 1000, .. })
    ));
    let limits = ParityLimits {
        max_bytes: 16 << 20,
        restarts: 0,
        ..base
    };
    match heavy_hex_cone(7).compile(7, &limits).err() {
        Some(ParityRefusal::WorkspaceBytes { required, limit }) => assert!(required > limit),
        other => panic!("expected a refusal on workspace bytes, got {other:?}"),
    }
}

#[test]
fn an_infeasible_depth_is_refused() {
    let cone = heavy_hex_cone(12);
    let limits = ParityLimits {
        restarts: 0,
        search_work: 1 << 22,
        ..ParityLimits::default()
    };
    match cone.compile(12, &limits).err() {
        Some(ParityRefusal::ProductBits { required, limit }) => assert!(required > limit),
        other => panic!("expected a refusal on product bits, got {other:?}"),
    }
}

#[test]
fn plans_and_values_are_deterministic_across_workspaces() {
    let cones: Vec<(usize, Cone)> = [5, 2, 4, 1, 3]
        .into_iter()
        .map(|depth| (depth, heavy_hex_cone(depth)))
        .collect();
    let run = |ws: &mut ParityWorkspace, depth: usize, plan: &ParityPlan| {
        let beta: Vec<f64> = (0..depth).map(|t| 0.5 - 0.09 * t as f64).collect();
        let gamma: Vec<f64> = (0..depth).map(|t| 0.4 + 0.11 * t as f64).collect();
        plan.eval(&beta, &gamma, &[0.9], ws).to_bits()
    };
    let mut shared = ParityWorkspace::default();
    for _ in 0..2 {
        for (depth, cone) in &cones {
            let (a, b) = (cone.plan(*depth), cone.plan(*depth));
            assert_eq!(a.report(), b.report());
            let fresh = run(&mut ParityWorkspace::default(), *depth, &a);
            assert_eq!(run(&mut shared, *depth, &a), fresh);
            assert_eq!(run(&mut shared, *depth, &b), fresh);
        }
    }
}

#[test]
fn native_scopes_cover_the_free_forms() {
    let cone = heavy_hex_cone(4);
    let system = System::build(cone.vertices, &cone.edges, cone.roots, &cone.dist, 4).unwrap();
    let free = system.free_scopes();
    assert_eq!(system.native.factors.len(), system.factors.len());
    assert_eq!(free.factors.len(), system.factors.len());
    assert_eq!(system.decisions - system.constraint_rank, system.free);
}
