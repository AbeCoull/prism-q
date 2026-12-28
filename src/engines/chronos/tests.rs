use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::classes::ColoredCone;
use super::*;
use crate::circuit::Circuit;
use crate::circuits::maxcut_qaoa_circuit;
use crate::gates::Gate;
use crate::test_support::statevector;

/// `<Z...Z>` on each vertex set, from the whole state.
fn dense(graph: &Graph, beta: &[f64], gamma: &[f64], sets: &[Vec<usize>]) -> Vec<f64> {
    let state = statevector(&maxcut_qaoa_circuit(graph, beta, gamma));
    sets.iter()
        .map(|set| {
            let mask = set.iter().fold(0usize, |m, &v| m | 1 << v);
            let signed = |(i, a): (usize, &num_complex::Complex64)| {
                let odd = (i & mask).count_ones() & 1 == 1;
                if odd { -a.norm_sqr() } else { a.norm_sqr() }
            };
            state.iter().enumerate().map(signed).sum()
        })
        .collect()
}

fn edge_sets(graph: &Graph) -> Vec<Vec<usize>> {
    let pair = |&(u, v): &(u32, u32)| vec![u as usize, v as usize];
    graph.edges().iter().map(pair).collect()
}

fn random_graph(rng: &mut ChaCha8Rng, n: usize, density: f64, weighted: bool) -> Graph {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in u + 1..n {
            if rng.random::<f64>() < density {
                edges.push((u, v));
            }
        }
    }
    let graph = Graph::new(n, edges).unwrap();
    if !weighted {
        return graph;
    }
    // Few distinct values, so that grouping still finds equal cones.
    let weights = (0..graph.num_edges())
        .map(|_| [1.0, -0.75, 0.3, 0.0][rng.random_range(0..4)])
        .collect();
    graph.with_weights(weights).unwrap()
}

fn random_angles(rng: &mut ChaCha8Rng, depth: usize) -> Vec<f64> {
    let quarter = std::f64::consts::FRAC_PI_4;
    (0..depth)
        .map(|_| match rng.random_range(0..6) {
            0 => 0.0,
            1 => quarter * f64::from(rng.random_range(-4..5)),
            2 => quarter + 1e-9,
            _ => rng.random::<f64>() * 4.0 - 2.0,
        })
        .collect()
}

fn assert_close(label: &str, got: &[f64], want: &[f64], eps: f64) {
    crate::test_support::assert_close(label, got, want, eps);
}

fn relabel(graph: &Graph, rng: &mut ChaCha8Rng) -> Graph {
    use rand::seq::SliceRandom;
    let mut names: Vec<usize> = (0..graph.num_vertices()).collect();
    names.shuffle(rng);
    let edges = graph
        .edges()
        .iter()
        .map(|&(u, v)| (names[u as usize], names[v as usize]));
    Graph::new(graph.num_vertices(), edges).unwrap()
}

#[test]
fn correlations_match_the_statevector_on_random_graphs() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for case in 0..160 {
        let n = rng.random_range(2..10);
        let depth = rng.random_range(1..5);
        let density = [0.2, 0.35, 0.6][case % 3];
        let graph = random_graph(&mut rng, n, density, case % 2 == 1);
        let (beta, gamma) = (
            random_angles(&mut rng, depth),
            random_angles(&mut rng, depth),
        );
        let want = dense(&graph, &beta, &gamma, &edge_sets(&graph));
        for grouped in [true, false] {
            let options = ChronosOptions::default().with_group_cones(grouped);
            let compiled = CompiledChronos::compile(&graph, depth, &options).unwrap();
            let got = compiled.evaluate(&beta, &gamma).unwrap();
            assert_close(&format!("case {case}"), &got.zz, &want, 1e-11);
            assert!(got.imaginary_residual < 1e-11);
        }
    }
}

#[test]
fn quotient_route_matches_the_folded_route() {
    let mut rng = ChaCha8Rng::seed_from_u64(43);
    for case in 0..24 {
        let n = rng.random_range(3..9);
        let depth = rng.random_range(1..3);
        let graph = random_graph(&mut rng, n, 0.4, case % 2 == 1);
        let (beta, gamma) = (
            random_angles(&mut rng, depth),
            random_angles(&mut rng, depth),
        );
        let run = |route| {
            let options = ChronosOptions::default().with_route(route);
            let compiled = CompiledChronos::compile(&graph, depth, &options).unwrap();
            let gradient = compiled.expected_cut_and_gradient(&beta, &gamma).unwrap();
            (compiled.evaluate(&beta, &gamma).unwrap().zz, gradient)
        };
        let (folded, quotient) = (run(ChronosRoute::Folded), run(ChronosRoute::Quotient));
        assert_close(&format!("case {case}"), &folded.0, &quotient.0, 1e-11);
        assert_close("by beta", &folded.1.1, &quotient.1.1, 1e-10);
        assert_close("by gamma", &folded.1.2, &quotient.1.2, 1e-10);
    }
}

#[test]
fn gradients_match_central_differences() {
    let mut rng = ChaCha8Rng::seed_from_u64(44);
    for case in 0..12 {
        let depth = 1 + case % 4;
        let graph = random_graph(&mut rng, 8, 0.35, case % 2 == 0);
        let (beta, gamma) = (
            random_angles(&mut rng, depth),
            random_angles(&mut rng, depth),
        );
        let compiled = CompiledChronos::compile(&graph, depth, &ChronosOptions::default()).unwrap();
        let (value, by_beta, by_gamma) = compiled.expected_cut_and_gradient(&beta, &gamma).unwrap();
        let at = |beta: &[f64], gamma: &[f64]| compiled.expected_cut(beta, gamma).unwrap();
        assert!((value - at(&beta, &gamma)).abs() < 1e-11);
        let h = 1e-5;
        let shifted = |angles: &[f64], t: usize, by: f64| {
            let mut out = angles.to_vec();
            out[t] += by;
            out
        };
        for t in 0..depth {
            let slope = (at(&shifted(&beta, t, h), &gamma) - at(&shifted(&beta, t, -h), &gamma))
                / (2.0 * h);
            assert!((slope - by_beta[t]).abs() < 1e-7, "case {case} beta {t}");
            let slope = (at(&beta, &shifted(&gamma, t, h)) - at(&beta, &shifted(&gamma, t, -h)))
                / (2.0 * h);
            assert!((slope - by_gamma[t]).abs() < 1e-7, "case {case} gamma {t}");
        }
    }
}

#[test]
fn parities_of_vertex_sets_match_the_statevector() {
    let mut rng = ChaCha8Rng::seed_from_u64(45);
    for _ in 0..20 {
        let graph = random_graph(&mut rng, 8, 0.3, false);
        let depth = rng.random_range(1..4);
        let (beta, gamma) = (
            random_angles(&mut rng, depth),
            random_angles(&mut rng, depth),
        );
        let sets = vec![
            vec![0, 5],
            vec![3],
            vec![1, 2, 6],
            vec![7, 0, 3, 2],
            vec![4, 1],
        ];
        let options = ChronosOptions::default();
        let compiled = CompiledChronos::compile_parities(&graph, &sets, depth, &options).unwrap();
        let got = compiled.evaluate(&beta, &gamma).unwrap().zz;
        assert_close(
            "parities",
            &got,
            &dense(&graph, &beta, &gamma, &sets),
            1e-11,
        );
    }
}

#[test]
fn relabeling_a_graph_keeps_the_groups_and_permutes_the_values() {
    let mut rng = ChaCha8Rng::seed_from_u64(46);
    let (beta, gamma) = ([0.52, 0.42, 0.29], [0.38, 0.58, 0.76]);
    let graph = Graph::random_regular(200, 3, 42).unwrap();
    let other = relabel(&graph, &mut rng);
    let options = ChronosOptions::default();
    let run = |g: &Graph| {
        let compiled = CompiledChronos::compile(g, 3, &options).unwrap();
        let zz = compiled.evaluate(&beta, &gamma).unwrap().zz;
        (compiled.report().evaluations, zz)
    };
    let (a, b) = (run(&graph), run(&other));
    assert_eq!(a.0, b.0);
    // `relabel` keeps the edge order.
    assert_close("relabeled", &a.1, &b.1, 1e-12);
}

#[test]
fn isomorphism_separates_cones_that_color_refinement_does_not() {
    // One hexagon against two triangles, both hung off the measured edge in full, so every
    // vertex sees the same colors.
    let hub = |ring: &[(usize, usize)]| {
        let mut edges = vec![(0, 1)];
        edges.extend((2..8).flat_map(|v| [(0, v), (1, v)]));
        edges.extend_from_slice(ring);
        let graph = Graph::new(8, edges).unwrap();
        let classes = WeightClasses::new(&graph, &[]);
        let cone = ConeGrower::new(&graph, &classes, 2)
            .grow([0, 1], 64)
            .unwrap();
        ColoredCone::new(cone)
    };
    let hexagon = hub(&[(2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (2, 7)]);
    let shuffled = hub(&[(2, 5), (5, 3), (3, 7), (7, 4), (4, 6), (6, 2)]);
    let triangles = hub(&[(2, 3), (3, 4), (2, 4), (5, 6), (6, 7), (5, 7)]);
    assert_eq!(hexagon.key, triangles.key);
    assert!(hexagon.is_isomorphic(&shuffled));
    assert!(!hexagon.is_isomorphic(&triangles));
}

#[test]
fn recompiling_after_an_edge_swap_plans_only_what_changed() {
    let graph = Graph::random_regular(400, 3, 42).unwrap();
    let options = ChronosOptions::default();
    let before = CompiledChronos::compile(&graph, 3, &options).unwrap();
    let mut edges: Vec<_> = edge_sets(&graph).iter().map(|e| (e[0], e[1])).collect();
    edges.remove(17);
    let changed = Graph::new(400, edges).unwrap();
    let after = before.recompile(&changed).unwrap();
    let fresh = CompiledChronos::compile(&changed, 3, &options).unwrap();
    assert_eq!(after.report().evaluations, fresh.report().evaluations);
    assert!(after.report().reused > 0);
    let (beta, gamma) = ([0.5, 0.4, 0.2], [0.3, 0.6, 0.8]);
    let (a, b) = (after.evaluate(&beta, &gamma), fresh.evaluate(&beta, &gamma));
    assert_close("recompiled", &a.unwrap().zz, &b.unwrap().zz, 1e-12);
}

#[test]
fn unusable_input_and_oversized_cones_are_refused() {
    let graph = Graph::random_regular(30, 3, 42).unwrap();
    let options = ChronosOptions::default();
    assert!(CompiledChronos::compile(&graph, 0, &options).is_err());
    for sets in [vec![], vec![vec![]], vec![vec![1, 1]], vec![vec![30]]] {
        assert!(CompiledChronos::compile_parities(&graph, &sets, 1, &options).is_err());
    }
    let compiled = CompiledChronos::compile(&graph, 2, &options).unwrap();
    assert!(compiled.evaluate(&[0.1], &[0.1, 0.2]).is_err());
    assert!(compiled.evaluate(&[0.1, f64::NAN], &[0.1, 0.2]).is_err());
    let tight = [
        options.clone().with_max_cone_vertices(8),
        options
            .clone()
            .with_route(ChronosRoute::Folded)
            .with_max_message_bits(3),
        options
            .with_route(ChronosRoute::Folded)
            .with_max_workspace_bytes(64),
    ];
    for options in tight {
        let refused = CompiledChronos::compile(&graph, 3, &options);
        assert!(matches!(refused, Err(PrismError::ResourceLimit(_))));
    }
}

#[test]
fn edgeless_graphs_compile_to_nothing() {
    let graph = Graph::new(5, []).unwrap();
    let compiled = CompiledChronos::compile(&graph, 2, &ChronosOptions::default()).unwrap();
    assert_eq!(
        compiled.expected_cut(&[0.1, 0.2], &[0.3, 0.4]).unwrap(),
        0.0
    );
}

#[test]
fn a_recognized_circuit_gives_back_its_graph_and_angles() {
    let mut rng = ChaCha8Rng::seed_from_u64(47);
    let (beta, gamma) = (vec![0.5, -0.4], vec![0.3, 0.7]);
    let mut plain = random_graph(&mut rng, 7, 0.5, false);
    let mut sorted: Vec<_> = edge_sets(&plain).iter().map(|e| (e[0], e[1])).collect();
    sorted.sort_unstable();
    plain = Graph::new(7, sorted).unwrap();
    let circuit = maxcut_qaoa_circuit(&plain, &beta, &gamma);
    let found = QaoaCircuit::recognize(&circuit).unwrap();
    assert_eq!((&found.graph, &found.gamma), (&plain, &gamma));
    assert_close("beta", &found.beta, &beta, 1e-15);

    let weights: Vec<f64> = (0..plain.num_edges()).map(|e| 0.5 + e as f64).collect();
    let weighted = plain.clone().with_weights(weights).unwrap();
    let circuit = maxcut_qaoa_circuit(&weighted, &beta, &gamma);
    let found = QaoaCircuit::recognize(&circuit).unwrap();
    let sets = edge_sets(&weighted);
    let compiled = CompiledChronos::compile(&found.graph, 2, &ChronosOptions::default()).unwrap();
    let got = compiled.evaluate(&found.beta, &found.gamma).unwrap().zz;
    assert_close(
        "weighted",
        &got,
        &dense(&weighted, &beta, &gamma, &sets),
        1e-11,
    );
}

#[test]
fn recognition_refuses_circuits_that_only_resemble_qaoa() {
    use crate::gates::Gate;
    let graph = Graph::new(3, [(0, 1), (1, 2)]).unwrap();
    let base = maxcut_qaoa_circuit(&graph, &[0.5, 0.4], &[0.3, 0.7]);
    assert!(QaoaCircuit::recognize(&base).is_ok());
    let edits: [(&str, Gate, &[usize]); 4] = [
        ("trailing cost gate", Gate::Rzz(0.2), &[0, 1]),
        ("trailing mixer", Gate::Rx(0.2), &[0]),
        ("second Hadamard", Gate::H, &[1]),
        ("foreign gate", Gate::T, &[2]),
    ];
    for (name, gate, targets) in edits {
        let mut c = base.clone();
        c.add_gate(gate, targets);
        assert!(QaoaCircuit::recognize(&c).is_err(), "{name}");
    }
    assert!(QaoaCircuit::recognize(&crate::circuits::qaoa_circuit(4, 2, 42)).is_err());
}

#[test]
fn a_cone_too_wide_for_any_route_is_refused() {
    let pairs = |n: u32| (0..n).flat_map(move |u| (u + 1..n).map(move |v| (u, v)));
    let order = order::search(130, pairs(130), 3, 1);
    assert_eq!(order.sequence.len(), 130);
    assert_eq!(order.work, u128::MAX);

    let complete = Graph::new(68, pairs(68).map(|(u, v)| (u as usize, v as usize))).unwrap();
    let options = ChronosOptions::default().with_order_restarts(1);
    let refused = CompiledChronos::compile_parities(&complete, &[vec![0]], 2, &options);
    assert!(matches!(refused, Err(PrismError::ResourceLimit(_))));
}

#[cfg(feature = "parallel")]
#[test]
fn thread_count_does_not_decide_what_a_memory_limit_refuses() {
    let graph = Graph::random_regular(60, 3, 7).unwrap();
    let (beta, gamma) = ([0.5, 0.3, 0.2], [0.4, 0.6, 0.8]);
    let run = |threads: usize, options: &ChronosOptions| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(|| {
            let compiled = CompiledChronos::compile(&graph, 3, options)?;
            let value = compiled.expected_cut(&beta, &gamma)?;
            let gradient = compiled.expected_cut_and_gradient(&beta, &gamma);
            let report = compiled.report();
            Ok::<_, PrismError>((report.folded, report.parity, value, gradient.ok()))
        })
    };
    let options = ChronosOptions::default().with_order_restarts(2);
    let compiled = CompiledChronos::compile(&graph, 3, &options).unwrap();
    let (value, gradient) = (compiled.memory.value, compiled.memory.gradient);
    let entries = 64 * (2 * 3 + 2 + 2 * 3);
    let limits = [value.largest, gradient.largest + entries, 400_000];
    for (limit, gradients) in limits.into_iter().zip([false, true, false]) {
        let options = options.clone().with_max_workspace_bytes(limit as usize);
        let one = run(1, &options).unwrap();
        assert_eq!(one.3.is_some(), gradients);
        for threads in [2, 5, 16] {
            assert_eq!(run(threads, &options).unwrap(), one, "{threads} threads");
        }
    }
    let options = options.with_max_workspace_bytes(value.largest as usize - 1);
    let refused = run(4, &options.with_route(ChronosRoute::Folded));
    assert!(matches!(refused, Err(PrismError::ResourceLimit(_))));
}

#[test]
fn compiled_pauli_graphs_share_one_memory_limit() {
    let graph = Graph::random_regular(60, 3, 7).unwrap();
    let options = ChronosOptions::default().with_route(ChronosRoute::Quotient);
    let compiled = CompiledChronos::compile(&graph, 2, &options).unwrap();
    let held = compiled.memory.graphs as usize;
    assert!(compiled.report().workspace_bytes > 0);
    let tight = options.with_max_workspace_bytes(2 * held - 2);
    let refused = CompiledChronos::compile(&graph, 2, &tight);
    assert!(matches!(refused, Err(PrismError::ResourceLimit(_))));
}

#[test]
fn angles_that_overflow_once_scaled_are_refused() {
    let edge = Graph::new(2, [(0, 1)]).unwrap();
    let heavy = edge.clone().with_weights(vec![1e200]).unwrap();
    for (graph, beta, gamma) in [(&heavy, 0.3, 1e200), (&edge, 1.7e308, 0.3)] {
        let compiled = CompiledChronos::compile(graph, 1, &ChronosOptions::default()).unwrap();
        assert!(compiled.evaluate(&[beta], &[gamma]).is_err());
        assert!(
            compiled
                .expected_cut_and_gradient(&[beta], &[gamma])
                .is_err()
        );
    }
}

#[test]
fn weights_of_earlier_graphs_do_not_pile_up() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut ring = || {
        let ring = Graph::new(8, (0..8).map(|v| (v, (v + 1) % 8))).unwrap();
        let weights = (0..8).map(|_| rng.random::<f64>()).collect();
        ring.with_weights(weights).unwrap()
    };
    let options = ChronosOptions::default();
    let mut compiled = CompiledChronos::compile(&ring(), 2, &options).unwrap();
    for _ in 0..20 {
        let graph = ring();
        compiled = compiled.recompile(&graph).unwrap();
        assert!(compiled.weights.len() <= 2 * 8 + 16);
        let fresh = CompiledChronos::compile(&graph, 2, &options).unwrap();
        let angles = ([0.3, 0.2], [0.4, 0.7]);
        let values = [&compiled, &fresh].map(|c| c.evaluate(&angles.0, &angles.1).unwrap().zz);
        assert_close("recompiled", &values[0], &values[1], 1e-12);
    }
}

#[test]
fn recognition_refuses_large_angles_that_only_agree_relatively() {
    let mut circuit = Circuit::new(3, 0);
    (0..3).for_each(|q| circuit.add_gate(Gate::H, &[q]));
    circuit.add_gate(Gate::Rzz(0.7), &[0, 1]);
    circuit.add_gate(Gate::Rzz(0.7), &[1, 2]);
    for (q, angle) in [1e12, 1e12 + 0.9, 1e12].into_iter().enumerate() {
        circuit.add_gate(Gate::Rx(angle), &[q]);
    }
    assert!(QaoaCircuit::recognize(&circuit).is_err());
}
