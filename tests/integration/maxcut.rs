//! MaxCut correlations, search and certificates against independently computed values.

use prism_q::circuits::maxcut_qaoa_circuit;
use prism_q::engines::chronos::{ChronosOptions, ChronosRoute, CompiledChronos, QaoaCircuit};
use prism_q::graphs::Graph;
use prism_q::optimization::{
    ClassicalStart, CutAssignment, CutBound, MaxCut, MaxCutOptions, Termination, verify_cut,
};

/// One graph of the fixture, whose probabilities a dense evolution written apart from this
/// crate produced.
struct Case {
    graph: Graph,
    beta: Vec<f64>,
    gamma: Vec<f64>,
    p_cut: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let numbers = |field: &str| -> Vec<f64> {
        field
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect()
    };
    include_str!("../fixtures/maxcut_dense_cases.csv")
        .lines()
        .skip(1)
        .map(|row| {
            let fields: Vec<&str> = row.split(',').collect();
            let (mut edges, mut weights) = (Vec::new(), Vec::new());
            for edge in fields[2].split(';').filter(|e| !e.is_empty()) {
                let (ends, weight) = edge.split_once(':').unwrap();
                let (u, v) = ends.split_once('-').unwrap();
                edges.push((u.parse().unwrap(), v.parse().unwrap()));
                weights.push(weight.parse().unwrap());
            }
            Case {
                graph: Graph::new(fields[1].parse().unwrap(), edges)
                    .and_then(|g| g.with_weights(weights))
                    .unwrap(),
                beta: numbers(fields[3]),
                gamma: numbers(fields[4]),
                p_cut: numbers(fields[5]),
            }
        })
        .collect()
}

fn assert_probabilities(label: &str, case: &Case, compiled: &CompiledChronos) {
    let got = compiled.evaluate(&case.beta, &case.gamma).unwrap();
    let got = got.cut_probabilities();
    assert_eq!(got.len(), case.p_cut.len());
    for (e, (got, want)) in got.iter().zip(&case.p_cut).enumerate() {
        assert!((got - want).abs() < 1e-11, "{label} edge {e}: {got} {want}");
    }
}

#[test]
fn edge_probabilities_match_the_fixture_on_every_route() {
    let cases = cases();
    assert_eq!(cases.len(), 40);
    for (i, case) in cases.iter().enumerate() {
        let depth = case.beta.len();
        for route in [
            ChronosRoute::Folded,
            ChronosRoute::Parity,
            ChronosRoute::Quotient,
        ] {
            // Propagation multiplies strings with depth on the dense cases.
            if route == ChronosRoute::Quotient && depth > 2 {
                continue;
            }
            let options = ChronosOptions::default().with_route(route);
            let compiled = CompiledChronos::compile(&case.graph, depth, &options).unwrap();
            assert_probabilities(&format!("case {i} {route:?}"), case, &compiled);
        }
    }
}

#[test]
fn recognized_circuits_reproduce_the_fixture() {
    for (i, case) in cases().iter().enumerate() {
        if case.gamma.iter().all(|&g| g == 0.0) || case.graph.num_edges() == 0 {
            continue;
        }
        let circuit = maxcut_qaoa_circuit(&case.graph, &case.beta, &case.gamma);
        let found = QaoaCircuit::recognize(&circuit).unwrap();
        let options = ChronosOptions::default();
        let compiled = CompiledChronos::compile(&found.graph, case.beta.len(), &options).unwrap();
        let zz = compiled.evaluate(&found.beta, &found.gamma).unwrap();
        // Recognition sorts the edges.
        for (&(u, v), got) in found.graph.edges().iter().zip(zz.cut_probabilities()) {
            let e = case
                .graph
                .edges()
                .iter()
                .position(|&e| e == (u, v))
                .unwrap();
            assert!((got - case.p_cut[e]).abs() < 1e-11, "case {i} edge {u} {v}");
        }
    }
}

fn maximum_cut(graph: &Graph) -> u64 {
    let n = graph.num_vertices();
    (0..1u64 << (n - 1))
        .map(|sides| {
            let cut = |&&(u, v): &&(u32, u32)| (sides >> u ^ sides >> v) & 1 == 1;
            graph.edges().iter().filter(cut).count() as u64
        })
        .max()
        .unwrap()
}

#[test]
fn small_cubic_graphs_are_solved_to_the_exhaustive_maximum() {
    let options = MaxCutOptions::default()
        .with_candidates(8)
        .with_seed(42)
        .with_upper_bound();
    for (n, seed) in [(4, 0), (6, 1), (10, 2), (14, 3), (16, 4), (18, 5)] {
        let graph = Graph::random_regular(n, 3, seed).unwrap();
        let maximum = maximum_cut(&graph);
        let problem = MaxCut::new(graph.clone()).unwrap();
        let mut solver = problem
            .clone()
            .compile(2, &ChronosOptions::default())
            .unwrap();
        let guided = solver.solve(&[0.52, 0.29], &[0.45, 0.8], &options).unwrap();
        let spectral = problem
            .solve_classical(ClassicalStart::Spectral, &options)
            .unwrap();
        let random = problem
            .solve_classical(ClassicalStart::Random, &options)
            .unwrap();
        for found in [&guided, &spectral, &random] {
            assert_eq!(found.cut_size, maximum, "{n} vertices, seed {seed}");
            assert_eq!(found.assignment.cut_size(&graph), maximum);
            assert!(found.upper_bound() >= maximum);
            assert!(found.guaranteed_ratio() <= 1.0);
            assert_eq!(found.termination(), Termination::Completed);
            if let Some(CutBound::Certified(certificate)) = &found.bound {
                certificate.verify(&graph).unwrap();
            }
        }
        let expected = guided.expected_cut.unwrap();
        assert!(expected < maximum as f64);
        let circuit = solver.compiled().expected_cut(&[0.52, 0.29], &[0.45, 0.8]);
        assert_eq!(expected.to_bits(), circuit.unwrap().to_bits());
        assert!(spectral.expected_cut.is_none() && random.correlations.is_none());
    }
}

#[test]
fn bipartite_graphs_are_cut_whole_and_proven() {
    let cube = Graph::new(
        8,
        (0..8usize).flat_map(|v| (0..3).map(move |b| (v, v ^ 1 << b)).filter(|(u, v)| u < v)),
    )
    .unwrap();
    let solution = MaxCut::new(cube)
        .unwrap()
        .solve_classical(ClassicalStart::Random, &MaxCutOptions::default())
        .unwrap();
    assert_eq!((solution.cut_size, solution.upper_bound()), (12, 12));
    assert!(solution.bipartite && solution.is_proven_optimal());
}

#[test]
fn a_heuristic_cut_below_the_bound_is_never_called_optimal() {
    let petersen =
        (0..5usize).flat_map(|v| [(v, (v + 1) % 5), (v, v + 5), (v + 5, (v + 2) % 5 + 5)]);
    let graph = Graph::new(10, petersen).unwrap();
    assert_eq!(maximum_cut(&graph), 12);
    let solution = MaxCut::new(graph)
        .unwrap()
        .solve_classical(ClassicalStart::Spectral, &MaxCutOptions::default())
        .unwrap();
    assert_eq!(solution.cut_size, 12);
    assert_eq!(solution.upper_bound(), 15);
    assert!(!solution.is_proven_optimal());
}

#[test]
fn isolated_vertices_and_flat_correlations_still_give_a_cut() {
    let graph = Graph::new(9, [(0, 1), (1, 2), (2, 0), (4, 5)]).unwrap();
    let mut solver = MaxCut::new(graph)
        .unwrap()
        .compile(1, &ChronosOptions::default())
        .unwrap();
    // No mixing leaves every correlation at zero, and with it the rounding matrix.
    let solution = solver
        .solve(&[0.0], &[0.0], &MaxCutOptions::default().with_candidates(4))
        .unwrap();
    assert_eq!(solution.expected_cut, Some(2.0));
    assert_eq!(solution.cut_size, 3);
    assert_eq!(solution.assignment.len(), 9);

    let edgeless = MaxCut::new(Graph::new(3, []).unwrap()).unwrap();
    let solution = edgeless
        .solve_classical(ClassicalStart::Spectral, &MaxCutOptions::default())
        .unwrap();
    assert_eq!((solution.cut_size, solution.guaranteed_ratio()), (0, 1.0));
}

#[test]
fn unusable_problems_and_corrupted_outputs_are_refused() {
    let graph = Graph::random_regular(20, 3, 42).unwrap();
    let weighted = graph.clone().with_weights(vec![2.0; 30]).unwrap();
    assert!(MaxCut::new(weighted).is_err());
    let unit = graph.clone().with_weights(vec![1.0; 30]).unwrap();
    assert!(MaxCut::new(unit).is_ok());

    let problem = MaxCut::new(graph.clone()).unwrap();
    let none = MaxCutOptions::default().with_candidates(0);
    assert!(
        problem
            .solve_classical(ClassicalStart::Random, &none)
            .is_err()
    );
    let options = MaxCutOptions::default().with_upper_bound();
    let solution = problem
        .solve_classical(ClassicalStart::Spectral, &options)
        .unwrap();
    let claimed = solution.cut_size;
    assert_eq!(
        verify_cut(&graph, &solution.assignment, claimed).unwrap(),
        30 - claimed
    );
    assert!(verify_cut(&graph, &solution.assignment, claimed + 1).is_err());
    let text = solution.assignment.to_csv();
    let row = format!("0,{}\n", solution.assignment.sides()[0]);
    let other = format!("0,{}\n", 1 - solution.assignment.sides()[0]);
    let flipped = CutAssignment::from_csv(&text.replacen(&row, &other, 1), 20).unwrap();
    assert!(verify_cut(&graph, &flipped, claimed).is_err());
    assert!(CutAssignment::from_csv(&text.replacen(&row, "", 1), 20).is_err());

    let Some(CutBound::Certified(certificate)) = solution.bound else {
        panic!("a cubic graph without a bipartite component has a bound");
    };
    certificate.verify(&graph).unwrap();
    let mut wrong = certificate.clone();
    wrong.bound -= 1;
    assert!(wrong.verify(&graph).is_err());
    let mut wrong = certificate.clone();
    wrong.trace -= 1;
    assert!(wrong.verify(&graph).is_err());
    let other = Graph::random_regular(20, 3, 43).unwrap();
    assert!(certificate.verify(&other).is_err());
}

#[cfg(feature = "parallel")]
#[test]
fn a_seed_fixes_the_whole_run_at_any_thread_count() {
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let graph = Graph::random_regular(300, 3, 42).unwrap();
            let options = MaxCutOptions::default().with_candidates(6).with_seed(105);
            let mut solver = MaxCut::new(graph)
                .unwrap()
                .compile(3, &ChronosOptions::default())
                .unwrap();
            let solution = solver
                .solve(&[0.5, 0.36, 0.2], &[0.42, 0.66, 0.8], &options)
                .unwrap();
            let zz = solution.correlations.unwrap().zz;
            let bits: Vec<u64> = zz.iter().map(|zz| zz.to_bits()).collect();
            (solution.assignment, solution.search.candidates, bits)
        })
    };
    let alone = run(1);
    assert_eq!(alone, run(3));
    assert_eq!(alone, run(8));
}
