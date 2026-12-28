use super::*;
use crate::optimization::eigen::symmetric_eigen;

const PAIRS: usize = 16;

fn solve(graph: &Graph, weights: &[f64]) -> EigenPairs {
    largest_eigenpairs(graph, weights, PAIRS, 42, 1e-10, 5000).unwrap()
}

fn dense_spectrum(graph: &Graph, weights: &[f64]) -> Vec<f64> {
    let n = graph.num_vertices();
    let mut dense = vec![0.0; n * n];
    for (&(u, v), &w) in graph.edges().iter().zip(weights) {
        dense[u as usize * n + v as usize] = w;
        dense[v as usize * n + u as usize] = w;
    }
    symmetric_eigen(dense, n).values
}

fn check_pairs(name: &str, graph: &Graph, weights: &[f64], expected: &[f64]) {
    let pairs = solve(graph, weights);
    let scale = expected.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(pairs.converged, "{name}: {:?}", pairs.residuals);
    for (i, (&value, &expected)) in pairs.values.iter().zip(expected).enumerate() {
        let error = (value - expected).abs();
        assert!(error <= 1e-9 * scale, "{name}: pair {i} is off by {error}");
        let v = pairs.vector(i);
        let mut image = vec![0.0; v.len()];
        for (&(a, b), &w) in graph.edges().iter().zip(weights) {
            image[a as usize] += w * v[b as usize];
            image[b as usize] += w * v[a as usize];
        }
        let squares = image.iter().zip(v).map(|(y, x)| y - value * x);
        let residual = squares.map(|d| d * d).sum::<f64>().sqrt();
        assert!(
            residual <= 1e-9 * scale,
            "{name}: residual {i} is {residual}"
        );
        for j in 0..=i {
            let overlap: f64 = v.iter().zip(pairs.vector(j)).map(|(x, y)| x * y).sum();
            let target = f64::from(i == j);
            assert!((overlap - target).abs() < 1e-10, "{name}: overlap {i} {j}");
        }
    }
}

#[test]
fn dense_solver_reproduces_known_spectra() {
    let mut cycle_values: Vec<f64> = (0..9)
        .map(|j| 2.0 * (std::f64::consts::TAU * j as f64 / 9.0).cos())
        .collect();
    cycle_values.sort_by(|a, b| b.total_cmp(a));
    let petersen = (0..5).flat_map(|v| [(v, (v + 1) % 5), (v, v + 5), (v + 5, (v + 2) % 5 + 5)]);
    let petersen = Graph::new(10, petersen).unwrap();
    let petersen_values = [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, -2.0, -2.0, -2.0, -2.0];
    let complete_values = [6.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];
    for (graph, expected) in [
        (cycle(9), cycle_values.as_slice()),
        (petersen, &petersen_values),
        (complete(7), &complete_values),
    ] {
        let found = dense_spectrum(&graph, &vec![1.0; graph.num_edges()]);
        for (x, y) in found.iter().zip(expected) {
            assert!((x - y).abs() < 1e-13, "{found:?}");
        }
    }
}

#[test]
fn eigenpairs_match_the_dense_solver() {
    let mut rng = rng(42);
    let hypercube = (0..128usize).flat_map(|v| (0..7).map(move |b| (v, v ^ 1 << b)));
    let hypercube = hypercube.filter(|(u, v)| u < v);
    let bipartite = (0..60).flat_map(|u| (60..120).map(move |v| (u, v)));
    let graphs = [
        ("cubic", Graph::random_regular(200, 3, 1).unwrap()),
        (
            "sparse with isolated vertices",
            random_graph(150, 0.01, &mut rng),
        ),
        ("dense random", random_graph(110, 0.3, &mut rng)),
        (
            "ten equal components",
            copies(&Graph::random_regular(12, 3, 2).unwrap(), 10),
        ),
        ("matching", copies(&complete(2), 70)),
        ("hypercube", Graph::new(128, hypercube).unwrap()),
        ("complete bipartite", Graph::new(120, bipartite).unwrap()),
        ("complete", complete(100)),
        ("star", Graph::new(130, (1..130).map(|v| (0, v))).unwrap()),
        ("cycle", cycle(150)),
        ("edgeless", Graph::new(120, []).unwrap()),
        ("small", Graph::random_regular(20, 3, 3).unwrap()),
    ];
    for (name, graph) in &graphs {
        let m = graph.num_edges();
        let guides = [
            vec![1.0; m],
            vec![-1.0; m],
            (0..m).map(|_| rng.random_range(-1.0..0.2)).collect(),
        ];
        for guide in &guides {
            check_pairs(name, graph, guide, &dense_spectrum(graph, guide));
        }
    }
}

#[test]
fn guide_scale_changes_neither_vectors_nor_convergence() {
    let graph = Graph::random_regular(200, 3, 1).unwrap();
    let unit = solve(&graph, &vec![-0.75; 300]);
    for exponent in [-900, -40, 40, 900] {
        let scale = 2f64.powi(exponent);
        let scaled = solve(&graph, &vec![-0.75 * scale; 300]);
        assert!(scaled.converged);
        assert_eq!(scaled.vector(3), unit.vector(3));
        assert_eq!(scaled.values[3], unit.values[3] * scale);
    }
}

#[test]
fn an_exhausted_budget_is_reported() {
    let graph = Graph::random_regular(400, 3, 1).unwrap();
    let pairs = largest_eigenpairs(&graph, &[1.0; 600], PAIRS, 42, 1e-10, 20).unwrap();
    assert!(!pairs.converged && pairs.products <= 21);
    assert!(pairs.residuals.iter().any(|&r| r > 1e-6));
}

#[test]
fn malformed_requests_are_rejected() {
    let graph = cycle(5);
    let run = |weights: &[f64], k, tolerance| {
        largest_eigenpairs(&graph, weights, k, 0, tolerance, 100).is_err()
    };
    assert!(run(&[1.0; 4], 2, 1e-10));
    assert!(run(&[1.0, 1.0, f64::NAN, 1.0, 1.0], 2, 1e-10));
    assert!(run(&[1.0; 5], 6, 1e-10));
    assert!(run(&[1.0; 5], 2, 0.0));
    assert!(!run(&[1.0; 5], 5, 1e-10) && !run(&[1.0; 5], 0, 1e-10));
}

#[test]
fn spectral_starts_are_pinned_and_independent_of_threads() {
    let graph = Graph::random_regular(500, 3, 9).unwrap();
    let guide: Vec<f64> = (0..750).map(|e| -0.5 - (e % 7) as f64 / 20.0).collect();
    let options = SpectralOptions::default();
    let [one, four] = on_two_pools(|| spectral_starts(&graph, &guide, &options).unwrap());
    assert_eq!(one, four);
    assert_eq!(one.assignments.len(), 32);
    assert_eq!(fingerprint(&one.assignments), 0x668f_3940_7078_01f4);
    let mean = |cuts: &[CutAssignment]| {
        let total: u64 = cuts.iter().map(|cut| cut.cut_size(&graph)).sum();
        total / cuts.len() as u64
    };
    assert!(mean(&one.assignments) > mean(&random_starts(500, 32, 1)) + 200);
}

#[test]
fn rounding_sends_zero_entries_to_side_zero() {
    let edgeless = Graph::new(3, []).unwrap();
    let options = SpectralOptions {
        combinations: 2,
        ..Default::default()
    };
    let starts = spectral_starts(&edgeless, &[], &options).unwrap();
    assert_eq!(starts.assignments.len(), 5);
    assert_eq!(starts.assignments[0].sides(), [1, 0, 0]);
    let empty = Graph::new(0, []).unwrap();
    let starts = spectral_starts(&empty, &[], &options).unwrap();
    assert!(starts.assignments.len() == 2 && starts.assignments[0].is_empty());
}
