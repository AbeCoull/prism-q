use super::*;
use crate::optimization::certify::excludes_eigenvalue;
use crate::optimization::eigen::symmetric_eigen;

const DEGREE: u32 = SpectralCertificate::DEFAULT_DEGREE;

fn certified(graph: &Graph) -> SpectralCertificate {
    match cubic_cut_bound(graph, DEGREE) {
        CutBound::Certified(certificate) => certificate,
        CutBound::NotAvailable(reason) => panic!("{reason}"),
    }
}

fn odd_cubic_graph(n: usize, seed: u64) -> Graph {
    (seed..)
        .map(|seed| Graph::random_regular(n, 3, seed).unwrap())
        .find(|graph| matches!(cubic_cut_bound(graph, 20), CutBound::Certified(_)))
        .unwrap()
}

#[test]
fn bound_holds_on_enumerated_cubic_graphs() {
    for n in (4..=16).step_by(2) {
        for seed in 0..6 {
            let graph = Graph::random_regular(n, 3, seed).unwrap();
            let optimum = exhaustive_maximum(&graph);
            for degree in [2, 10, 60, 128] {
                if let CutBound::Certified(certificate) = cubic_cut_bound(&graph, degree) {
                    assert!(certificate.bound >= optimum, "n {n} seed {seed}");
                    assert!(certificate.bound < graph.num_edges() as u64);
                    certificate.verify(&graph).unwrap();
                }
            }
            match bipartition(&graph) {
                Some(cut) => {
                    assert_eq!(cut.cut_size(&graph), graph.num_edges() as u64);
                    assert_eq!(optimum, graph.num_edges() as u64);
                    assert!(matches!(
                        cubic_cut_bound(&graph, DEGREE),
                        CutBound::NotAvailable(_)
                    ));
                }
                None => assert!(optimum < graph.num_edges() as u64),
            }
        }
    }
}

#[test]
fn eigenvalue_bound_brackets_the_smallest_eigenvalue() {
    for seed in 0..4 {
        let graph = odd_cubic_graph(60, 100 * seed);
        let mut dense = vec![0.0; 3600];
        for &(u, v) in graph.edges() {
            dense[(u * 60 + v) as usize] = 1.0;
            dense[(v * 60 + u) as usize] = 1.0;
        }
        let smallest = -symmetric_eigen(dense, 60).values[59];
        let certificate = certified(&graph);
        let r = certificate.r_numerator as f64 / certificate.r_denominator as f64;
        assert!(
            r > smallest && r < smallest.max(8f64.sqrt()) + 0.1,
            "{r} {smallest}"
        );
    }
}

#[test]
fn a_degree_past_the_integer_range_falls_back() {
    let graph = odd_cubic_graph(12, 0);
    let CutBound::Certified(certificate) = cubic_cut_bound(&graph, 128) else {
        panic!("a lower degree certifies this graph");
    };
    assert!(certificate.degree < 128);
    certificate.verify(&graph).unwrap();
    assert!(certificate.bound >= exhaustive_maximum(&graph));
}

#[test]
fn unsupported_graphs_get_no_bound() {
    let cubic = Graph::random_regular(20, 3, 4).unwrap();
    let edges = cubic.edges().iter().map(|&(u, v)| (u as usize, v as usize));
    let with_isolated = Graph::new(21, edges).unwrap();
    let bipartite = Graph::new(6, (0..3).flat_map(|u| (3..6).map(move |v| (u, v)))).unwrap();
    for (graph, reason) in [
        (cycle(8), "degree 2"),
        (with_isolated, "degree 0"),
        (
            cubic.clone().with_weights(vec![2.0; 30]).unwrap(),
            "unweighted",
        ),
        (Graph::new(0, []).unwrap(), "vertices"),
        (copies(&bipartite, 5), "above -3"),
        (bipartite, "above -3"),
    ] {
        match cubic_cut_bound(&graph, DEGREE) {
            CutBound::NotAvailable(found) => assert!(found.contains(reason), "{found}"),
            CutBound::Certified(certificate) => panic!("{certificate:?}"),
        }
    }
    let unit = cubic.clone().with_weights(vec![1.0; 30]).unwrap();
    assert_eq!(cubic_cut_bound(&unit, 40), cubic_cut_bound(&cubic, 40));
    for degree in [0, 1, 59, 130] {
        assert!(matches!(
            cubic_cut_bound(&cubic, degree),
            CutBound::NotAvailable(_)
        ));
    }
}

#[test]
fn corrupted_certificates_are_rejected() {
    let graph = odd_cubic_graph(40, 0);
    let good = certified(&graph);
    good.verify(&graph).unwrap();
    let edits: [fn(&mut SpectralCertificate); 11] = [
        |c| c.num_vertices += 2,
        |c| c.degree -= 2,
        |c| c.degree += 1,
        |c| c.degree = 130,
        |c| c.trace -= 1,
        |c| c.trace = 0,
        |c| c.r_numerator -= 1,
        |c| c.r_numerator = 3 * c.r_denominator,
        |c| c.r_denominator = 0,
        |c| c.bound -= 1,
        |c| (c.r_numerator, c.r_denominator) = (u64::MAX, u64::MAX),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut bad = good.clone();
        edit(&mut bad);
        assert!(bad.verify(&graph).is_err(), "edit {i} passed");
    }
    assert!(good.verify(&odd_cubic_graph(40, 1000)).is_err());
    assert!(good.verify(&cycle(40)).is_err());
}

#[test]
fn exact_comparison_agrees_with_floating_point() {
    for (p, q) in [(14181u64, 5000u64), (29, 10), (3 * 65536 - 1, 65536)] {
        for degree in [2, 16, 40] {
            let r = p as f64 / q as f64;
            let (mut previous, mut current) = (2.0, r);
            for _ in 2..=degree {
                (previous, current) = (current, r * current - 2.0 * previous);
            }
            let value = ((3.0 + r) * current).powi(2);
            assert!(excludes_eigenvalue(
                (value * 0.999_999) as u128,
                p,
                q,
                degree
            ));
            assert!(!excludes_eigenvalue(
                (value * 1.000_001) as u128 + 1,
                p,
                q,
                degree
            ));
        }
    }
}

#[test]
fn bipartition_covers_disconnected_graphs() {
    let even = copies(&cycle(6), 3);
    let cut = bipartition(&even).unwrap();
    assert_eq!(cut.cut_size(&even), 18);
    assert!(bipartition(&copies(&cycle(5), 2)).is_none());
    assert_eq!(bipartition(&Graph::new(0, []).unwrap()).unwrap().len(), 0);
}
