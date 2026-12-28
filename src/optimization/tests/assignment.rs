use super::*;

#[test]
fn flip_gain_matches_full_rescoring() {
    let mut rng = rng(42);
    for n in 1..12 {
        let graph = random_graph(n, 0.4, &mut rng);
        for cut in random_starts(n, 8, n as u64) {
            let before = cut.cut_size(&graph) as i64;
            let mut improving = Vec::new();
            for v in 0..n {
                let mut sides = cut.sides().to_vec();
                sides[v] ^= 1;
                let after = CutAssignment::new(sides).unwrap().cut_size(&graph) as i64;
                assert_eq!(cut.flip_gain(&graph, v), after - before);
                if after > before {
                    improving.push(v);
                }
            }
            assert_eq!(cut.improving_vertices(&graph), improving);
        }
    }
}

#[test]
fn canonical_form_keeps_the_cut() {
    let graph = random_graph(9, 0.5, &mut rng(3));
    for bits in 0..1u32 << 9 {
        let cut = assignment_of(9, bits);
        let complement = assignment_of(9, !bits);
        assert_eq!(cut.cut_size(&graph), complement.cut_size(&graph));
        assert_eq!(cut.clone().canonical(), complement.canonical());
        assert_eq!(cut.canonical().sides()[0], 0);
    }
}

#[test]
fn csv_round_trips_in_any_row_order() {
    let cut = CutAssignment::new(vec![1, 0, 0, 1]).unwrap();
    assert_eq!(CutAssignment::from_csv(&cut.to_csv(), 4).unwrap(), cut);
    let shuffled = "\u{feff}vertex,side\r\n2,0\r\n0,1\r\n\r\n3, 1\r\n1,0\r\n";
    assert_eq!(CutAssignment::from_csv(shuffled, 4).unwrap(), cut);
    let empty = CutAssignment::from_csv("vertex,side\n", 0).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn malformed_csv_is_rejected_at_its_line() {
    for (text, bad) in [
        ("", 1),
        ("side,vertex\n0,0\n0,1", 1),
        ("vertex,side\n0,0\n0,1", 3),
        ("vertex,side\n0,0\n2,1", 3),
        ("vertex,side\n0,2\n1,0", 2),
        ("vertex,side\n0,01\n1,0", 2),
        ("vertex,side\n0,0,1\n1,0", 2),
        ("vertex,side\n-1,0\n1,0", 2),
        ("vertex,side\n0\n1,0", 2),
    ] {
        match CutAssignment::from_csv(text, 2) {
            Err(PrismError::Parse { line, .. }) => assert_eq!(line, bad, "{text:?}"),
            other => panic!("{text:?} gave {other:?}"),
        }
    }
    let missing = CutAssignment::from_csv("vertex,side\n0,1\n", 2);
    assert!(matches!(missing, Err(PrismError::InvalidParameter { .. })));
}

#[test]
fn verification_rejects_corrupt_witnesses() {
    let graph = Graph::random_regular(30, 3, 5).unwrap();
    let cut = random_starts(30, 1, 5).remove(0);
    let size = cut.cut_size(&graph);
    assert_eq!(verify_cut(&graph, &cut, size).unwrap(), 45 - size);
    assert!(verify_cut(&graph, &cut, size + 1).is_err());
    assert!(verify_cut(&graph, &random_starts(29, 1, 5)[0], size).is_err());
    let flipped = (0..30).find(|&v| cut.flip_gain(&graph, v) != 0).unwrap();
    let mut sides = cut.sides().to_vec();
    sides[flipped] ^= 1;
    let corrupt = CutAssignment::new(sides).unwrap();
    assert!(verify_cut(&graph, &corrupt, size).is_err());
    assert!(CutAssignment::new(vec![0, 1, 2]).is_err());
}
