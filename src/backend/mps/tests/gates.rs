use super::super::linalg::swap_gate_qubits;
use super::super::svd::l2_norm;
use super::*;
use crate::circuit::Circuit;
use crate::gates::mcu_matrix;
use crate::test_support::assert_probs_close;

#[test]
fn test_init_zero_state() {
    let mut b = MpsBackend::new(42, 64);
    b.init(3, 0).unwrap();
    assert_eq!(b.sites.len(), 3);
    for s in &b.sites {
        assert_eq!(s.bond_left, 1);
        assert_eq!(s.bond_right, 1);
        assert_eq!(s.data.len(), 2);
        assert!((s.data[0] - ONE).norm() < EPS);
        assert!((s.data[1] - ZERO).norm() < EPS);
    }
}

#[test]
fn test_x_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::X, &[0]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 1.0], EPS);
}

#[test]
fn test_h_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    assert_probs_close(&run_mps_probs(&c), &[0.5, 0.5], EPS);
}

#[test]
fn test_hh_is_identity() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[0]);
    assert_probs_close(&run_mps_probs(&c), &[1.0, 0.0], EPS);
}

#[test]
fn test_rz_preserves_zero() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rz(1.234), &[0]);
    assert_probs_close(&run_mps_probs(&c), &[1.0, 0.0], EPS);
}

#[test]
fn test_rx_pi() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(std::f64::consts::PI), &[0]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 1.0], EPS);
}

#[test]
fn test_bell_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[0.5, 0.0, 0.0, 0.5], EPS);
}

#[test]
fn test_bell_bond_dim() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let b = run_mps(&c);
    assert_eq!(b.sites[0].bond_right, 2);
    assert_eq!(b.sites[1].bond_left, 2);
}

#[test]
fn test_cx_no_flip() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::Cx, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[1.0, 0.0, 0.0, 0.0], EPS);
}

#[test]
fn test_cz_phase() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 0.0, 0.0, 1.0], EPS);
}

#[test]
fn test_swap() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Swap, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 1.0, 0.0, 0.0], EPS);
}

#[test]
fn test_ghz_3() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let probs = run_mps_probs(&c);
    assert_probs_close(&probs, &[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], EPS);
}

#[test]
fn test_non_adjacent_cx() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cx, &[0, 2]);
    assert_probs_close(
        &run_mps_probs(&c),
        &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        EPS,
    );
}

#[test]
fn test_fused_gate() {
    let h_mat = Gate::H.matrix_2x2();
    let t_mat = Gate::T.matrix_2x2();
    let mut fused = [[ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                fused[i][j] += t_mat[i][k] * h_mat[k][j];
            }
        }
    }

    let mut c1 = Circuit::new(1, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::T, &[0]);
    let p1 = run_mps_probs(&c1);

    let mut c2 = Circuit::new(1, 0);
    c2.add_gate(Gate::Fused(Box::new(fused)), &[0]);
    let p2 = run_mps_probs(&c2);

    assert_probs_close(&p1, &p2, EPS);
}

#[test]
fn test_supports_fused_gates() {
    let b = MpsBackend::new(42, 64);
    assert!(b.supports_fused_gates());
}

#[test]
fn test_mcu_matrix_toffoli() {
    let x_mat = Gate::X.matrix_2x2();
    let gate = mcu_matrix(2, &x_mat);
    // 8×8 matrix: identity for states 0..5, then X on target for states 6,7
    // state 6 = |110⟩, state 7 = |111⟩ → swap these
    assert!((gate[6 * 8 + 6] - ZERO).norm() < 1e-12); // 6→6 should be 0
    assert!((gate[7 * 8 + 6] - ONE).norm() < 1e-12); // 6→7
    assert!((gate[6 * 8 + 7] - ONE).norm() < 1e-12); // 7→6
    assert!((gate[7 * 8 + 7] - ZERO).norm() < 1e-12); // 7→7 should be 0
    // Diagonal entries for 0..5 should be 1
    for s in 0..6 {
        assert!((gate[s * 8 + s] - ONE).norm() < 1e-12, "state {s}");
    }
}

#[test]
fn test_toffoli_adjacent() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(3, 0);
    // Set controls to |1⟩
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    // Toffoli: should flip target
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_toffoli_no_flip() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(3, 0);
    // Only one control is set, should NOT flip target
    c.add_gate(Gate::X, &[0]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_toffoli_non_adjacent() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(5, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 2,
        })),
        &[0, 2, 4],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_cccx() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 3,
        })),
        &[0, 1, 2, 3],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_mcu_arbitrary_unitary() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let ry_mat = Gate::Ry(std::f64::consts::FRAC_PI_4).matrix_2x2();
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: ry_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_non_adjacent_layout_tracks_logical_targets() {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[5]);
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::Ry(0.37), &[0]);
    c.add_gate(Gate::Rz(-0.52), &[5]);
    c.add_gate(Gate::Swap, &[0, 3]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::Cx, &[1, 4]);
    c.add_gate(Gate::H, &[4]);
    assert_mps_matches_statevector(&c);
}

#[test]
fn canonicalize_logical_order_preserves_state() {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[5]);
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::Ry(0.37), &[2]);
    c.add_gate(Gate::Cz, &[2, 5]);

    let mut b = run_mps(&c);
    let before = b.export_statevector().unwrap();
    b.canonicalize_logical_order().unwrap();
    assert_eq!(b.logical_to_site, vec![0, 1, 2, 3, 4, 5]);
    let after = b.export_statevector().unwrap();
    for (i, (a, e)) in after.iter().zip(&before).enumerate() {
        assert!(
            (*a - *e).norm() < EPS,
            "amp[{i}] differs: actual={a:?}, expected={e:?}"
        );
    }
}

#[test]
fn test_batch_phase_decomposition() {
    use crate::circuit::Circuit;
    use crate::gates::BatchPhaseData;

    let phase1 = Complex64::from_polar(1.0, 0.5);
    let phase2 = Complex64::from_polar(1.0, 1.2);

    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![(1, phase1), (2, phase2)],
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

// Dispatch resolves sites before the bubble, and the one-phase case goes
// through the logical entry point instead, so a routed layout is what tells a
// mapping done once from one done twice.
#[test]
fn a_one_phase_batch_follows_the_routed_layout() {
    use crate::gates::BatchPhaseData;

    let n = 8;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Cz, &[0, 5]);
    c.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![(2, Complex64::from_polar(1.0, 0.9))],
        })),
        &[5, 2],
    );
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    assert_mps_matches_statevector(&c);
}

// Brick layers with fixed angles: rotations on every qubit, then an
// entangling gate on each pair of the parity the layer index sets, written
// left to right or, on `snaked` layers, right to left.
fn brick_layers(
    n: usize,
    depth: usize,
    entangler: impl Fn(usize) -> Gate,
    snaked: impl Fn(usize) -> bool,
) -> Circuit {
    let mut c = Circuit::new(n, 1);
    for layer in 0..depth {
        for q in 0..n {
            let angle = 0.1 + 0.37 * (layer * n + q) as f64;
            c.add_gate(Gate::Ry(angle), &[q]);
            c.add_gate(Gate::Rz(angle * 0.5), &[q]);
        }
        let mut pairs: Vec<usize> = (layer % 2..n - 1).step_by(2).collect();
        if snaked(layer) {
            pairs.reverse();
        }
        for q in pairs {
            c.add_gate(entangler(q), &[q, q + 1]);
        }
    }
    c
}

fn applied_one_at_a_time(mut b: MpsBackend, circuit: &Circuit) -> MpsBackend {
    for instruction in &circuit.instructions {
        b.apply(instruction).unwrap();
    }
    b
}

fn applied_as_a_batch(mut b: MpsBackend, circuit: &Circuit) -> MpsBackend {
    b.apply_instructions(&circuit.instructions).unwrap();
    b
}

fn assert_chains_identical(a: &MpsBackend, b: &MpsBackend, label: &str) {
    assert_eq!(a.center, b.center, "{label}: center");
    assert_eq!(a.center_steps, b.center_steps, "{label}: center steps");
    for (site, (x, y)) in a.sites.iter().zip(&b.sites).enumerate() {
        assert_eq!(
            (x.bond_left, x.bond_right),
            (y.bond_left, y.bond_right),
            "{label}: site {site} shape"
        );
        assert!(x.data == y.data, "{label}: site {site} data differs");
    }
}

// The snake: with the center at the right end, the even layers here start
// from their last pair and the odd ones from their first, so each layer costs
// its interior steps and nothing to reach it. The batch must produce exactly
// the run that the snaked circuit produces gate by gate, and the state the
// written order produces up to rounding.
#[test]
fn a_brick_layer_enters_from_the_end_the_center_is_at() {
    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let written = brick_layers(n, 4, |_| Gate::Cz, |_| false);
    let snaked = brick_layers(n, 4, |_| Gate::Cz, |layer| layer % 2 == 0);

    let reordered = applied_as_a_batch(warm.clone(), &written);
    let reference = applied_one_at_a_time(warm.clone(), &snaked);
    let plain = applied_one_at_a_time(warm.clone(), &written);

    // Four layers of three interior steps, plus one on the third: it starts
    // with the center on the left site of its last pair, so the update parks
    // the weight on the right and the walk steps back across it. Written
    // order pays the width of the chain back to the first pair on every
    // layer.
    assert_eq!(reference.center_steps - warm.center_steps, 13);
    assert_eq!(plain.center_steps - warm.center_steps, 35);
    assert_chains_identical(&reordered, &reference, "batch against snaked");

    let expected = plain.export_statevector().unwrap();
    let actual = reordered.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-13,
            "amplitude {i} reads {a} against {e}"
        );
    }
}

// Anything that is not such a gate ends a run where it stands, so a divider
// inside a layer that the walk would otherwise enter from the far end leaves
// the layer applied as written on both sides of it.
#[test]
fn a_run_does_not_cross_a_barrier() {
    use crate::circuit::{ClassicalCondition, SmallVec};

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let layer = |divider: Option<Instruction>| {
        let mut c = Circuit::new(n, 1);
        c.add_gate(Gate::Cz, &[0, 1]);
        if let Some(divider) = divider {
            c.instructions.push(divider);
        }
        for q in (2..n - 1).step_by(2) {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
        c
    };

    let whole = layer(None);
    assert_eq!(
        applied_as_a_batch(warm.clone(), &whole).center_steps - warm.center_steps,
        3,
        "the undivided layer is the fixture the reorder fires on"
    );
    assert_eq!(
        applied_one_at_a_time(warm.clone(), &whole).center_steps - warm.center_steps,
        10
    );

    let dividers: Vec<(&str, Instruction)> = vec![
        (
            "barrier",
            Instruction::Barrier {
                qubits: SmallVec::from_slice(&[0, 1]),
            },
        ),
        (
            "measure",
            Instruction::Measure {
                qubit: 0,
                classical_bit: 0,
            },
        ),
        ("reset", Instruction::Reset { qubit: 0 }),
        (
            "conditional",
            Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(0),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[0]),
            },
        ),
        (
            "region",
            crate::circuit::guarded(
                ClassicalCondition::BitIsOne(0),
                vec![
                    Instruction::Gate {
                        gate: Gate::X,
                        targets: SmallVec::from_slice(&[0]),
                    },
                    Instruction::Reset { qubit: 0 },
                ],
            )
            .unwrap(),
        ),
        (
            "rotation",
            Instruction::Gate {
                gate: Gate::Ry(0.3),
                targets: SmallVec::from_slice(&[n - 1]),
            },
        ),
        (
            "routed pair",
            Instruction::Gate {
                gate: Gate::Cz,
                targets: SmallVec::from_slice(&[0, n - 1]),
            },
        ),
    ];
    for (label, divider) in dividers {
        let divided = layer(Some(divider));
        let batch = applied_as_a_batch(warm.clone(), &divided);
        let one_at_a_time = applied_one_at_a_time(warm.clone(), &divided);
        assert_chains_identical(&batch, &one_at_a_time, label);
        assert!(
            batch.center_steps - warm.center_steps >= 6,
            "{label}: the run crossed the divider"
        );
    }
}

// A sequence that is not a run of disjoint adjacent pairs with increasing
// left sites is applied as written: overlapping pairs, pairs written right to
// left, and pairs that need routing.
#[test]
fn a_sequence_that_is_not_a_brick_layer_is_applied_as_written() {
    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;

    let mut ladder = Circuit::new(n, 1);
    for q in 0..n - 1 {
        ladder.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut leftward = Circuit::new(n, 1);
    for q in (0..n - 1).rev().step_by(2) {
        leftward.add_gate(Gate::Cz, &[q, q + 1]);
    }
    let mut hop_first = Circuit::new(n, 1);
    hop_first.add_gate(Gate::Cz, &[0, 5]);
    for q in (2..n - 1).step_by(2) {
        hop_first.add_gate(Gate::Cz, &[q, q + 1]);
    }
    let matched = crate::circuits::matched_brickwork_circuit(n, 4, 42);

    for (label, circuit) in [
        ("ladder", &ladder),
        ("leftward", &leftward),
        ("hop first", &hop_first),
        ("matched", &matched),
    ] {
        let batch = applied_as_a_batch(warm.clone(), circuit);
        let one_at_a_time = applied_one_at_a_time(warm.clone(), circuit);
        assert_chains_identical(&batch, &one_at_a_time, label);
    }
}

// The fused forms carry the same layers as lists inside one gate, so they
// take the same walk and land on the same bits as the written gates.
#[test]
fn fused_pair_lists_take_the_same_walk() {
    use crate::circuit::SmallVec;
    use crate::gates::{BatchRzzData, Multi2qData};

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let angle = |q: usize| 0.2 + 0.11 * q as f64;
    let written = brick_layers(n, 4, |q| Gate::Rzz(angle(q)), |_| false);

    let mut multi = Circuit::new(n, 1);
    let mut batched = Circuit::new(n, 1);
    let mut gates = Vec::new();
    let mut edges = Vec::new();
    let mut qubits: SmallVec<[usize; 4]> = SmallVec::new();
    let flush = |gates: &mut Vec<_>, edges: &mut Vec<_>, qubits: &mut SmallVec<[usize; 4]>| {
        let mut out = Vec::new();
        if !gates.is_empty() {
            let data = Multi2qData {
                gates: std::mem::take(gates),
            };
            out.push(Instruction::Gate {
                gate: Gate::Multi2q(Box::new(data)),
                targets: qubits.clone(),
            });
            let data = BatchRzzData {
                edges: std::mem::take(edges),
            };
            out.push(Instruction::Gate {
                gate: Gate::BatchRzz(Box::new(data)),
                targets: std::mem::take(qubits),
            });
        }
        out
    };
    for instruction in &written.instructions {
        match instruction {
            Instruction::Gate {
                gate: Gate::Rzz(theta),
                targets,
            } => {
                gates.push((targets[0], targets[1], Gate::Rzz(*theta).matrix_4x4()));
                edges.push((targets[0], targets[1], *theta));
                qubits.extend_from_slice(targets);
            }
            other => {
                if let [m, b] = flush(&mut gates, &mut edges, &mut qubits).as_slice() {
                    multi.instructions.push(m.clone());
                    batched.instructions.push(b.clone());
                }
                multi.instructions.push(other.clone());
                batched.instructions.push(other.clone());
            }
        }
    }
    if let [m, b] = flush(&mut gates, &mut edges, &mut qubits).as_slice() {
        multi.instructions.push(m.clone());
        batched.instructions.push(b.clone());
    }

    let reordered = applied_as_a_batch(warm.clone(), &written);
    assert_eq!(reordered.center_steps - warm.center_steps, 13);
    let multi = applied_as_a_batch(warm.clone(), &multi);
    assert_chains_identical(&multi, &reordered, "multi2q");
    let batched = applied_as_a_batch(warm.clone(), &batched);
    assert_chains_identical(&batched, &reordered, "batch rzz");
}

// An overlapping pair list inside a fused payload is applied as written as
// well: the scan inside the arm stops at the second pair, so the list lands
// on the same bits as the gates applied one at a time.
#[test]
fn an_overlapping_pair_list_in_a_fused_payload_is_applied_as_written() {
    use crate::circuit::SmallVec;
    use crate::gates::{BatchRzzData, Multi2qData};

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let qubits: SmallVec<[usize; 4]> = (0..n).collect();

    let mut ladder = Circuit::new(n, 1);
    let mut gates = Vec::new();
    for q in 0..n - 1 {
        ladder.add_gate(Gate::Cx, &[q, q + 1]);
        gates.push((q, q + 1, Gate::Cx.matrix_4x4()));
    }
    let mut multi = warm.clone();
    multi
        .apply(&Instruction::Gate {
            gate: Gate::Multi2q(Box::new(Multi2qData { gates })),
            targets: qubits.clone(),
        })
        .unwrap();
    assert_chains_identical(
        &multi,
        &applied_one_at_a_time(warm.clone(), &ladder),
        "multi2q",
    );

    let mut rzz_ladder = Circuit::new(n, 1);
    let mut edges = Vec::new();
    for q in 0..n - 1 {
        let theta = 0.3 + 0.2 * q as f64;
        rzz_ladder.add_gate(Gate::Rzz(theta), &[q, q + 1]);
        edges.push((q, q + 1, theta));
    }
    let mut batched = warm.clone();
    batched
        .apply(&Instruction::Gate {
            gate: Gate::BatchRzz(Box::new(BatchRzzData { edges })),
            targets: qubits,
        })
        .unwrap();
    assert_chains_identical(
        &batched,
        &applied_one_at_a_time(warm.clone(), &rzz_ladder),
        "batch rzz",
    );
}

// The snake changes which cuts truncate against which environment, so the
// realized error of a capped run must land where the written order lands it,
// not merely where the booked total says.
#[test]
fn the_snake_loses_no_more_than_the_written_order() {
    let circuit = crate::circuits::brickwork_circuit(18, 24, 0xDEAD_BEEF);
    let n = circuit.num_qubits;

    let mut exact = MpsBackend::new(42, 1 << 20);
    exact.init(n, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    assert!(
        exact.truncation_discarded() < 1e-20,
        "the reference truncated"
    );
    let exact_norm = exact.pauli_expectation(&[]).unwrap().re;

    let infidelity = |capped: &MpsBackend| {
        let overlap = exact.inner_product(capped).unwrap().norm_sqr();
        1.0 - overlap / (exact_norm * capped.pauli_expectation(&[]).unwrap().re)
    };

    let mut snake = MpsBackend::new(42, 64);
    snake.init(n, 0).unwrap();
    snake.apply_instructions(&circuit.instructions).unwrap();
    let mut written = MpsBackend::new(42, 64);
    written.init(n, 0).unwrap();
    for instruction in &circuit.instructions {
        written.apply(instruction).unwrap();
    }
    assert!(
        snake.center_steps < written.center_steps,
        "the snake never fired"
    );

    let snake_error = infidelity(&snake);
    let written_error = infidelity(&written);
    assert!(
        snake_error <= 1.05 * written_error,
        "the snake sits {snake_error:.6e} from the reference against {written_error:.6e}"
    );
}

// Fusion hands a brick layer over in pieces, a `Multi2q` with the leftover
// pairs as `Fused2q` gates or a second list, so a run has to be counted in
// gate entries across the instructions rather than in instructions.
#[test]
fn a_brick_layer_split_across_fused_instructions_still_enters_from_the_near_end() {
    use crate::circuit::SmallVec;
    use crate::gates::Multi2qData;

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let written = brick_layers(n, 4, |_| Gate::Cz, |_| false);

    let mut split = Circuit::new(n, 1);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut layer = 0;
    let list = |pairs: &[(usize, usize)]| Instruction::Gate {
        gate: Gate::Multi2q(Box::new(Multi2qData {
            gates: pairs
                .iter()
                .map(|&(q0, q1)| (q0, q1, Gate::Cz.matrix_4x4()))
                .collect(),
        })),
        targets: pairs.iter().flat_map(|&(q0, q1)| [q0, q1]).collect(),
    };
    let fused = |(q0, q1): (usize, usize)| Instruction::Gate {
        gate: Gate::Fused2q(Box::new(Gate::Cz.matrix_4x4())),
        targets: SmallVec::from_slice(&[q0, q1]),
    };
    let flush = |pairs: &mut Vec<(usize, usize)>, layer: &mut usize, out: &mut Circuit| {
        if pairs.is_empty() {
            return;
        }
        let m = pairs.len();
        if layer.is_multiple_of(2) {
            out.instructions.push(list(&pairs[..m - 2]));
            out.instructions.push(fused(pairs[m - 2]));
            out.instructions.push(fused(pairs[m - 1]));
        } else {
            out.instructions.push(list(&pairs[..m - 1]));
            out.instructions.push(list(&pairs[m - 1..]));
        }
        pairs.clear();
        *layer += 1;
    };
    for instruction in &written.instructions {
        match instruction {
            Instruction::Gate {
                gate: Gate::Cz,
                targets,
            } => pairs.push((targets[0], targets[1])),
            other => {
                flush(&mut pairs, &mut layer, &mut split);
                split.instructions.push(other.clone());
            }
        }
    }
    flush(&mut pairs, &mut layer, &mut split);
    assert_eq!(layer, 4);

    let reordered = applied_as_a_batch(warm.clone(), &written);
    assert_eq!(reordered.center_steps - warm.center_steps, 13);
    let from_pieces = applied_as_a_batch(warm.clone(), &split);
    assert_chains_identical(&from_pieces, &reordered, "split layers");
}

#[test]
fn mps_clone_leaves_all_scratch_and_svd_workspaces_empty() {
    let circuit = crate::circuits::brickwork_circuit(8, 8, 42);
    let mut b = mps_after(&circuit, 64);
    b.establish_center(0);
    b.move_center(7);
    let _ = b.schmidt_values(&[0, 1, 2]).unwrap();
    assert!(b.scratch_theta.capacity() > 0);
    assert!(b.scratch_mat.capacity() > 0);
    assert!(b.scratch_absorb.capacity() > 0);
    assert!(b.qr.q.capacity() > 0);
    assert!(b.qr.r.capacity() > 0);
    assert!(b.svd.result.u.capacity() > 0);
    assert!(b.svd.result.s.capacity() > 0);
    assert!(b.svd.result.vt.capacity() > 0);

    let cloned = b.clone();
    assert_eq!(cloned.scratch_theta.capacity(), 0);
    assert_eq!(cloned.scratch_mat.capacity(), 0);
    assert_eq!(cloned.scratch_absorb.capacity(), 0);
    assert_eq!(cloned.qr.q.capacity(), 0);
    assert_eq!(cloned.qr.r.capacity(), 0);
    assert_eq!(cloned.svd.result.u.capacity(), 0);
    assert_eq!(cloned.svd.result.s.capacity(), 0);
    assert_eq!(cloned.svd.result.vt.capacity(), 0);
}

#[test]
fn cut_adjacent_pair_fused_matches_dense_across_shapes_and_non_unitary_gates() {
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let mut non_unitary = [[ZERO; 4]; 4];
    for row in &mut non_unitary {
        for cell in row {
            *cell = Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5);
        }
    }
    let mut rand_data = |len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };

    for &(bl, bond_mid, br) in &[(1, 1, 1), (1, 4, 16), (16, 4, 1), (32, 8, 32), (32, 64, 32)] {
        for &left_is_first in &[true, false] {
            let mut b = MpsBackend::new(42, 1024);
            b.svd_epsilon = 0.0;
            b.init(4, 0).unwrap();
            b.sites[0] = SiteTensor {
                bond_left: 1,
                bond_right: bl,
                data: rand_data(2 * bl),
            };
            b.sites[1] = SiteTensor {
                bond_left: bl,
                bond_right: bond_mid,
                data: rand_data(bl * 2 * bond_mid),
            };
            b.sites[2] = SiteTensor {
                bond_left: bond_mid,
                bond_right: br,
                data: rand_data(bond_mid * 2 * br),
            };
            b.sites[3] = SiteTensor {
                bond_left: br,
                bond_right: 1,
                data: rand_data(br * 2),
            };
            let before = b.export_statevector().unwrap();

            // Apply the 2q gate to qubits (1, 2) or (2, 1) directly on `before` as reference.
            let mut expected = vec![ZERO; 16];
            let g = if left_is_first {
                non_unitary
            } else {
                swap_gate_qubits(&non_unitary)
            };
            for (basis_out, slot) in expected.iter_mut().enumerate() {
                let q1p = (basis_out >> 1) & 1;
                let q2p = (basis_out >> 2) & 1;
                let mut acc = ZERO;
                for q1 in 0..2usize {
                    for q2 in 0..2usize {
                        let basis_in = (basis_out & !0b0110) | (q1 << 1) | (q2 << 2);
                        acc += g[q1p * 2 + q2p][q1 * 2 + q2] * before[basis_in];
                    }
                }
                *slot = acc;
            }

            let ok = b.cut_adjacent_pair(&non_unitary, 1, left_is_first).unwrap();
            assert!(ok);
            let exp_norm = l2_norm(&expected);
            for z in &mut expected {
                *z /= exp_norm;
            }
            let actual = b.export_statevector().unwrap();
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).norm() < 1e-11,
                    "shape ({bl},{bond_mid},{br}) left_first={left_is_first} amp {i}: {a} vs {e}"
                );
            }
        }
    }
}

#[test]
fn contract_n_sites_gemm_matches_reference_across_faer_threshold() {
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let mut rand_data = |len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };

    // At k=2 (3 sites): bl=16, cur_dim=4 -> bl*cur_dim=64, bond_mid=64, 2*next_right=128 (524_288 >= MIN_FAER_GEMM_WORK).
    let mut b = MpsBackend::new(42, 256);
    b.init(5, 0).unwrap();
    let dims = [(1usize, 16usize), (16, 48), (48, 64), (64, 64), (64, 1)];
    for (site, &(bl, br)) in dims.iter().enumerate() {
        b.sites[site] = SiteTensor {
            bond_left: bl,
            bond_right: br,
            data: rand_data(bl * 2 * br),
        };
    }

    let (theta, bl, br) = b.contract_n_sites(1, 3);
    assert_eq!(bl, 16);
    assert_eq!(br, 64);
    assert_eq!(theta.len(), bl * 8 * br);

    // Direct scalar reference contraction of sites 1, 2, 3.
    let s1 = &b.sites[1];
    let s2 = &b.sites[2];
    let s3 = &b.sites[3];
    for alpha in 0..bl {
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for beta in 0..br {
                        let mut ref_val = ZERO;
                        for g1 in 0..s1.bond_right {
                            let a1 = s1.data[s1.idx(alpha, i, g1)];
                            for g2 in 0..s2.bond_right {
                                ref_val +=
                                    a1 * s2.data[s2.idx(g1, j, g2)] * s3.data[s3.idx(g2, k, beta)];
                            }
                        }
                        let s = (i * 2 + j) * 2 + k;
                        let got = theta[alpha * (8 * br) + s * br + beta];
                        assert!(
                            (got - ref_val).norm() < 1e-11,
                            "theta[{alpha},{s},{beta}]: {got} vs {ref_val}"
                        );
                    }
                }
            }
        }
    }
}
