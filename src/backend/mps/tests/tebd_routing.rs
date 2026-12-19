use super::*;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Instruction, SmallVec};
use crate::gates::{
    BatchRzzData, DiagEntry, DiagonalBatchData, Multi2qData, MultiFusedData, PauliRotData,
};
use crate::pauli::PauliAxis;

fn statevector_for(circuit: &Circuit) -> Vec<Complex64> {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv.export_statevector().unwrap()
}

fn assert_statevectors_close(actual: &[Complex64], expected: &[Complex64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).norm() < tol,
            "{label}: amp[{i}] actual={a:?}, expected={e:?}, diff={:.3e}",
            (a - e).norm()
        );
    }
}

fn state_fidelity(a: &[Complex64], b: &[Complex64]) -> f64 {
    let inner: Complex64 = a.iter().zip(b).map(|(x, y)| x.conj() * y).sum();
    inner.norm_sqr().min(1.0)
}

#[test]
fn dense_tebd_untruncated_brickwork_matches_statevector_and_sequential() {
    for (n, depth) in [(6usize, 6usize), (10, 8), (12, 8)] {
        let circuit = crate::circuits::brickwork_circuit(n, depth, 0xCAFE_BABE);
        let expected = statevector_for(&circuit);

        // Forced TEBD execution (tests Hastings kernel on small and medium widths alike).
        let mut tebd = MpsBackend::new(42, 1024);
        tebd.init(n, 0).unwrap();
        let plan = super::super::tebd::extract_dense_tebd_plan(
            &circuit.instructions,
            &tebd.logical_to_site,
        );
        assert_eq!(plan.consumed, circuit.instructions.len());
        assert!(plan.layers.len() >= depth);
        tebd.execute_dense_tebd_plan(&plan).unwrap();
        let tebd_sv = tebd.export_statevector().unwrap();
        assert_statevectors_close(&tebd_sv, &expected, 1e-11, &format!("tebd_{n}q_d{depth}"));

        // End-to-end apply_instructions path matches as well.
        let mut auto = MpsBackend::new(42, 1024);
        auto.init(n, 0).unwrap();
        auto.apply_instructions(&circuit.instructions).unwrap();
        let auto_sv = auto.export_statevector().unwrap();
        assert_statevectors_close(&auto_sv, &expected, 1e-11, &format!("auto_{n}q_d{depth}"));
    }
}

#[test]
fn dense_tebd_truncated_brickwork_certifies_fidelity_and_is_deterministic() {
    let n = 14;
    let circuit = crate::circuits::brickwork_circuit(n, 16, 0x1234_5678);
    let exact_sv = statevector_for(&circuit);

    for cap in [8usize, 16, 32] {
        let mut run1 = MpsBackend::new(42, cap);
        run1.init(n, 0).unwrap();
        run1.apply_instructions(&circuit.instructions).unwrap();

        let mut run2 = MpsBackend::new(42, cap);
        run2.init(n, 0).unwrap();
        run2.apply_instructions(&circuit.instructions).unwrap();

        // Bit-for-bit deterministic across repeated parallel runs.
        assert_eq!(run1.truncation_discarded(), run2.truncation_discarded());
        assert_eq!(run1.truncation_angle(), run2.truncation_angle());
        assert_eq!(run1.current_max_bond_dim(), run2.current_max_bond_dim());
        for (s1, s2) in run1.sites.iter().zip(&run2.sites) {
            assert_eq!(s1.data, s2.data);
        }

        let mps_sv = run1.export_statevector().unwrap();
        let true_fid = state_fidelity(&exact_sv, &mps_sv);
        let cert_fid = run1.fidelity_lower_bound();
        assert!(
            cert_fid <= true_fid + 1e-11,
            "cap {cap}: certified {cert_fid:.6e} > true {true_fid:.6e}"
        );
        assert!(run1.current_max_bond_dim() <= cap);
    }
}

#[test]
fn dense_tebd_interleaved_fused_gates_and_mid_circuit_breaks_match_statevector() {
    let n = 12;
    let mut c = Circuit::new(n, 0);

    // Prefix: fused 1q + Multi2q + BatchRzz + DiagonalBatch brickwork layers.
    for layer in 0..8 {
        let mut mf = Vec::new();
        for q in 0..n {
            let angle = 0.17 * (layer * n + q + 1) as f64;
            mf.push((q, Gate::Ry(angle).matrix_2x2()));
        }
        c.instructions.push(Instruction::Gate {
            gate: Gate::MultiFused(Box::new(MultiFusedData {
                gates: mf,
                all_diagonal: false,
            })),
            targets: (0..n).collect(),
        });
        let parity = layer % 2;
        if layer % 3 == 0 {
            let mut edges = Vec::new();
            let mut tgts = SmallVec::new();
            for q in (parity..n - 1).step_by(2) {
                edges.push((q, q + 1, 0.25 + 0.03 * q as f64));
                tgts.push(q);
                tgts.push(q + 1);
            }
            c.instructions.push(Instruction::Gate {
                gate: Gate::BatchRzz(Box::new(BatchRzzData::new(edges))),
                targets: tgts,
            });
        } else if layer % 3 == 1 {
            let mut entries = Vec::new();
            let mut tgts = SmallVec::new();
            for q in (parity..n - 1).step_by(2) {
                entries.push(DiagEntry::Phase1q {
                    qubit: q,
                    d0: ONE,
                    d1: Complex64::from_polar(1.0, 0.2 * q as f64),
                });
                entries.push(DiagEntry::Phase2q {
                    q0: q,
                    q1: q + 1,
                    phase: Complex64::from_polar(1.0, -0.4),
                });
                tgts.push(q);
                tgts.push(q + 1);
            }
            c.instructions.push(Instruction::Gate {
                gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(entries))),
                targets: tgts,
            });
        } else {
            let mut gates = Vec::new();
            let mut tgts = SmallVec::new();
            for q in (parity..n - 1).step_by(2) {
                gates.push((q, q + 1, Gate::Cx.matrix_4x4()));
                tgts.push(q);
                tgts.push(q + 1);
            }
            c.instructions.push(Instruction::Gate {
                gate: Gate::Multi2q(Box::new(Multi2qData::new(gates))),
                targets: tgts,
            });
        }
    }

    // Mid-circuit break: weight-4 PauliRot + non-adjacent Cz, then warm-start TEBD tail.
    c.instructions.push(Instruction::Gate {
        gate: Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.43,
            axes: vec![PauliAxis::X, PauliAxis::Y, PauliAxis::Z, PauliAxis::X],
        })),
        targets: SmallVec::from_slice(&[1, 4, 7, 10]),
    });
    c.add_gate(Gate::Cz, &[0, 9]);
    for layer in 0..4 {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.21 + 0.05 * q as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
    }

    let expected = statevector_for(&c);
    let mut mps = MpsBackend::new(42, 256);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&c.instructions).unwrap();
    let actual = mps.export_statevector().unwrap();
    assert_statevectors_close(&actual, &expected, 1e-10, "interleaved_tebd");
}

#[test]
fn pauli_rot_mpo_weight_3_4_5_contiguous_and_gapped_matches_statevector() {
    let n = 8;
    let mut c = Circuit::new(n, 0);
    // Prepare a nontrivial entangled base state, including a non-adjacent gate to permute layout.
    for q in 0..n {
        c.add_gate(Gate::Ry(0.31 * (q + 1) as f64), &[q]);
        c.add_gate(Gate::Rz(-0.19 * (q + 1) as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::Cz, &[1, 6]);

    let cases: &[(&str, f64, &[usize], &[PauliAxis])] = &[
        (
            "weight3_contig",
            0.73,
            &[1, 2, 3],
            &[PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
        ),
        (
            "weight4_gapped",
            -1.15,
            &[0, 2, 5, 7],
            &[PauliAxis::Y, PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
        ),
        (
            "weight5_gapped",
            0.47,
            &[0, 1, 3, 5, 7],
            &[
                PauliAxis::Z,
                PauliAxis::X,
                PauliAxis::Y,
                PauliAxis::X,
                PauliAxis::Z,
            ],
        ),
        (
            "angle_zero",
            0.0,
            &[1, 4, 6],
            &[PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
        ),
        (
            "angle_pi",
            std::f64::consts::PI,
            &[0, 3, 6],
            &[PauliAxis::Y, PauliAxis::Z, PauliAxis::X],
        ),
        (
            "angle_neg_pi",
            -std::f64::consts::PI,
            &[2, 4, 5, 7],
            &[PauliAxis::X, PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
        ),
        (
            "angle_two_pi",
            2.0 * std::f64::consts::PI,
            &[0, 2, 4],
            &[PauliAxis::Z, PauliAxis::Y, PauliAxis::X],
        ),
    ];

    for &(label, theta, tgts, axes) in cases {
        let mut test_c = c.clone();
        test_c.instructions.push(Instruction::Gate {
            gate: Gate::PauliRot(Box::new(PauliRotData {
                theta,
                axes: axes.to_vec(),
            })),
            targets: SmallVec::from_slice(tgts),
        });

        let expected = statevector_for(&test_c);
        let mut mps = MpsBackend::new(42, 128);
        mps.init(n, 0).unwrap();
        mps.apply_instructions(&test_c.instructions).unwrap();
        let actual = mps.export_statevector().unwrap();
        assert_statevectors_close(&actual, &expected, 1e-11, label);

        // Also compare against explicit CNOT-ladder lowering on MPS.
        let mut ladder_c = c.clone();
        crate::circuit::pauli_rotation_lowering(theta, tgts, axes, |gate, g_tgts| {
            ladder_c.add_gate(gate, g_tgts);
        });
        let mut ladder_mps = MpsBackend::new(42, 128);
        ladder_mps.init(n, 0).unwrap();
        ladder_mps
            .apply_instructions(&ladder_c.instructions)
            .unwrap();
        let ladder_sv = ladder_mps.export_statevector().unwrap();
        assert_statevectors_close(&actual, &ladder_sv, 1e-11, &format!("{label}_vs_ladder"));
    }
}

#[test]
fn pauli_rot_mpo_respects_bond_cap_canonical_gauge_and_truncation_tracking() {
    let n = 8;
    let mut c = crate::circuits::brickwork_circuit(n, 6, 42);
    c.instructions.push(Instruction::Gate {
        gate: Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.9,
            axes: vec![PauliAxis::X, PauliAxis::Y, PauliAxis::Z, PauliAxis::Y],
        })),
        targets: SmallVec::from_slice(&[0, 2, 5, 7]),
    });

    let exact_sv = statevector_for(&c);
    let cap = 4usize;
    let mut mps = MpsBackend::new(42, cap);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&c.instructions).unwrap();

    assert!(mps.current_max_bond_dim() <= cap);
    assert!(mps.truncation_discarded() > 0.0);
    let center = mps.center.expect("MPO compression must maintain center");
    assert!(
        mps.gauge_deviation(center) < 1e-12,
        "gauge deviation {:.3e}",
        mps.gauge_deviation(center)
    );

    let mps_sv = mps.export_statevector().unwrap();
    let true_fid = state_fidelity(&exact_sv, &mps_sv);
    assert!(
        mps.fidelity_lower_bound() <= true_fid + 1e-11,
        "bound {:.6e} exceeded true fidelity {:.6e}",
        mps.fidelity_lower_bound(),
        true_fid
    );
}

#[test]
fn swap_routing_picks_low_bond_meeting_and_matches_statevector() {
    // Two entangled 4-qubit blocks (0..4 and 4..8) separated by a product bond at cut 3|4.
    let n = 8;
    let mut prep = Circuit::new(n, 0);
    for block in [0usize, 4usize] {
        for layer in 0..4 {
            for q in block..block + 4 {
                prep.add_gate(Gate::Ry(0.37 + 0.13 * (layer * n + q) as f64), &[q]);
            }
            for q in (block + layer % 2..block + 3).step_by(2) {
                prep.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    }

    let mut mps = MpsBackend::new(42, 64);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&prep.instructions).unwrap();
    assert_eq!(mps.bond_dim(3), 1, "expected product cut between blocks");
    assert!(mps.bond_dim(1) >= 4 && mps.bond_dim(5) >= 4);

    // For a gate between site 0 and site 7, the router should meet at the bottleneck cut 3
    // rather than greedily bubbling site 7 all the way across block 0..4 to site 0.
    let (meet, _) = mps.choose_swap_meeting(0, 7);
    assert_eq!(
        meet,
        3,
        "expected bottleneck meeting bond 3, got {meet} with bonds {:?}",
        interior_bonds(&mps)
    );

    // Apply non-adjacent gates across the bottleneck and verify exact statevector match + gauge.
    mps.establish_center(1);
    let mut full = prep.clone();
    for (gate, q0, q1) in [
        (Gate::Cx, 0usize, 7usize),
        (Gate::Rzz(0.61), 1, 6),
        (Gate::Cz, 2, 5),
        (Gate::Cx, 7, 0),
    ] {
        full.add_gate(gate.clone(), &[q0, q1]);
        mps.dispatch_gate(&gate, &[q0, q1]).unwrap();
        let center = mps.center.expect("center must be maintained");
        assert!(
            mps.gauge_deviation(center) < 1e-12,
            "gauge deviation {:.3e} after ({q0}, {q1})",
            mps.gauge_deviation(center)
        );
    }

    let expected = statevector_for(&full);
    let actual = mps.export_statevector().unwrap();
    assert_statevectors_close(&actual, &expected, 1e-11, "bottleneck_routing");

    // Asymmetric chain: sites 0..4 product states (bond 1), sites 4..8 entangled.
    let mut asym = Circuit::new(n, 0);
    for layer in 0..4 {
        for q in 4..8 {
            asym.add_gate(Gate::Ry(0.29 * (layer * 4 + q) as f64), &[q]);
        }
        for q in (4 + layer % 2..7).step_by(2) {
            asym.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut asym_mps = MpsBackend::new(42, 64);
    asym_mps.init(n, 0).unwrap();
    asym_mps.apply_instructions(&asym.instructions).unwrap();
    let (asym_meet, _) = asym_mps.choose_swap_meeting(0, 7);
    assert!(
        asym_meet >= 3,
        "expected router to move product qubit 0 rightward to meet >= 3, got {asym_meet}"
    );
    asym.add_gate(Gate::Cx, &[0, 7]);
    asym_mps.dispatch_gate(&Gate::Cx, &[0, 7]).unwrap();
    assert_statevectors_close(
        &asym_mps.export_statevector().unwrap(),
        &statevector_for(&asym),
        1e-11,
        "asymmetric_routing",
    );
}

#[test]
fn batch_rzz_swap_network_all_to_all_and_sparse_match_statevector() {
    // All-to-all 6-qubit QAOA with 2 layers of BatchRzz + Rx mixer (15 edges per layer).
    let n = 6;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for layer in 0..2 {
        let mut edges = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                let theta = 0.13 * ((layer + 1) * (i * n + j + 1)) as f64;
                edges.push((i, j, theta));
            }
        }
        // Include a duplicate edge in layer 0 to verify angle summation.
        if layer == 0 {
            edges.push((0, 5, 0.27));
        }
        c.instructions.push(Instruction::Gate {
            gate: Gate::BatchRzz(Box::new(BatchRzzData::new(edges))),
            targets: (0..n).collect(),
        });
        for q in 0..n {
            c.add_gate(Gate::Rx(0.41 + 0.07 * q as f64), &[q]);
        }
    }

    let expected = statevector_for(&c);
    let mut mps = MpsBackend::new(42, 128);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&c.instructions).unwrap();
    let actual = mps.export_statevector().unwrap();
    assert_statevectors_close(&actual, &expected, 1e-11, "all_to_all_batch_rzz");

    // Sparse long-range BatchRzz on 10 qubits (exercises greedy shortest-distance + fusion).
    let n_sparse = 10;
    let mut sparse = Circuit::new(n_sparse, 0);
    for q in 0..n_sparse {
        sparse.add_gate(Gate::Ry(0.2 + 0.11 * q as f64), &[q]);
    }
    let sparse_edges = vec![(0, 9, 0.45), (1, 8, -0.33), (2, 7, 0.51), (0, 2, 0.19)];
    sparse.instructions.push(Instruction::Gate {
        gate: Gate::BatchRzz(Box::new(BatchRzzData::new(sparse_edges))),
        targets: SmallVec::from_slice(&[0, 1, 2, 7, 8, 9]),
    });
    let expected_sparse = statevector_for(&sparse);
    let mut sparse_mps = MpsBackend::new(42, 128);
    sparse_mps.init(n_sparse, 0).unwrap();
    sparse_mps.apply_instructions(&sparse.instructions).unwrap();
    assert_statevectors_close(
        &sparse_mps.export_statevector().unwrap(),
        &expected_sparse,
        1e-11,
        "sparse_batch_rzz",
    );
}

#[test]
fn multi2q_swap_network_disjoint_and_dependent_pairs_match_statevector() {
    let n = 8;
    let mut base = Circuit::new(n, 0);
    for q in 0..n {
        base.add_gate(Gate::Ry(0.23 * (q + 1) as f64), &[q]);
        base.add_gate(Gate::Rz(0.17 * (q + 1) as f64), &[q]);
    }

    // 1. Non-adjacent disjoint pairs (reordering + opportunistic gate-into-SWAP fusion).
    let mut disjoint = base.clone();
    let disjoint_gates = vec![
        (0, 7, Gate::Cx.matrix_4x4()),
        (
            1,
            5,
            Gate::Cu(Box::new(Gate::Ry(0.8).matrix_2x2())).matrix_4x4(),
        ),
        (2, 6, Gate::Rzz(0.55).matrix_4x4()),
        (3, 4, Gate::Cz.matrix_4x4()),
    ];
    disjoint.instructions.push(Instruction::Gate {
        gate: Gate::Multi2q(Box::new(Multi2qData::new(disjoint_gates))),
        targets: (0..n).collect(),
    });
    let expected_disjoint = statevector_for(&disjoint);
    let mut mps_disjoint = MpsBackend::new(42, 128);
    mps_disjoint.init(n, 0).unwrap();
    mps_disjoint
        .apply_instructions(&disjoint.instructions)
        .unwrap();
    assert_statevectors_close(
        &mps_disjoint.export_statevector().unwrap(),
        &expected_disjoint,
        1e-11,
        "multi2q_disjoint_non_adjacent",
    );

    // 2. Non-adjacent overlapping non-commuting pairs (must preserve dependency order on shared qubits).
    let mut dep = base.clone();
    let u1 = Gate::Cu(Box::new(Gate::Ry(0.7).matrix_2x2())).matrix_4x4();
    let u2 = Gate::Cu(Box::new(Gate::Rx(-0.9).matrix_2x2())).matrix_4x4();
    let dep_gates = vec![
        (0, 5, Gate::Cx.matrix_4x4()),
        (5, 2, u1),
        (2, 7, Gate::Cx.matrix_4x4()),
        (7, 0, u2),
        (1, 6, Gate::Cx.matrix_4x4()),
        (6, 3, u1),
    ];
    dep.instructions.push(Instruction::Gate {
        gate: Gate::Multi2q(Box::new(Multi2qData::new(dep_gates))),
        targets: SmallVec::from_slice(&[0, 1, 2, 3, 5, 6, 7]),
    });
    let expected_dep = statevector_for(&dep);
    let mut mps_dep = MpsBackend::new(42, 128);
    mps_dep.init(n, 0).unwrap();
    mps_dep.apply_instructions(&dep.instructions).unwrap();
    assert_statevectors_close(
        &mps_dep.export_statevector().unwrap(),
        &expected_dep,
        1e-11,
        "multi2q_dependent_non_adjacent",
    );
}

#[test]
fn dense_tebd_right_export_sets_center_zero_and_holds_gauge_under_gram_evd() {
    // 16q d16 at cap=32 exercises try_gram_evd_factor_seq (64x64 cuts) and conditioned
    // Lambda^{-1} updates, exporting right-canonical form with center at site 0.
    let n = 16;
    let circuit = crate::circuits::brickwork_circuit(n, 16, 0xCAFE_BABE);
    let mut mps = MpsBackend::new(42, 32);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&circuit.instructions).unwrap();
    #[cfg(feature = "parallel")]
    assert_eq!(mps.center_site(), Some(0));
    if let Some(center) = mps.center_site() {
        mps.assert_gauge(center);
    }

    // Untruncated 12q d10: exact right-canonical export at center 0 matching statevector.
    let c12 = crate::circuits::brickwork_circuit(12, 10, 0xBEEF_1234);
    let expected = statevector_for(&c12);
    let mut exact = MpsBackend::new(42, 256);
    exact.init(12, 0).unwrap();
    exact.apply_instructions(&c12.instructions).unwrap();
    #[cfg(feature = "parallel")]
    assert_eq!(exact.center_site(), Some(0));
    if let Some(exact_center) = exact.center_site() {
        exact.assert_gauge(exact_center);
    }
    assert_statevectors_close(
        &exact.export_statevector().unwrap(),
        &expected,
        1e-11,
        "dense_tebd_right_export_12q",
    );

    // Ill-conditioned small-angle circuit forces Hastings fallback past Lambda^{-1} guard.
    let mut small = Circuit::new(12, 0);
    for layer in 0..8 {
        for q in 0..12 {
            small.add_gate(Gate::Ry(1e-4 * (q + 1) as f64), &[q]);
        }
        for q in (layer % 2..11).step_by(2) {
            small.add_gate(Gate::Rzz(1e-4), &[q, q + 1]);
            small.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let expected_small = statevector_for(&small);
    let mut mps_small = MpsBackend::new(42, 128);
    mps_small.init(12, 0).unwrap();
    mps_small.apply_instructions(&small.instructions).unwrap();
    assert_statevectors_close(
        &mps_small.export_statevector().unwrap(),
        &expected_small,
        1e-11,
        "dense_tebd_ill_conditioned_fallback",
    );
}
