use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::gates::{Gate, PauliRotData};
use crate::pauli::{PauliAxis, PauliTerm};
use crate::sim::{BackendKind, simulate};

fn build_real_amplitudes(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let pi = std::f64::consts::PI;
    for l in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random_range(-pi..pi)), &[q]);
        }
        let mut q = l % 2;
        while q + 1 < n {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            q += 2;
        }
        if l % 2 == 1 && n >= 2 && n.is_multiple_of(2) {
            c.add_gate(Gate::Cx, &[n - 1, 0]);
        }
    }
    c
}

#[test]
fn real_statevector_matches_complex_statevector_across_fusion_and_subcubes() {
    // 16q exercises parallel thresholds, 15-bit L2 tiles, and subcube gather/scatter!
    let n = 16;
    let c = build_real_amplitudes(n, 5, 42);
    assert!(circuit_is_real(&c));

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.run_circuit(&c).unwrap();
    let real_amps = rsv.export_statevector().unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    let ref_amps = sv.export_statevector().unwrap();

    let max_err = real_amps
        .iter()
        .zip(ref_amps.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "16q RealAmplitudes max_err = {max_err}");
}

#[test]
fn real_statevector_all_real_gates_pauli_expectations_and_promotion() {
    let n = 6;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.7), &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(Gate::Z, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[1, 2]);
    c.add_gate(Gate::Swap, &[0, 3]);
    c.add_gate(Gate::Ry(-0.4), &[4]);
    c.add_gate(Gate::Cx, &[3, 5]);
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            axes: vec![PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
            theta: 0.55,
        })),
        &[0, 2, 4],
    );

    // Add a real 3-qubit orthogonal permutation unitary.
    let mut u3 = vec![Complex64::new(0.0, 0.0); 64];
    for i in 0..8 {
        u3[((i + 3) % 8) * 8 + i] = Complex64::new(1.0, 0.0);
    }
    c.add_gate(Gate::unitary(u3, 3).unwrap(), &[1, 3, 5]);
    assert!(circuit_is_real(&c));

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.run_circuit(&c).unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(3)],
        vec![PauliTerm::y(0)],
        vec![PauliTerm::y(0), PauliTerm::y(2)],
        vec![
            PauliTerm::x(0),
            PauliTerm::y(1),
            PauliTerm::y(4),
            PauliTerm::z(5),
        ],
    ];
    let got_exp = rsv.pauli_expectations(&obs).unwrap();
    let ref_exp = sv.pauli_expectations(&obs).unwrap();
    for (g, r) in got_exp.iter().zip(ref_exp.iter()) {
        assert!((g - r).abs() < 1e-12, "exp {g} vs {r}");
    }
    // Odd Y expectation is identically 0 on real states.
    assert_eq!(got_exp[2], 0.0);

    // Promote to complex StatevectorBackend and apply a complex T gate, comparing with ref.
    let mut promoted = rsv.promote_to_complex().unwrap();
    let t_inst = Instruction::Gate {
        gate: Gate::T,
        targets: smallvec::smallvec![2],
    };
    promoted.apply(&t_inst).unwrap();
    sv.apply(&t_inst).unwrap();
    let max_err = promoted
        .state_vector()
        .iter()
        .zip(sv.state_vector().iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "after promotion max_err = {max_err}");
}

#[test]
fn real_statevector_detects_and_rejects_complex_gates() {
    assert!(gate_is_real(&Gate::H));
    assert!(gate_is_real(&Gate::Ry(0.5)));
    assert!(gate_is_real(&Gate::Cx));
    assert!(gate_is_real(&Gate::PauliRot(Box::new(PauliRotData {
        axes: vec![PauliAxis::Y],
        theta: 0.3,
    }))));
    assert!(!gate_is_real(&Gate::T));
    assert!(!gate_is_real(&Gate::S));
    assert!(!gate_is_real(&Gate::Rx(0.3)));
    assert!(!gate_is_real(&Gate::Rz(0.3)));
    assert!(!gate_is_real(&Gate::Rzz(0.3)));
    assert!(!gate_is_real(&Gate::PauliRot(Box::new(PauliRotData {
        axes: vec![PauliAxis::Y, PauliAxis::Y],
        theta: 0.3,
    }))));

    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    assert!(!circuit_is_real(&c));

    let mut rsv = RealStatevectorBackend::new(42);
    assert!(rsv.run_circuit(&c).is_err());

    let mut rsv2 = RealStatevectorBackend::new(42);
    rsv2.init(2, 0).unwrap();
    assert!(
        rsv2.apply(&Instruction::Gate {
            gate: Gate::Rz(0.4),
            targets: smallvec::smallvec![0],
        })
        .is_err()
    );
}

#[test]
fn real_statevector_measurement_reset_and_overlap() {
    let mut c = Circuit::new(3, 3);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.run_circuit(&c).unwrap();

    let mut rsv_copy = RealStatevectorBackend::new(99);
    rsv_copy.run_circuit(&c).unwrap();
    assert!((rsv.overlap_sq(&rsv_copy).unwrap() - 1.0).abs() < 1e-12);

    let probs = rsv.probabilities().unwrap();
    let ref_probs = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    for (p, rp) in probs.iter().zip(ref_probs.iter()) {
        assert!((p - rp).abs() < 1e-12);
    }

    rsv.apply(&Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    })
    .unwrap();
    rsv.apply(&Instruction::Measure {
        qubit: 1,
        classical_bit: 1,
    })
    .unwrap();
    rsv.apply(&Instruction::Measure {
        qubit: 2,
        classical_bit: 2,
    })
    .unwrap();
    let bits = rsv.classical_results();
    assert_eq!(bits[0], bits[1]);
    assert_eq!(bits[1], bits[2]);

    rsv.reset(0).unwrap();
    rsv.reset(1).unwrap();
    rsv.reset(2).unwrap();
    assert!((rsv.probabilities().unwrap()[0] - 1.0).abs() < 1e-12);
}

#[test]
fn real_statevector_snaps_near_real_gates_before_fusion() {
    let n = 10;
    let eps = 8e-14;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::P(std::f64::consts::PI + eps), &[0]);
    c.add_gate(Gate::Ry(0.7), &[0]);
    c.add_gate(Gate::P(std::f64::consts::PI + eps), &[0]);
    assert!(circuit_is_real(&c));

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.run_circuit(&c).unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    let max_err = rsv
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap().iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "fused snapped real max_err = {max_err}");
}

#[test]
fn real_statevector_asymmetric_2q_all_lo_hi_orientations_and_pauli_orders() {
    let n = 6;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.17 * (q as f64 + 1.0)), &[q]);
    }
    // Asymmetric 4x4 real orthogonal matrix exercising q0 < q1 and q0 > q1 across
    // lo == 0, lo == 1, and lo >= 2 AVX2 paths.
    let m_base = crate::gates::mat_mul_4x4(
        &Gate::Cx.matrix_4x4(),
        &crate::gates::kron_2x2(&Gate::Ry(0.63).matrix_2x2(), &Gate::H.matrix_2x2()),
    );
    let pairs = [
        (0, 3),
        (3, 0),
        (1, 4),
        (4, 1),
        (2, 5),
        (5, 2),
        (0, 1),
        (1, 0),
    ];
    for &(q0, q1) in &pairs {
        c.add_gate(Gate::Fused2q(Box::new(m_base)), &[q0, q1]);
    }
    // Odd Y (3 and 5) PauliRot plus even Y PauliRot at theta = 2*pi.
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            axes: vec![PauliAxis::Y, PauliAxis::Y, PauliAxis::Y],
            theta: 0.41,
        })),
        &[0, 2, 4],
    );
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            axes: vec![
                PauliAxis::Y,
                PauliAxis::Y,
                PauliAxis::Y,
                PauliAxis::Y,
                PauliAxis::Y,
            ],
            theta: -0.33,
        })),
        &[0, 1, 2, 3, 5],
    );
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            axes: vec![PauliAxis::X, PauliAxis::Z],
            theta: std::f64::consts::TAU,
        })),
        &[1, 3],
    );

    let mut rsv = RealStatevectorBackend::new(42);
    assert!(rsv.supports_pauli_rotation());
    rsv.init(n, 0).unwrap();
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        rsv.apply(inst).unwrap();
        sv.apply(inst).unwrap();
    }
    let max_err = rsv
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap().iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(
        max_err < 1e-12,
        "asymmetric 2q + PauliRot max_err = {max_err}"
    );

    // 4-Y expectation value check.
    let obs = vec![vec![
        PauliTerm::y(0),
        PauliTerm::y(1),
        PauliTerm::y(3),
        PauliTerm::y(5),
    ]];
    let got = rsv.pauli_expectations(&obs).unwrap()[0];
    let exact = sv.pauli_expectations(&obs).unwrap()[0];
    assert!((got - exact).abs() < 1e-12, "4-Y exp {got} vs {exact}");
}

#[test]
fn real_statevector_controlled_diagonal_and_batch_gates_match_reference() {
    use crate::gates::{
        BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, McuData, MultiFusedData,
        MultiPauliRotData,
    };

    let n = 4;
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(n, 0).unwrap();
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();

    let mut insts = Vec::new();
    for q in 0..n {
        insts.push(Instruction::Gate {
            gate: Gate::Ry(0.3 * (q as f64 + 1.0)),
            targets: smallvec::smallvec![q],
        });
    }
    insts.push(Instruction::Gate {
        gate: Gate::Cu(Box::new(Gate::Ry(0.5).matrix_2x2())),
        targets: smallvec::smallvec![0, 2],
    });
    insts.push(Instruction::Gate {
        gate: Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat: Gate::H.matrix_2x2(),
        })),
        targets: smallvec::smallvec![0, 1, 3],
    });
    insts.push(Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![
                (1, Complex64::new(-1.0, 0.0)),
                (2, Complex64::new(1.0, 0.0)),
            ],
        })),
        targets: smallvec::smallvec![0],
    });
    insts.push(Instruction::Gate {
        gate: Gate::BatchRzz(Box::new(BatchRzzData {
            edges: vec![(0, 1, std::f64::consts::TAU), (2, 3, 0.0)],
        })),
        targets: smallvec::smallvec![],
    });
    insts.push(Instruction::Gate {
        gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: vec![
                DiagEntry::Phase1q {
                    qubit: 0,
                    d0: Complex64::new(1.0, 0.0),
                    d1: Complex64::new(-1.0, 0.0),
                },
                DiagEntry::Phase2q {
                    q0: 1,
                    q1: 2,
                    phase: Complex64::new(-1.0, 0.0),
                },
                DiagEntry::Parity2q {
                    q0: 0,
                    q1: 3,
                    same: Complex64::new(-1.0, 0.0),
                    diff: Complex64::new(1.0, 0.0),
                },
            ],
        })),
        targets: smallvec::smallvec![],
    });
    insts.push(Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData {
            gates: vec![(0, Gate::Ry(0.25).matrix_2x2()), (3, Gate::H.matrix_2x2())],
            all_diagonal: false,
        })),
        targets: smallvec::smallvec![],
    });
    insts.push(Instruction::Gate {
        gate: Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: vec![(0b0101, 0b0001, 0.4), (0b1010, 0b1000, -0.2)],
        })),
        targets: smallvec::smallvec![],
    });

    for inst in &insts {
        rsv.apply(inst).unwrap();
        sv.apply(inst).unwrap();
    }
    let max_err = rsv
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap().iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(
        max_err < 1e-12,
        "controlled/batch gates max_err = {max_err}"
    );

    // Verify 1q RDM matches StatevectorBackend.
    for q in 0..n {
        let rdm = rsv.reduced_density_matrix_1q(q).unwrap();
        let ref_rdm = sv.reduced_density_matrix_1q(q).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!((rdm[r][c] - ref_rdm[r][c]).norm() < 1e-12);
            }
        }
    }
}

#[test]
fn real_statevector_atomic_error_nan_and_limits_contract() {
    use crate::gates::{DiagEntry, DiagonalBatchData, MultiFusedData};

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(2, 0).unwrap();
    rsv.apply(&Instruction::Gate {
        gate: Gate::Ry(0.5),
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    let before = rsv.real_state_vector().to_vec();

    // Second subgate is complex: state must remain unchanged.
    let bad_multi = Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData {
            gates: vec![(0, Gate::H.matrix_2x2()), (1, Gate::S.matrix_2x2())],
            all_diagonal: false,
        })),
        targets: smallvec::smallvec![],
    };
    assert!(rsv.apply(&bad_multi).is_err());
    assert_eq!(rsv.real_state_vector(), before.as_slice());

    let bad_diag = Instruction::Gate {
        gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: vec![
                DiagEntry::Phase1q {
                    qubit: 0,
                    d0: Complex64::new(1.0, 0.0),
                    d1: Complex64::new(-1.0, 0.0),
                },
                DiagEntry::Phase2q {
                    q0: 0,
                    q1: 1,
                    phase: Complex64::new(0.0, 1.0),
                },
            ],
        })),
        targets: smallvec::smallvec![],
    };
    assert!(rsv.apply(&bad_diag).is_err());
    assert_eq!(rsv.real_state_vector(), before.as_slice());

    // NaN angle on even Y PauliRot must return an error rather than ignore the gate.
    let nan_rot = Instruction::Gate {
        gate: Gate::PauliRot(Box::new(PauliRotData {
            axes: vec![PauliAxis::Z],
            theta: f64::NAN,
        })),
        targets: smallvec::smallvec![0],
    };
    assert!(rsv.apply(&nan_rot).is_err());

    // Out-of-range Pauli observable must fail even on an uninitialized (zero) backend.
    let empty = RealStatevectorBackend::new(42);
    assert!(empty.pauli_expectations(&[vec![PauliTerm::z(0)]]).is_err());

    // ResourceLimit when exceeding statevector limit + 1 or probability cap.
    let mut lim = crate::Limits::new();
    lim.max_statevector_qubits = Some(2);
    lim.max_probability_qubits = Some(2);
    let resolved = ResolvedLimits::resolve(Some(&lim));
    let mut capped = RealStatevectorBackend::with_limits(42, &resolved);
    assert!(capped.init(3, 0).is_ok());
    assert!(matches!(
        capped.probabilities(),
        Err(PrismError::ResourceLimit(_))
    ));
    assert!(matches!(
        capped.init(4, 0),
        Err(PrismError::ResourceLimit(_))
    ));
}

#[test]
#[should_panic]
fn real_statevector_panics_on_oob_1q_target() {
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(1, 0).unwrap();
    let _ = rsv.apply_1q_matrix(1, &Gate::H.matrix_2x2());
}

#[test]
#[should_panic]
fn real_statevector_panics_on_duplicate_2q_targets() {
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(3, 0).unwrap();
    let _ = rsv.apply(&Instruction::Gate {
        gate: Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())),
        targets: smallvec::smallvec![1, 1],
    });
}

#[test]
fn real_statevector_sampling_never_emits_zero_prob_tail_under_norm_drift() {
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(3, 0).unwrap();
    // Leave amps[7] == 0.0 while total norm_sq is strictly below 1.0.
    rsv.amps = vec![0.6, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let samples = rsv.sample_basis_states(1_000, 42).unwrap();
    for shot in 0..1_000 {
        let mut bits = 0usize;
        for q in 0..3 {
            if samples.bit(shot, q) {
                bits |= 1 << q;
            }
        }
        assert!(bits <= 1, "sampled zero-probability state {bits}");
    }
}

#[test]
fn real_statevector_single_pass_mixed_diag_and_offdiag_expectations() {
    let n = 12;
    let c = build_real_amplitudes(n, 3, 99);
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.run_circuit(&c).unwrap();
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::x(2), PauliTerm::z(5)],
        vec![PauliTerm::y(0), PauliTerm::y(3)],
        vec![PauliTerm::y(4)],
        vec![],
    ];
    let got = rsv.pauli_expectations(&obs).unwrap();
    let expected = sv.pauli_expectations(&obs).unwrap();
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!((g - e).abs() < 1e-13, "got={g}, expected={e}");
    }
}
