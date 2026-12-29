use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::circuit::Instruction;
use crate::error::PrismError;
use crate::gates::{DiagEntry, DiagonalBatchData, McuData};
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

fn non_symmetric_real_so4() -> [[Complex64; 4]; 4] {
    // Asymmetric orthogonal 4x4 matrix so swapping q0 <-> q1 changes the action.
    let a = 0.37f64;
    let b = -0.61f64;
    let c = 0.29f64;
    let d = 0.53f64;
    let rot = |i: usize, j: usize, th: f64| {
        let mut m = [[0.0f64; 4]; 4];
        for (k, row) in m.iter_mut().enumerate() {
            row[k] = 1.0;
        }
        let cs = th.cos();
        let sn = th.sin();
        m[i][i] = cs;
        m[i][j] = -sn;
        m[j][i] = sn;
        m[j][j] = cs;
        m
    };
    let mul = |x: [[f64; 4]; 4], y: [[f64; 4]; 4]| {
        let mut o = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for col in 0..4 {
                for k in 0..4 {
                    o[r][col] += x[r][k] * y[k][col];
                }
            }
        }
        o
    };
    let m = mul(
        mul(rot(0, 1, a), rot(1, 2, b)),
        mul(rot(2, 3, c), rot(0, 3, d)),
    );
    m.map(|row| row.map(|v| Complex64::new(v, 0.0)))
}

#[test]
fn real_2q_kernels_match_statevector_across_all_layouts_and_orientations() {
    let mat = non_symmetric_real_so4();
    let rm = mat4_to_real(&mat).unwrap();
    for n in [2usize, 3, 4, 5, 15, 16] {
        let pairs: Vec<(usize, usize)> = if n <= 5 {
            (0..n)
                .flat_map(|q0| (0..n).filter(move |&q1| q1 != q0).map(move |q1| (q0, q1)))
                .collect()
        } else {
            vec![
                (0, 1),
                (1, 0),
                (0, 2),
                (2, 0),
                (1, 2),
                (2, 1),
                (0, 3),
                (3, 0),
                (1, 4),
                (4, 1),
                (2, 5),
                (5, 2),
                (0, n - 1),
                (n - 1, 0),
                (n - 2, n - 1),
                (n - 1, n - 2),
            ]
        };
        let mut c = Circuit::new(n, 0);
        for q in 0..n {
            c.add_gate(Gate::Ry(0.17 * (q + 1) as f64), &[q]);
        }
        for &(q0, q1) in &pairs {
            c.add_gate(Gate::Fused2q(Box::new(mat)), &[q0, q1]);
        }
        let mut rsv = RealStatevectorBackend::new(42);
        rsv.init(n, 0).unwrap();
        rsv.apply_instructions(&c.instructions).unwrap();

        let mut sv = StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        for inst in &c.instructions {
            sv.apply(inst).unwrap();
        }
        let expected = sv.state_vector();
        for (i, (&r, e)) in rsv.real_state_vector().iter().zip(expected).enumerate() {
            assert!(
                (r - e.re).abs() < 1e-12 && e.im.abs() < 1e-12,
                "n={n} idx={i}: real={r} sv={e}"
            );
        }

        // Also test direct tile kernel on exact buffer across every pair.
        let mut direct_rsv = rsv.real_state_vector().to_vec();
        let mut sv2 = StatevectorBackend::new(42);
        sv2.init_from_amplitudes(expected.to_vec(), 0).unwrap();
        for &(q0, q1) in &pairs {
            kernels::apply_2q_real_in_tile(&mut direct_rsv, q0, q1, &rm);
            sv2.apply(&Instruction::Gate {
                gate: Gate::Fused2q(Box::new(mat)),
                targets: smallvec::smallvec![q0, q1],
            })
            .unwrap();
        }
        for (i, (&r, e)) in direct_rsv.iter().zip(sv2.state_vector()).enumerate() {
            assert!(
                (r - e.re).abs() < 1e-12,
                "direct tile n={n} idx={i}: {r} vs {}",
                e.re
            );
        }
    }
}

#[test]
fn real_1q_top_gates_multi_fused_and_fast_mcu_match_statevector_at_16q() {
    let n = 16;
    let mut c = Circuit::new(n, 0);
    let mf_gates: Vec<(usize, [[Complex64; 2]; 2])> = (0..n)
        .map(|q| (q, Gate::Ry(0.19 * (q + 1) as f64).matrix_2x2()))
        .collect();
    let targets: smallvec::SmallVec<[usize; 4]> = (0..n).collect();
    c.instructions.push(Instruction::Gate {
        gate: Gate::MultiFused(Box::new(crate::gates::MultiFusedData::new(mf_gates))),
        targets: targets.clone(),
    });
    // High qubit X, Z, CX, CZ, SWAP (hi >= n - 3) plus low qubit 1q parallel AVX2.
    c.add_gate(Gate::X, &[n - 1]);
    c.add_gate(Gate::Z, &[n - 2]);
    c.add_gate(Gate::Ry(0.41), &[0]);
    c.add_gate(Gate::Ry(-0.33), &[1]);
    c.add_gate(Gate::Cx, &[n - 1, 2]);
    c.add_gate(Gate::Cx, &[1, n - 1]);
    c.add_gate(Gate::Cz, &[n - 2, n - 1]);
    c.add_gate(Gate::Swap, &[0, n - 1]);

    // 15-control Grover MCZ (free_bits = 0) + 2-control Toffoli (free_bits = 13).
    let z_mat = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
    ];
    let x_mat = Gate::X.matrix_2x2();
    c.add_gate(
        Gate::Mcu(Box::new(McuData::new(z_mat, (n - 1) as u8))),
        &targets,
    );
    c.add_gate(
        Gate::Mcu(Box::new(McuData::new(x_mat, 2))),
        &[0, n - 1, n - 2],
    );

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(n, 0).unwrap();
    rsv.apply_instructions(&c.instructions).unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    for (i, (&r, e)) in rsv
        .real_state_vector()
        .iter()
        .zip(sv.state_vector())
        .enumerate()
    {
        assert!(
            (r - e.re).abs() < 1e-12 && e.im.abs() < 1e-12,
            "16q parity mismatch at {i}: real={r} sv={e}"
        );
    }
}

#[test]
fn real_apply_stream_mixed_stages_pauli_barriers_and_errors() {
    use crate::gates::PauliRotData;
    use crate::pauli::PauliAxis;

    let n = 16;
    let mut c = Circuit::new(n, 2);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.13 * (q + 1) as f64), &[q]);
    }
    // Mix 1q, 2q, CX (both tile and outer controls), SWAP, CZ, DiagonalBatch, and PauliRot.
    c.add_gate(Gate::Cx, &[n - 1, 0]);
    c.add_gate(Gate::Cx, &[2, 5]);
    c.add_gate(Gate::Swap, &[1, n - 2]);
    c.add_gate(Gate::Cz, &[0, n - 1]);
    c.add_gate(
        Gate::Fused2q(Box::new(non_symmetric_real_so4())),
        &[3, n - 1],
    );
    c.instructions.push(Instruction::Gate {
        gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: n - 1,
                d0: Complex64::new(1.0, 0.0),
                d1: Complex64::new(-1.0, 0.0),
            },
            DiagEntry::Phase2q {
                q0: 0,
                q1: n - 2,
                phase: Complex64::new(-1.0, 0.0),
            },
            DiagEntry::Parity2q {
                q0: 2,
                q1: 4,
                same: Complex64::new(1.0, 0.0),
                diff: Complex64::new(-1.0, 0.0),
            },
        ]))),
        targets: smallvec::smallvec![0, 2, 4, n - 2, n - 1],
    });
    // Odd Y narrow PauliRot (tiled) plus odd Y wide PauliRot (> high budget, opaque).
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.47,
            axes: vec![PauliAxis::Y, PauliAxis::X, PauliAxis::Z],
        })),
        &[1, 3, n - 1],
    );
    let wide_targets: Vec<usize> = (6..n).collect();
    let mut wide_axes = vec![PauliAxis::X; wide_targets.len()];
    wide_axes[0] = PauliAxis::Y;
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: -0.29,
            axes: wide_axes,
        })),
        &wide_targets,
    );
    // Even Y real PauliRot: identity (0.0) and global sign flip (2*pi).
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.0,
            axes: vec![PauliAxis::Z, PauliAxis::Z],
        })),
        &[0, 1],
    );
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 2.0 * std::f64::consts::PI,
            axes: vec![PauliAxis::X, PauliAxis::X],
        })),
        &[2, 3],
    );
    c.instructions.push(Instruction::Barrier {
        qubits: smallvec::smallvec![0, 1],
    });
    c.add_gate(Gate::Ry(0.25), &[0]);

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(n, 2).unwrap();
    rsv.apply_instructions(&c.instructions).unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 2).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    for (i, (&r, e)) in rsv
        .real_state_vector()
        .iter()
        .zip(sv.state_vector())
        .enumerate()
    {
        assert!(
            (r - e.re).abs() < 1e-12 && e.im.abs() < 1e-12,
            "mixed stream mismatch at {i}: real={r} sv={e}"
        );
    }

    // Even Y PauliRot with nonzero angle errors cleanly via opaque fallback.
    let mut bad = Circuit::new(4, 0);
    bad.add_gate(Gate::H, &[0]);
    bad.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.5,
            axes: vec![PauliAxis::Z, PauliAxis::Z],
        })),
        &[0, 1],
    );
    let mut rsv_bad = RealStatevectorBackend::new(42);
    rsv_bad.init(4, 0).unwrap();
    assert!(rsv_bad.apply_instructions(&bad.instructions).is_err());

    // Small Ry(1e-13) is not elided as diagonal in stream lowering, and off-diagonal NaN is
    // preserved rather than dropped by diagonal classification.
    let mut tiny = Circuit::new(2, 0);
    tiny.add_gate(Gate::Ry(1e-13), &[0]);
    tiny.add_gate(Gate::Cx, &[0, 1]);
    let mut rsv_tiny = RealStatevectorBackend::new(42);
    rsv_tiny.init(2, 0).unwrap();
    rsv_tiny.apply_instructions(&tiny.instructions).unwrap();
    assert!(
        (rsv_tiny.real_state_vector()[3] - (0.5e-13)).abs() < 1e-16,
        "small Ry(1e-13) should not be elided: {:?}",
        rsv_tiny.real_state_vector()
    );

    let mut nan_mat = Gate::Cz.matrix_4x4();
    nan_mat[0][1] = Complex64::new(f64::NAN, 0.0);
    let mut nan_c = Circuit::new(2, 0);
    nan_c.add_gate(Gate::H, &[1]);
    nan_c.instructions.push(Instruction::Gate {
        gate: Gate::Fused2q(Box::new(nan_mat)),
        targets: crate::circuit::SmallVec::from_slice(&[0, 1]),
    });
    let mut rsv_nan = RealStatevectorBackend::new(42);
    rsv_nan.init(2, 0).unwrap();
    rsv_nan.apply_instructions(&nan_c.instructions).unwrap();
    assert!(
        rsv_nan.real_state_vector()[0].is_nan(),
        "off-diagonal NaN must propagate rather than be dropped as diagonal"
    );
}

#[test]
fn real_pauli_expectations_low_high_off_diag_and_overlap_parity_15q() {
    let n = 15;
    let mut c = Circuit::new(n, 0);
    for layer in 0..3 {
        for q in 0..n {
            c.add_gate(Gate::Ry(0.17 * (q + 1) as f64 + 0.23 * layer as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        c.add_gate(Gate::Cx, &[0, n - 1]);
    }
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(n, 0).unwrap();
    rsv.apply_instructions(&c.instructions).unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();

    // Cover diagonal Z, low bit off-diagonal (xmask < 4096), high bit off-diagonal
    // (xmask >= 4096), mixed low and high, even Y, and odd Y observables.
    let obs = vec![
        vec![],
        vec![PauliTerm::z(0), PauliTerm::z(14)],
        vec![PauliTerm::x(0)],
        vec![PauliTerm::x(3), PauliTerm::x(11)],
        vec![PauliTerm::x(12)],
        vec![PauliTerm::x(1), PauliTerm::x(13), PauliTerm::z(14)],
        vec![PauliTerm::y(2), PauliTerm::y(14)],
        vec![PauliTerm::y(0), PauliTerm::y(5)],
        vec![PauliTerm::y(13)],
        vec![PauliTerm::y(0), PauliTerm::y(4), PauliTerm::y(12)],
    ];
    let got = rsv.pauli_expectations(&obs).unwrap();
    let expected = sv.pauli_expectations(&obs).unwrap();
    for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        assert!((g - e).abs() < 1e-12, "pauli obs {i}: got {g} vs {e}");
    }

    // Fast path for all odd Y observables returns zeros.
    let odd_only = vec![vec![PauliTerm::y(0)], vec![PauliTerm::y(14)]];
    assert_eq!(rsv.pauli_expectations(&odd_only).unwrap(), vec![0.0, 0.0]);

    // Parallel probabilities, statevector export, and direct overlap against complex state.
    let probs_r = rsv.probabilities().unwrap();
    let probs_c = sv.probabilities().unwrap();
    for (i, (&pr, &pc)) in probs_r.iter().zip(&probs_c).enumerate() {
        assert!((pr - pc).abs() < 1e-13, "prob {i}: {pr} vs {pc}");
    }
    let exported = rsv.export_statevector().unwrap();
    for (i, (&er, &ec)) in exported.iter().zip(sv.state_vector()).enumerate() {
        assert!((er - ec).norm() < 1e-12, "export {i}: {er:?} vs {ec:?}");
    }
    let ov_rc = rsv.overlap_sq(&sv).unwrap();
    assert!(
        (ov_rc - 1.0).abs() < 1e-12,
        "real with complex overlap: {ov_rc}"
    );
    let ov_cr = sv.overlap_sq(&rsv).unwrap();
    assert!(
        (ov_cr - 1.0).abs() < 1e-12,
        "complex with real overlap: {ov_cr}"
    );
    let ov_rr = rsv.overlap_sq(&rsv).unwrap();
    assert!(
        (ov_rr - 1.0).abs() < 1e-12,
        "real with real overlap: {ov_rr}"
    );

    // Uninitialized backend returns empty output without reading uninitialized memory.
    let uninit = RealStatevectorBackend::new(42);
    assert!(uninit.probabilities().unwrap().is_empty());
    assert!(uninit.export_statevector().unwrap().is_empty());
}

#[test]
fn real_parallel_prob_measure_and_promote_match_statevector_16q() {
    let n = 16;
    let mut c = Circuit::new(n, 2);
    for layer in 0..2 {
        for q in 0..n {
            c.add_gate(Gate::Ry(0.19 * (q + 1) as f64 + 0.31 * layer as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }

    let mut rsv = RealStatevectorBackend::new(42);
    rsv.init(n, 2).unwrap();
    rsv.apply_instructions(&c.instructions).unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 2).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();

    // Check `qubit_probability` across both low (`step < MIN_PAR_ELEMS`) and high
    // (`step >= MIN_PAR_ELEMS`) qubits.
    for q in [0, 2, 11, 12, 14, 15] {
        let pr = rsv.qubit_probability(q).unwrap();
        let pc = sv.qubit_probability(q).unwrap();
        assert!((pr - pc).abs() < 1e-12, "qubit {q} prob: {pr} vs {pc}");
    }

    // Check `promote_to_complex` initializes every amplitude accurately.
    let mut rsv_promote = RealStatevectorBackend::new(42);
    rsv_promote.init(n, 2).unwrap();
    rsv_promote.apply_instructions(&c.instructions).unwrap();
    let promoted = rsv_promote.promote_to_complex().unwrap();
    crate::test_support::assert_amps_close(promoted.state_vector(), sv.state_vector(), 1e-12);

    // Check parallel `measure_qubit` on both a low qubit (`q = 2`) and a high qubit (`q = 14`).
    for (q, cbit) in [(2usize, 0usize), (14usize, 1usize)] {
        let meas = Instruction::Measure {
            qubit: q,
            classical_bit: cbit,
        };
        rsv.apply(&meas).unwrap();
        sv.apply(&meas).unwrap();
        assert_eq!(rsv.classical_results()[cbit], sv.classical_results()[cbit]);
        let exported = rsv.export_statevector().unwrap();
        let expected = sv.export_statevector().unwrap();
        crate::test_support::assert_amps_close(&exported, &expected, 1e-12);
    }
}

#[test]
fn s_gauge_detection_and_conjugation_rules() {
    // Rx + Cz is S-gauge real on every qubit.
    let mut rx_cz = Circuit::new(4, 0);
    for q in 0..4 {
        rx_cz.add_gate(Gate::Rx(0.25 * (q + 1) as f64), &[q]);
    }
    for q in 0..3 {
        rx_cz.add_gate(Gate::Cz, &[q, q + 1]);
    }
    assert_eq!(detect_s_gauge_real(&rx_cz), Some(0b1111));
    let conj = conjugate_circuit_by_s_gauge(&rx_cz, 0b1111);
    assert!(circuit_is_real(&conj));

    // Mixed Rx on control, Ry on target of CX: only control qubits need S-gauge.
    let mut mixed = Circuit::new(3, 0);
    mixed.add_gate(Gate::Rx(0.3), &[0]);
    mixed.add_gate(Gate::Ry(0.4), &[1]);
    mixed.add_gate(Gate::Cx, &[0, 1]);
    mixed.add_gate(Gate::Cz, &[1, 2]);
    assert_eq!(detect_s_gauge_real(&mixed), Some(0b001));

    // Already real circuit returns None (no gauge transform needed).
    let mut already_real = Circuit::new(3, 0);
    already_real.add_gate(Gate::Ry(0.3), &[0]);
    already_real.add_gate(Gate::Cz, &[0, 1]);
    assert_eq!(detect_s_gauge_real(&already_real), None);

    // Rx on CX target conflicts with target needing to stay out of S-gauge.
    let mut conflict_cx = Circuit::new(2, 0);
    conflict_cx.add_gate(Gate::Rx(0.3), &[1]);
    conflict_cx.add_gate(Gate::Cx, &[0, 1]);
    assert_eq!(detect_s_gauge_real(&conflict_cx), None);

    // Rx and H on same qubit conflict.
    let mut conflict_h = Circuit::new(2, 0);
    conflict_h.add_gate(Gate::Rx(0.3), &[0]);
    conflict_h.add_gate(Gate::H, &[0]);
    conflict_h.add_gate(Gate::Cz, &[0, 1]);
    assert_eq!(detect_s_gauge_real(&conflict_h), None);
}

#[test]
fn s_gauge_conjugated_probabilities_and_paulis_match_complex_statevector() {
    let n = 6;
    let mut c = Circuit::new(n, 0);
    for layer in 0..2 {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.21 * (q + 1) as f64 + 0.37 * layer as f64), &[q]);
        }
        c.add_gate(Gate::Y, &[1]);
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
        c.add_gate(Gate::Swap, &[0, 2]);
    }
    let mask = detect_s_gauge_real(&c).expect("Rx+Y+Cz+Swap circuit is S-gauge real");
    let conj = conjugate_circuit_by_s_gauge(&c, mask);

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();
    let mut rsv = RealStatevectorBackend::new(42);
    rsv.run_circuit(&conj).unwrap();

    let probs_c = sv.probabilities().unwrap();
    let probs_r = rsv.probabilities().unwrap();
    crate::test_support::assert_probs_close(&probs_r, &probs_c, 1e-12);

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(3)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::x(0), PauliTerm::y(1)],
        vec![PauliTerm::y(0), PauliTerm::y(3)],
        vec![PauliTerm::x(2), PauliTerm::z(4)],
    ];
    let want = sv.pauli_expectations(&obs).unwrap();
    let (mapped, signs): (Vec<_>, Vec<_>) = obs
        .iter()
        .map(|o| conjugate_pauli_by_s_gauge(o, mask))
        .unzip();
    let got_raw = rsv.pauli_expectations(&mapped).unwrap();
    for (k, (&w, (&g, &s))) in want.iter().zip(got_raw.iter().zip(&signs)).enumerate() {
        assert!(
            (w - g * s).abs() < 1e-12,
            "obs[{k}]: want={w}, got={}",
            g * s
        );
    }
}

#[test]
fn s_gauge_auto_promotes_rx_cz_ising_at_20q() {
    use crate::{BackendKind, PauliObservable, ResolvedBackend, simulate};

    let n = 20;
    let mut c = Circuit::new(n, 0);
    for layer in 0..4 {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.13 * (q + 1) as f64 + 0.29 * layer as f64), &[q]);
        }
        let stride = if layer % 2 == 0 { 1 } else { 5 };
        for q in 0..n {
            c.add_gate(Gate::Cz, &[q, (q + stride) % n]);
        }
    }
    let obs = vec![
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::x(3), PauliTerm::y(4)],
    ];
    let run_auto = simulate(&c)
        .backend(BackendKind::Auto)
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(run_auto.metadata.backend, ResolvedBackend::RealStatevector);

    let auto = simulate(&c)
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::RealStatevector);

    let complex = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (k, (&a, &b)) in auto.values.iter().zip(&complex).enumerate() {
        assert!((a - b).abs() < 1e-11, "20q obs[{k}]: auto={a} complex={b}");
    }

    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::y(2)]),
    ])
    .unwrap();
    let auto_ham = simulate(&c)
        .backend(BackendKind::Auto)
        .seed(42)
        .observable_expectation(&ham)
        .unwrap();
    let complex_ham = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&ham)
        .unwrap();
    assert!((auto_ham.mean - complex_ham.mean).abs() < 1e-11);
}
