//! GPU vs CPU parity tests for `RealStatevectorBackend` on CUDA devices.
//!
//! Every test fails when no CUDA device opens unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod gpu_device;

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use num_complex::Complex64;

use prism_q::backend::Backend;
use prism_q::backend::real_statevector::RealStatevectorBackend;
use prism_q::circuit::{ClassicalCondition, GuardedRegion, Instruction, SaveSpec, smallvec};
use prism_q::error::PrismError;
use prism_q::gates::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Gate, McuData, Multi2qData,
    MultiFusedData,
};
use prism_q::gpu::GpuContext;
use prism_q::{Circuit, CircuitBuilder, PauliTerm, Placement, StatevectorBackend};

const EPS: f64 = 1e-14;

fn rot2(theta: f64) -> [[Complex64; 2]; 2] {
    let (s, c) = (theta / 2.0).sin_cos();
    [
        [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
        [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
    ]
}

fn so4_mat(a: f64, b: f64, g: f64) -> [[Complex64; 4]; 4] {
    let (sa, ca) = a.sin_cos();
    let (sb, cb) = b.sin_cos();
    let (sg, cg) = g.sin_cos();
    // Product of three real Givens rotations in SO(4).
    let r01 = [
        [ca, -sa, 0.0, 0.0],
        [sa, ca, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let r12 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cb, -sb, 0.0],
        [0.0, sb, cb, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let r23 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, cg, -sg],
        [0.0, 0.0, sg, cg],
    ];
    let mul = |x: [[f64; 4]; 4], y: [[f64; 4]; 4]| {
        let mut out = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    out[i][j] += x[i][k] * y[k][j];
                }
            }
        }
        out
    };
    let m = mul(mul(r01, r12), r23);
    let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = Complex64::new(m[i][j], 0.0);
        }
    }
    out
}

fn assert_sv_close(a: &[Complex64], b: &[Complex64], eps: f64, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_err = 0.0_f64;
    let mut worst = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).norm();
        if d > max_err {
            max_err = d;
            worst = i;
        }
    }
    assert!(
        max_err < eps,
        "{label}: max amplitude diff {max_err:.3e} >= {eps:.3e} at idx {worst} (a={:?}, b={:?})",
        a[worst],
        b[worst]
    );
}

fn compare_instructions(
    ctx: &std::sync::Arc<GpuContext>,
    num_qubits: usize,
    num_classical: usize,
    seed: u64,
    instructions: &[Instruction],
    label: &str,
) {
    let mut cpu = StatevectorBackend::new(seed);
    cpu.init(num_qubits, num_classical).unwrap();
    let mut gpu = RealStatevectorBackend::new(seed).with_gpu(ctx.clone());
    gpu.init(num_qubits, num_classical).unwrap();
    assert_eq!(gpu.placement(), Placement::Device);

    cpu.apply_instructions(instructions).unwrap();
    gpu.apply_instructions(instructions).unwrap();

    assert_eq!(
        cpu.classical_results(),
        gpu.classical_results(),
        "{label}: classical bits mismatch"
    );
    let cpu_sv = cpu.export_statevector().unwrap();
    let gpu_sv = gpu.export_statevector().unwrap();
    assert_sv_close(&cpu_sv, &gpu_sv, EPS, label);
}

#[test]
fn real_gpu_matches_cpu_across_all_real_gates() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 5;
    let m2a = rot2(0.73);
    let m2b = rot2(-1.19);
    let m4a = so4_mat(0.31, -0.57, 0.89);
    let m4b = so4_mat(-0.44, 0.62, -0.25);

    // Build an 8x8 real orthogonal unitary (3-qubit Kronecker product of real rotations).
    let r0 = rot2(0.41);
    let r1 = rot2(-0.83);
    let r2 = rot2(1.07);
    let mut u3 = vec![Complex64::new(0.0, 0.0); 64];
    for r in 0..8 {
        for c in 0..8 {
            u3[r * 8 + c] =
                r0[(r >> 2) & 1][(c >> 2) & 1] * r1[(r >> 1) & 1][(c >> 1) & 1] * r2[r & 1][c & 1];
        }
    }

    let insts = vec![
        Instruction::Gate {
            gate: Gate::H,
            targets: smallvec![0],
        },
        Instruction::Gate {
            gate: Gate::Ry(0.61),
            targets: smallvec![1],
        },
        Instruction::Gate {
            gate: Gate::Ry(-0.93),
            targets: smallvec![2],
        },
        Instruction::Gate {
            gate: Gate::H,
            targets: smallvec![3],
        },
        Instruction::Gate {
            gate: Gate::Ry(1.27),
            targets: smallvec![4],
        },
        Instruction::Gate {
            gate: Gate::Id,
            targets: smallvec![0],
        },
        Instruction::Gate {
            gate: Gate::X,
            targets: smallvec![1],
        },
        Instruction::Gate {
            gate: Gate::Z,
            targets: smallvec![2],
        },
        Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec![0, 3],
        },
        Instruction::Gate {
            gate: Gate::Cz,
            targets: smallvec![1, 4],
        },
        Instruction::Gate {
            gate: Gate::Swap,
            targets: smallvec![2, 0],
        },
        Instruction::Gate {
            gate: Gate::Rx(TAU),
            targets: smallvec![1],
        },
        Instruction::Gate {
            gate: Gate::Rz(TAU),
            targets: smallvec![2],
        },
        Instruction::Gate {
            gate: Gate::P(PI),
            targets: smallvec![3],
        },
        Instruction::Gate {
            gate: Gate::Rzz(TAU),
            targets: smallvec![0, 4],
        },
        Instruction::Gate {
            gate: Gate::Cu(Box::new(m2a)),
            targets: smallvec![0, 1],
        },
        Instruction::Gate {
            gate: Gate::Cu(Box::new([
                [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
            ])),
            targets: smallvec![2, 3],
        },
        Instruction::Gate {
            gate: Gate::Mcu(Box::new(McuData::new(m2b, 2))),
            targets: smallvec![0, 2, 4],
        },
        Instruction::Gate {
            gate: Gate::Mcu(Box::new(McuData::new(
                [
                    [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                    [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
                ],
                3,
            ))),
            targets: smallvec![0, 1, 3, 4],
        },
        Instruction::Gate {
            gate: Gate::Fused(Box::new(m2a)),
            targets: smallvec![3],
        },
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(m4a)),
            targets: smallvec![1, 4],
        },
        Instruction::Gate {
            gate: Gate::MultiFused(Box::new(MultiFusedData::new(vec![(0, m2a), (2, m2b)]))),
            targets: smallvec![0, 2],
        },
        Instruction::Gate {
            gate: Gate::Multi2q(Box::new(Multi2qData::new(vec![(0, 1, m4a), (2, 3, m4b)]))),
            targets: smallvec![0, 1, 2, 3],
        },
        Instruction::Gate {
            gate: Gate::unitary(u3, 3).unwrap(),
            targets: smallvec![4, 1, 0],
        },
        Instruction::Gate {
            gate: Gate::BatchPhase(Box::new(BatchPhaseData::new(vec![
                (1, Complex64::new(-1.0, 0.0)),
                (3, Complex64::new(1.0, 0.0)),
            ]))),
            targets: smallvec![0, 1, 3],
        },
        Instruction::Gate {
            gate: Gate::BatchRzz(Box::new(BatchRzzData::new(vec![(0, 1, TAU), (2, 4, 0.0)]))),
            targets: smallvec![0, 1, 2, 4],
        },
        Instruction::Gate {
            gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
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
                    q0: 3,
                    q1: 4,
                    same: Complex64::new(1.0, 0.0),
                    diff: Complex64::new(-1.0, 0.0),
                },
            ]))),
            targets: smallvec![0, 1, 2, 3, 4],
        },
    ];
    let mut pr = Circuit::new(n, 0);
    // Odd Y Pauli rotations (1 Y factor and 3 Y factors) plus even Y at TAU.
    pr.add_pauli_rotation(0.77, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)]);
    pr.add_pauli_rotation(-0.53, &[PauliTerm::z(0), PauliTerm::y(1), PauliTerm::x(3)]);
    pr.add_pauli_rotation(0.41, &[PauliTerm::y(0), PauliTerm::y(2), PauliTerm::y(4)]);
    pr.add_pauli_rotation(TAU, &[PauliTerm::x(0), PauliTerm::z(1)]);
    let mut insts = insts;
    insts.extend(pr.instructions);

    compare_instructions(&ctx, n, 0, 42, &insts, "all_real_gates");
}

#[test]
fn real_gpu_tiled_matches_cpu_on_hea_grover_and_so4() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };

    for &n in &[14usize, 18] {
        // RealAmplitudes HEA (Ry + Cx) with enough layers to trigger tiling at 14q and 18q.
        let mut cb = CircuitBuilder::new(n);
        for layer in 0..4 {
            for q in 0..n {
                cb.ry(0.17 * (q + 1) as f64 + 0.31 * layer as f64, q);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                cb.cx(q, q + 1);
            }
        }
        let circuit = cb.build();

        let mut cpu = StatevectorBackend::new(42);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();

        let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
        gpu.run_circuit(&circuit).unwrap();
        assert_eq!(gpu.placement(), Placement::Device);

        let cpu_sv = cpu.export_statevector().unwrap();
        let gpu_sv = gpu.export_statevector().unwrap();
        assert_sv_close(&cpu_sv, &gpu_sv, EPS, &format!("hea_real_{n}q"));
    }

    // SO(4) brickwork at 14q with dense real 4x4 gates across tile boundaries.
    let n = 14usize;
    let mut insts = Vec::new();
    for q in 0..n {
        insts.push(Instruction::Gate {
            gate: Gate::H,
            targets: smallvec![q],
        });
    }
    for layer in 0..4 {
        for q in (layer % 2..n - 1).step_by(2) {
            let m = so4_mat(
                0.13 * (q + 1) as f64,
                -0.21 * (layer + 1) as f64,
                0.09 * (q + layer + 1) as f64,
            );
            insts.push(Instruction::Gate {
                gate: Gate::Fused2q(Box::new(m)),
                targets: smallvec![q, q + 1],
            });
        }
    }
    compare_instructions(&ctx, n, 0, 42, &insts, "so4_brickwork_14q");

    // Grover style circuit with H, X, and multi-controlled Z at 14q.
    let mut ginsts = Vec::new();
    for q in 0..n {
        ginsts.push(Instruction::Gate {
            gate: Gate::H,
            targets: smallvec![q],
        });
    }
    let mcz = Gate::Mcu(Box::new(McuData::new(
        [
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
        ],
        5,
    )));
    for _ in 0..2 {
        ginsts.push(Instruction::Gate {
            gate: mcz.clone(),
            targets: smallvec![0, 3, 6, 9, 11, 13],
        });
        for q in 0..n {
            ginsts.push(Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![q],
            });
            ginsts.push(Instruction::Gate {
                gate: Gate::X,
                targets: smallvec![q],
            });
        }
        ginsts.push(Instruction::Gate {
            gate: mcz.clone(),
            targets: smallvec![1, 2, 5, 7, 10, 12],
        });
        for q in 0..n {
            ginsts.push(Instruction::Gate {
                gate: Gate::X,
                targets: smallvec![q],
            });
            ginsts.push(Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![q],
            });
        }
    }
    compare_instructions(&ctx, n, 0, 42, &ginsts, "grover_14q");
}

#[test]
fn real_gpu_rejects_complex_gates_atomically() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 6;
    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
    gpu.init(n, 0).unwrap();
    for q in 0..n {
        gpu.apply(&Instruction::Gate {
            gate: Gate::Ry(0.35 * (q + 1) as f64),
            targets: smallvec![q],
        })
        .unwrap();
    }
    gpu.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec![0, 5],
    })
    .unwrap();
    let before = gpu.export_statevector().unwrap();

    let complex_2x2 = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 1.0)],
    ];
    let bad_gates = vec![
        Instruction::Gate {
            gate: Gate::S,
            targets: smallvec![0],
        },
        Instruction::Gate {
            gate: Gate::Y,
            targets: smallvec![1],
        },
        Instruction::Gate {
            gate: Gate::Rx(0.5),
            targets: smallvec![2],
        },
        Instruction::Gate {
            gate: Gate::MultiFused(Box::new(MultiFusedData::new(vec![
                (0, rot2(0.5)),
                (1, complex_2x2),
            ]))),
            targets: smallvec![0, 1],
        },
        Instruction::Gate {
            gate: Gate::BatchPhase(Box::new(BatchPhaseData::new(vec![
                (1, Complex64::new(-1.0, 0.0)),
                (2, Complex64::new(0.0, 1.0)),
            ]))),
            targets: smallvec![0, 1, 2],
        },
        Instruction::Gate {
            gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
                DiagEntry::Phase1q {
                    qubit: 0,
                    d0: Complex64::new(1.0, 0.0),
                    d1: Complex64::new(-1.0, 0.0),
                },
                DiagEntry::Phase2q {
                    q0: 1,
                    q1: 2,
                    phase: Complex64::new(0.0, 1.0),
                },
            ]))),
            targets: smallvec![0, 1, 2],
        },
    ];
    let mut bad_pr = Circuit::new(n, 0);
    bad_pr.add_pauli_rotation(0.4, &[PauliTerm::x(0), PauliTerm::z(1)]);
    let mut bad_gates = bad_gates;
    bad_gates.extend(bad_pr.instructions);

    for inst in &bad_gates {
        assert!(
            matches!(gpu.apply(inst), Err(PrismError::BackendUnsupported { .. })),
            "expected BackendUnsupported for {inst:?}"
        );
    }
    assert!(matches!(
        gpu.apply_1q_matrix(0, &complex_2x2),
        Err(PrismError::BackendUnsupported { .. })
    ));

    let after = gpu.export_statevector().unwrap();
    assert_eq!(before, after, "complex_rejection_atomicity");
}

#[test]
fn real_gpu_snaps_near_real_entries_including_inside_regions() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let tiny = 5e-14;
    let near_real = [
        [Complex64::new(1.0, tiny), Complex64::new(0.0, -tiny)],
        [Complex64::new(0.0, tiny), Complex64::new(-1.0, -tiny)],
    ];
    let mut circuit = prism_q::Circuit::new(4, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit
        .instructions
        .push(Instruction::Region(Box::new(GuardedRegion::new(
            ClassicalCondition::BitIsOne(0),
            vec![Instruction::Gate {
                gate: Gate::Fused(Box::new(near_real)),
                targets: smallvec![1],
            }],
        ))));

    let mut cpu = RealStatevectorBackend::new(42);
    cpu.run_circuit(&circuit).unwrap();
    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx);
    gpu.run_circuit(&circuit).unwrap();
    assert_eq!(gpu.placement(), Placement::Device);
    assert_eq!(gpu.classical_results(), cpu.classical_results());
    assert_sv_close(
        &cpu.export_statevector().unwrap(),
        &gpu.export_statevector().unwrap(),
        EPS,
        "near_real_region",
    );
}

#[test]
fn real_gpu_measure_reset_deferred_log_conditional_region_and_seeds() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };

    for &seed in &[42u64, 0xDEAD_BEEF] {
        // 150 repeated H + Reset rounds exercise the deferred log norm fold beyond 128 slots.
        let mut insts = Vec::new();
        for q in 0..4 {
            insts.push(Instruction::Gate {
                gate: Gate::Ry(0.45 * (q + 1) as f64),
                targets: smallvec![q],
            });
        }
        insts.push(Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec![0, 1],
        });
        for i in 0..150 {
            let q = i % 4;
            insts.push(Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![q],
            });
            insts.push(Instruction::Measure {
                qubit: q,
                classical_bit: q,
            });
            insts.push(Instruction::Reset { qubit: q });
        }
        insts.push(Instruction::Gate {
            gate: Gate::Ry(0.83),
            targets: smallvec![2],
        });
        insts.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::X,
            targets: smallvec![3],
        });
        insts.push(Instruction::Region(Box::new(GuardedRegion::new(
            ClassicalCondition::BitIsZero(1),
            vec![
                Instruction::Gate {
                    gate: Gate::H,
                    targets: smallvec![1],
                },
                Instruction::Measure {
                    qubit: 1,
                    classical_bit: 1,
                },
            ],
        ))));

        compare_instructions(
            &ctx,
            4,
            4,
            seed,
            &insts,
            &format!("deferred_measure_reset_seed_{seed}"),
        );
    }

    // Save must fail cleanly rather than being silently ignored.
    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx);
    gpu.init(4, 1).unwrap();
    let save_err = gpu.apply(&Instruction::Save {
        spec: SaveSpec::StateVector,
        qubits: smallvec![0, 1, 2, 3],
        label: "snap".to_string(),
    });
    assert!(save_err.is_err());
}

#[test]
fn real_gpu_readouts_rdm_pauli_overlap_promote_and_init_from_amplitudes() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 6;
    let mut cb = CircuitBuilder::new(n);
    for q in 0..n {
        cb.ry(0.29 * (q + 1) as f64, q);
    }
    for q in 0..n - 1 {
        cb.cx(q, q + 1);
    }
    cb.cz(0, n - 1).ry(-0.71, 2);
    let circuit = cb.build();

    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 0).unwrap();
    cpu.apply_instructions(&circuit.instructions).unwrap();

    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
    gpu.run_circuit(&circuit).unwrap();

    // Probabilities
    let p_cpu = cpu.probabilities().unwrap();
    let p_gpu = gpu.probabilities().unwrap();
    for (i, (&a, &b)) in p_cpu.iter().zip(p_gpu.iter()).enumerate() {
        assert!((a - b).abs() < EPS, "prob[{i}] mismatch: {a} vs {b}");
    }

    // Qubit probability & 1q RDM
    for q in 0..n {
        let qp_cpu = cpu.qubit_probability(q).unwrap();
        let qp_gpu = gpu.qubit_probability(q).unwrap();
        assert!((qp_cpu - qp_gpu).abs() < EPS, "qubit_probability({q})");

        let rdm_cpu = cpu.reduced_density_matrix_1q(q).unwrap();
        let rdm_gpu = gpu.reduced_density_matrix_1q(q).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!(
                    (rdm_cpu[r][c] - rdm_gpu[r][c]).norm() < EPS,
                    "rdm({q})[{r}][{c}]: {:?} vs {:?}",
                    rdm_cpu[r][c],
                    rdm_gpu[r][c]
                );
            }
        }
    }

    // Pauli expectations: identity, Z, X, XX, YY (2 Ys -> even), Y (1 Y -> 0), XYZ (1 Y -> 0)
    let obs = vec![
        vec![],
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(2)],
        vec![PauliTerm::x(0), PauliTerm::x(5)],
        vec![PauliTerm::y(1), PauliTerm::y(4)],
        vec![PauliTerm::y(3)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)],
        vec![PauliTerm::z(1), PauliTerm::z(3), PauliTerm::z(5)],
    ];
    let e_cpu = cpu.pauli_expectations(&obs).unwrap();
    let e_gpu = gpu.pauli_expectations(&obs).unwrap();
    for (i, (&a, &b)) in e_cpu.iter().zip(e_gpu.iter()).enumerate() {
        assert!((a - b).abs() < EPS, "pauli[{i}] mismatch: cpu={a}, gpu={b}");
    }
    // Odd Y terms must be identically zero on real states.
    assert_eq!(e_gpu[5], 0.0);
    assert_eq!(e_gpu[6], 0.0);

    // A qubit index beyond register width must still be rejected even inside an odd Y term.
    let bad_obs = vec![vec![PauliTerm::y(n)]];
    assert!(gpu.pauli_expectations(&bad_obs).is_err());

    // Overlap: GPU real vs CPU complex, and GPU real vs itself.
    let ov_cpu = gpu.overlap_sq(&cpu).unwrap();
    assert!((ov_cpu - 1.0).abs() < EPS, "overlap vs cpu: {ov_cpu}");
    let ov_self = gpu.overlap_sq(&gpu).unwrap();
    assert!((ov_self - 1.0).abs() < EPS, "overlap vs self: {ov_self}");

    // Promote to complex preserves amplitudes against export.
    let promoted = gpu.promote_to_complex().unwrap();
    assert_sv_close(
        &cpu.export_statevector().unwrap(),
        &promoted.export_statevector().unwrap(),
        EPS,
        "promote_to_complex",
    );

    // init_from_amplitudes uploads real state and rejects complex state.
    let mut gpu2 = RealStatevectorBackend::new(42).with_gpu(ctx);
    gpu2.init_from_amplitudes(cpu.export_statevector().unwrap(), 0)
        .unwrap();
    assert_eq!(gpu2.placement(), Placement::Device);
    assert_sv_close(
        &cpu.export_statevector().unwrap(),
        &gpu2.export_statevector().unwrap(),
        EPS,
        "init_from_amplitudes",
    );

    let mut bad_init = vec![Complex64::new(0.0, 0.0); 4];
    bad_init[0] = Complex64::new(0.0, 1.0);
    assert!(matches!(
        gpu2.init_from_amplitudes(bad_init, 0),
        Err(PrismError::BackendUnsupported { .. })
    ));
}

#[test]
fn real_gpu_30q_vram_fit_and_reinit_reuse() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    if !ctx.fits_real_statevector_with_scratch(30).unwrap_or(false) {
        eprintln!(
            "SKIP: device cannot fit 30q real statevector with scratch; free={:?}",
            ctx.vram_available()
        );
        return;
    }

    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx);
    gpu.init(30, 0).unwrap();
    assert_eq!(gpu.placement(), Placement::Device);

    // Prepare a product + Bell pair across endpoints (q0 and q29) plus rotation on q15.
    let theta = FRAC_PI_2 / 3.0;
    let insts = vec![
        Instruction::Gate {
            gate: Gate::H,
            targets: smallvec![0],
        },
        Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec![0, 29],
        },
        Instruction::Gate {
            gate: Gate::Ry(theta),
            targets: smallvec![15],
        },
        Instruction::Gate {
            gate: Gate::Cz,
            targets: smallvec![0, 15],
        },
    ];
    gpu.apply_instructions(&insts).unwrap();

    // Analytical expectations:
    // <Z_0> = 0, <Z_29> = 0, <Z_0 Z_29> = 1, <Z_15> = cos(theta), <Y_0> = 0.
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(29)],
        vec![PauliTerm::z(0), PauliTerm::z(29)],
        vec![PauliTerm::z(15)],
        vec![PauliTerm::y(0)],
    ];
    let vals = gpu.pauli_expectations(&obs).unwrap();
    assert!(vals[0].abs() < 1e-13, "30q <Z_0> = {}", vals[0]);
    assert!(vals[1].abs() < 1e-13, "30q <Z_29> = {}", vals[1]);
    assert!(
        (vals[2] - 1.0).abs() < 1e-13,
        "30q <Z_0 Z_29> = {}",
        vals[2]
    );
    assert!(
        (vals[3] - theta.cos()).abs() < 1e-13,
        "30q <Z_15> = {} vs {}",
        vals[3],
        theta.cos()
    );
    assert_eq!(vals[4], 0.0);

    let p1_q15 = gpu.qubit_probability(15).unwrap();
    let expected_p1 = (theta / 2.0).sin().powi(2);
    assert!(
        (p1_q15 - expected_p1).abs() < 1e-13,
        "30q p1(15) = {p1_q15} vs {expected_p1}"
    );

    // Initialize again at 30q to verify in-place buffer reuse without double VRAM allocation.
    gpu.init(30, 0).unwrap();
    let z0 = gpu.pauli_expectations(&[vec![PauliTerm::z(0)]]).unwrap()[0];
    assert!((z0 - 1.0).abs() < 1e-13, "30q reinit <Z_0> = {z0}");
}

#[test]
fn real_gpu_staged_probabilities_and_pending_norm_readouts() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };

    // 19q real state is 4 MiB, hitting the staged pinned probability readback path.
    let n = 19usize;
    let mut cb = CircuitBuilder::new(n);
    for q in 0..n {
        cb.ry(0.11 * (q + 1) as f64, q);
    }
    for q in 0..n - 1 {
        cb.cx(q, q + 1);
    }
    let circuit = cb.build();
    let mut cpu = RealStatevectorBackend::new(42);
    cpu.run_circuit(&circuit).unwrap();
    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
    gpu.run_circuit(&circuit).unwrap();
    let p_cpu = cpu.probabilities().unwrap();
    let p_gpu = gpu.probabilities().unwrap();
    assert_eq!(p_cpu.len(), p_gpu.len());
    for (i, (&a, &b)) in p_cpu.iter().zip(p_gpu.iter()).enumerate() {
        assert!((a - b).abs() < EPS, "19q staged prob[{i}]: {a} vs {b}");
    }

    // Exercise every readout while pending_norm != 1.0 (immediately after a single collapse).
    let mut cpu6 = StatevectorBackend::new(42);
    let mut gpu6 = RealStatevectorBackend::new(42).with_gpu(ctx);
    cpu6.init(6, 2).unwrap();
    gpu6.init(6, 2).unwrap();
    let mut insts = Vec::new();
    for q in 0..6 {
        insts.push(Instruction::Gate {
            gate: Gate::Ry(0.37 * (q + 1) as f64),
            targets: smallvec![q],
        });
    }
    insts.push(Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec![0, 1],
    });
    insts.push(Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec![2, 3],
    });
    insts.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    });
    insts.push(Instruction::Gate {
        gate: Gate::Ry(0.41),
        targets: smallvec![4],
    });
    cpu6.apply_instructions(&insts).unwrap();
    gpu6.apply_instructions(&insts).unwrap();
    assert_eq!(gpu6.classical_results(), cpu6.classical_results());

    assert_sv_close(
        &cpu6.export_statevector().unwrap(),
        &gpu6.export_statevector().unwrap(),
        EPS,
        "pending_norm_export",
    );
    let pc = cpu6.probabilities().unwrap();
    let pg = gpu6.probabilities().unwrap();
    for (i, (&a, &b)) in pc.iter().zip(pg.iter()).enumerate() {
        assert!((a - b).abs() < EPS, "pending_norm prob[{i}]: {a} vs {b}");
    }
    for q in 0..6 {
        let qc = cpu6.qubit_probability(q).unwrap();
        let qg = gpu6.qubit_probability(q).unwrap();
        assert!((qc - qg).abs() < EPS, "pending_norm qp({q}): {qc} vs {qg}");
        let rc = cpu6.reduced_density_matrix_1q(q).unwrap();
        let rg = gpu6.reduced_density_matrix_1q(q).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!((rc[r][c] - rg[r][c]).norm() < EPS, "pending_norm rdm({q})");
            }
        }
    }
    // More than 8 observables sharing xmask = 0 and xmask != 0 exercises multiple groups.
    let mut obs = Vec::new();
    for mask in 0usize..12 {
        let mut terms = Vec::new();
        for q in 0..6 {
            if (mask >> q) & 1 != 0 {
                terms.push(PauliTerm::z(q));
            }
        }
        obs.push(terms);
    }
    for mask in 0usize..10 {
        let mut terms = vec![PauliTerm::x(0)];
        for q in 1..6 {
            if (mask >> (q - 1)) & 1 != 0 {
                terms.push(PauliTerm::z(q));
            }
        }
        obs.push(terms);
    }
    let ec = cpu6.pauli_expectations(&obs).unwrap();
    let eg = gpu6.pauli_expectations(&obs).unwrap();
    for (i, (&a, &b)) in ec.iter().zip(eg.iter()).enumerate() {
        assert!((a - b).abs() < EPS, "pending_norm pauli[{i}]: {a} vs {b}");
    }
}

#[test]
fn real_gpu_tiled_control_flow_diag_run_multi_pauli_and_small_ry() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };

    // 14q tiled stream with consecutive Z/CZ (diag_run), tiny Ry(5e-14), MultiPauliRot with
    // empty targets (masks must include data.support()), Measure, Reset, Conditional, Region.
    let n = 14usize;
    let mut insts = Vec::new();
    for q in 0..n {
        insts.push(Instruction::Gate {
            gate: Gate::Ry(0.21 * (q + 1) as f64),
            targets: smallvec![q],
        });
    }
    // Consecutive pure Z and CZ ops to trigger diag_run fusion inside real_apply_mixed_tile.
    for q in 0..6 {
        insts.push(Instruction::Gate {
            gate: Gate::Z,
            targets: smallvec![q],
        });
    }
    for q in 0..5 {
        insts.push(Instruction::Gate {
            gate: Gate::Cz,
            targets: smallvec![q, q + 1],
        });
    }
    // Small real rotation that must not be elided by REAL_EPS.
    insts.push(Instruction::Gate {
        gate: Gate::Ry(5e-14),
        targets: smallvec![0],
    });
    // Build a fused MultiPauliRot (testing empty targets so masks must read data.support()).
    let mut pr_circ = Circuit::new(16, 0);
    pr_circ.add_pauli_rotation(0.43, &[PauliTerm::x(0), PauliTerm::y(3), PauliTerm::z(5)]);
    pr_circ.add_pauli_rotation(-0.31, &[PauliTerm::y(2), PauliTerm::x(11), PauliTerm::z(4)]);
    let fused_pr = prism_q::circuit::fusion::fuse_circuit(&pr_circ, true);
    let mpr_gate = fused_pr
        .instructions
        .iter()
        .find_map(|i| match i {
            Instruction::Gate {
                gate: g @ Gate::MultiPauliRot(_),
                ..
            } => Some(g.clone()),
            _ => None,
        })
        .expect("fuse_circuit at 16q batches consecutive PauliRot gates");
    insts.push(Instruction::Gate {
        gate: mpr_gate,
        targets: smallvec![],
    });
    for q in 0..n - 1 {
        insts.push(Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec![q, q + 1],
        });
    }
    insts.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    });
    insts.push(Instruction::Reset { qubit: 1 });
    insts.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::Ry(0.55),
        targets: smallvec![2],
    });
    insts.push(Instruction::Region(Box::new(GuardedRegion::new(
        ClassicalCondition::BitIsZero(0),
        vec![
            Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![3],
            },
            Instruction::Measure {
                qubit: 3,
                classical_bit: 1,
            },
        ],
    ))));

    compare_instructions(&ctx, n, 2, 42, &insts, "tiled_control_flow_and_mpr");

    // A MultiPauliRot mask beyond register width must fail atomically without modifying device state.
    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
    gpu.init(4, 0).unwrap();
    gpu.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec![0],
    })
    .unwrap();
    let before = gpu.export_statevector().unwrap();
    let mut wide_pr = Circuit::new(16, 0);
    wide_pr.add_pauli_rotation(0.3, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)]);
    wide_pr.add_pauli_rotation(0.2, &[PauliTerm::x(0), PauliTerm::y(6), PauliTerm::z(7)]);
    let wide_fused = prism_q::circuit::fusion::fuse_circuit(&wide_pr, true);
    let mpr_inst = wide_fused
        .instructions
        .iter()
        .find(|i| {
            matches!(
                i,
                Instruction::Gate {
                    gate: Gate::MultiPauliRot(_),
                    ..
                }
            )
        })
        .expect("16q PauliRot batch yields MultiPauliRot");
    assert!(gpu.apply(mpr_inst).is_err());
    assert_eq!(before, gpu.export_statevector().unwrap());

    // with_gpu_auto falls back to host when device allocation fails.
    let mut auto_gpu = RealStatevectorBackend::new(42).with_gpu_auto(ctx);
    assert!(auto_gpu.init(40, 0).is_err());
    assert_eq!(auto_gpu.placement(), Placement::Host);
}

#[test]
fn auto_gpu_routes_real_circuits_to_gpu_real_statevector_with_plan_parity() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    use prism_q::{NoiseModel, Query, ResolvedBackend, RouteRule, simulate};

    let n = 18;
    let mut real_circ = Circuit::new(n, 0);
    for layer in 0..5 {
        for q in 0..n {
            real_circ.add_gate(Gate::Ry(0.19 * (q + 1) as f64 + 0.27 * layer as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            real_circ.add_gate(Gate::Cx, &[q, q + 1]);
        }
        // Long-range coupling prevents 1D MPS / lightcone tensor / cone clustering shortcuts.
        for q in 0..n / 2 {
            real_circ.add_gate(Gate::Cx, &[q, (q + 5 + layer) % n]);
        }
    }
    for q in 0..n {
        real_circ.add_gate(Gate::Ry(0.11 * (q + 1) as f64), &[q]);
    }

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
        vec![PauliTerm::x(2), PauliTerm::z(5)],
        vec![PauliTerm::y(1), PauliTerm::y(4)],
    ];

    // 1. Expectations: plan() and execution agree on RealStatevector + Device.
    let exp_plan = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .plan(Query::Expectation(&obs))
        .unwrap();
    assert_eq!(exp_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(exp_plan.placement, Placement::Device);
    assert_eq!(exp_plan.rule, RouteRule::RealStatevector);
    assert_eq!(exp_plan.fallbacks.len(), 1);
    assert_eq!(
        exp_plan.fallbacks[0].rule,
        RouteRule::DeviceInitializationFallback
    );

    let gpu_exp = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(gpu_exp.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(gpu_exp.metadata.placement, Placement::Device);
    assert_eq!(gpu_exp.metadata.reason, RouteRule::RealStatevector);

    let cpu_exp = simulate(&real_circ)
        .backend(prism_q::BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (g, c) in gpu_exp.values.iter().zip(cpu_exp.iter()) {
        assert!((g - c).abs() < 1e-13, "gpu={g} cpu={c}");
    }

    // 1b. Weighted observable: plan() and execution agree on RealStatevector + Device.
    let weighted = prism_q::PauliObservable::from_terms(vec![
        (0.5, vec![PauliTerm::z(0)]),
        (-0.25, vec![PauliTerm::z(0), PauliTerm::z(n - 1)]),
        (0.75, vec![PauliTerm::x(2), PauliTerm::z(5)]),
        (-0.4, vec![PauliTerm::y(1), PauliTerm::y(4)]),
    ])
    .unwrap();
    let obs_plan = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .plan(Query::Observable(&weighted))
        .unwrap();
    assert_eq!(obs_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(obs_plan.placement, Placement::Device);
    assert_eq!(obs_plan.rule, RouteRule::RealStatevector);

    let gpu_obs = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .seed(42)
        .observable_expectation(&weighted)
        .unwrap();
    assert_eq!(gpu_obs.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(gpu_obs.metadata.placement, Placement::Device);
    assert_eq!(gpu_obs.metadata.reason, RouteRule::RealStatevector);
    let cpu_obs = simulate(&real_circ)
        .backend(prism_q::BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&weighted)
        .unwrap();
    assert!(
        (gpu_obs.mean - cpu_obs.mean).abs() < 1e-13,
        "obs gpu={} cpu={}",
        gpu_obs.mean,
        cpu_obs.mean
    );

    // 1c. Trailing Clifford peeling (>15% dropped gates, k == 18 == n) on a full cone
    // 18q real circuit must keep GPU RealStatevector promotion on both Expectation and
    // single term Observable queries rather than dropping to complex Statevector.
    let mut peeled_real = real_circ.clone();
    for layer in 0..5 {
        for q in (layer % 2..n - 1).step_by(2) {
            peeled_real.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    for q in 0..n {
        peeled_real.add_gate(Gate::H, &[q]);
    }
    let peeled_exp_plan = simulate(&peeled_real)
        .gpu_auto(ctx.clone())
        .plan(Query::Expectation(&obs))
        .unwrap();
    assert_eq!(peeled_exp_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(peeled_exp_plan.placement, Placement::Device);
    assert_eq!(peeled_exp_plan.rule, RouteRule::RealStatevector);

    let peeled_exp = simulate(&peeled_real)
        .gpu_auto(ctx.clone())
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(
        peeled_exp.metadata.backend,
        ResolvedBackend::RealStatevector
    );
    assert_eq!(peeled_exp.metadata.placement, Placement::Device);
    assert_eq!(peeled_exp.metadata.reason, RouteRule::RealStatevector);
    let cpu_peeled_exp = simulate(&peeled_real)
        .backend(prism_q::BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (g, c) in peeled_exp.values.iter().zip(cpu_peeled_exp.iter()) {
        assert!((g - c).abs() < 1e-13, "peeled exp gpu={g} cpu={c}");
    }

    let single_obs =
        prism_q::PauliObservable::from_terms(vec![(0.75, vec![PauliTerm::z(0)])]).unwrap();
    let peeled_single_plan = simulate(&peeled_real)
        .gpu_auto(ctx.clone())
        .plan(Query::Observable(&single_obs))
        .unwrap();
    assert_eq!(peeled_single_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(peeled_single_plan.placement, Placement::Device);
    assert_eq!(peeled_single_plan.rule, RouteRule::RealStatevector);

    let peeled_single = simulate(&peeled_real)
        .gpu_auto(ctx.clone())
        .seed(42)
        .observable_expectation(&single_obs)
        .unwrap();
    assert_eq!(
        peeled_single.metadata.backend,
        ResolvedBackend::RealStatevector
    );
    assert_eq!(peeled_single.metadata.placement, Placement::Device);
    assert_eq!(peeled_single.metadata.reason, RouteRule::RealStatevector);
    let cpu_peeled_single = simulate(&peeled_real)
        .backend(prism_q::BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&single_obs)
        .unwrap();
    assert!(
        (peeled_single.mean - cpu_peeled_single.mean).abs() < 1e-13,
        "peeled single obs gpu={} cpu={}",
        peeled_single.mean,
        cpu_peeled_single.mean
    );

    // 1d. Multi term Observable with 19q -> 18q qubit compaction (allow_peel == false
    // below sv_cap) must also keep GPU RealStatevector promotion.
    let mut comp19_real = Circuit::new(n + 1, 0);
    for inst in &real_circ.instructions {
        comp19_real.instructions.push(inst.clone());
    }
    comp19_real.add_gate(Gate::Cx, &[0, n]);
    comp19_real.add_gate(Gate::Ry(0.3), &[n]);

    let comp19_obs_plan = simulate(&comp19_real)
        .gpu_auto(ctx.clone())
        .plan(Query::Observable(&weighted))
        .unwrap();
    assert_eq!(comp19_obs_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(comp19_obs_plan.placement, Placement::Device);
    assert_eq!(comp19_obs_plan.rule, RouteRule::RealStatevector);

    let comp19_obs = simulate(&comp19_real)
        .gpu_auto(ctx.clone())
        .seed(42)
        .observable_expectation(&weighted)
        .unwrap();
    assert_eq!(
        comp19_obs.metadata.backend,
        ResolvedBackend::RealStatevector
    );
    assert_eq!(comp19_obs.metadata.placement, Placement::Device);
    assert_eq!(comp19_obs.metadata.reason, RouteRule::RealStatevector);
    let cpu_comp19_obs = simulate(&comp19_real)
        .backend(prism_q::BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&weighted)
        .unwrap();
    assert!(
        (comp19_obs.mean - cpu_comp19_obs.mean).abs() < 1e-13,
        "comp19 obs gpu={} cpu={}",
        comp19_obs.mean,
        cpu_comp19_obs.mean
    );

    // 2. Marginals: plan() and execution agree on RealStatevector + Device.
    let marg_plan = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .plan(Query::Marginals)
        .unwrap();
    assert_eq!(marg_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(marg_plan.placement, Placement::Device);
    assert_eq!(marg_plan.rule, RouteRule::RealStatevector);

    let gpu_marg = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(gpu_marg.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(gpu_marg.metadata.placement, Placement::Device);
    assert_eq!(gpu_marg.metadata.reason, RouteRule::RealStatevector);
    let cpu_marg = simulate(&real_circ)
        .backend(prism_q::BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();
    for (&(gp0, gp1), &(cp0, cp1)) in gpu_marg.marginals.iter().zip(cpu_marg.marginals.iter()) {
        assert!((gp0 - cp0).abs() < 1e-13, "marg p0 gpu={gp0} cpu={cp0}");
        assert!((gp1 - cp1).abs() < 1e-13, "marg p1 gpu={gp1} cpu={cp1}");
    }

    // 3. Run: plan() and execution agree on RealStatevector + Device.
    let run_plan = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .plan(Query::Run)
        .unwrap();
    assert_eq!(run_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(run_plan.placement, Placement::Device);
    assert_eq!(run_plan.rule, RouteRule::RealStatevector);

    let gpu_run = simulate(&real_circ)
        .gpu_auto(ctx.clone())
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(gpu_run.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(gpu_run.metadata.placement, Placement::Device);
    assert_eq!(gpu_run.metadata.reason, RouteRule::RealStatevector);

    // 4. Terminal shots and counts: native device sampling, RouteRule::NativeSampling.
    let mut measured = real_circ.clone();
    measured.measure_all();
    let shots_plan = simulate(&measured)
        .gpu_auto(ctx.clone())
        .plan(Query::Shots(4_000))
        .unwrap();
    assert_eq!(shots_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(shots_plan.placement, Placement::Device);
    assert_eq!(shots_plan.rule, RouteRule::NativeSampling);

    let gpu_shots = simulate(&measured)
        .gpu_auto(ctx.clone())
        .seed(42)
        .shots(4_000)
        .unwrap();
    assert_eq!(gpu_shots.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(gpu_shots.metadata.placement, Placement::Device);
    assert_eq!(gpu_shots.metadata.reason, RouteRule::NativeSampling);
    assert_eq!(gpu_shots.num_shots(), 4_000);

    // Check sampled single-qubit Z marginals against exact CPU marginals (5-sigma bound).
    for q in 0..4 {
        let ones = (0..4_000).filter(|&s| gpu_shots.shots[s][q]).count() as f64 / 4_000.0;
        let expected_p1 = cpu_marg.marginals[q].1;
        assert!(
            (ones - expected_p1).abs() < 0.04,
            "qubit {q}: sampled p1={ones} expected={expected_p1}"
        );
    }

    let gpu_counts = simulate(&measured)
        .gpu_auto(ctx.clone())
        .seed(42)
        .sample_counts(4_000)
        .unwrap();
    assert_eq!(
        gpu_counts.metadata.backend,
        ResolvedBackend::RealStatevector
    );
    assert_eq!(gpu_counts.metadata.placement, Placement::Device);
    assert_eq!(gpu_counts.metadata.reason, RouteRule::NativeSampling);
    assert_eq!(gpu_counts.counts.values().sum::<u64>(), 4_000);

    // 5. Complex circuit stays on Statevector + Device.
    let mut complex_circ = real_circ.clone();
    complex_circ.add_gate(Gate::Rz(0.37), &[0]);
    let complex_plan = simulate(&complex_circ)
        .gpu_auto(ctx.clone())
        .plan(Query::Expectation(&obs))
        .unwrap();
    assert_eq!(complex_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(complex_plan.placement, Placement::Device);

    // 6. Noisy trajectory reroutes off RealStatevector onto Statevector.
    let noise = NoiseModel::uniform_depolarizing(&measured, 0.002);
    let noisy_plan = simulate(&measured)
        .gpu_auto(ctx.clone())
        .noise(&noise)
        .plan(Query::Shots(16))
        .unwrap();
    assert_eq!(noisy_plan.backend, ResolvedBackend::Statevector);
}

#[test]
fn real_gpu_native_sampling_matches_cpu_and_handles_zero_norm() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 14;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.23 * (q + 1) as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let mut gpu = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
    gpu.run_circuit(&c).unwrap();
    let gpu_samples = gpu.sample_basis_states(2_000, 99).unwrap();

    let mut cpu = RealStatevectorBackend::new(42);
    cpu.run_circuit(&c).unwrap();
    let cpu_samples = cpu.sample_basis_states(2_000, 99).unwrap();

    // Check sampled bit means match within statistical tolerance (and zero shots edge case).
    for q in 0..n {
        let g = (0..2_000).filter(|&s| gpu_samples.bit(s, q)).count() as f64 / 2_000.0;
        let h = (0..2_000).filter(|&s| cpu_samples.bit(s, q)).count() as f64 / 2_000.0;
        assert!((g - h).abs() < 0.05, "q={q}: gpu={g} cpu={h}");
    }
    let zero_shots = gpu.sample_basis_states(0, 99).unwrap();
    assert_eq!(zero_shots.num_shots(), 0);
}

#[test]
fn real_gpu_tiled_wht_moments_expectation_and_adjoint_match_cpu() {
    use prism_q::{BackendKind, Parameters, PauliObservable, PreparedCircuit, simulate};

    let Some(ctx) = gpu_device::context() else {
        return;
    };

    // 18q crosses GPU real threshold (>= 18) and L = 11 tile length (2^11 = 2048).
    let n = 18usize;
    let mut c = Circuit::new(n, 0);
    for layer in 0..2 {
        for q in 0..n {
            c.add_gate(Gate::Ry(0.17 + 0.05 * ((q + 3 * layer) as f64)), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }

    // 250-term even-Y JW Hamiltonian exercises adjoint_real_tiled_operator (>= 64 terms).
    let raw_jw = prism_q::circuits::jordan_wigner_hamiltonian(n, 250, 0xDEAD_BEEF);
    let even_terms: Vec<(f64, Vec<PauliTerm>)> = raw_jw
        .into_iter()
        .filter(|(_, factors)| {
            factors
                .iter()
                .filter(|t| matches!(t.axis, prism_q::PauliAxis::Y))
                .count()
                % 2
                == 0
        })
        .collect();
    assert!(even_terms.len() >= 64);
    let even_ham = PauliObservable::from_terms(even_terms.clone()).unwrap();

    // Also add odd-Y terms to verify two-pass real GPU operator_moments parity.
    let mut mixed_terms = even_terms;
    mixed_terms.push((0.63, vec![PauliTerm::y(0)]));
    mixed_terms.push((
        -0.47,
        vec![PauliTerm::y(3), PauliTerm::x(9), PauliTerm::z(15)],
    ));
    mixed_terms.push((0.25, Vec::new()));
    let mixed_ham = PauliObservable::from_terms(mixed_terms).unwrap();

    let cpu_exp = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&even_ham)
        .unwrap();
    let gpu_exp = simulate(&c)
        .gpu_auto(ctx.clone())
        .seed(42)
        .observable_expectation(&even_ham)
        .unwrap();
    assert!((cpu_exp.mean - gpu_exp.mean).abs() < 1e-11);

    let cpu_var = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_variance(&mixed_ham)
        .unwrap();
    let gpu_var = simulate(&c)
        .gpu_auto(ctx.clone())
        .seed(42)
        .observable_variance(&mixed_ham)
        .unwrap();
    assert!((cpu_var.mean - gpu_var.mean).abs() < 1e-11);
    assert!((cpu_var.variance - gpu_var.variance).abs() < 1e-10);

    // One-shot GPU real adjoint and PreparedAdjoint::GpuReal with >= 64 terms.
    let params = Parameters::all_rotations(&c);
    let cpu_grad = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_gradient(&even_ham, &params)
        .unwrap();
    let gpu_grad = simulate(&c)
        .gpu(ctx.clone())
        .seed(42)
        .expectation_gradient(&even_ham, &params)
        .unwrap();
    assert!((cpu_grad.value - gpu_grad.value).abs() < 1e-11);
    for (i, (&a, &b)) in cpu_grad.gradient.iter().zip(&gpu_grad.gradient).enumerate() {
        assert!(
            (a - b).abs() < 1e-10,
            "gpu real tiled grad[{i}]: {a} vs {b}"
        );
    }

    let mut prep = PreparedCircuit::with_backend(
        c.clone(),
        params.clone(),
        BackendKind::StatevectorGpu {
            context: ctx.clone(),
        },
    )
    .unwrap()
    .prepare_adjoint(&even_ham)
    .unwrap();
    let angles = params.values(&c).unwrap();
    let prep_grad = prep.evaluate(&angles).unwrap();
    assert!((cpu_grad.value - prep_grad.value).abs() < 1e-11);
    for (i, (&a, &b)) in cpu_grad
        .gradient
        .iter()
        .zip(&prep_grad.gradient)
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-10,
            "prepared gpu real tiled grad[{i}]: {a} vs {b}"
        );
    }

    // GPU PTM single-pass observable_variance on an 8q noisy circuit.
    let mut dm_c = Circuit::new(8, 0);
    for q in 0..8 {
        dm_c.add_gate(Gate::Ry(0.29 + 0.04 * q as f64), &[q]);
        dm_c.add_gate(Gate::Rz(0.13 + 0.03 * q as f64), &[q]);
    }
    for q in 0..7 {
        dm_c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut after_gate = vec![Vec::new(); dm_c.instructions.len()];
    for (idx, inst) in dm_c.instructions.iter().enumerate() {
        if let prism_q::Instruction::Gate { targets, .. } = inst
            && targets.len() == 1
        {
            after_gate[idx].push(prism_q::NoiseEvent {
                channel: prism_q::NoiseChannel::Depolarizing { p: 0.025 },
                qubits: vec![targets[0]].into(),
            });
        }
    }
    let noise = prism_q::NoiseModel {
        after_gate,
        readout: Vec::new(),
    };
    let dm_ham = PauliObservable::from_terms([
        (0.2, Vec::new()),
        (0.8, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(1), PauliTerm::x(2)]),
        (0.4, vec![PauliTerm::y(0), PauliTerm::y(3)]),
        (-0.3, vec![PauliTerm::z(2), PauliTerm::x(4)]),
    ])
    .unwrap();
    let cpu_dm_var = simulate(&dm_c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .observable_variance(&dm_ham)
        .unwrap();
    let gpu_dm_var = simulate(&dm_c)
        .backend(BackendKind::DensityMatrixGpu { context: ctx })
        .noise(&noise)
        .seed(42)
        .observable_variance(&dm_ham)
        .unwrap();
    assert!((cpu_dm_var.mean - gpu_dm_var.mean).abs() < 1e-12);
    assert!((cpu_dm_var.variance - gpu_dm_var.variance).abs() < 1e-11);
}
