use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use super::ops::{PtmOp, pauli_axis_code, ptm_2q_from_kraus};
use super::{PtmDensityMatrixBackend, cpu};
use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::circuit::Circuit;
use crate::circuits::hardware_efficient_ansatz;
#[cfg(feature = "gpu")]
use crate::circuits::random_circuit;
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, apply_noise_event_dm};

const EPS: f64 = 1e-12;

#[test]
fn ptm_special_2q_kernels_match_dense_ptm_matrix() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let n = 4;
    let len = 1usize << (2 * n);
    let base_state: Vec<f64> = (0..len).map(|_| rng.random::<f64>() - 0.5).collect();

    let rzz_theta = 0.73_f64;
    let (s, c) = rzz_theta.sin_cos();

    let cases: Vec<(&str, PtmOp, [[f64; 16]; 16])> = vec![
        (
            "cx",
            PtmOp::Cx {
                control: 1,
                target: 3,
            },
            ptm_2q_from_kraus(&[Gate::Cx.matrix_4x4()]),
        ),
        (
            "cx_rev",
            PtmOp::Cx {
                control: 3,
                target: 0,
            },
            ptm_2q_from_kraus(&[Gate::Cx.matrix_4x4()]),
        ),
        (
            "cz",
            PtmOp::Cz { a: 0, b: 2 },
            ptm_2q_from_kraus(&[Gate::Cz.matrix_4x4()]),
        ),
        (
            "swap",
            PtmOp::Swap { a: 1, b: 2 },
            ptm_2q_from_kraus(&[Gate::Swap.matrix_4x4()]),
        ),
        (
            "rzz",
            PtmOp::Rzz { a: 2, b: 0, c, s },
            ptm_2q_from_kraus(&[Gate::Rzz(rzz_theta).matrix_4x4()]),
        ),
    ];

    for (label, special_op, mat) in cases {
        let (a, b) = match special_op {
            PtmOp::Cx { control, target } => (control, target),
            PtmOp::Cz { a, b } | PtmOp::Swap { a, b } | PtmOp::Rzz { a, b, .. } => (a, b),
            _ => unreachable!(),
        };
        let dense_op = PtmOp::Mat2 {
            a,
            b,
            m: Box::new(mat),
        };

        let mut got = PtmDensityMatrixBackend::new();
        got.num_qubits = n;
        got.state = base_state.clone();
        got.execute_ops(&[special_op]).unwrap();

        let mut want = PtmDensityMatrixBackend::new();
        want.num_qubits = n;
        want.state = base_state.clone();
        want.execute_ops(&[dense_op]).unwrap();

        for (i, (g, w)) in got.state.iter().zip(&want.state).enumerate() {
            assert!((g - w).abs() < EPS, "{label} entry {i}: got {g}, want {w}");
        }
    }
}

#[test]
fn ptm_butterfly_round_trips_arbitrary_density_matrix() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for n in 1..=5 {
        let d = 1usize << n;
        let mut rho = vec![Complex64::new(0.0, 0.0); d * d];
        for w in [0.5_f64, 0.3, 0.2] {
            let mut psi: Vec<Complex64> = (0..d)
                .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                .collect();
            let norm = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            for z in &mut psi {
                *z /= norm;
            }
            for r in 0..d {
                for c in 0..d {
                    rho[r * d + c] += w * psi[r] * psi[c].conj();
                }
            }
        }
        let ptm = cpu::density_matrix_to_ptm(&rho, n);
        let back = cpu::ptm_to_density_matrix(&ptm, n);
        for (i, (a, b)) in back.iter().zip(&rho).enumerate() {
            assert!((a - b).norm() < EPS, "n={n} entry {i}: {a:?} vs {b:?}");
        }

        let mut ptm_dm = PtmDensityMatrixBackend::new();
        ptm_dm.init_from_density_matrix(&rho, n).unwrap();
        let probs = ptm_dm.probabilities().unwrap();
        for r in 0..d {
            assert!(
                (probs[r] - rho[r * d + r].re).abs() < EPS,
                "n={n} prob[{r}]: {} vs {}",
                probs[r],
                rho[r * d + r].re
            );
        }
        let want_purity: f64 = rho.iter().map(|z| z.norm_sqr()).sum();
        assert!(
            (ptm_dm.purity().unwrap() - want_purity).abs() < EPS,
            "n={n} purity mismatch"
        );
    }
}

fn build_rich_noisy_circuit(n: usize) -> (Circuit, NoiseModel) {
    let mut circuit = hardware_efficient_ansatz(n, 3, 42);
    // Add diverse 2q gates (CZ, Swap, Rzz) and a mid-circuit Reset.
    circuit.add_gate(Gate::Cz, &[0, n - 1]);
    let swap_b = if n >= 4 { n - 2 } else { 2 };
    circuit.add_gate(Gate::Swap, &[1, swap_b]);
    circuit.add_gate(Gate::Rzz(0.57), &[0, 2]);
    circuit.add_reset(n - 1);
    circuit.add_gate(Gate::Ry(0.63), &[n - 1]);
    circuit.add_gate(Gate::Cx, &[n - 1, 0]);
    circuit.add_gate(Gate::Rx(-0.41), &[0]);

    let mut model = NoiseModel::with_amplitude_damping(&circuit, 0.04);
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let crate::circuit::Instruction::Gate { targets, .. } = inst
            && targets.len() == 2
        {
            model.after_gate[idx].push(NoiseEvent {
                qubits: smallvec![targets[0], targets[1]],
                channel: NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
            });
            model.after_gate[idx].push(NoiseEvent {
                qubits: smallvec![targets[0]],
                channel: NoiseChannel::ThermalRelaxation {
                    t1: 50.0,
                    t2: 30.0,
                    gate_time: 1.5,
                    excited_population: 0.08,
                },
            });
        }
    }
    (circuit, model)
}

#[test]
fn ptm_cpu_matches_complex_density_matrix_across_single_and_multi_tile_widths() {
    // n = 4 fits in one tile; n = 8 exercises multi-tile 6q gather/scatter + Rayon.
    for n in [4usize, 8] {
        let (circuit, model) = build_rich_noisy_circuit(n);

        let mut dm = DensityMatrixBackend::new(42);
        dm.init(n, 0).unwrap();
        for (inst, events) in circuit.instructions.iter().zip(&model.after_gate) {
            dm.apply(inst).unwrap();
            for ev in events {
                apply_noise_event_dm(&mut dm, ev);
            }
        }

        let mut ptm = PtmDensityMatrixBackend::new();
        ptm.init(n).unwrap();
        ptm.evolve(&circuit, Some(&model)).unwrap();

        let want_probs = dm.probabilities().unwrap();
        let got_probs = ptm.probabilities().unwrap();
        for (i, (g, w)) in got_probs.iter().zip(&want_probs).enumerate() {
            assert!((g - w).abs() < EPS, "n={n} prob[{i}]: {g} vs {w}");
        }

        assert!(
            (ptm.purity().unwrap() - dm.purity()).abs() < EPS,
            "n={n} purity mismatch: {} vs {}",
            ptm.purity().unwrap(),
            dm.purity()
        );

        let observables = vec![
            vec![PauliTerm::new(0, PauliAxis::Z)],
            vec![PauliTerm::new(n - 1, PauliAxis::X)],
            vec![
                PauliTerm::new(0, PauliAxis::Y),
                PauliTerm::new(n - 1, PauliAxis::Z),
            ],
            vec![
                PauliTerm::new(1, PauliAxis::X),
                PauliTerm::new(2, PauliAxis::Y),
                PauliTerm::new(3, PauliAxis::Z),
            ],
        ];
        let want_exp = dm.pauli_expectations(&observables).unwrap();
        let got_exp = ptm.pauli_expectations(&observables).unwrap();
        for (k, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
            assert!((g - w).abs() < EPS, "n={n} obs[{k}]: {g} vs {w}");
        }

        if n <= 5 {
            let want_rho = dm.density_matrix().unwrap();
            let got_rho = ptm.density_matrix().unwrap();
            for (i, (g, w)) in got_rho.iter().zip(&want_rho).enumerate() {
                assert!((g - w).norm() < EPS, "n={n} rho[{i}]: {g:?} vs {w:?}");
            }
        }
    }

    // Verify Pauli axis codes match observable_to_ptm_index convention.
    assert_eq!(pauli_axis_code(PauliAxis::X), 1);
    assert_eq!(pauli_axis_code(PauliAxis::Y), 2);
    assert_eq!(pauli_axis_code(PauliAxis::Z), 3);
}

#[cfg(feature = "gpu")]
#[test]
fn ptm_gpu_matches_complex_density_matrix_across_single_and_multi_tile_widths() {
    let Ok(ctx) = crate::gpu::GpuContext::new(0) else {
        if std::env::var_os("PRISM_REQUIRE_GPU").is_some() {
            panic!("PRISM_REQUIRE_GPU set but CUDA device 0 unavailable");
        }
        return;
    };

    // Exercise n = 3 (single sub-tile), n = 6 (full 1-block 6q tile), n = 8 (multi-tile 6q),
    // plus a random circuit with general 2q Kraus channels.
    for n in [3usize, 6, 8] {
        let (circuit, model) = build_rich_noisy_circuit(n);

        let mut dm = DensityMatrixBackend::new(42);
        dm.init(n, 0).unwrap();
        for (inst, events) in circuit.instructions.iter().zip(&model.after_gate) {
            dm.apply(inst).unwrap();
            for ev in events {
                apply_noise_event_dm(&mut dm, ev);
            }
        }

        let mut ptm = PtmDensityMatrixBackend::new().with_gpu(ctx.clone());
        ptm.init(n).unwrap();
        ptm.evolve(&circuit, Some(&model)).unwrap();

        let want_probs = dm.probabilities().unwrap();
        let got_probs = ptm.probabilities().unwrap();
        for (i, (g, w)) in got_probs.iter().zip(&want_probs).enumerate() {
            assert!((g - w).abs() < 1e-11, "gpu n={n} prob[{i}]: {g} vs {w}");
        }

        assert!(
            (ptm.purity().unwrap() - dm.purity()).abs() < 1e-11,
            "gpu n={n} purity mismatch: {} vs {}",
            ptm.purity().unwrap(),
            dm.purity()
        );

        let observables = vec![
            vec![PauliTerm::new(0, PauliAxis::Z)],
            vec![PauliTerm::new(n - 1, PauliAxis::Y)],
            vec![
                PauliTerm::new(0, PauliAxis::X),
                PauliTerm::new(n - 1, PauliAxis::Z),
            ],
        ];
        let want_exp = dm.pauli_expectations(&observables).unwrap();
        let got_exp = ptm.pauli_expectations(&observables).unwrap();
        for (k, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
            assert!((g - w).abs() < 1e-11, "gpu n={n} obs[{k}]: {g} vs {w}");
        }
    }

    // Random circuit + explicit general 2q Kraus channel (both q0 < q1 and reversed q0 > q1)
    // + GPU density_matrix round-trip + small widths (n = 1, 2) + empty observables.
    let n = 7;
    let rcs = random_circuit(n, 3, 42);
    let noise = NoiseModel::with_amplitude_damping(&rcs, 0.03);
    let kraus_2q = asymmetric_2q_kraus();

    let mut cpu_ptm = PtmDensityMatrixBackend::new();
    cpu_ptm.init(n).unwrap();
    cpu_ptm.evolve(&rcs, Some(&noise)).unwrap();
    cpu_ptm.apply_2q_kraus(1, 5, &kraus_2q).unwrap();
    cpu_ptm.apply_2q_kraus(5, 1, &kraus_2q).unwrap();
    cpu_ptm.apply_2q_depolarizing(4, 2, 0.07).unwrap();

    let mut gpu_ptm = PtmDensityMatrixBackend::new().with_gpu(ctx.clone());
    gpu_ptm.init(n).unwrap();
    gpu_ptm.evolve(&rcs, Some(&noise)).unwrap();
    gpu_ptm.apply_2q_kraus(1, 5, &kraus_2q).unwrap();
    gpu_ptm.apply_2q_kraus(5, 1, &kraus_2q).unwrap();
    gpu_ptm.apply_2q_depolarizing(4, 2, 0.07).unwrap();

    let want = cpu_ptm.probabilities().unwrap();
    let got = gpu_ptm.probabilities().unwrap();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-11, "rcs gpu n={n} prob[{i}]: {g} vs {w}");
    }
    assert!(
        (gpu_ptm.purity().unwrap() - cpu_ptm.purity().unwrap()).abs() < 1e-11,
        "rcs gpu n={n} purity mismatch"
    );
    assert!(gpu_ptm.pauli_expectations(&[]).unwrap().is_empty());
    let id_exp = gpu_ptm.pauli_expectations(&[vec![]]).unwrap();
    assert!((id_exp[0] - 1.0).abs() < 1e-11);

    // Small widths n = 1 (tile_len = 4 < 256) and n = 2 on GPU vs complex DM.
    for small_n in [1usize, 2] {
        let (c, m) = build_small_width_circuit(small_n);
        let mut dm = DensityMatrixBackend::new(42);
        dm.init(small_n, 0).unwrap();
        for (inst, events) in c.instructions.iter().zip(&m.after_gate) {
            dm.apply(inst).unwrap();
            for ev in events {
                apply_noise_event_dm(&mut dm, ev);
            }
        }
        let mut g = PtmDensityMatrixBackend::new().with_gpu(ctx.clone());
        g.init(small_n).unwrap();
        g.evolve(&c, Some(&m)).unwrap();
        let want_rho = dm.density_matrix().unwrap();
        let got_rho = g.density_matrix().unwrap();
        for (i, (a, b)) in got_rho.iter().zip(&want_rho).enumerate() {
            assert!((a - b).norm() < 1e-11, "gpu small n={small_n} rho[{i}]");
        }
    }

    // Sparse-start non-unital zero-tile-skip test on GPU at n = 8:
    // ThermalRelaxation(excited > 0) and Reset on high qubit q = 7 from |0...0>.
    {
        let (c, m) = build_sparse_non_unital_circuit(8);
        let mut dm = DensityMatrixBackend::new(42);
        dm.init(8, 0).unwrap();
        for (inst, events) in c.instructions.iter().zip(&m.after_gate) {
            dm.apply(inst).unwrap();
            for ev in events {
                apply_noise_event_dm(&mut dm, ev);
            }
        }
        let mut g = PtmDensityMatrixBackend::new().with_gpu(ctx.clone());
        g.init(8).unwrap();
        g.evolve(&c, Some(&m)).unwrap();
        let want_p = dm.probabilities().unwrap();
        let got_p = g.probabilities().unwrap();
        for (i, (a, b)) in got_p.iter().zip(&want_p).enumerate() {
            assert!(
                (a - b).abs() < 1e-11,
                "gpu non-unital n=8 prob[{i}]: {a} vs {b}"
            );
        }
        assert!(
            (g.purity().unwrap() - dm.purity()).abs() < 1e-11,
            "gpu non-unital n=8 purity mismatch"
        );
    }

    // GPU init_from_density_matrix + density_matrix download round-trip at n = 4.
    let mut dm4 = DensityMatrixBackend::new(42);
    let (c4, m4) = build_rich_noisy_circuit(4);
    dm4.init(4, 0).unwrap();
    for (inst, events) in c4.instructions.iter().zip(&m4.after_gate) {
        dm4.apply(inst).unwrap();
        for ev in events {
            apply_noise_event_dm(&mut dm4, ev);
        }
    }
    let rho4 = dm4.density_matrix().unwrap();
    let mut gpu4 = PtmDensityMatrixBackend::new().with_gpu(ctx);
    gpu4.init_from_density_matrix(&rho4, 4).unwrap();
    let back4 = gpu4.density_matrix().unwrap();
    for (i, (g, w)) in back4.iter().zip(&rho4).enumerate() {
        assert!((g - w).norm() < 1e-11, "gpu4 rho[{i}]: {g:?} vs {w:?}");
    }
}

fn asymmetric_2q_kraus() -> Vec<[[Complex64; 4]; 4]> {
    let g = 0.12_f64;
    let l = 0.18_f64;
    let ad = [
        [
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            [
                Complex64::new(0.0, 0.0),
                Complex64::new((1.0 - g).sqrt(), 0.0),
            ],
        ],
        [
            [Complex64::new(0.0, 0.0), Complex64::new(g.sqrt(), 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
        ],
    ];
    let pd = [
        [
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            [
                Complex64::new(0.0, 0.0),
                Complex64::new((1.0 - l).sqrt(), 0.0),
            ],
        ],
        [
            [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(l.sqrt(), 0.0)],
        ],
    ];
    let mut kraus = Vec::with_capacity(4);
    for a in &ad {
        for b in &pd {
            let mut k = [[Complex64::new(0.0, 0.0); 4]; 4];
            for r0 in 0..2 {
                for c0 in 0..2 {
                    for r1 in 0..2 {
                        for c1 in 0..2 {
                            k[r0 * 2 + r1][c0 * 2 + c1] = a[r0][c0] * b[r1][c1];
                        }
                    }
                }
            }
            kraus.push(k);
        }
    }
    kraus
}

fn build_small_width_circuit(n: usize) -> (Circuit, NoiseModel) {
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Ry(0.71), &[0]);
    c.add_gate(Gate::Rz(-0.43), &[0]);
    c.add_gate(
        Gate::PauliRot(Box::new(crate::gates::PauliRotData {
            axes: vec![PauliAxis::Y],
            theta: 0.37,
        })),
        &[0],
    );
    if n >= 2 {
        c.add_gate(Gate::Rx(0.55), &[1]);
        c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.83).matrix_2x2())), &[1, 0]);
        c.add_gate(
            Gate::PauliRot(Box::new(crate::gates::PauliRotData {
                axes: vec![PauliAxis::X, PauliAxis::Y],
                theta: -0.49,
            })),
            &[1, 0],
        );
        c.add_gate(
            Gate::Fused2q(Box::new(Gate::Rzz(0.31).matrix_4x4())),
            &[0, 1],
        );
    }
    let mut m = NoiseModel::with_amplitude_damping(&c, 0.06);
    if n >= 2 {
        let last = c.instructions.len() - 1;
        m.after_gate[last].push(NoiseEvent {
            qubits: smallvec![1, 0],
            channel: NoiseChannel::Kraus2q {
                kraus: asymmetric_2q_kraus(),
            },
        });
    }
    (c, m)
}

fn build_sparse_non_unital_circuit(n: usize) -> (Circuit, NoiseModel) {
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Id, &[n - 1]);
    c.add_gate(Gate::Ry(0.45), &[n - 1]);
    c.add_reset(n - 1);
    c.add_gate(Gate::Id, &[n - 1]);
    let mut m = NoiseModel::noiseless_for(&c);
    m.after_gate[0].push(NoiseEvent {
        qubits: smallvec![n - 1],
        channel: NoiseChannel::ThermalRelaxation {
            t1: 20.0,
            t2: 15.0,
            gate_time: 8.0,
            excited_population: 0.25,
        },
    });
    m.after_gate[3].push(NoiseEvent {
        qubits: smallvec![n - 1],
        channel: NoiseChannel::ThermalRelaxation {
            t1: 25.0,
            t2: 18.0,
            gate_time: 5.0,
            excited_population: 0.30,
        },
    });
    (c, m)
}

#[test]
fn ptm_cpu_small_widths_reversed_2q_and_non_unital_zero_tile_skip() {
    for n in [1usize, 2] {
        let (c, m) = build_small_width_circuit(n);
        let mut dm = DensityMatrixBackend::new(42);
        dm.init(n, 0).unwrap();
        for (inst, events) in c.instructions.iter().zip(&m.after_gate) {
            dm.apply(inst).unwrap();
            for ev in events {
                apply_noise_event_dm(&mut dm, ev);
            }
        }
        let mut ptm = PtmDensityMatrixBackend::new();
        ptm.init(n).unwrap();
        ptm.evolve(&c, Some(&m)).unwrap();
        let want_rho = dm.density_matrix().unwrap();
        let got_rho = ptm.density_matrix().unwrap();
        for (i, (a, b)) in got_rho.iter().zip(&want_rho).enumerate() {
            assert!((a - b).norm() < EPS, "small n={n} rho[{i}]: {a:?} vs {b:?}");
        }
    }

    // Direct apply_1q_kraus, apply_2q_kraus (q0 > q1), and apply_2q_depolarizing vs DM.
    {
        let n = 4;
        let mut c = Circuit::new(n, 0);
        c.add_gate(Gate::Ry(0.6), &[0]);
        c.add_gate(Gate::Rx(0.8), &[3]);
        c.add_gate(Gate::Cx, &[0, 3]);
        let kraus2 = asymmetric_2q_kraus();
        let g = 0.15_f64;
        let kraus1 = [
            [
                [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                [
                    Complex64::new(0.0, 0.0),
                    Complex64::new((1.0 - g).sqrt(), 0.0),
                ],
            ],
            [
                [Complex64::new(0.0, 0.0), Complex64::new(g.sqrt(), 0.0)],
                [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
            ],
        ];

        let mut dm = DensityMatrixBackend::new(42);
        dm.init(n, 0).unwrap();
        for inst in &c.instructions {
            dm.apply(inst).unwrap();
        }
        apply_noise_event_dm(
            &mut dm,
            &NoiseEvent {
                qubits: smallvec![2],
                channel: NoiseChannel::Custom {
                    kraus: kraus1.to_vec(),
                },
            },
        );
        apply_noise_event_dm(
            &mut dm,
            &NoiseEvent {
                qubits: smallvec![3, 0],
                channel: NoiseChannel::Kraus2q {
                    kraus: kraus2.clone(),
                },
            },
        );
        apply_noise_event_dm(
            &mut dm,
            &NoiseEvent {
                qubits: smallvec![3, 1],
                channel: NoiseChannel::TwoQubitDepolarizing { p: 0.09 },
            },
        );

        let mut ptm = PtmDensityMatrixBackend::new();
        ptm.init(n).unwrap();
        ptm.evolve(&c, None).unwrap();
        ptm.apply_1q_kraus(2, &kraus1).unwrap();
        ptm.apply_2q_kraus(3, 0, &kraus2).unwrap();
        ptm.apply_2q_depolarizing(3, 1, 0.09).unwrap();

        let want_rho = dm.density_matrix().unwrap();
        let got_rho = ptm.density_matrix().unwrap();
        for (i, (a, b)) in got_rho.iter().zip(&want_rho).enumerate() {
            assert!(
                (a - b).norm() < EPS,
                "direct kraus rho[{i}]: {a:?} vs {b:?}"
            );
        }
    }

    // Sparse-start non-unital zero-tile-skip on CPU at n = 8.
    {
        let (c, m) = build_sparse_non_unital_circuit(8);
        let mut dm = DensityMatrixBackend::new(42);
        dm.init(8, 0).unwrap();
        for (inst, events) in c.instructions.iter().zip(&m.after_gate) {
            dm.apply(inst).unwrap();
            for ev in events {
                apply_noise_event_dm(&mut dm, ev);
            }
        }
        let mut ptm = PtmDensityMatrixBackend::new();
        ptm.init(8).unwrap();
        ptm.evolve(&c, Some(&m)).unwrap();
        let want_p = dm.probabilities().unwrap();
        let got_p = ptm.probabilities().unwrap();
        for (i, (a, b)) in got_p.iter().zip(&want_p).enumerate() {
            assert!(
                (a - b).abs() < EPS,
                "cpu non-unital n=8 prob[{i}]: {a} vs {b}"
            );
        }
        assert!(
            got_p[128] > 0.05,
            "expected non-unital excited population on q7"
        );
    }
}

#[test]
fn ptm_validation_and_error_edge_cases() {
    let mut uninit = PtmDensityMatrixBackend::new();
    assert!(uninit.probabilities().is_err());
    assert!(uninit.purity().is_err());
    assert!(uninit.density_matrix().is_err());
    assert!(uninit.pauli_expectations(&[vec![]]).is_err());
    assert!(uninit.evolve(&Circuit::new(1, 0), None).is_err());
    assert!(uninit.init(0).is_err());
    assert!(uninit.init(25).is_err());

    // init_from_density_matrix validation: width bounds, shift overflow, bad len, non-Hermitian,
    // bad trace, NaN.
    let one = [Complex64::new(1.0, 0.0)];
    assert!(uninit.init_from_density_matrix(&one, 0).is_err());
    assert!(uninit.init_from_density_matrix(&one, 32).is_err());
    assert!(uninit.init_from_density_matrix(&one, 1).is_err());
    let non_herm = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.1, 0.2),
        Complex64::new(0.1, 0.2),
        Complex64::new(0.5, 0.0),
    ];
    assert!(uninit.init_from_density_matrix(&non_herm, 1).is_err());
    let bad_trace = [
        Complex64::new(0.6, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.6, 0.0),
    ];
    assert!(uninit.init_from_density_matrix(&bad_trace, 1).is_err());
    let nan_rho = [
        Complex64::new(f64::NAN, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
    ];
    assert!(uninit.init_from_density_matrix(&nan_rho, 1).is_err());

    let mut b = PtmDensityMatrixBackend::new();
    b.init(3).unwrap();

    // Direct channel parameter checks.
    assert!(b.apply_1q_kraus(3, &[]).is_err());
    assert!(b.apply_1q_kraus(0, &[]).is_err());
    assert!(b.apply_2q_kraus(1, 1, &asymmetric_2q_kraus()).is_err());
    assert!(b.apply_2q_kraus(0, 3, &asymmetric_2q_kraus()).is_err());
    assert!(b.apply_2q_kraus(0, 1, &[]).is_err());
    assert!(b.apply_2q_depolarizing(1, 1, 0.1).is_err());
    assert!(b.apply_2q_depolarizing(0, 3, 0.1).is_err());
    assert!(b.apply_2q_depolarizing(0, 1, -0.01).is_err());
    assert!(b.apply_2q_depolarizing(0, 1, 1.1).is_err());
    assert!(b.apply_2q_depolarizing(0, 1, f64::NAN).is_err());

    // Observable checks: empty list, identity `[]` == 1.0, duplicate qubit, OOB qubit.
    assert!(b.pauli_expectations(&[]).unwrap().is_empty());
    assert!((b.pauli_expectations(&[vec![]]).unwrap()[0] - 1.0).abs() < EPS);
    assert!(
        b.pauli_expectations(&[vec![
            PauliTerm::new(1, PauliAxis::X),
            PauliTerm::new(1, PauliAxis::Z),
        ]])
        .is_err()
    );
    assert!(
        b.pauli_expectations(&[vec![PauliTerm::new(3, PauliAxis::Z)]])
            .is_err()
    );

    // Mid-circuit measurement rejection.
    let mut mid_meas = Circuit::new(3, 1);
    mid_meas.add_gate(Gate::H, &[0]);
    mid_meas.add_measure(0, 0);
    mid_meas.add_gate(Gate::X, &[0]);
    assert!(b.evolve(&mid_meas, None).is_err());

    // Terminal measurement with settled post-measurement noise is stripped rather than applied.
    let mut term_meas = Circuit::new(3, 1);
    term_meas.add_gate(Gate::X, &[0]);
    term_meas.add_measure(0, 0);
    let mut settled_noise = NoiseModel::noiseless_for(&term_meas);
    settled_noise.after_gate[1].push(NoiseEvent {
        qubits: smallvec![0],
        channel: NoiseChannel::AmplitudeDamping { gamma: 1.0 },
    });
    b.init(3).unwrap();
    b.evolve(&term_meas, Some(&settled_noise)).unwrap();
    // Qubit 0 stays |1> because the post-measurement noise was settled/stripped.
    assert!((b.probabilities().unwrap()[1] - 1.0).abs() < EPS);

    // Unsupported 3q gate (`Mcu`) rejection.
    let mut c3 = Circuit::new(3, 0);
    c3.add_gate(
        Gate::Mcu(Box::new(crate::gates::McuData {
            mat: Gate::X.matrix_2x2(),
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert!(b.evolve(&c3, None).is_err());

    // Unsupported noise channels and mismatched after_gate length.
    let mut c_ok = Circuit::new(3, 0);
    c_ok.add_gate(Gate::H, &[0]);
    let mut bad_len = NoiseModel::noiseless_for(&c_ok);
    bad_len.after_gate.clear();
    assert!(b.evolve(&c_ok, Some(&bad_len)).is_err());

    for bad_ch in [
        NoiseChannel::Leakage { p: 0.01 },
        NoiseChannel::Seepage { p: 0.01 },
        NoiseChannel::LeakageTransport { p: 0.01 },
    ] {
        let mut nm = NoiseModel::noiseless_for(&c_ok);
        let qs = if matches!(bad_ch, NoiseChannel::LeakageTransport { .. }) {
            smallvec![0, 1]
        } else {
            smallvec![0]
        };
        nm.after_gate[0].push(NoiseEvent {
            qubits: qs,
            channel: bad_ch,
        });
        assert!(b.evolve(&c_ok, Some(&nm)).is_err());
    }
}

#[test]
fn ptm_cphase_lowering_matches_complex_density_matrix() {
    let n = 5;
    let mut circuit = Circuit::new(n, 0);
    for i in 0..n {
        circuit.add_gate(Gate::H, &[i]);
        circuit.add_gate(Gate::Ry(0.27 * (i as f64 + 1.0)), &[i]);
        for j in i + 1..n {
            let theta = std::f64::consts::PI / (1u64 << (j - i)) as f64;
            // Exercise both target orderings (a < b and a > b).
            if (i + j) % 2 == 0 {
                circuit.add_gate(Gate::cphase(theta), &[j, i]);
            } else {
                circuit.add_gate(Gate::cphase(-theta), &[i, j]);
            }
        }
    }
    // Exercise edge angles (pi branch cut and zero elision) plus non-unital Reset and
    // AmplitudeDamping immediately before a CPhase to pin pending composition order.
    circuit.add_gate(Gate::cphase(std::f64::consts::PI), &[0, 4]);
    circuit.add_gate(Gate::cphase(0.0), &[1, 3]);
    circuit.add_reset(2);
    circuit.add_gate(Gate::Ry(0.81), &[2]);
    let before_cphase_idx = circuit.instructions.len() - 1;
    circuit.add_gate(Gate::cphase(0.93), &[2, 0]);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    noise.after_gate[before_cphase_idx].push(NoiseEvent {
        qubits: smallvec![2],
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.15 },
    });

    // Confirm lowering emits Rzz rather than dense Mat2 for CPhase gates.
    let ops = super::ops::lower_circuit_to_ptm(&circuit, Some(&noise)).unwrap();
    assert!(ops.iter().any(|op| matches!(op, PtmOp::Rzz { .. })));
    assert!(!ops.iter().any(|op| matches!(op, PtmOp::Mat2 { .. })));

    let mut dm = DensityMatrixBackend::new(42);
    dm.init(n, 0).unwrap();
    for (inst, events) in circuit.instructions.iter().zip(&noise.after_gate) {
        dm.apply(inst).unwrap();
        for ev in events {
            apply_noise_event_dm(&mut dm, ev);
        }
    }

    let mut ptm = PtmDensityMatrixBackend::new();
    ptm.init(n).unwrap();
    ptm.evolve(&circuit, Some(&noise)).unwrap();

    let want_rho = dm.density_matrix().unwrap();
    let got_rho = ptm.density_matrix().unwrap();
    for (i, (g, w)) in got_rho.iter().zip(&want_rho).enumerate() {
        assert!((g - w).norm() < EPS, "cphase rho[{i}]: {g:?} vs {w:?}");
    }
}

fn eval_dm_observable_reference(
    circuit: &Circuit,
    noise: &NoiseModel,
    obs: &crate::PauliObservable,
) -> f64 {
    let mut dm = DensityMatrixBackend::new(42);
    dm.init(circuit.num_qubits, 0).unwrap();
    for (inst, events) in circuit.instructions.iter().zip(&noise.after_gate) {
        dm.apply(inst).unwrap();
        for ev in events {
            apply_noise_event_dm(&mut dm, ev);
        }
    }
    let terms: Vec<Vec<PauliTerm>> = obs.terms().iter().map(|(_, t)| t.clone()).collect();
    let vals = dm.pauli_expectations(&terms).unwrap();
    obs.terms()
        .iter()
        .zip(&vals)
        .map(|((coeff, _), v)| coeff * v)
        .sum()
}

#[test]
fn sim_noisy_density_matrix_routes_ptm_and_falls_back_cleanly() {
    use crate::PauliObservable;
    use crate::circuit::Parameters;
    use crate::sim::noise::ptm_routed_executions;
    use crate::sim::{BackendKind, simulate};

    let n = crate::sim::noise::MIN_PTM_CPU_QUBITS;
    let mut circuit = hardware_efficient_ansatz(n, 2, 42);
    circuit.add_gate(Gate::cphase(0.61), &[n - 1, 0]);
    circuit.add_reset(n - 1);
    circuit.add_gate(Gate::Ry(0.45), &[n - 1]);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.015);

    // Reference direct complex DensityMatrixBackend evolution.
    let mut dm = DensityMatrixBackend::new(42);
    dm.init(n, 0).unwrap();
    for (inst, events) in circuit.instructions.iter().zip(&noise.after_gate) {
        dm.apply(inst).unwrap();
        for ev in events {
            apply_noise_event_dm(&mut dm, ev);
        }
    }
    let want_probs = dm.probabilities().unwrap();

    // 1. simulate().run() (density_matrix_probabilities -> PTM).
    let before = ptm_routed_executions();
    let run = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(ptm_routed_executions(), before + 1);
    let got_probs = run.probabilities.unwrap().to_vec();
    for (i, (g, w)) in got_probs.iter().zip(&want_probs).enumerate() {
        assert!((g - w).abs() < EPS, "sim run prob[{i}]: {g} vs {w}");
    }

    // 2. simulate().expectation_values() (reset_channel_expectations -> PTM).
    let obs = vec![
        vec![PauliTerm::new(0, PauliAxis::Z)],
        vec![PauliTerm::new(n - 1, PauliAxis::X)],
        vec![
            PauliTerm::new(0, PauliAxis::Y),
            PauliTerm::new(n - 1, PauliAxis::Z),
        ],
    ];
    let want_exp = dm.pauli_expectations(&obs).unwrap();
    let before = ptm_routed_executions();
    let got_exp = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    assert_eq!(ptm_routed_executions(), before + 1);
    for (k, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
        assert!((g - w).abs() < EPS, "sim reset exp[{k}]: {g} vs {w}");
    }

    // 3. simulate().expectation_gradient_shift() (dm_expectation_values -> PTM).
    let hea = hardware_efficient_ansatz(n, 1, 42);
    let hea_noise = NoiseModel::uniform_depolarizing(&hea, 0.01);
    let mut params = Parameters::new(2);
    params.link(0, 0);
    params.link(1, 1);
    let ham = PauliObservable::from_terms(vec![
        (1.0, vec![PauliTerm::new(0, PauliAxis::Z)]),
        (
            0.5,
            vec![
                PauliTerm::new(0, PauliAxis::Z),
                PauliTerm::new(1, PauliAxis::Z),
            ],
        ),
    ])
    .unwrap();
    let before = ptm_routed_executions();
    let grad = simulate(&hea)
        .backend(BackendKind::DensityMatrix)
        .noise(&hea_noise)
        .seed(42)
        .expectation_gradient_shift(&ham, &params)
        .unwrap();
    // Base evaluation runs on the calling thread; multi-link shifts may fan out on Rayon.
    assert!(ptm_routed_executions() > before);
    assert_eq!(grad.gradient.len(), 2);

    // Single-link gradient runs every shift on the calling thread (base + 2 shifts = 3).
    let mut single_param = Parameters::new(1);
    single_param.link(0, 0);
    let before = ptm_routed_executions();
    let single_grad = simulate(&hea)
        .backend(BackendKind::DensityMatrix)
        .noise(&hea_noise)
        .seed(42)
        .expectation_gradient_shift(&ham, &single_param)
        .unwrap();
    assert_eq!(ptm_routed_executions(), before + 3);
    assert!((single_grad.gradient[0] - grad.gradient[0]).abs() < EPS);

    // Direct complex DensityMatrixBackend reference for value and parameter-shift gradient.
    let want_val = eval_dm_observable_reference(&hea, &hea_noise, &ham);
    assert!(
        (grad.value - want_val).abs() < EPS,
        "sim grad value: {} vs {}",
        grad.value,
        want_val
    );
    let base_angles = params.values(&hea).unwrap();
    let shift = std::f64::consts::FRAC_PI_2;
    for p in 0..2 {
        let mut plus = base_angles.clone();
        plus[p] += shift;
        let mut minus = base_angles.clone();
        minus[p] -= shift;
        let c_plus = params.bind(&hea, &plus).unwrap();
        let c_minus = params.bind(&hea, &minus).unwrap();
        let want_g = 0.5
            * (eval_dm_observable_reference(&c_plus, &hea_noise, &ham)
                - eval_dm_observable_reference(&c_minus, &hea_noise, &ham));
        assert!(
            (grad.gradient[p] - want_g).abs() < EPS,
            "sim grad[{p}]: {} vs {}",
            grad.gradient[p],
            want_g
        );
    }

    // 4. Below-floor width stays on complex DensityMatrixBackend (counter unchanged).
    let small = hardware_efficient_ansatz(n - 1, 1, 42);
    let small_noise = NoiseModel::uniform_depolarizing(&small, 0.01);
    let before = ptm_routed_executions();
    let _ = simulate(&small)
        .backend(BackendKind::DensityMatrix)
        .noise(&small_noise)
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(ptm_routed_executions(), before);

    // 5. Fallback to complex DensityMatrixBackend on unsupported 3q gate (`Mcu`).
    let mut fallback = hardware_efficient_ansatz(n, 1, 42);
    fallback.add_gate(
        Gate::Mcu(Box::new(crate::gates::McuData {
            mat: Gate::X.matrix_2x2(),
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    let fb_noise = NoiseModel::uniform_depolarizing(&fallback, 0.01);
    let mut fb_ref = DensityMatrixBackend::new(42);
    fb_ref.init(n, 0).unwrap();
    for (inst, events) in fallback.instructions.iter().zip(&fb_noise.after_gate) {
        fb_ref.apply(inst).unwrap();
        for ev in events {
            apply_noise_event_dm(&mut fb_ref, ev);
        }
    }
    let want_fb_probs = fb_ref.probabilities().unwrap();

    let before = ptm_routed_executions();
    let fb_run = simulate(&fallback)
        .backend(BackendKind::DensityMatrix)
        .noise(&fb_noise)
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(ptm_routed_executions(), before);
    let fb_probs = fb_run.probabilities.unwrap().to_vec();
    for (i, (g, w)) in fb_probs.iter().zip(&want_fb_probs).enumerate() {
        assert!((g - w).abs() < EPS, "fallback prob[{i}]: {g} vs {w}");
    }

    #[cfg(feature = "gpu")]
    match crate::gpu::GpuContext::new(0) {
        Ok(ctx) => {
            let before = ptm_routed_executions();
            let gpu_run = simulate(&circuit)
                .backend(BackendKind::DensityMatrixGpu {
                    context: ctx.clone(),
                })
                .noise(&noise)
                .seed(42)
                .run()
                .unwrap();
            assert_eq!(ptm_routed_executions(), before + 1);
            let gpu_probs = gpu_run.probabilities.unwrap().to_vec();
            for (i, (g, w)) in gpu_probs.iter().zip(&want_probs).enumerate() {
                assert!((g - w).abs() < 1e-11, "gpu sim run prob[{i}]: {g} vs {w}");
            }

            let before = ptm_routed_executions();
            let gpu_grad = simulate(&hea)
                .backend(BackendKind::DensityMatrixGpu { context: ctx })
                .noise(&hea_noise)
                .seed(42)
                .expectation_gradient_shift(&ham, &params)
                .unwrap();
            assert_eq!(ptm_routed_executions(), before + 5);
            assert!(
                (gpu_grad.value - want_val).abs() < 1e-10,
                "gpu grad value: {} vs {}",
                gpu_grad.value,
                want_val
            );
            for (k, (g, w)) in gpu_grad.gradient.iter().zip(&grad.gradient).enumerate() {
                assert!((g - w).abs() < 1e-10, "gpu grad[{k}]: {g} vs {w}");
            }
        }
        Err(e) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU set but CUDA device 0 unavailable: {e}"
            );
        }
    }
}
