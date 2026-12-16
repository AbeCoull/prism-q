use super::*;

const EPS: f64 = 1e-12;

fn one_qubit_gates() -> Vec<Gate> {
    let fused = [
        [Complex64::new(0.6, 0.0), Complex64::new(0.0, 0.8)],
        [Complex64::new(0.0, 0.8), Complex64::new(0.6, 0.0)],
    ];
    vec![
        Gate::Id,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::SX,
        Gate::SXdg,
        Gate::Rx(0.37),
        Gate::Ry(-1.21),
        Gate::Rz(2.05),
        Gate::P(0.83),
        Gate::Fused(Box::new(fused)),
    ]
}

fn random_ket(rng: &mut ChaCha8Rng, dim: usize) -> Vec<Complex64> {
    let mut psi: Vec<Complex64> = (0..dim)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let norm = psi.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    for a in &mut psi {
        *a /= norm;
    }
    psi
}

/// `sum_k w_k |psi_k><psi_k|` over `weights.len()` random kets, row-major.
fn random_rho(rng: &mut ChaCha8Rng, n: usize, weights: &[f64]) -> Vec<Complex64> {
    let dim = 1usize << n;
    let mut rho = vec![Complex64::new(0.0, 0.0); dim * dim];
    for &w in weights {
        let psi = random_ket(rng, dim);
        for r in 0..dim {
            for c in 0..dim {
                rho[r * dim + c] += w * psi[r] * psi[c].conj();
            }
        }
    }
    rho
}

#[test]
fn rzz_run_sweep_equals_full_sweep() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let one = Complex64::new(1.0, 0.0);
    // n = 6 runs the scalar arms and n = 8 the rayon ones.
    for n in [6, 8] {
        let rho = random_rho(&mut rng, n, &[0.5, 0.3, 0.2]);
        let mut full = DensityMatrixBackend::new(42);
        full.init_from_density_matrix(rho.clone(), 0).unwrap();
        let mut runs = DensityMatrixBackend::new(42);
        runs.init_from_density_matrix(rho.clone(), 0).unwrap();
        let mut routed = DensityMatrixBackend::new(42);
        routed.init_from_density_matrix(rho.clone(), 0).unwrap();
        for theta in [0.7, 0.3, -2.4] {
            let diag = DensityMatrixBackend::rzz_sandwich_diagonal(theta);
            assert_eq!(
                diag.iter().filter(|&&d| d == one).count(),
                8,
                "theta={theta}"
            );
            for q0 in 0..n {
                for q1 in 0..n {
                    full.sv.state.copy_from_slice(&rho);
                    full.kraus_2q_diagonal_sweep(&diag, q0, q1).unwrap();

                    runs.sv.state.copy_from_slice(&rho);
                    runs.kraus_2q_diagonal_runs(&diag, q0, q1);
                    assert!(
                        runs.sv.state == full.sv.state,
                        "run sweep n={n} ({q0}, {q1}) theta={theta}"
                    );

                    routed.sv.state.copy_from_slice(&rho);
                    routed.apply_rzz_sandwich(q0, q1, theta).unwrap();
                    assert!(
                        routed.sv.state == full.sv.state,
                        "routed sandwich n={n} ({q0}, {q1}) theta={theta}"
                    );
                }
            }
        }
    }
}

#[test]
fn blocked_1q_sandwich_matches_two_register_passes() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for n in 1..=7 {
        let states = [
            random_rho(&mut rng, n, &[1.0]),
            random_rho(&mut rng, n, &[0.5, 0.3, 0.2]),
        ];
        for rho in &states {
            for gate in one_qubit_gates() {
                let mat = matrix_1q(&gate).expect("one-qubit gate");
                for qubit in 0..n {
                    let mut reference = DensityMatrixBackend::new(42);
                    reference.init_from_density_matrix(rho.clone(), 0).unwrap();
                    reference.sv.apply_1q_matrix(qubit + n, &mat).unwrap();
                    reference
                        .sv
                        .apply_1q_matrix(qubit, &conjugate_2x2(&mat))
                        .unwrap();

                    let mut blocked = rho.clone();
                    simd::apply_1q_sandwich_blocked(&mut blocked, n, qubit, &mat);

                    for (i, (got, want)) in blocked.iter().zip(&reference.sv.state).enumerate() {
                        assert!(
                            (got - want).norm() < EPS,
                            "{gate:?} n={n} qubit={qubit} entry {i}: {got} vs {want}",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn expectations_pauli_match_a_serial_trace_across_the_parallel_floor() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for n in 1..=7 {
        let d = 1usize << n;
        let rho = random_rho(&mut rng, n, &[0.5, 0.3, 0.2]);
        let masks: Vec<(usize, usize, u32)> = (0..d)
            .flat_map(|x| (0..d).map(move |z| (x, z, (x & z).count_ones())))
            .collect();
        let mut dm = DensityMatrixBackend::new(42);
        dm.init_from_density_matrix(rho.clone(), 0).unwrap();
        let got = dm.expectations_pauli(&masks);

        for (&(xmask, zmask, num_y), got) in masks.iter().zip(&got) {
            let trace: Complex64 = (0..d)
                .map(|j| {
                    let sign = if (j & zmask).count_ones() % 2 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    rho[j * d + (j ^ xmask)] * sign
                })
                .sum();
            let want = (trace * i_pow(num_y)).re;
            assert!(
                (got - want).abs() < EPS,
                "n={n} x={xmask:#b} z={zmask:#b}: {got} vs {want}",
            );
        }
    }
}

#[test]
fn kraus_2q_superoperator_real_and_sparse_arms_match_scalar() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let n = 4;
    let rho = random_rho(&mut rng, n, &[0.5, 0.3, 0.2]);

    let make_sparse =
        |rng: &mut ChaCha8Rng, complex: bool, empty_row: bool| -> [[Complex64; 16]; 16] {
            let mut s = [[Complex64::new(0.0, 0.0); 16]; 16];
            for (r, row) in s.iter_mut().enumerate() {
                if empty_row && (r == 0 || r == 7) {
                    continue;
                }
                let nnz = (r % 4) + 1;
                for k in 0..nnz {
                    let c = (r * 3 + k * 5) & 15;
                    let re = rng.random::<f64>() - 0.5;
                    let im = if complex {
                        rng.random::<f64>() - 0.5
                    } else {
                        0.0
                    };
                    row[c] = Complex64::new(re, im);
                }
            }
            s
        };
    let make_dense = |rng: &mut ChaCha8Rng, complex: bool| -> [[Complex64; 16]; 16] {
        std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                Complex64::new(
                    rng.random::<f64>() - 0.5,
                    if complex {
                        rng.random::<f64>() - 0.5
                    } else {
                        0.0
                    },
                )
            })
        })
    };

    let cases = [
        ("sparse_real", make_sparse(&mut rng, false, false)),
        ("sparse_real_empty_row", make_sparse(&mut rng, false, true)),
        ("sparse_complex", make_sparse(&mut rng, true, false)),
        (
            "sparse_complex_empty_row",
            make_sparse(&mut rng, true, true),
        ),
        ("dense_real", make_dense(&mut rng, false)),
        ("dense_complex", make_dense(&mut rng, true)),
    ];

    for (label, s) in &cases {
        for (q0, q1) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            let mut got = DensityMatrixBackend::new(42);
            got.init_from_density_matrix(rho.clone(), 0).unwrap();
            got.apply_2q_superoperator(q0, q1, s);

            let mut want = DensityMatrixBackend::new(42);
            want.init_from_density_matrix(rho.clone(), 0).unwrap();
            let (positions, flats, num_groups) = want.block_layout(q0, q1);
            want.kraus_2q_sweep::<1>(s, &positions, &flats, num_groups);

            for (i, (a, b)) in got.sv.state.iter().zip(&want.sv.state).enumerate() {
                assert!(
                    (a - b).norm() < EPS,
                    "{label} ({q0}, {q1}) entry {i}: {a:?} vs {b:?}"
                );
            }
        }
    }
}

#[test]
fn tiled_noisy_dm_matches_gate_by_gate_reference() {
    use crate::circuit::Circuit;
    use crate::gates::PauliRotData;
    use crate::pauli::PauliAxis;
    use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, apply_noise_event_dm};
    use smallvec::smallvec;

    let n = 8;
    let mut circuit = Circuit::new(n, 0);
    let mut model = NoiseModel::noiseless_for(&circuit);

    let add = |c: &mut Circuit, m: &mut NoiseModel, gate: Gate, targets: &[usize]| {
        c.add_gate(gate, targets);
        m.after_gate.push(Vec::new());
    };

    for q in 0..n {
        add(
            &mut circuit,
            &mut model,
            Gate::Ry(0.3 + 0.17 * q as f64),
            &[q],
        );
        add(
            &mut circuit,
            &mut model,
            Gate::Rz(-0.2 + 0.13 * q as f64),
            &[q],
        );
        model.after_gate.last_mut().unwrap().push(NoiseEvent {
            qubits: smallvec![q],
            channel: NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        });
    }
    let diag_cu = Gate::Cu(Box::new([
        [Complex64::from_polar(1.0, 0.31), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::from_polar(1.0, -0.47)],
    ]));
    let non_diag_cu = Gate::Cu(Box::new(Gate::Rx(0.62).matrix_2x2()));
    let fused_2q = Gate::Fused2q(Box::new(Gate::Rzz(0.33).matrix_4x4()));
    let pauli_even_y = Gate::PauliRot(Box::new(PauliRotData {
        axes: vec![PauliAxis::Y, PauliAxis::Y],
        theta: 0.44,
    }));
    let pauli_odd_y = Gate::PauliRot(Box::new(PauliRotData {
        axes: vec![PauliAxis::X, PauliAxis::Y],
        theta: -0.39,
    }));

    for (q0, q1, gate) in [
        (0, 1, Gate::Cx),
        (2, 3, Gate::Cz),
        (4, 5, Gate::Swap),
        (6, 7, Gate::Rzz(0.41)),
        (1, 2, diag_cu),
        (3, 4, non_diag_cu),
        (5, 6, fused_2q),
        (0, 4, pauli_even_y),
        (2, 5, pauli_odd_y),
    ] {
        add(&mut circuit, &mut model, gate, &[q0, q1]);
        let evs = model.after_gate.last_mut().unwrap();
        evs.push(NoiseEvent {
            qubits: smallvec![q0],
            channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        });
        evs.push(NoiseEvent {
            qubits: smallvec![q1],
            channel: NoiseChannel::Depolarizing { p: 0.04 },
        });
    }
    // Include complete dephasing (singular diagonal block superoperator diag(1, 0, 0, 1))
    // and mid-circuit reset to guard against division-by-zero NaNs and ordering drift.
    add(&mut circuit, &mut model, Gate::Rz(0.37), &[0]);
    model.after_gate.last_mut().unwrap().push(NoiseEvent {
        qubits: smallvec![0],
        channel: NoiseChannel::PhaseDamping { gamma: 1.0 },
    });
    add(&mut circuit, &mut model, Gate::Ry(0.29), &[1]);
    model.after_gate.last_mut().unwrap().push(NoiseEvent {
        qubits: smallvec![1],
        channel: NoiseChannel::Pauli {
            px: 0.0,
            py: 0.0,
            pz: 0.5,
        },
    });
    circuit.add_reset(6);
    model.after_gate.push(Vec::new());

    // Insert a 2q depolarizing barrier + straddling event mid-circuit, then resume tiling.
    add(&mut circuit, &mut model, Gate::Cx, &[0, 3]);
    model.after_gate.last_mut().unwrap().push(NoiseEvent {
        qubits: smallvec![0, 3],
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.06 },
    });
    model.after_gate.last_mut().unwrap().push(NoiseEvent {
        qubits: smallvec![3, 4],
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
    });
    for q in 0..n {
        add(
            &mut circuit,
            &mut model,
            Gate::Rx(0.25 + 0.11 * q as f64),
            &[q],
        );
        model.after_gate.last_mut().unwrap().push(NoiseEvent {
            qubits: smallvec![q],
            channel: NoiseChannel::PhaseDamping { gamma: 0.07 },
        });
    }
    add(&mut circuit, &mut model, Gate::Cx, &[1, 5]);
    add(&mut circuit, &mut model, Gate::Cz, &[2, 7]);

    let mut reference = DensityMatrixBackend::new(42);
    reference.init(n, 0).unwrap();
    for (inst, events) in circuit.instructions.iter().zip(&model.after_gate) {
        reference.apply(inst).unwrap();
        for ev in events {
            apply_noise_event_dm(&mut reference, ev);
        }
    }
    let want_rho = reference.density_matrix().unwrap();

    for tile_noisy in [false, true] {
        let mut dm = DensityMatrixBackend::new(42);
        dm.init(n, 0).unwrap();
        let dm = crate::sim::noise::evolve_noisy_dm(dm, &circuit, &model, tile_noisy).unwrap();
        let got_rho = dm.density_matrix().unwrap();

        assert_eq!(got_rho.len(), want_rho.len());
        for (i, (g, w)) in got_rho.iter().zip(&want_rho).enumerate() {
            assert!(
                (g - w).norm() < EPS,
                "tile_noisy={tile_noisy} rho[{i}]: {g:?} vs {w:?}"
            );
        }
    }

    // Directly exercise `sv.apply_scheduled` on singular diagonal superoperators
    // (complete dephasing `diag(1, 0, 0, 1)` + asymmetric singular diagonal + CX) so
    // `try_push_diagonal` and `apply_mixed_stage` run on every host regardless of L3 size.
    let mut sched_ref = DensityMatrixBackend::new(42);
    sched_ref.init(n, 0).unwrap();
    let mut sched_got = DensityMatrixBackend::new(42);
    sched_got.init(n, 0).unwrap();
    for q in 0..n {
        let g = Instruction::Gate {
            gate: Gate::Ry(0.4 + 0.1 * q as f64),
            targets: smallvec![q],
        };
        sched_ref.apply(&g).unwrap();
        sched_got.apply(&g).unwrap();
    }
    let complete_deph =
        superop::block_superoperator(&crate::sim::noise::kraus_1q(&NoiseChannel::PhaseDamping {
            gamma: 1.0,
        }));
    let mut asym_singular = [[Complex64::new(0.0, 0.0); 4]; 4];
    asym_singular[0][0] = Complex64::new(1.0, 0.0);
    asym_singular[3][3] = Complex64::from_polar(1.0, 0.5);
    let ops = vec![
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(complete_deph)),
            targets: smallvec![n, 0],
        },
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(complete_deph)),
            targets: smallvec![n + 1, 1],
        },
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(asym_singular)),
            targets: smallvec![n + 2, 2],
        },
        Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec![0, 1],
        },
        Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec![n, n + 1],
        },
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(asym_singular)),
            targets: smallvec![n + 3, 3],
        },
    ];
    for inst in &ops {
        sched_ref.sv.apply(inst).unwrap();
    }
    sched_got.sv.apply_scheduled(&ops).unwrap();
    for (i, (g, w)) in sched_got
        .sv
        .state
        .iter()
        .zip(&sched_ref.sv.state)
        .enumerate()
    {
        assert!(g.re.is_finite() && g.im.is_finite(), "NaN at entry {i}");
        assert!(
            (g - w).norm() < EPS,
            "scheduled singular diagonal entry {i}: {g:?} vs {w:?}"
        );
    }

    // Also test all-diagonal `apply_scheduled` (DeferredSuperoperators::flush path).
    let diag_only = vec![
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(complete_deph)),
            targets: smallvec![n, 0],
        },
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(asym_singular)),
            targets: smallvec![n + 1, 1],
        },
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(complete_deph)),
            targets: smallvec![n + 2, 2],
        },
    ];
    for inst in &diag_only {
        sched_ref.sv.apply(inst).unwrap();
    }
    sched_got.sv.apply_scheduled(&diag_only).unwrap();
    for (i, (g, w)) in sched_got
        .sv
        .state
        .iter()
        .zip(&sched_ref.sv.state)
        .enumerate()
    {
        assert!(g.re.is_finite() && g.im.is_finite(), "NaN at entry {i}");
        assert!(
            (g - w).norm() < EPS,
            "scheduled all-diagonal singular entry {i}: {g:?} vs {w:?}"
        );
    }
}
