//! Device against host for the GPU spectral density matrix and noisy reverse-mode adjoint
//! gradients. Compares expectations, probabilities, purity, full exported density matrices,
//! and parameter gradients against exact `DensityMatrixBackend` and CPU `SpectralDmState`.
//! A missing device fails every test unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod gpu_device;

use std::sync::Arc;

use num_complex::Complex64;
use prism_q::circuit::{Circuit, Instruction, ParamLink, Parameters, smallvec};
use prism_q::engines::spectral_dm::{
    SpectralDmOptions, SpectralDmState, run_spectral_dm_gradient, run_spectral_dm_gradient_with_gpu,
};
use prism_q::gates::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Gate, McuData, Multi2qData,
    MultiFusedData,
};
use prism_q::gpu::{GpuContext, cublas_available};
use prism_q::sim::noise::density_matrix_expectation_values;
use prism_q::{
    BackendKind, GateFilter, NoiseBuilder, NoiseChannel, NoiseEvent, NoiseModel, PauliObservable,
    PauliTerm, PrismError, ResourceKind, SaveSpec, SavedValue, circuits, simulate,
};

const EPS_STATE: f64 = 1e-12;
const EPS_GRAD: f64 = 1e-10;
const SEED: u64 = 42;

fn ctx() -> Option<Arc<GpuContext>> {
    gpu_device::context()
}

fn build_noisy_hea(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_angle = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        0.15 + 2.6 * u
    };
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(next_angle()), &[q]);
            c.add_gate(Gate::Rz(next_angle()), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            if layer % 2 == 0 {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            } else {
                // Exercise reversed control/target order (q0 > q1).
                c.add_gate(Gate::Cx, &[q + 1, q]);
            }
        }
    }
    c
}

fn mixed_noise_model(circuit: &Circuit, p1: f64, gamma_ad: f64, p2: f64) -> NoiseModel {
    let mut after_gate = vec![Vec::new(); circuit.instructions.len()];
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 1 {
                let q = targets[0];
                let ch = match idx % 3 {
                    0 => NoiseChannel::Depolarizing { p: p1 },
                    1 => NoiseChannel::AmplitudeDamping { gamma: gamma_ad },
                    _ => NoiseChannel::PhaseDamping { gamma: p1 },
                };
                after_gate[idx].push(NoiseEvent {
                    channel: ch,
                    qubits: smallvec![q],
                });
            } else if targets.len() == 2 && p2 > 0.0 {
                after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: p2 },
                    qubits: smallvec![targets[0], targets[1]],
                });
            }
        }
    }
    NoiseModel {
        after_gate,
        readout: Vec::new(),
    }
}

#[test]
fn untruncated_parity_against_density_matrix_and_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 6;
    let mut circuit = build_noisy_hea(n, 2, SEED);
    circuit.add_reset(2);
    circuit.add_gate(Gate::Ry(0.73), &[2]);
    circuit.add_gate(Gate::Cx, &[4, 1]);
    let noise = mixed_noise_model(&circuit, 0.03, 0.04, 0.02);

    let opts = SpectralDmOptions {
        max_rank: 1 << n,
        eigen_cutoff: 0.0,
        fuse_unitary_runs: true,
    };
    let mut gpu = SpectralDmState::new_with_gpu(n, opts, ctx).unwrap();
    gpu.evolve(&circuit, Some(&noise)).unwrap();

    let mut cpu = SpectralDmState::new(n, opts).unwrap();
    cpu.evolve(&circuit, Some(&noise)).unwrap();

    let dm_outcome = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap();

    assert!((gpu.trace() - 1.0).abs() < EPS_STATE);
    assert!((gpu.trace() - cpu.trace()).abs() < EPS_STATE);
    assert!((gpu.purity() - cpu.purity()).abs() < EPS_STATE);
    assert!(gpu.discarded_trace() < 1e-13);

    let probs_gpu = gpu.probabilities().unwrap();
    let probs_cpu = cpu.probabilities().unwrap();
    let probs_dm = dm_outcome.probabilities.unwrap().to_vec();
    for i in 0..(1 << n) {
        assert!(
            (probs_gpu[i] - probs_dm[i]).abs() < EPS_STATE,
            "prob[{i}] mismatch: gpu={} dm={}",
            probs_gpu[i],
            probs_dm[i]
        );
        assert!((probs_gpu[i] - probs_cpu[i]).abs() < EPS_STATE);
    }

    let rho_gpu = gpu.export_density_matrix().unwrap();
    let rho_cpu = cpu.export_density_matrix().unwrap();
    for i in 0..rho_cpu.len() {
        assert!(
            (rho_gpu[i] - rho_cpu[i]).norm() < EPS_STATE,
            "rho[{i}] mismatch vs CPU: gpu={} cpu={}",
            rho_gpu[i],
            rho_cpu[i]
        );
    }

    let obs_list = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::y(3)],
        vec![PauliTerm::y(0), PauliTerm::y(2), PauliTerm::z(5)],
    ];
    let exp_gpu = gpu.pauli_expectations(&obs_list).unwrap();
    let exp_cpu = cpu.pauli_expectations(&obs_list).unwrap();
    let exp_dm =
        density_matrix_expectation_values(&circuit, &obs_list, Some(&noise), SEED).unwrap();
    for (k, terms) in obs_list.iter().enumerate() {
        let single = gpu.pauli_expectation(terms).unwrap();
        assert!((single - exp_gpu[k]).abs() < EPS_STATE);
        assert!((exp_gpu[k] - exp_cpu[k]).abs() < EPS_STATE);
        assert!((exp_gpu[k] - exp_dm[k]).abs() < EPS_STATE);
    }

    let ham = PauliObservable::from_terms([
        (0.5, vec![]),
        (1.2, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.8, vec![PauliTerm::x(2), PauliTerm::y(4)]),
    ])
    .unwrap();
    let h_gpu = gpu.observable_expectation(&ham).unwrap();
    let h_cpu = cpu.observable_expectation(&ham).unwrap();
    assert!((h_gpu - h_cpu).abs() < EPS_STATE);
}

#[test]
fn large_ozaki_paths_14q_and_16q_match_cpu() {
    let Some(ctx) = ctx() else { return };
    // 14q with non-degenerate asymmetric Pauli and amplitude damping noise so truncation at
    // `max_rank = 32` never splits an exact degenerate eigenspace, while exercising
    // `rows = 4096..8192`, `K = 64..128` (16m batched Gram + 15m MMA + 16m tiled recomb).
    let n = 14;
    let circuit = build_noisy_hea(n, 2, 0xDEAD_BEEF);
    let mut after_gate = vec![Vec::new(); circuit.instructions.len()];
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 1 {
                let q = targets[0];
                let scale = 1.0 + 0.07 * (q as f64) + 0.011 * (idx as f64);
                let ch = if idx % 2 == 0 {
                    NoiseChannel::Pauli {
                        px: 1.1e-4 * scale,
                        py: 1.7e-4 * scale,
                        pz: 2.3e-4 * scale,
                    }
                } else {
                    NoiseChannel::AmplitudeDamping {
                        gamma: 3.1e-4 * scale,
                    }
                };
                after_gate[idx].push(NoiseEvent {
                    channel: ch,
                    qubits: smallvec![q],
                });
            } else if targets.len() == 2 {
                let p = 6.0e-4 * (1.0 + 0.05 * (targets[0] as f64));
                after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p },
                    qubits: smallvec![targets[0], targets[1]],
                });
            }
        }
    }
    let noise = NoiseModel {
        after_gate,
        readout: Vec::new(),
    };
    let opts = SpectralDmOptions {
        max_rank: 32,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: true,
    };

    let mut gpu = SpectralDmState::new_with_gpu(n, opts, ctx.clone()).unwrap();
    gpu.evolve(&circuit, Some(&noise)).unwrap();

    let mut cpu = SpectralDmState::new(n, opts).unwrap();
    cpu.evolve(&circuit, Some(&noise)).unwrap();

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(n - 1)],
        vec![PauliTerm::x(3), PauliTerm::y(7)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(2)],
    ];
    let g_exp = gpu.pauli_expectations(&obs).unwrap();
    let c_exp = cpu.pauli_expectations(&obs).unwrap();
    for (k, (&gv, &cv)) in g_exp.iter().zip(&c_exp).enumerate() {
        assert!(
            (gv - cv).abs() < EPS_STATE,
            "14q obs[{k}] mismatch (cublas={}): gpu={gv} cpu={cv}",
            cublas_available()
        );
    }
    assert!((gpu.trace() - cpu.trace()).abs() < EPS_STATE);
    assert!((gpu.purity() - cpu.purity()).abs() < EPS_STATE);
    assert!((gpu.discarded_trace() - cpu.discarded_trace()).abs() < EPS_STATE);

    // 16q exact up to rank 32 exercises 16m tiled transpose recomb (`K = 4 * 32 = 128`)
    // and 16m Hermitian Gram (`rows = 16384`, `cols = 128`) with zero degeneracy ambiguity.
    let n16 = 16;
    let mut c16 = Circuit::new(n16, 0);
    for q in 0..n16 {
        c16.add_gate(Gate::Ry(0.3 + 0.05 * q as f64), &[q]);
    }
    for q in (0..n16 - 1).step_by(2) {
        c16.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut ag16 = vec![Vec::new(); c16.instructions.len()];
    // Apply 5 distinct 1q amplitude damping channels to reach rank 2^5 = 32 with distinct
    // eigenvalues, then apply a 2q channel with K = N = 128.
    ag16[0].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.02 },
        qubits: smallvec![0],
    });
    ag16[1].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.03 },
        qubits: smallvec![1],
    });
    ag16[2].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        qubits: smallvec![2],
    });
    ag16[3].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.07 },
        qubits: smallvec![3],
    });
    ag16[4].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.11 },
        qubits: smallvec![4],
    });
    // Rank is now 32 with distinct eigenvalues; the 2q channel has K = N = 128,
    // exercising 16m Gram and 16m tiled transpose recomb.
    ag16[n16].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 1e-3 },
        qubits: smallvec![0, 1],
    });
    let noise16 = NoiseModel {
        after_gate: ag16,
        readout: Vec::new(),
    };
    let opts16 = SpectralDmOptions {
        max_rank: 32,
        eigen_cutoff: 1e-15,
        fuse_unitary_runs: true,
    };
    let mut g16 = SpectralDmState::new_with_gpu(n16, opts16, ctx).unwrap();
    g16.evolve(&c16, Some(&noise16)).unwrap();
    let mut cpu16 = SpectralDmState::new(n16, opts16).unwrap();
    cpu16.evolve(&c16, Some(&noise16)).unwrap();

    let z0 = [PauliTerm::z(0)];
    let z15 = [PauliTerm::z(15)];
    assert!(
        (g16.pauli_expectation(&z0).unwrap() - cpu16.pauli_expectation(&z0).unwrap()).abs()
            < EPS_STATE
    );
    assert!(
        (g16.pauli_expectation(&z15).unwrap() - cpu16.pauli_expectation(&z15).unwrap()).abs()
            < EPS_STATE
    );
    assert!((g16.trace() - cpu16.trace()).abs() < EPS_STATE);
}

#[test]
fn ill_conditioned_and_skewed_spectra_guard() {
    let Some(ctx) = ctx() else { return };
    // 14q with tiny depolarizing rates `p = 1e-12` and `1e-14` plus skewed amplitudes spanning
    // more than 24 binary exponents (including subnormal entries) to exercise both the Ozaki-II
    // dynamic range fallback and the thin QR and SVD ill-conditioned spectrum guard.
    let n = 14;
    let dim = 1usize << n;
    let mut amps = vec![Complex64::new(0.0, 0.0); dim];
    amps[0] = Complex64::new(1.0, 0.0);
    amps[1] = Complex64::new(1e-10, -2e-10);
    amps[2] = Complex64::new(1e-315, 0.0);
    amps[dim - 1] = Complex64::new(-3e-5, 4e-5);
    let norm = amps.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
    for a in &mut amps {
        *a /= norm;
    }

    for &p in &[1e-12_f64, 1e-14_f64] {
        let opts = SpectralDmOptions {
            max_rank: 16,
            eigen_cutoff: 1e-16,
            fuse_unitary_runs: false,
        };
        let mut gpu =
            SpectralDmState::from_pure_state_with_gpu(n, &amps, opts, ctx.clone()).unwrap();
        let mut cpu = SpectralDmState::from_pure_state(n, &amps, opts).unwrap();

        for q in 0..4 {
            let ch = NoiseChannel::Depolarizing { p };
            gpu.apply_channel(&[q], &ch).unwrap();
            cpu.apply_channel(&[q], &ch).unwrap();
        }
        let ch2 = NoiseChannel::TwoQubitDepolarizing { p };
        gpu.apply_channel(&[0, 1], &ch2).unwrap();
        cpu.apply_channel(&[0, 1], &ch2).unwrap();

        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(0)],
            vec![PauliTerm::z(0), PauliTerm::z(1)],
        ];
        let gv = gpu.pauli_expectations(&obs).unwrap();
        let cv = cpu.pauli_expectations(&obs).unwrap();
        for k in 0..obs.len() {
            assert!(
                (gv[k] - cv[k]).abs() < 1e-10,
                "ill-conditioned p={p:e} obs[{k}]: gpu={} cpu={}",
                gv[k],
                cv[k]
            );
        }
        assert!((gpu.trace() - cpu.trace()).abs() < 1e-10);
        assert!((gpu.purity() - cpu.purity()).abs() < 1e-10);
    }
}

#[test]
fn single_qubit_and_single_kraus_nonunitary_purity() {
    let Some(ctx) = ctx() else { return };
    // n = 1 edge case with non-unital amplitude damping.
    let mut c1 = Circuit::new(1, 0);
    c1.add_gate(Gate::Ry(1.1), &[0]);
    let n1 = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.25 },
        )
        .build(&c1)
        .unwrap();
    let opts = SpectralDmOptions::default();
    let mut g1 = SpectralDmState::new_with_gpu(1, opts, ctx.clone()).unwrap();
    let mut cpu1 = SpectralDmState::new(1, opts).unwrap();
    g1.evolve(&c1, Some(&n1)).unwrap();
    cpu1.evolve(&c1, Some(&n1)).unwrap();
    assert!((g1.trace() - cpu1.trace()).abs() < EPS_STATE);
    assert!((g1.purity() - cpu1.purity()).abs() < EPS_STATE);
    let rho_g = g1.export_density_matrix().unwrap();
    let rho_c = cpu1.export_density_matrix().unwrap();
    for (a, b) in rho_g.iter().zip(&rho_c) {
        assert!((a - b).norm() < EPS_STATE);
    }

    // Single non-unitary Kraus operator (m = 1) on rank > 1 breaks ket orthogonality;
    // `purity()` must still match `||Phi^H Phi||_F^2`.
    let n = 4;
    let mut g = SpectralDmState::new_with_gpu(n, opts, ctx).unwrap();
    let mut cpu = SpectralDmState::new(n, opts).unwrap();
    g.apply_gate(&Gate::H, &[0]).unwrap();
    cpu.apply_gate(&Gate::H, &[0]).unwrap();
    g.apply_channel(&[0], &NoiseChannel::Depolarizing { p: 0.2 })
        .unwrap();
    cpu.apply_channel(&[0], &NoiseChannel::Depolarizing { p: 0.2 })
        .unwrap();

    let nonunitary = [[
        [Complex64::new(0.8, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.4, 0.1)],
    ]];
    g.apply_1q_kraus(0, &nonunitary).unwrap();
    cpu.apply_1q_kraus(0, &nonunitary).unwrap();
    assert!((g.trace() - cpu.trace()).abs() < EPS_STATE);
    assert!((g.purity() - cpu.purity()).abs() < EPS_STATE);
}

#[test]
fn exhaustive_gate_variants_parity() {
    let Some(ctx) = ctx() else { return };
    let n = 5;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Id, &[0]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Y, &[2]);
    c.add_gate(Gate::Z, &[3]);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Sdg, &[1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Tdg, &[3]);
    c.add_gate(Gate::SX, &[4]);
    c.add_gate(Gate::SXdg, &[0]);
    c.add_gate(Gate::Rx(0.41), &[1]);
    c.add_gate(Gate::Ry(0.67), &[2]);
    c.add_gate(Gate::Rz(0.89), &[3]);
    c.add_gate(Gate::P(0.53), &[4]);
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::Cz, &[3, 1]);
    c.add_gate(Gate::Swap, &[4, 0]);
    c.add_gate(Gate::Rzz(0.37), &[2, 4]);
    c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.44).matrix_2x2())), &[1, 3]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData::new(Gate::Rx(0.61).matrix_2x2(), 3))),
        &[0, 1, 2, 4],
    );
    c.add_pauli_rotation(0.71, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)]);
    c.add_pauli_rotation(0.29, &[PauliTerm::z(1), PauliTerm::z(3)]);

    // 3-qubit dense unitary built from a 3q QFT matrix.
    let mut u3 = circuits::qft_circuit(3);
    u3.instructions.push(Instruction::Save {
        label: "sv".to_string(),
        spec: SaveSpec::StateVector,
        qubits: smallvec![],
    });
    let mut sv_mat = vec![Complex64::new(0.0, 0.0); 64];
    for col in 0..8 {
        let mut init = vec![Complex64::new(0.0, 0.0); 8];
        init[col] = Complex64::new(1.0, 0.0);
        let outcome = simulate(&u3)
            .backend(BackendKind::Statevector)
            .initial_state(&init)
            .seed(SEED)
            .run()
            .unwrap();
        let sv = match &outcome.saves[0].value {
            SavedValue::StateVector(v) => v,
            other => panic!("expected StateVector save, got {other:?}"),
        };
        for row in 0..8 {
            sv_mat[row * 8 + col] = sv[row];
        }
    }
    c.add_gate(Gate::unitary(sv_mat, 3).unwrap(), &[4, 1, 0]);
    c.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 3,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &[0, 1, 2],
    );
    c.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([
            (1, Complex64::from_polar(1.0, 0.3)),
            (3, Complex64::from_polar(1.0, -0.7)),
        ]))),
        &[0, 1, 3],
    );
    c.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(vec![(0, 1, 0.2), (2, 4, -0.5)]))),
        &[0, 1, 2, 4],
    );
    c.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 0,
                d0: Complex64::from_polar(1.0, 0.1),
                d1: Complex64::from_polar(1.0, -0.4),
            },
            DiagEntry::Phase2q {
                q0: 1,
                q1: 2,
                phase: Complex64::from_polar(1.0, 0.8),
            },
            DiagEntry::Parity2q {
                q0: 3,
                q1: 4,
                same: Complex64::from_polar(1.0, 0.25),
                diff: Complex64::from_polar(1.0, -0.25),
            },
        ]))),
        &[0, 1, 2, 3, 4],
    );
    c.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![
            (0, Gate::Ry(0.3).matrix_2x2()),
            (2, Gate::Rz(0.5).matrix_2x2()),
        ]))),
        &[0, 2],
    );
    c.add_gate(
        Gate::Multi2q(Box::new(Multi2qData::new(vec![(
            1,
            3,
            Gate::Rzz(0.4).matrix_4x4(),
        )]))),
        &[1, 3],
    );

    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.02 },
        )
        .build(&c)
        .unwrap();
    let opts = SpectralDmOptions {
        max_rank: 32,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: false,
    };
    let mut gpu = SpectralDmState::new_with_gpu(n, opts, ctx).unwrap();
    let mut cpu = SpectralDmState::new(n, opts).unwrap();
    gpu.evolve(&c, Some(&noise)).unwrap();
    cpu.evolve(&c, Some(&noise)).unwrap();

    let rho_g = gpu.export_density_matrix().unwrap();
    let rho_c = cpu.export_density_matrix().unwrap();
    for (i, (a, b)) in rho_g.iter().zip(&rho_c).enumerate() {
        assert!((a - b).norm() < EPS_STATE, "rho[{i}] mismatch: {a} vs {b}");
    }
}

#[test]
fn noisy_adjoint_gradient_untruncated_matches_shift_oracle() {
    let Some(ctx) = ctx() else { return };
    let n = 6;
    let mut circuit = build_noisy_hea(n, 2, SEED);
    circuit.add_gate(Gate::P(0.45), &[0]);
    circuit.add_gate(Gate::Rzz(0.31), &[1, 4]);
    circuit.add_pauli_rotation(0.52, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(5)]);
    circuit.add_reset(3);
    circuit.add_gate(Gate::Ry(0.63), &[3]);

    // Include shared parameter slots, a scale factor, a zero rate channel, non-unital damping,
    // and a single Kraus operator (m = 1) event on the tape.
    let mut noise = mixed_noise_model(&circuit, 0.02, 0.03, 0.015);
    noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::Depolarizing { p: 0.0 },
        qubits: smallvec![0],
    });
    noise.after_gate[2].push(NoiseEvent {
        channel: NoiseChannel::Custom {
            kraus: vec![Gate::Ry(0.35).matrix_2x2()],
        },
        qubits: smallvec![2],
    });

    // Build shared and scaled links across rotation gates.
    let base_params = Parameters::all_rotations(&circuit);
    let mut links: Vec<ParamLink> = base_params.links().to_vec();
    let shared_slot = base_params.num_slots();
    links.push(ParamLink {
        instruction: 0,
        slot: shared_slot,
        scale: 0.5,
        offset: 0.0,
    });
    links.push(ParamLink {
        instruction: 1,
        slot: shared_slot,
        scale: -1.5,
        offset: 0.0,
    });
    let params = Parameters::from_links(links, shared_slot + 1);

    let ham = PauliObservable::from_terms([
        (0.75, vec![]),
        (1.0, vec![PauliTerm::z(0)]),
        (-0.6, vec![PauliTerm::x(1), PauliTerm::y(3)]),
        (0.4, vec![PauliTerm::z(2), PauliTerm::z(5)]),
    ])
    .unwrap();

    let opts = SpectralDmOptions {
        max_rank: 1 << n,
        eigen_cutoff: 0.0,
        fuse_unitary_runs: false,
    };

    let gpu_out =
        run_spectral_dm_gradient_with_gpu(&circuit, Some(&noise), &ham, &params, opts, ctx.clone())
            .unwrap();
    let cpu_out = run_spectral_dm_gradient(&circuit, Some(&noise), &ham, &params, opts).unwrap();

    assert!((gpu_out.value - cpu_out.value).abs() < EPS_STATE);
    assert_eq!(gpu_out.gradient.len(), cpu_out.gradient.len());
    for (i, (&g, &c)) in gpu_out.gradient.iter().zip(&cpu_out.gradient).enumerate() {
        assert!((g - c).abs() < EPS_GRAD, "grad[{i}] gpu={g} cpu={c}");
    }

    // Pure CPTP circuit verified directly against DensityMatrixBackend central finite difference
    // over explicit single slot bindings.
    let cptp_noise = mixed_noise_model(&circuit, 0.02, 0.03, 0.015);
    let simple_params = Parameters::all_rotations(&circuit);
    let gpu_cptp = run_spectral_dm_gradient_with_gpu(
        &circuit,
        Some(&cptp_noise),
        &ham,
        &simple_params,
        opts,
        ctx.clone(),
    )
    .unwrap();

    let eval_dm_cptp = |circ: &Circuit| -> f64 {
        let non_id: Vec<Vec<PauliTerm>> = ham
            .terms()
            .iter()
            .filter(|(_, t)| !t.is_empty())
            .map(|(_, t)| t.clone())
            .collect();
        let vals =
            density_matrix_expectation_values(circ, &non_id, Some(&cptp_noise), SEED).unwrap();
        let mut total = 0.0;
        let mut vi = 0;
        for (coeff, terms) in ham.terms() {
            if terms.is_empty() {
                total += coeff;
            } else {
                total += coeff * vals[vi];
                vi += 1;
            }
        }
        total
    };
    assert!((gpu_cptp.value - eval_dm_cptp(&circuit)).abs() < EPS_STATE);

    let h = 1e-6;
    let base_vals = simple_params.values(&circuit).unwrap();
    for slot in [
        0,
        1,
        2,
        3,
        base_vals.len() - 3,
        base_vals.len() - 2,
        base_vals.len() - 1,
    ] {
        let mut plus = base_vals.clone();
        let mut minus = base_vals.clone();
        plus[slot] += h;
        minus[slot] -= h;
        let c_plus = simple_params.bind(&circuit, &plus).unwrap();
        let c_minus = simple_params.bind(&circuit, &minus).unwrap();
        let fd = (eval_dm_cptp(&c_plus) - eval_dm_cptp(&c_minus)) / (2.0 * h);
        assert!(
            (gpu_cptp.gradient[slot] - fd).abs() < 1e-7,
            "CPTP grad[{slot}] mismatch vs DM oracle: gpu={} fd={}",
            gpu_cptp.gradient[slot],
            fd
        );
    }

    // Edge cases: empty links and an identity only Hamiltonian.
    let empty_params = Parameters::new(0);
    let empty_out = run_spectral_dm_gradient_with_gpu(
        &circuit,
        Some(&cptp_noise),
        &ham,
        &empty_params,
        opts,
        ctx.clone(),
    )
    .unwrap();
    assert!(empty_out.gradient.is_empty());
    assert!((empty_out.value - gpu_cptp.value).abs() < EPS_STATE);

    let id_only = PauliObservable::from_terms([(2.5, vec![])]).unwrap();
    let id_out = run_spectral_dm_gradient_with_gpu(
        &circuit,
        Some(&cptp_noise),
        &id_only,
        &simple_params,
        opts,
        ctx,
    )
    .unwrap();
    assert!((id_out.value - 2.5 * id_out.report.trace).abs() < EPS_STATE);
    assert!(id_out.gradient.iter().all(|&g| g == 0.0));
}

#[test]
fn noisy_adjoint_gradient_truncated_14q_matches_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 14;
    let circuit = build_noisy_hea(n, 2, 0xDEAD_BEEF);
    // Asymmetric noise across qubits avoids exact eigenvalue degeneracies at the `max_rank = 16`
    // truncation boundary so GPU and CPU select the identical spectral subspace.
    let mut after_gate = vec![Vec::new(); circuit.instructions.len()];
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 1 {
                let q = targets[0];
                let scale = 1.0 + 0.09 * (q as f64) + 0.013 * (idx as f64);
                let ch = if idx % 2 == 0 {
                    NoiseChannel::Pauli {
                        px: 1.5e-4 * scale,
                        py: 2.1e-4 * scale,
                        pz: 2.9e-4 * scale,
                    }
                } else {
                    NoiseChannel::AmplitudeDamping {
                        gamma: 4.0e-4 * scale,
                    }
                };
                after_gate[idx].push(NoiseEvent {
                    channel: ch,
                    qubits: smallvec![q],
                });
            } else if targets.len() == 2 {
                let p = 8.0e-4 * (1.0 + 0.07 * (targets[0] as f64));
                after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p },
                    qubits: smallvec![targets[0], targets[1]],
                });
            }
        }
    }
    let noise = NoiseModel {
        after_gate,
        readout: Vec::new(),
    };
    let params = Parameters::all_rotations(&circuit);
    let ham = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(4), PauliTerm::y(9)]),
        (0.25, vec![PauliTerm::z(n - 1)]),
    ])
    .unwrap();
    let opts = SpectralDmOptions {
        max_rank: 16,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: false,
    };

    let gpu_out =
        run_spectral_dm_gradient_with_gpu(&circuit, Some(&noise), &ham, &params, opts, ctx)
            .unwrap();
    let cpu_out = run_spectral_dm_gradient(&circuit, Some(&noise), &ham, &params, opts).unwrap();

    assert!(gpu_out.report.discarded_trace > 0.0);
    assert!((gpu_out.value - cpu_out.value).abs() < EPS_STATE);
    assert!((gpu_out.report.discarded_trace - cpu_out.report.discarded_trace).abs() < EPS_STATE);
    for (i, (&g, &c)) in gpu_out.gradient.iter().zip(&cpu_out.gradient).enumerate() {
        assert!(
            (g - c).abs() < EPS_GRAD,
            "14q truncated grad[{i}]: gpu={g} cpu={c}"
        );
    }
}

#[test]
fn fits_spectral_dm_and_vram_limit() {
    let Some(ctx) = ctx() else { return };
    assert!(ctx.fits_spectral_dm(14, 32).unwrap());
    assert!(!ctx.fits_spectral_dm(14, 0).unwrap());
    assert!(!ctx.fits_spectral_dm(0, 4).unwrap());

    // Request a ket slab guaranteed to exceed device VRAM.
    let vram = ctx.vram_bytes().unwrap();
    let max_rank = (vram / (16 * (1usize << 24))) + 64;
    assert!(!ctx.fits_spectral_dm(24, max_rank).unwrap());
    let opts = SpectralDmOptions {
        max_rank,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: true,
    };
    let err = SpectralDmState::new_with_gpu(24, opts, ctx).err().unwrap();
    assert!(
        matches!(
            err,
            PrismError::ResourceLimit(ref rl) if rl.resource == ResourceKind::DeviceBytes
        ),
        "expected DeviceBytes ResourceLimit, got {err:?}"
    );
}

fn build_noisy_real_hea(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_angle = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        0.15 + 2.6 * u
    };
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(next_angle()), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

#[test]
fn real_symmetric_untruncated_and_promotion_parity() {
    let Some(ctx) = ctx() else { return };
    let n = 6;
    let mut circuit = build_noisy_real_hea(n, 2, SEED);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::X, &[1]);
    circuit.add_gate(Gate::Y, &[2]);
    circuit.add_gate(Gate::Z, &[3]);
    circuit.add_gate(Gate::Cz, &[1, 4]);
    circuit.add_gate(Gate::Swap, &[2, 5]);
    circuit.add_pauli_rotation(0.41, &[PauliTerm::y(0), PauliTerm::z(3)]);
    circuit.add_reset(2);
    circuit.add_gate(Gate::Ry(0.67), &[2]);
    let noise = mixed_noise_model(&circuit, 0.03, 0.04, 0.02);

    let opts = SpectralDmOptions {
        max_rank: 1 << n,
        eigen_cutoff: 0.0,
        fuse_unitary_runs: true,
    };
    let mut gpu = SpectralDmState::new_with_gpu(n, opts, ctx.clone()).unwrap();
    gpu.evolve(&circuit, Some(&noise)).unwrap();
    let mut cpu = SpectralDmState::new(n, opts).unwrap();
    cpu.evolve(&circuit, Some(&noise)).unwrap();

    assert!((gpu.trace() - cpu.trace()).abs() < EPS_STATE);
    assert!((gpu.purity() - cpu.purity()).abs() < EPS_STATE);
    let rho_g = gpu.export_density_matrix().unwrap();
    let rho_c = cpu.export_density_matrix().unwrap();
    for (i, (&g, &c)) in rho_g.iter().zip(&rho_c).enumerate() {
        assert!((g - c).norm() < EPS_STATE, "real rho[{i}]: gpu={g} cpu={c}");
    }
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::x(4)],
        vec![PauliTerm::y(0), PauliTerm::y(3)],
        vec![PauliTerm::x(1), PauliTerm::y(2)],
    ];
    let eg = gpu.pauli_expectations(&obs).unwrap();
    let ec = cpu.pauli_expectations(&obs).unwrap();
    for (k, (&gv, &cv)) in eg.iter().zip(&ec).enumerate() {
        assert!(
            (gv - cv).abs() < EPS_STATE,
            "real obs[{k}]: gpu={gv} cpu={cv}"
        );
    }

    // Mid-evolution promotion on a non-real Kraus channel and subsequent gates.
    let s = 0.5_f64.sqrt();
    let k0 = [
        [
            Complex64::new(0.8_f64.sqrt(), 0.0),
            Complex64::new(0.0, 0.0),
        ],
        [
            Complex64::new(0.0, 0.0),
            Complex64::new(0.8_f64.sqrt(), 0.0),
        ],
    ];
    let a = 0.2_f64.sqrt() * s;
    let k1 = [
        [Complex64::new(a, 0.0), Complex64::new(0.0, a)],
        [Complex64::new(0.0, a), Complex64::new(a, 0.0)],
    ];
    gpu.apply_1q_kraus(1, &[k0, k1]).unwrap();
    cpu.apply_1q_kraus(1, &[k0, k1]).unwrap();
    gpu.apply_gate(&Gate::Ry(0.31), &[1]).unwrap();
    cpu.apply_gate(&Gate::Ry(0.31), &[1]).unwrap();
    let rho_g2 = gpu.export_density_matrix().unwrap();
    let rho_c2 = cpu.export_density_matrix().unwrap();
    for (i, (&g, &c)) in rho_g2.iter().zip(&rho_c2).enumerate() {
        assert!(
            (g - c).norm() < EPS_STATE,
            "promoted rho[{i}]: gpu={g} cpu={c}"
        );
    }

    // Real-to-complex promotion on a non-real gate mid-circuit.
    let mut g3 = SpectralDmState::new_with_gpu(n, opts, ctx).unwrap();
    let mut c3 = SpectralDmState::new(n, opts).unwrap();
    g3.evolve(&circuit, Some(&noise)).unwrap();
    c3.evolve(&circuit, Some(&noise)).unwrap();
    g3.apply_gate(&Gate::Rz(0.55), &[3]).unwrap();
    c3.apply_gate(&Gate::Rz(0.55), &[3]).unwrap();
    g3.apply_gate(&Gate::Cx, &[3, 4]).unwrap();
    c3.apply_gate(&Gate::Cx, &[3, 4]).unwrap();
    let pg = g3.probabilities().unwrap();
    let pc = c3.probabilities().unwrap();
    for (i, (&a, &b)) in pg.iter().zip(&pc).enumerate() {
        assert!(
            (a - b).abs() < EPS_STATE,
            "promoted prob[{i}]: gpu={a} cpu={b}"
        );
    }
}

#[test]
fn real_symmetric_14q_ozaki_and_adjoint_gradient_match_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 14;
    let circuit = build_noisy_real_hea(n, 3, 0xDEAD_BEEF);
    let mut after_gate = vec![Vec::new(); circuit.instructions.len()];
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 1 {
                let q = targets[0];
                let scale = 1.0 + 0.09 * (q as f64) + 0.013 * (idx as f64);
                let ch = if idx % 2 == 0 {
                    NoiseChannel::Pauli {
                        px: 1.5e-4 * scale,
                        py: 2.1e-4 * scale,
                        pz: 2.9e-4 * scale,
                    }
                } else {
                    NoiseChannel::AmplitudeDamping {
                        gamma: 4.0e-4 * scale,
                    }
                };
                after_gate[idx].push(NoiseEvent {
                    channel: ch,
                    qubits: smallvec![q],
                });
            } else if targets.len() == 2 {
                let p = 8.0e-4 * (1.0 + 0.07 * (targets[0] as f64));
                after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p },
                    qubits: smallvec![targets[0], targets[1]],
                });
            }
        }
    }
    let noise = NoiseModel {
        after_gate,
        readout: Vec::new(),
    };
    let opts = SpectralDmOptions {
        max_rank: 32,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: true,
    };

    let mut gpu = SpectralDmState::new_with_gpu(n, opts, ctx.clone()).unwrap();
    gpu.evolve(&circuit, Some(&noise)).unwrap();
    let mut cpu = SpectralDmState::new(n, opts).unwrap();
    cpu.evolve(&circuit, Some(&noise)).unwrap();

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(n - 1)],
        vec![PauliTerm::x(2), PauliTerm::x(7)],
        vec![PauliTerm::y(1), PauliTerm::y(5)],
        vec![PauliTerm::x(3), PauliTerm::y(8)],
    ];
    let g_exp = gpu.pauli_expectations(&obs).unwrap();
    let c_exp = cpu.pauli_expectations(&obs).unwrap();
    for (k, (&gv, &cv)) in g_exp.iter().zip(&c_exp).enumerate() {
        assert!(
            (gv - cv).abs() < EPS_STATE,
            "14q real obs[{k}]: gpu={gv} cpu={cv}"
        );
    }
    assert!((gpu.trace() - cpu.trace()).abs() < EPS_STATE);
    assert!((gpu.purity() - cpu.purity()).abs() < EPS_STATE);
    assert!((gpu.discarded_trace() - cpu.discarded_trace()).abs() < EPS_STATE);

    // Real-symmetric noisy reverse-mode adjoint gradient on 14q (even-Y Hamiltonian).
    let grad_c = build_noisy_real_hea(n, 2, 0xDEAD_BEEF);
    let grad_noise = NoiseModel {
        after_gate: noise.after_gate[..grad_c.instructions.len()].to_vec(),
        readout: Vec::new(),
    };
    let params = Parameters::all_rotations(&grad_c);
    let real_ham = PauliObservable::from_terms([
        (0.5, vec![]),
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.4, vec![PauliTerm::x(3), PauliTerm::x(8)]),
        (0.3, vec![PauliTerm::y(2), PauliTerm::y(6)]),
    ])
    .unwrap();
    let grad_opts = SpectralDmOptions {
        max_rank: 32,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: false,
    };
    let gpu_out = run_spectral_dm_gradient_with_gpu(
        &grad_c,
        Some(&grad_noise),
        &real_ham,
        &params,
        grad_opts,
        ctx,
    )
    .unwrap();
    let cpu_out =
        run_spectral_dm_gradient(&grad_c, Some(&grad_noise), &real_ham, &params, grad_opts)
            .unwrap();
    assert!(gpu_out.report.discarded_trace > 0.0);
    assert!(
        (gpu_out.value - cpu_out.value).abs() < EPS_STATE,
        "14q real grad value: gpu={} cpu={}",
        gpu_out.value,
        cpu_out.value,
    );
    assert!(
        (gpu_out.report.discarded_trace - cpu_out.report.discarded_trace).abs() < EPS_STATE,
        "14q real grad discarded: gpu={} cpu={}",
        gpu_out.report.discarded_trace,
        cpu_out.report.discarded_trace,
    );
    for (i, (&g, &c)) in gpu_out.gradient.iter().zip(&cpu_out.gradient).enumerate() {
        assert!(
            (g - c).abs() < EPS_GRAD,
            "14q real grad[{i}]: gpu={g} cpu={c}"
        );
    }
}
