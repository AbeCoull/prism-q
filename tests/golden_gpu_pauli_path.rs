//! Device against host for the GPU Pauli path and budgeted SPD observable engines.
//! Compares untruncated, noisy, `n > 64`, and budgeted results against
//! `StatevectorBackend`, `DensityMatrixBackend`, and CPU `run_pauli_path_observable`.
//! A missing device fails every test unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod gpu_device;

use std::sync::Arc;

use num_complex::Complex64;
use prism_q::circuit::{Circuit, Instruction, smallvec};
use prism_q::engines::unified_pauli::run_pauli_path_observable;
use prism_q::engines::unified_pauli::{
    GPU_PAULI_PATH_MAX_QUBITS, run_pauli_path_observable_budgeted_gpu,
    run_pauli_path_observable_gpu, run_spd_observable_budgeted, run_spd_observable_budgeted_gpu,
};
use prism_q::gates::Gate;
use prism_q::gpu::GpuContext;
use prism_q::sim::noise::density_matrix_expectation_values;
use prism_q::{
    BackendKind, NoiseChannel, NoiseEvent, NoiseModel, PauliTerm, PrismError, ReadoutError,
    simulate,
};

const EPS_EXACT: f64 = 1e-12;
const SEED: u64 = 42;

fn ctx() -> Option<Arc<GpuContext>> {
    gpu_device::context()
}

fn noiseless(c: &Circuit) -> NoiseModel {
    NoiseModel {
        after_gate: vec![Vec::new(); c.instructions.len()],
        readout: Vec::new(),
    }
}

fn build_2d_kicked_ising(
    rows: usize,
    cols: usize,
    depth: usize,
    rx_angle: f64,
    rzz_angle: f64,
    p_depol: f64,
) -> (Circuit, NoiseModel) {
    let n = rows * cols;
    let mut c = Circuit::new(n, 0);
    let mut edges = Vec::new();
    for r in 0..rows {
        for col in 0..cols {
            let u = r * cols + col;
            if col + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols));
            }
        }
    }
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Rx(rx_angle), &[q]);
        }
        for &(u, v) in &edges {
            c.add_gate(Gate::Rzz(rzz_angle), &[u, v]);
        }
    }
    let mut after_gate = vec![Vec::new(); c.instructions.len()];
    if p_depol > 0.0 {
        for (idx, inst) in c.instructions.iter().enumerate() {
            if let Instruction::Gate { targets, .. } = inst {
                if targets.len() == 1 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::Depolarizing { p: p_depol },
                        qubits: smallvec![targets[0]],
                    });
                } else if targets.len() == 2 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::TwoQubitDepolarizing { p: p_depol },
                        qubits: smallvec![targets[0], targets[1]],
                    });
                }
            }
        }
    }
    (
        c,
        NoiseModel {
            after_gate,
            readout: Vec::new(),
        },
    )
}

fn build_heavy_hex_127(
    depth: usize,
    rx_angle: f64,
    rzz_angle: f64,
    p_depol: f64,
) -> (Circuit, NoiseModel) {
    let n = 127usize;
    let mut c = Circuit::new(n, 0);
    let mut edges = Vec::new();
    for q in 0..n - 1 {
        if q % 15 != 14 {
            edges.push((q, q + 1));
        }
    }
    for row in 0..7 {
        let base = row * 15;
        for col in (0..15).step_by(4) {
            let u = base + col;
            let v = u + 15;
            if v < n {
                edges.push((u, v));
            }
        }
    }
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Rx(rx_angle), &[q]);
        }
        for &(u, v) in &edges {
            c.add_gate(Gate::Rzz(rzz_angle), &[u, v]);
        }
    }
    let mut after_gate = vec![Vec::new(); c.instructions.len()];
    if p_depol > 0.0 {
        for (idx, inst) in c.instructions.iter().enumerate() {
            if let Instruction::Gate { targets, .. } = inst {
                if targets.len() == 1 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::Depolarizing { p: p_depol },
                        qubits: smallvec![targets[0]],
                    });
                } else if targets.len() == 2 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::TwoQubitDepolarizing { p: p_depol },
                        qubits: smallvec![targets[0], targets[1]],
                    });
                }
            }
        }
    }
    (
        c,
        NoiseModel {
            after_gate,
            readout: Vec::new(),
        },
    )
}

#[test]
fn untruncated_exact_parity_n64_against_statevector_and_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 10;
    let mut c = Circuit::new(n, 0);
    // Cover every Clifford plus common rotation and multi-qubit Pauli gates.
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[4]);
    c.add_gate(Gate::Z, &[5]);
    c.add_gate(Gate::SX, &[6]);
    c.add_gate(Gate::SXdg, &[7]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[4, 5]);
    c.add_gate(Gate::Swap, &[6, 7]);

    c.add_gate(Gate::Rx(0.41), &[0]);
    c.add_gate(Gate::Ry(-0.57), &[1]);
    c.add_gate(Gate::Rz(0.83), &[2]);
    c.add_gate(Gate::P(0.29), &[3]);
    c.add_gate(Gate::T, &[4]);
    c.add_gate(Gate::Tdg, &[5]);
    c.add_gate(Gate::Rzz(0.37), &[0, 4]);
    c.add_pauli_rotation(-0.22, &[PauliTerm::x(1), PauliTerm::x(6)]);
    c.add_pauli_rotation(0.19, &[PauliTerm::y(2), PauliTerm::y(8)]);
    c.add_pauli_rotation(0.31, &[PauliTerm::x(3), PauliTerm::y(5), PauliTerm::z(7)]);
    c.add_gate(Gate::cphase(0.27), &[0, 9]);
    c.add_gate(Gate::Cx, &[4, 8]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Rx(0.23), &[5]);
    c.add_gate(Gate::Rzz(-0.18), &[3, 7]);

    let noise = noiseless(&c);
    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(4), PauliTerm::y(8)],
        vec![PauliTerm::z(0), PauliTerm::x(3), PauliTerm::y(9)],
        vec![PauliTerm::z(2), PauliTerm::z(5), PauliTerm::z(7)],
    ];

    let sv_res = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();

    for (idx, obs) in observables.iter().enumerate() {
        let gpu = run_pauli_path_observable_gpu(&ctx, &c, &noise, obs, 0.0, 0).unwrap();
        let cpu = run_pauli_path_observable(&c, &noise, obs, 0.0, 0).unwrap();
        assert!(
            (gpu.mean - sv_res[idx]).abs() < EPS_EXACT,
            "obs[{idx}] GPU vs SV mismatch: gpu={} sv={}",
            gpu.mean,
            sv_res[idx]
        );
        assert!(
            (gpu.mean - cpu.mean).abs() < EPS_EXACT,
            "obs[{idx}] GPU vs CPU mismatch: gpu={} cpu={}",
            gpu.mean,
            cpu.mean
        );
        assert_eq!(gpu.total_discarded, 0.0);
        assert!(gpu.peak_terms >= 1);
    }
}

#[test]
fn untruncated_word_boundary_n128_matches_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 72;
    let mut c = Circuit::new(n, 0);
    // Straddle the 64-bit word boundary at qubits 62, 63, 64, 65.
    for &q in &[0usize, 1, 62, 63, 64, 65, 71] {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Rx(0.31 + 0.03 * (q % 7) as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[63, 64]);
    c.add_gate(Gate::SX, &[62]);
    c.add_gate(Gate::S, &[65]);
    c.add_gate(Gate::Rzz(0.45), &[63, 64]);
    c.add_pauli_rotation(-0.27, &[PauliTerm::x(0), PauliTerm::x(64)]);
    c.add_pauli_rotation(0.33, &[PauliTerm::y(63), PauliTerm::y(71)]);
    c.add_gate(Gate::Swap, &[63, 64]);
    c.add_gate(Gate::Cz, &[65, 63]);
    c.add_gate(Gate::Ry(0.52), &[63]);
    c.add_gate(Gate::Rz(-0.41), &[64]);

    let noise = noiseless(&c);
    let observables = [
        vec![PauliTerm::z(63), PauliTerm::z(64)],
        vec![PauliTerm::x(63), PauliTerm::y(64)],
        vec![PauliTerm::z(0), PauliTerm::z(63), PauliTerm::x(71)],
    ];

    for (idx, obs) in observables.iter().enumerate() {
        let gpu = run_pauli_path_observable_gpu(&ctx, &c, &noise, obs, 0.0, 0).unwrap();
        let cpu = run_pauli_path_observable(&c, &noise, obs, 0.0, 0).unwrap();
        assert!(
            (gpu.mean - cpu.mean).abs() < EPS_EXACT,
            "n128 obs[{idx}] mismatch: gpu={} cpu={}",
            gpu.mean,
            cpu.mean
        );
        assert_eq!(gpu.total_discarded, 0.0);

        let gpu_spd = run_spd_observable_budgeted_gpu(&ctx, &c, obs, 100_000).unwrap();
        assert!((gpu_spd.mean - cpu.mean).abs() < EPS_EXACT);
    }
}

#[test]
fn noisy_channels_exact_parity_against_density_matrix_and_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 7;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.35 + 0.07 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rx(0.28 + 0.05 * q as f64), &[q]);
    }
    c.add_gate(Gate::Rzz(-0.31), &[1, 4]);
    c.add_pauli_rotation(0.22, &[PauliTerm::x(2), PauliTerm::x(5)]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::Ry(-0.42), &[6]);

    let mut after_gate = vec![Vec::new(); c.instructions.len()];
    for (idx, inst) in c.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 1 {
                let q = targets[0];
                let ch = match idx % 5 {
                    0 => NoiseChannel::Depolarizing { p: 0.03 },
                    1 => NoiseChannel::Pauli {
                        px: 0.01,
                        py: 0.02,
                        pz: 0.015,
                    },
                    2 => NoiseChannel::PhaseDamping { gamma: 0.04 },
                    3 => NoiseChannel::AmplitudeDamping { gamma: 0.05 },
                    _ => NoiseChannel::ThermalRelaxation {
                        t1: 50.0,
                        t2: 40.0,
                        gate_time: 1.5,
                        excited_population: 0.12,
                    },
                };
                after_gate[idx].push(NoiseEvent {
                    channel: ch,
                    qubits: smallvec![q],
                });
            } else if targets.len() == 2 {
                after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: 0.025 },
                    qubits: smallvec![targets[0], targets[1]],
                });
            }
        }
    }
    let noise = NoiseModel {
        after_gate,
        readout: Vec::new(),
    };

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::y(3)],
        vec![PauliTerm::z(2), PauliTerm::z(4), PauliTerm::z(6)],
    ];

    let dm_vals = density_matrix_expectation_values(&c, &observables, Some(&noise), SEED).unwrap();

    for (idx, obs) in observables.iter().enumerate() {
        let gpu = run_pauli_path_observable_gpu(&ctx, &c, &noise, obs, 0.0, 0).unwrap();
        let cpu = run_pauli_path_observable(&c, &noise, obs, 0.0, 0).unwrap();
        assert!(
            (gpu.mean - dm_vals[idx]).abs() < EPS_EXACT,
            "noisy obs[{idx}] GPU vs DM mismatch: gpu={} dm={}",
            gpu.mean,
            dm_vals[idx]
        );
        assert!(
            (gpu.mean - cpu.mean).abs() < EPS_EXACT,
            "noisy obs[{idx}] GPU vs CPU mismatch: gpu={} cpu={}",
            gpu.mean,
            cpu.mean
        );
        assert_eq!(gpu.total_discarded, 0.0);
    }
}

#[test]
fn noisy_nonunital_n128_matches_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 70;
    let mut c = Circuit::new(n, 0);
    for &q in &[62usize, 63, 64, 65] {
        c.add_gate(Gate::Ry(0.47 + 0.05 * (q - 62) as f64), &[q]);
    }
    c.add_gate(Gate::Rzz(0.39), &[63, 64]);
    c.add_gate(Gate::Cx, &[62, 65]);
    c.add_gate(Gate::Rx(-0.29), &[63]);
    c.add_gate(Gate::Ry(0.31), &[64]);

    let mut after_gate = vec![Vec::new(); c.instructions.len()];
    after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.07 },
        qubits: smallvec![62],
    });
    after_gate[1].push(NoiseEvent {
        channel: NoiseChannel::ThermalRelaxation {
            t1: 45.0,
            t2: 35.0,
            gate_time: 2.0,
            excited_population: 0.15,
        },
        qubits: smallvec![63],
    });
    after_gate[2].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.06 },
        qubits: smallvec![64],
    });
    after_gate[4].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        qubits: smallvec![63, 64],
    });
    let noise = NoiseModel {
        after_gate,
        readout: Vec::new(),
    };

    let obs = [PauliTerm::z(63), PauliTerm::z(64)];
    let gpu = run_pauli_path_observable_gpu(&ctx, &c, &noise, &obs, 0.0, 0).unwrap();
    let cpu = run_pauli_path_observable(&c, &noise, &obs, 0.0, 0).unwrap();
    assert!(
        (gpu.mean - cpu.mean).abs() < EPS_EXACT,
        "noisy n128 mismatch: gpu={} cpu={}",
        gpu.mean,
        cpu.mean
    );
}

#[test]
fn budgeted_and_spd_parity_and_bounds_50q_kicked_ising() {
    let Some(ctx) = ctx() else { return };
    let (circuit, noise) = build_2d_kicked_ising(5, 10, 4, 0.35, -0.25, 0.02);
    let obs = [PauliTerm::z(22)];
    let max_terms = 4096;

    let gpu =
        run_pauli_path_observable_budgeted_gpu(&ctx, &circuit, &noise, &obs, max_terms).unwrap();
    let cpu = run_pauli_path_observable(&circuit, &noise, &obs, 1e-6, max_terms).unwrap();

    assert!(gpu.peak_terms <= max_terms);
    assert!(gpu.total_discarded >= 0.0);
    let l1_tol = gpu.total_discarded + cpu.total_discarded + 1e-11;
    assert!(
        (gpu.mean - cpu.mean).abs() <= l1_tol,
        "50q budgeted diff {} exceeded L1 bound {} (gpu={} cpu={})",
        (gpu.mean - cpu.mean).abs(),
        l1_tol,
        gpu.mean,
        cpu.mean
    );

    // Noiseless budgeted SPD entry point.
    let gpu_spd = run_spd_observable_budgeted_gpu(&ctx, &circuit, &obs, max_terms).unwrap();
    let cpu_spd = run_spd_observable_budgeted(&circuit, &obs, max_terms).unwrap();
    let spd_tol = gpu_spd.total_discarded + cpu_spd.total_discarded + 1e-11;
    assert!(gpu_spd.peak_terms <= max_terms);
    assert!(
        (gpu_spd.mean - cpu_spd.mean).abs() <= spd_tol,
        "50q SPD diff {} exceeded L1 bound {} (gpu={} cpu={})",
        (gpu_spd.mean - cpu_spd.mean).abs(),
        spd_tol,
        gpu_spd.mean,
        cpu_spd.mean
    );
}

#[test]
fn uniform_angle_tie_breaking_127q_heavy_hex() {
    let Some(ctx) = ctx() else { return };
    let (circuit, noise) = build_heavy_hex_127(4, 0.30, -0.25, 0.02);
    let obs = [PauliTerm::z(63)];
    let max_terms = 4096;

    let gpu =
        run_pauli_path_observable_budgeted_gpu(&ctx, &circuit, &noise, &obs, max_terms).unwrap();
    let cpu = run_pauli_path_observable(&circuit, &noise, &obs, 1e-6, max_terms).unwrap();

    assert!(gpu.peak_terms <= max_terms);
    let l1_tol = gpu.total_discarded + cpu.total_discarded + 1e-11;
    assert!(
        (gpu.mean - cpu.mean).abs() <= l1_tol,
        "127q budgeted diff {} exceeded L1 bound {} (gpu={} cpu={})",
        (gpu.mean - cpu.mean).abs(),
        l1_tol,
        gpu.mean,
        cpu.mean
    );
}

#[test]
fn error_paths_and_upfront_validation() {
    let Some(ctx) = ctx() else { return };

    // Empty observable returns identity expectation 1.0.
    let mut c2 = Circuit::new(2, 0);
    c2.add_gate(Gate::Rx(0.4), &[0]);
    let noiseless2 = noiseless(&c2);
    let id_res = run_pauli_path_observable_gpu(&ctx, &c2, &noiseless2, &[], 0.0, 0).unwrap();
    assert!((id_res.mean - 1.0).abs() < EPS_EXACT);
    assert_eq!(id_res.peak_terms, 1);

    // Width above GPU_PAULI_PATH_MAX_QUBITS is rejected upfront.
    let c_wide = Circuit::new(GPU_PAULI_PATH_MAX_QUBITS + 1, 0);
    let noiseless_wide = noiseless(&c_wide);
    let err =
        run_pauli_path_observable_gpu(&ctx, &c_wide, &noiseless_wide, &[PauliTerm::z(0)], 0.0, 0)
            .unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));

    // Invalid epsilon and max_terms == 0 are rejected upfront.
    let err = run_pauli_path_observable_gpu(&ctx, &c2, &noiseless2, &[PauliTerm::z(0)], -1e-4, 0)
        .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));
    let err =
        run_pauli_path_observable_gpu(&ctx, &c2, &noiseless2, &[PauliTerm::z(0)], f64::NAN, 0)
            .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));
    let err = run_pauli_path_observable_budgeted_gpu(&ctx, &c2, &noiseless2, &[PauliTerm::z(0)], 0)
        .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));
    let err = run_spd_observable_budgeted_gpu(&ctx, &c2, &[PauliTerm::z(0)], 0).unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));

    // Out-of-range observable qubit.
    let err = run_pauli_path_observable_gpu(&ctx, &c2, &noiseless2, &[PauliTerm::z(2)], 0.0, 0)
        .unwrap_err();
    assert!(matches!(err, PrismError::InvalidQubit { .. }));

    // Mid-circuit measurement is rejected; reset is supported as a non-unital channel.
    let mut c_meas = Circuit::new(2, 1);
    c_meas.add_measure(0, 0);
    let nm_meas = noiseless(&c_meas);
    let err = run_pauli_path_observable_gpu(&ctx, &c_meas, &nm_meas, &[PauliTerm::z(0)], 0.0, 0)
        .unwrap_err();
    assert!(matches!(err, PrismError::IncompatibleBackend { .. }));

    let mut c_reset = Circuit::new(2, 0);
    c_reset.add_gate(Gate::X, &[0]);
    c_reset.add_reset(0);
    let nm_reset = noiseless(&c_reset);
    let reset_gpu =
        run_pauli_path_observable_gpu(&ctx, &c_reset, &nm_reset, &[PauliTerm::z(0)], 0.0, 0)
            .unwrap();
    assert!(
        (reset_gpu.mean - 1.0).abs() < 1e-12,
        "GPU PauliPath reset should restore |0> (<Z_0> = 1.0), got {}",
        reset_gpu.mean
    );

    // Readout error is rejected.
    let mut c_ro = Circuit::new(2, 1);
    c_ro.add_gate(Gate::Rx(0.4), &[0]);
    let readout_noise = NoiseModel {
        after_gate: vec![Vec::new(); c_ro.instructions.len()],
        readout: vec![Some(ReadoutError {
            p01: 0.05,
            p10: 0.05,
        })],
    };
    let err =
        run_pauli_path_observable_gpu(&ctx, &c_ro, &readout_noise, &[PauliTerm::z(0)], 0.0, 0)
            .unwrap_err();
    assert!(matches!(err, PrismError::IncompatibleBackend { .. }));

    // Custom Kraus channel is rejected.
    let k0 = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ];
    let kraus_noise = NoiseModel {
        after_gate: vec![vec![NoiseEvent {
            channel: NoiseChannel::Custom { kraus: vec![k0] },
            qubits: smallvec![0],
        }]],
        readout: Vec::new(),
    };
    let err = run_pauli_path_observable_gpu(&ctx, &c2, &kraus_noise, &[PauliTerm::z(0)], 0.0, 0)
        .unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));
}
