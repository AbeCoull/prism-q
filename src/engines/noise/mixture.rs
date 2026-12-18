//! Kraus forms of the noise channels for exact density-matrix evolution.

use num_complex::Complex64;

use crate::backend::density_matrix::DensityMatrixBackend;

use super::{NoiseChannel, NoiseEvent};

fn amplitude_damping_kraus(gamma: f64) -> [[[Complex64; 2]; 2]; 2] {
    let s = (1.0 - gamma).max(0.0).sqrt();
    let g = gamma.max(0.0).sqrt();
    [
        [
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(s, 0.0)],
        ],
        [
            [Complex64::new(0.0, 0.0), Complex64::new(g, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
        ],
    ]
}

/// Kraus set of generalized amplitude damping: decay toward `|0>` at rate
/// `gamma` weighted by `1 - excited`, excitation toward `|1>` at the same rate
/// weighted by `excited`. At `excited == 0` the last two operators vanish and
/// the set is the amplitude-damping pair.
fn generalized_amplitude_damping_kraus(gamma: f64, excited: f64) -> [[[Complex64; 2]; 2]; 4] {
    let s = (1.0 - gamma).max(0.0).sqrt();
    let g = gamma.max(0.0).sqrt();
    let cold = (1.0 - excited).max(0.0).sqrt();
    let hot = excited.max(0.0).sqrt();
    let c = |re: f64| Complex64::new(re, 0.0);
    [
        [[c(cold), c(0.0)], [c(0.0), c(cold * s)]],
        [[c(0.0), c(cold * g)], [c(0.0), c(0.0)]],
        [[c(hot * s), c(0.0)], [c(0.0), c(hot)]],
        [[c(0.0), c(0.0)], [c(hot * g), c(0.0)]],
    ]
}

fn phase_damping_kraus(gamma: f64) -> [[[Complex64; 2]; 2]; 2] {
    let s = (1.0 - gamma).max(0.0).sqrt();
    let g = gamma.max(0.0).sqrt();
    [
        [
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(s, 0.0)],
        ],
        [
            [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(g, 0.0)],
        ],
    ]
}

pub(crate) use crate::circuit::noise::thermal_relaxation_rates;

/// Lower a single-qubit noise channel to its Kraus operators for exact
/// density-matrix evolution. Thermal relaxation (`t2 <= 2*t1`, zero
/// temperature) is the amplitude-damping channel composed with a pure-dephasing
/// channel chosen so populations decay as `exp(-t/t1)` and coherences as
/// `exp(-t/t2)`.
pub(crate) fn kraus_1q(channel: &NoiseChannel) -> Vec<[[Complex64; 2]; 2]> {
    let id = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ];
    let x = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    let y = [
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, -1.0)],
        [Complex64::new(0.0, 1.0), Complex64::new(0.0, 0.0)],
    ];
    let z = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
    ];
    let scale = |m: [[Complex64; 2]; 2], s: f64| {
        let s = Complex64::new(s, 0.0);
        [[m[0][0] * s, m[0][1] * s], [m[1][0] * s, m[1][1] * s]]
    };
    let pauli = |px: f64, py: f64, pz: f64| {
        let pi = (1.0 - px - py - pz).max(0.0);
        vec![
            scale(id, pi.sqrt()),
            scale(x, px.sqrt()),
            scale(y, py.sqrt()),
            scale(z, pz.sqrt()),
        ]
    };
    match channel {
        NoiseChannel::Pauli { px, py, pz } => pauli(*px, *py, *pz),
        NoiseChannel::Depolarizing { p } => pauli(p / 3.0, p / 3.0, p / 3.0),
        NoiseChannel::AmplitudeDamping { gamma } => amplitude_damping_kraus(*gamma).to_vec(),
        NoiseChannel::PhaseDamping { gamma } => phase_damping_kraus(*gamma).to_vec(),
        NoiseChannel::ThermalRelaxation {
            t1,
            t2,
            gate_time,
            excited_population,
        } => {
            let (gad, gpd) = thermal_relaxation_rates(*t1, *t2, *gate_time);
            let ad = generalized_amplitude_damping_kraus(gad, *excited_population);
            let pd = phase_damping_kraus(gpd);
            let mut out = Vec::with_capacity(8);
            for a in &ad {
                for p in &pd {
                    let k = crate::gates::mat_mul_2x2(a, p);
                    // A zero operator is a branch that never fires, and at zero
                    // temperature half the set is zero.
                    if k.iter().flatten().any(|e| e.norm_sqr() > 0.0) {
                        out.push(k);
                    }
                }
            }
            out
        }
        NoiseChannel::Custom { kraus } => kraus.clone(),
        NoiseChannel::TwoQubitDepolarizing { .. }
        | NoiseChannel::Kraus2q { .. }
        | NoiseChannel::Kraus { .. }
        | NoiseChannel::LeakageTransport { .. } => {
            unreachable!("multi-qubit channels have no single-qubit Kraus lowering")
        }
        NoiseChannel::QuasiStatic { weights, .. } if weights.is_empty() => vec![id],
        NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::QuasiStatic { .. } => {
            unreachable!("evolve_density_matrix rejects channels with per-shot memory")
        }
    }
}

/// Apply one noise event to a density-matrix backend exactly.
pub(crate) fn apply_noise_event_dm(dm: &mut DensityMatrixBackend, event: &NoiseEvent) {
    match &event.channel {
        NoiseChannel::TwoQubitDepolarizing { p } => {
            dm.apply_2q_depolarizing(event.qubits[0], event.qubits[1], *p);
        }
        NoiseChannel::Kraus2q { kraus } => {
            dm.apply_2q_kraus(event.qubits[0], event.qubits[1], kraus);
        }
        NoiseChannel::Kraus { kraus, .. } => {
            dm.apply_nq_kraus(&event.qubits, kraus)
                .expect("validated Kraus event targets are in bounds");
        }
        other => {
            let kraus = kraus_1q(other);
            dm.apply_1q_kraus(event.qubits[0], &kraus);
        }
    }
}
