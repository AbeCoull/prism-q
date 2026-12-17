//! Input validation, memory budgeting, compression records, and Kraus helpers.

use num_complex::Complex64;

use crate::backend::statevector::StatevectorBackend;
use crate::backend::{check_state_allocation, reserve_dense_output};
use crate::circuit::{Circuit, Instruction};
use crate::engines::noise::{NoiseChannel, NoiseModel};
use crate::error::{PrismError, ResourceKind, Result};
use crate::gates::Gate;
use crate::limits::{LimitKnob, ResolvedLimits, resource_limit_error};

use super::*;

/// Recorded linear compression step for reverse-mode noisy adjoint backpropagation.
pub(super) enum CompressionKind {
    OneQubit(usize),
    TwoQubit(usize, usize),
}

pub(super) struct RecordedCompression {
    pub(super) kind: CompressionKind,
    pub(super) r_in: usize,
    pub(super) r_out: usize,
    /// Column-major `(d * r_in) x (d * r_out)` effective operator matrix `C`.
    pub(super) c_mat: Vec<Complex64>,
}

pub(super) fn new_ket_with_limits(
    num_qubits: usize,
    state: Vec<Complex64>,
    limits: &ResolvedLimits,
) -> StatevectorBackend {
    let mut sv = StatevectorBackend::with_limits(0, limits);
    sv.num_qubits = num_qubits;
    sv.state = state;
    sv
}

pub(super) fn check_spectral_budget(
    num_qubits: usize,
    rank: usize,
    limits: &ResolvedLimits,
    operation: &str,
) -> Result<()> {
    check_state_allocation(
        "spectral_dm",
        num_qubits,
        limits.statevector_qubits,
        LimitKnob::StatevectorQubits,
    )?;
    let cap_q = limits.statevector_qubits.value;
    if cap_q < usize::BITS as usize {
        let cap_amps = 1u128 << cap_q;
        let required = (rank as u128).saturating_mul(1u128 << num_qubits);
        if required > cap_amps {
            return Err(resource_limit_error(
                "spectral_dm",
                operation,
                ResourceKind::Amplitudes,
                required,
                cap_amps,
                LimitKnob::StatevectorQubits,
                limits.statevector_qubits.source,
            ));
        }
    }
    Ok(())
}

pub(super) fn alloc_complex_buf(len: usize, operation: &str) -> Result<Vec<Complex64>> {
    let mut buf = Vec::new();
    reserve_dense_output(&mut buf, len, "spectral_dm", operation)?;
    buf.resize(len, ZERO);
    Ok(buf)
}

pub(super) fn ensure_complex_scratch(
    buf: &mut Vec<Complex64>,
    len: usize,
    operation: &str,
) -> Result<()> {
    if buf.len() < len {
        reserve_dense_output(buf, len - buf.len(), "spectral_dm", operation)?;
        buf.resize(len, ZERO);
    }
    Ok(())
}

pub(super) fn zero_ket_with_limits(
    num_qubits: usize,
    limits: &ResolvedLimits,
) -> Result<StatevectorBackend> {
    let state = alloc_complex_buf(1usize << num_qubits, "spectral ket")?;
    Ok(new_ket_with_limits(num_qubits, state, limits))
}

pub(super) fn validate_kraus_finite<const D: usize>(
    kraus: &[[[Complex64; D]; D]],
    label: &str,
) -> Result<()> {
    for op in kraus {
        for row in op {
            for c in row {
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(PrismError::InvalidParameter {
                        message: format!("{label} Kraus operator contains an invalid entry"),
                    });
                }
            }
        }
    }
    Ok(())
}

pub(super) fn select_retained_rank(evals: &[f64], options: SpectralDmOptions) -> (usize, f64) {
    let mut keep = 0usize;
    let mut dropped = 0.0f64;
    for (idx, &ev) in evals.iter().enumerate() {
        if idx == 0 || (keep < options.max_rank && ev > options.eigen_cutoff) {
            keep += 1;
        } else if ev > 0.0 {
            dropped += ev;
        }
    }
    (keep, dropped)
}

pub(super) fn validate_channel_targets(
    targets: &[usize],
    channel: &NoiseChannel,
    num_qubits: usize,
) -> Result<()> {
    channel.validate()?;
    if targets.len() != channel.num_qubits() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "channel expects {} targets, got {}",
                channel.num_qubits(),
                targets.len()
            ),
        });
    }
    for &q in targets {
        validate_target(q, num_qubits)?;
    }
    if targets.len() == 2 && targets[0] == targets[1] {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "two-qubit channel targets must be distinct, got ({}, {})",
                targets[0], targets[1]
            ),
        });
    }
    if matches!(
        channel,
        NoiseChannel::Leakage { .. }
            | NoiseChannel::Seepage { .. }
            | NoiseChannel::LeakageTransport { .. }
            | NoiseChannel::QuasiStatic { .. }
    ) {
        return Err(PrismError::IncompatibleBackend {
            backend: "SpectralDm".into(),
            reason: "leakage and quasi-static channels require sampled shot trajectories".into(),
        });
    }
    Ok(())
}

pub(super) fn validate_evolution_inputs(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    num_qubits: usize,
    allow_qft_block: bool,
) -> Result<()> {
    if circuit.num_qubits != num_qubits {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "circuit has {} qubits but spectral state has {num_qubits}",
                circuit.num_qubits
            ),
        });
    }
    if let Some(model) = noise {
        model.validate_for(circuit)?;
        if !model.readout.is_empty() {
            return Err(PrismError::IncompatibleBackend {
                backend: "SpectralDm".into(),
                reason: "readout error applies to sampled shots, not the mixed state".into(),
            });
        }
        for events in &model.after_gate {
            for ev in events {
                validate_channel_targets(&ev.qubits, &ev.channel, num_qubits)?;
            }
        }
    }
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                gate.validate_targets(targets, num_qubits)?;
                if !allow_qft_block && matches!(gate, Gate::QftBlock { .. }) {
                    return Err(PrismError::IncompatibleBackend {
                        backend: "SpectralDm".into(),
                        reason:
                            "adjoint gradients do not support QftBlock; expand it to primitive gates"
                                .into(),
                    });
                }
            }
            Instruction::Reset { qubit } => validate_target(*qubit, num_qubits)?,
            Instruction::Barrier { .. } => {}
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "SpectralDm".into(),
                    reason:
                        "spectral density matrix supports unitary gates, resets, and CPTP channels only"
                            .into(),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn validate_qubit_count(num_qubits: usize) -> Result<()> {
    if num_qubits == 0 || num_qubits > MAX_SPECTRAL_DM_QUBITS {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "spectral density matrix requires 1..={MAX_SPECTRAL_DM_QUBITS} qubits, got {num_qubits}"
            ),
        });
    }
    Ok(())
}

pub(super) fn validate_target(qubit: usize, num_qubits: usize) -> Result<()> {
    if qubit >= num_qubits {
        return Err(PrismError::InvalidQubit {
            index: qubit,
            register_size: num_qubits,
        });
    }
    Ok(())
}

/// Build the 16 Kraus operators of symmetric two-qubit depolarizing noise of rate `p`,
/// omitting branches with zero weight.
pub(super) fn depolarizing_2q_kraus(p: f64) -> Vec<[[Complex64; 4]; 4]> {
    let mut out = Vec::with_capacity(16);
    let c0 = (1.0 - p).max(0.0).sqrt();
    if c0 > 0.0 {
        let mut id = [[ZERO; 4]; 4];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = Complex64::new(c0, 0.0);
        }
        out.push(id);
    }
    let cp = (p / 15.0).max(0.0).sqrt();
    if cp == 0.0 {
        return out;
    }
    let paulis: [[[Complex64; 2]; 2]; 4] = [
        [[ONE, ZERO], [ZERO, ONE]],
        [[ZERO, ONE], [ONE, ZERO]],
        [
            [ZERO, Complex64::new(0.0, -1.0)],
            [Complex64::new(0.0, 1.0), ZERO],
        ],
        [[ONE, ZERO], [ZERO, Complex64::new(-1.0, 0.0)]],
    ];
    let s = Complex64::new(cp, 0.0);
    for a in 0..4 {
        for b in 0..4 {
            if a == 0 && b == 0 {
                continue;
            }
            let pa = &paulis[a];
            let pb = &paulis[b];
            let mut m = [[ZERO; 4]; 4];
            for r0 in 0..2 {
                for r1 in 0..2 {
                    for c0 in 0..2 {
                        for c1 in 0..2 {
                            m[(r0 << 1) | r1][(c0 << 1) | c1] = s * pa[r0][c0] * pb[r1][c1];
                        }
                    }
                }
            }
            out.push(m);
        }
    }
    out
}
