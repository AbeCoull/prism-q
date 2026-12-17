//! Exact circuit prepasses: trailing Heisenberg peeling and causal cone compaction.

pub(crate) mod cone;
pub(crate) mod peel;

#[cfg(test)]
mod tests;

use crate::circuit::noise::{NoiseChannel, NoiseModel};
use crate::circuit::{Circuit, Instruction};
use crate::pauli::PauliAxis;

/// Minimum register width for noiseless causal cone compaction and clustering.
/// Below this floor, dense statevector evolution fits in L1 cache and rewriting
/// overhead outweighs cone savings.
pub(crate) const MIN_PREPASS_QUBITS: usize = 12;

/// Minimum register width for noisy density matrix causal cone compaction within cap.
pub(crate) const MIN_NOISY_PREPASS_QUBITS: usize = 6;

pub(super) const LETTER_I: u8 = 1 << 0;
pub(super) const LETTER_Z: u8 = 1 << 1;
pub(super) const LETTER_X: u8 = 1 << 2;
pub(super) const LETTER_Y: u8 = 1 << 3;
pub(super) const LETTER_ALL: u8 = 0b1111;

#[inline]
pub(super) fn axis_bit(axis: PauliAxis) -> u8 {
    match axis {
        PauliAxis::Z => LETTER_Z,
        PauliAxis::X => LETTER_X,
        PauliAxis::Y => LETTER_Y,
    }
}

#[inline]
pub(super) fn axis_code(axis: PauliAxis) -> u8 {
    match axis {
        PauliAxis::Z => 1,
        PauliAxis::X => 2,
        PauliAxis::Y => 3,
    }
}

#[inline]
pub(super) fn code_to_axis(code: u8) -> Option<PauliAxis> {
    match code {
        0 => None,
        1 => Some(PauliAxis::Z),
        2 => Some(PauliAxis::X),
        3 => Some(PauliAxis::Y),
        _ => unreachable!("invalid Pauli code"),
    }
}

#[inline]
pub(super) fn swap_letter_bits(m: u8, a: u8, b: u8) -> u8 {
    let ba = (m >> a) & 1;
    let bb = (m >> b) & 1;
    if ba != bb { m ^ (1 << a) ^ (1 << b) } else { m }
}

/// True when `channel` is a trace-preserving memoryless channel on its declared qubits.
pub(crate) fn channel_is_cptp_memoryless(channel: &NoiseChannel) -> bool {
    match channel {
        NoiseChannel::Pauli { .. }
        | NoiseChannel::Depolarizing { .. }
        | NoiseChannel::AmplitudeDamping { .. }
        | NoiseChannel::PhaseDamping { .. }
        | NoiseChannel::ThermalRelaxation { .. }
        | NoiseChannel::TwoQubitDepolarizing { .. }
        | NoiseChannel::Custom { .. }
        | NoiseChannel::Kraus2q { .. }
        | NoiseChannel::Kraus { .. } => true,
        NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::LeakageTransport { .. }
        | NoiseChannel::QuasiStatic { .. } => false,
    }
}

pub(crate) fn noise_supports_compaction(noise: &NoiseModel) -> bool {
    noise
        .after_gate
        .iter()
        .flatten()
        .all(|ev| channel_is_cptp_memoryless(&ev.channel))
}

/// True when `circuit` contains only unitary gates, resets, and barriers (no measurements,
/// conditionals, guarded regions, or save points).
pub(crate) fn circuit_supports_compaction(circuit: &Circuit) -> bool {
    circuit.instructions.iter().all(|inst| {
        matches!(
            inst,
            Instruction::Gate { .. } | Instruction::Reset { .. } | Instruction::Barrier { .. }
        )
    })
}
