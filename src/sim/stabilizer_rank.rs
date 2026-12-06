//! Stabilizer rank simulation entry points for Clifford+T circuits.

pub use crate::engines::stabilizer_rank::*;
#[allow(unused_imports)]
pub(crate) use crate::engines::stabilizer_rank::{
    MAX_PROBABILITY_REGISTER_QUBITS, deferred_register_circuit, register_expectations,
    register_units_per_shot, split_work, terminal_split_work, validate_probability_circuit,
    validate_shots_circuit, would_use_fastnorm,
};

use crate::circuit::Circuit;
use crate::error::Result;
use crate::limits::ResolvedLimits;

/// Shot sampling on a Clifford+T circuit.
///
/// Samples from the coherent output distribution `|⟨x|ψ⟩|²`. The T branches
/// `T = αI + βZ` must be summed into a single amplitude before squaring;
/// sampling each branch independently as a classical mixture discards the
/// interference between branches and produces the wrong outcome distribution
/// (for example `H·T·H` would collapse to `[0.5, 0.5]` instead of
/// `[cos²(π/8), sin²(π/8)]`).
///
/// Terminal measurements of a unitary circuit are drawn from a Clifford tableau over a
/// register holding only the qubits the T gates reach, split into independent parts: a
/// part is held as one dense table of up to 26 qubits or cut in two sides of at most 20,
/// up to 64 register qubits in all. Past that split cap, circuits with up to 32 active T
/// gates fall back to Chained-Cat stabilizer decomposition with FastNorm sequential Born
/// sampling (reporting [`Exactness::Approximate`](super::Exactness::Approximate)); wider
/// circuits return `BackendUnsupported`. A circuit with mid-circuit measurements, guards
/// or resets takes the same register once its measurements move to the end, which holds
/// when every guard applies a Pauli and no gate reuses a measured qubit before a reset.
/// Otherwise its measurements are sampled by projecting coherent weighted branches and
/// contracting branch overlaps, up to 20 T gates, guarded ones included; past that it
/// returns `BackendUnsupported` before the first shot. Neither route is bound by the dense
/// statevector cap.
pub fn run_stabilizer_rank_shots(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
) -> Result<super::ShotsResult> {
    let limits = ResolvedLimits::process_default();
    limits.validate()?;
    run_stabilizer_rank_shots_with_limits(circuit, num_shots, seed, &limits)
}

pub(super) fn run_stabilizer_rank_shots_with_limits(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<super::ShotsResult> {
    let lowered = crate::engines::stabilizer_rank::lower_clifford_t_circuit(circuit)?;
    let circuit = &*lowered;
    if !circuit.has_t_gates() {
        return super::run_shots_with(
            super::BackendKind::Stabilizer,
            circuit,
            num_shots,
            seed,
            limits,
        );
    }
    crate::engines::stabilizer_rank::run_stabilizer_rank_shots_t_circuit(
        circuit, num_shots, seed, limits,
    )
}
