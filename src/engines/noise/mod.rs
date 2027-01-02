//! Noise channels, noise models, and noisy samplers. Pauli-only models on
//! Clifford circuits compile into a [`NoisyCompiledSampler`]; general
//! channels run through the trajectory engine.

pub mod builder;
mod compiled;
mod frame;
#[cfg(feature = "gpu")]
mod gpu_cache;
mod guarded;
mod mixture;

#[cfg(test)]
use crate::circuit::noise::thermal_relaxation_rates;
pub(crate) use crate::circuit::noise::{AnalyticalPauliChannel, analytical_pauli_channel};
pub use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
pub use builder::{DriftDistribution, GateFilter, NoiseBuilder};
pub use compiled::*;
pub(crate) use frame::*;
pub(crate) use guarded::*;
pub(crate) use mixture::*;

pub(crate) use crate::engines::trajectory::run_shots_noisy_brute_with;

use std::collections::HashMap;

use crate::backend::stabilizer::StabilizerBackend;
use crate::circuit::Circuit;
use crate::engines::compiled::{
    DeferredCircuit, defer_noisy_circuit, supports_compiled_measurement_sampling,
};
use crate::engines::shots::{ShotsResult, packed_shots_to_classical_counts};
use crate::error::Result;
use crate::limits::ResolvedLimits;
use crate::metadata::{Engine, ResolvedBackend, RouteRule, RunMetadata};

/// Sample a Pauli-noisy Clifford circuit through the compiled noisy sampler or
/// the frame sampler.
///
/// A circuit with resets, mid-circuit measurements, or guarded Pauli gates is
/// first rewritten to terminal measurements: a reset moves its qubit to a fresh
/// one, a measured qubit used again copies its record onto a fresh one, and a
/// guarded Pauli becomes that Pauli controlled by the measured qubits its
/// condition reads, which holds for a single bit, a parity, or a register
/// comparison reading one measured bit. A comparison reading several measured
/// bits lands its Pauli as record flips on the shots it holds. A circuit the rewrite declines, such as
/// one guarding a gate that is not a Pauli, falls back to per-shot stabilizer
/// replay. Non-Clifford circuits take the same fallback and error on
/// the first non-Clifford gate; the public entry point routes them to the
/// trajectory engine before reaching here.
pub fn run_shots_noisy(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    crate::circuit::decline_saves(circuit, "NoisyCompiledSampler", "noisy sampling")?;
    noise.validate_for(circuit)?;
    run_validated_shots_noisy(circuit, noise, num_shots, seed)
}

/// [`run_shots_noisy`] for a model already checked by [`NoiseModel::validate_for`].
pub(crate) fn run_validated_shots_noisy(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    ResolvedLimits::process_default().validate()?;
    noise.ensure_only_pauli_channels()?;
    if !circuit.is_clifford_only() {
        let limits = ResolvedLimits::process_default();
        return run_shots_noisy_brute_with(
            |s| Box::new(StabilizerBackend::with_limits(s, &limits)),
            circuit,
            noise,
            num_shots,
            seed,
        );
    }

    if !supports_compiled_measurement_sampling(circuit) {
        if let Ok(deferred) = defer_noisy_circuit(circuit, noise) {
            return run_deferred_shots_noisy(&deferred, num_shots, seed);
        }
        let limits = ResolvedLimits::process_default();
        return run_shots_noisy_brute_with(
            |s| Box::new(StabilizerBackend::with_limits(s, &limits)),
            circuit,
            noise,
            num_shots,
            seed,
        );
    }

    if takes_compiled_sampler(circuit) {
        run_shots_noisy_compiled(circuit, noise, num_shots, seed)
    } else {
        run_shots_noisy_frame(circuit, noise, num_shots, seed)
    }
}

pub(crate) fn noisy_sampler_metadata() -> RunMetadata {
    RunMetadata::exact(ResolvedBackend::CompiledStabilizer)
        .with_engine(Engine::NoisyCompiledSampler)
        .with_reason(RouteRule::CompiledCliffordSampler)
}

/// Whether [`run_validated_shots_noisy`] takes the compiled sampler, so that
/// [`run_counts_noisy_compiled`] counts the shots it would return.
pub(crate) fn takes_compiled_sampler(circuit: &Circuit) -> bool {
    supports_compiled_measurement_sampling(circuit) && !use_frame_sampler(circuit)
}

/// Histogram of the shots [`run_shots_noisy_compiled`] would return, counted while packed.
/// `place` moves the sampler to the device that runs it.
pub(crate) fn run_counts_noisy_compiled(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
    place: impl FnOnce(NoisyCompiledSampler) -> NoisyCompiledSampler,
) -> Result<HashMap<Vec<u64>, u64>> {
    ResolvedLimits::process_default().validate()?;
    let mut sampler = place(compile_validated_noisy(circuit, noise, seed)?);
    let packed = sampler.try_sample_bulk_packed(num_shots)?;
    Ok(packed_shots_to_classical_counts(
        &packed,
        &circuit.classical_bit_order(),
        circuit.num_classical_bits,
        packed.num_measurements(),
    ))
}

/// Sample a circuit [`defer_noisy_circuit`] rewrote: its terminal form through
/// [`run_validated_shots_noisy`] when no guarded body carries an event, else through
/// [`run_shots_noisy_guarded`].
pub(crate) fn run_deferred_shots_noisy(
    deferred: &DeferredCircuit,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    ResolvedLimits::process_default().validate()?;
    if deferred.guarded.is_empty() {
        return run_validated_shots_noisy(&deferred.circuit, &deferred.noise, num_shots, seed);
    }
    run_shots_noisy_guarded(deferred, num_shots, seed)
}

#[cfg(feature = "gpu")]
pub(crate) fn run_shots_noisy_with_gpu(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
    context: std::sync::Arc<crate::gpu::GpuContext>,
) -> Result<ShotsResult> {
    ResolvedLimits::process_default().validate()?;
    noise.ensure_only_pauli_channels()?;
    if !circuit.is_clifford_only() {
        let limits = ResolvedLimits::process_default();
        return run_shots_noisy_brute_with(
            |s| Box::new(StabilizerBackend::with_limits(s, &limits)),
            circuit,
            noise,
            num_shots,
            seed,
        );
    }

    if !supports_compiled_measurement_sampling(circuit) {
        if let Ok(deferred) = defer_noisy_circuit(circuit, noise) {
            if !deferred.guarded.is_empty() {
                return run_shots_noisy_guarded(&deferred, num_shots, seed);
            }
            return run_shots_noisy_with_gpu(
                &deferred.circuit,
                &deferred.noise,
                num_shots,
                seed,
                context,
            );
        }
        let limits = ResolvedLimits::process_default();
        return run_shots_noisy_brute_with(
            |s| Box::new(StabilizerBackend::with_limits(s, &limits)),
            circuit,
            noise,
            num_shots,
            seed,
        );
    }

    if !takes_compiled_sampler(circuit) {
        return run_shots_noisy_frame(circuit, noise, num_shots, seed);
    }

    let sampler = compile_validated_noisy(circuit, noise, seed)?.with_gpu(context);
    finish_noisy_compiled_run(sampler, circuit, num_shots)
}

#[cfg(test)]
mod tests;
