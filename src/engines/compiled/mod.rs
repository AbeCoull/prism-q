//! Compiled Clifford measurement sampling: each measurement outcome is a
//! fixed reference bit XOR a parity over `rank` independent random bits, so
//! drawing shots is GF(2) linear algebra instead of circuit re-execution.

mod accumulator;
mod bts;
mod compile;
mod defer;
#[cfg(feature = "gpu")]
mod device;
mod flip_lut;
mod forward;
mod live_forward;
mod packed;
pub(crate) use crate::parity;
mod pauli;
mod propagation;
pub(crate) use crate::rng;
mod sampler;
#[cfg(test)]
mod sign_truth_table_tests;
#[cfg(test)]
mod tests;

use std::sync::OnceLock;

#[cfg(feature = "gpu")]
use crate::gpu::kernels::bts::GpuBtsCache;
use rand_chacha::ChaCha8Rng;

pub(crate) use crate::backend::word_ops::xor_words;
#[cfg(test)]
use crate::circuit::Circuit;
pub use accumulator::{
    CorrelatorAccumulator, HistogramAccumulator, MarginalsAccumulator, NullAccumulator,
    PauliExpectationAccumulator, ShotAccumulator, default_chunk_size, optimal_chunk_size,
};
pub(crate) use accumulator::{
    counts_from_chunks, for_each_chunk, marginals_from_chunks, transpose_64x64_dispatch,
};
#[cfg(test)]
use bts::BTS_BATCH_SHOTS;
#[cfg(test)]
use compile::compile_measurements_filtered;
#[cfg(feature = "gpu")]
pub use compile::run_shots_compiled_with_gpu;
pub(crate) use compile::supports_compiled_measurement_sampling;
pub use compile::{compile_detector_sampler, compile_measurements, run_shots_compiled};
use compile::{finish_sampler, incompatible, require_compilable};
pub(crate) use defer::{
    DeferredCircuit, Guard, GuardedEvent, GuardedKind, defer_clifford_t_circuit,
    defer_guarded_circuit, defer_measure_reset_circuit, defer_noisy_circuit,
};
#[cfg(feature = "gpu")]
pub use device::DevicePackedShots;
use flip_lut::FlipLut;
#[cfg(all(test, feature = "parallel"))]
use flip_lut::MIN_KEYS_FOR_PAR_MULTINOMIAL;
#[cfg(test)]
use flip_lut::{
    FlipGroups, LUT_MIN_RANK, MAX_FLIP_LUT_BYTES, MAX_RANK_FOR_RANK_SPACE, MIN_SHOTS_FOR_FLIP_LUT,
    MIN_SHOTS_PER_OUTCOME, MIN_SHOTS_PER_OUTCOME_MULTINOMIAL, shots_mostly_distinct,
};
pub(crate) use flip_lut::{LUT_GROUP_SIZE, build_xor_group_table};
pub use forward::compile_forward;
pub use packed::{PackedShots, ShotLayout};
pub(crate) use packed::{
    clear_meas_major_shot_padding, count_vec_key, count_vec_key_masked, measurement_tail_mask,
    shot_major_padding_bits_set, shot_tail_mask, xor_mask_shot_major,
};
pub use parity::ParityStats;
#[cfg(test)]
use parity::minimize_flip_row_weight;
pub(crate) use parity::{ParityBlocks, SparseParity};
pub(crate) use pauli::{PauliVec, flip_bit, get_bit, set_bit};
#[cfg(test)]
pub(crate) use propagation::propagate_backward;
pub(crate) use propagation::propagate_backward_words;
pub(crate) use propagation::{
    batch_propagate_backward, batch_propagate_backward_flat, pair_rows_mut,
};
#[cfg(test)]
use rng::{Xoshiro256PlusPlus, binomial_sample};
#[cfg(test)]
use sampler::pack_bools;

/// Sampler for a compiled Clifford measurement circuit, built by
/// [`compile_measurements`] or [`compile_forward`]. Shots XOR a random subset
/// of `rank` flip rows into fixed reference bits; deterministic per seed.
/// `try_` methods propagate GPU errors; their plain twins fall back to the
/// CPU path.
pub struct CompiledSampler {
    pub(super) flip_rows: Vec<Vec<u64>>,
    pub(super) ref_bits_packed: Vec<u64>,
    pub(super) rank: usize,
    pub(super) num_measurements: usize,
    pub(super) rng: ChaCha8Rng,
    lut: OnceLock<Option<FlipLut>>,
    /// Shot-major shots drawn so far, toward [`MIN_SHOTS_FOR_FLIP_LUT`].
    pub(super) shot_major_shots: usize,
    pub(crate) sparse: Option<SparseParity>,
    pub(crate) parity_blocks: Option<ParityBlocks>,
    #[cfg(feature = "gpu")]
    pub(super) gpu_context: Option<std::sync::Arc<crate::gpu::GpuContext>>,
    #[cfg(feature = "gpu")]
    pub(super) gpu_bts_cache: Option<GpuBtsCache>,
}

/// Compiled sampler for measurement, detector, and observable records.
pub struct CompiledDetectorSampler {
    pub(super) measurement_sampler: CompiledSampler,
    pub(super) detector_rows: Vec<Vec<usize>>,
    pub(super) observable_rows: Vec<Vec<usize>>,
    pub(super) num_measurements: usize,
}

/// Packed measurement, detector, and observable samples from one shot batch.
#[derive(Debug, Clone)]
pub struct DetectorSampleBatch {
    pub measurements: PackedShots,
    pub detectors: PackedShots,
    pub observables: PackedShots,
}
