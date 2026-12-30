//! Full state-vector simulation backend.
//!
//! Stores the complete 2^n amplitude vector and applies gates via direct
//! index manipulation. This is the reference backend. The qubit cap is derived
//! from detected system memory at dispatch time; `PRISM_MAX_SV_QUBITS`
//! overrides it.
//!
//! # Memory layout
//!
//! State is a contiguous `Vec<Complex64>` of length 2^n, indexed by computational
//! basis state in standard binary order (qubit 0 = least significant bit).
//!
//! # Gate support
//!
//! The full gate set, including MCU, every fused or batched variant, a native
//! `Gate::QftBlock` kernel (on the CPU path for blocks starting at qubit 0, on the
//! device for any range), and native `Gate::Unitary` and `Gate::PauliRot` kernels
//! on both host and device.
//!
//! # When to prefer this backend
//!
//! - Exact amplitudes for arbitrary circuits within the memory cap.
//! - Dense entanglement, where structured backends lose their advantage.
//! - Reference results when validating other backends.
//!
//! # When NOT to use this backend
//!
//! - Qubit counts past the memory cap (dispatch picks sparse or MPS instead).
//! - Clifford-only circuits, where the stabilizer tableau is exact at any size.
//! - Non-entangling or sparse-entanglement circuits, where product or factored
//!   states are exponentially cheaper.
//!
//! # Hot-path design
//!
//! - Single-qubit gates: iterate 2^(n-1) pairs with stride 2^target.
//! - CX/CZ/SWAP: specialized routines avoid materializing a 4×4 matrix.
//! - QFT twiddle tables allocate once outside the per-amplitude loop and are
//!   bounded by cache policy.
//!
//! # Threading and SIMD
//!
//! The pair-iteration loops are embarrassingly parallel. With the `parallel`
//! feature at `PARALLEL_THRESHOLD_QUBITS` (15) and above, each kernel splits
//! across Rayon with `par_chunks_mut` / `split_at_mut`; a few hot kernels use
//! raw pointers after proving disjoint access.
//!
//! The single-qubit kernel runs through the shared `simd` module: matrix
//! entries are precomputed as broadcast pairs `[re, re]` / `[im, im]`, and
//! runtime dispatch picks AVX2+FMA (256-bit), FMA (128-bit), SSE2, or scalar.
//! Two-qubit gate and measurement loops use the SIMD bulk helpers
//! (`negate_slice`, `swap_slices`, `norm_sqr_sum`, `zero_slice`).

#[cfg(target_arch = "x86_64")]
mod gauge;
pub(crate) mod kernels;
pub(crate) mod pinned;
pub(crate) mod schedule;
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) mod sweeps;
#[cfg(test)]
mod tests;

mod backend_impl;
#[cfg(feature = "gpu")]
mod gpu_ops;
mod ops;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "gpu")]
use std::sync::Arc;

use crate::limits::ResolvedLimits;

#[cfg(feature = "gpu")]
use crate::gpu::{GpuContext, GpuState};

#[cfg(feature = "parallel")]
use super::{MIN_PAR_ELEMS, SendPtr};

/// Width from which `init` zeroes the state with the thread pool, which spreads the first
/// touch of every page of a fresh buffer: 157 ms to 63 ms at 26 qubits. At 16 qubits
/// waking the pool cost more than the fill and read +6% on a loop of fresh runs.
/// Under miri the floor and chunk drop so `tests/determinism.rs` exercises the parallel
/// zeroing path at its reduced widths.
#[cfg(all(feature = "parallel", not(miri)))]
const PARALLEL_INIT_QUBITS: usize = 20;
#[cfg(all(feature = "parallel", miri))]
const PARALLEL_INIT_QUBITS: usize = 6;

/// Amplitudes one pool task zeroes on `init`, 1 MiB.
#[cfg(all(feature = "parallel", not(miri)))]
const INIT_ZERO_CHUNK: usize = 1 << 16;
#[cfg(all(feature = "parallel", miri))]
const INIT_ZERO_CHUNK: usize = 16;

/// `pending_norm` past which a no-jump damping branch folds it into the amplitudes.
/// Each branch shrinks the `|1>` half and grows the deferred norm, so a long
/// trajectory would otherwise walk its amplitudes toward the subnormal range.
const MAX_PENDING_NORM: f64 = 1e32;

/// Partial sums for a 1q reduced density matrix: `(p0, p1, r)` over the halves of
/// one `2 * 2^qubit` block, or matching tiles of them, with `lo` holding the qubit-0
/// amplitudes.
#[inline(always)]
pub(super) fn rdm_pair_sums(lo: &[Complex64], hi: &[Complex64]) -> (f64, f64, Complex64) {
    let mut p0 = 0.0f64;
    let mut p1 = 0.0f64;
    let mut r = Complex64::new(0.0, 0.0);
    for (&a0, &a1) in lo.iter().zip(hi.iter()) {
        p0 += a0.norm_sqr();
        p1 += a1.norm_sqr();
        r += a1 * a0.conj();
    }
    (p0, p1, r)
}

/// Sum of `(p0, p1, r)` triples, the reduction [`rdm_pair_sums`] folds under.
#[inline(always)]
pub(super) fn rdm_sum_add(
    a: (f64, f64, Complex64),
    b: (f64, f64, Complex64),
) -> (f64, f64, Complex64) {
    (a.0 + b.0, a.1 + b.1, a.2 + b.2)
}

#[cfg(feature = "gpu")]
use gpu_ops::check_device_budget;

pub struct StatevectorBackend {
    pub(crate) num_qubits: usize,
    pub(crate) state: Vec<Complex64>,
    pub(crate) classical_bits: Vec<bool>,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) pending_norm: f64,
    pub(crate) batch_tables: kernels::BatchTableScratch,
    pub(crate) limits: ResolvedLimits,
    pub(crate) pinned: pinned::PinnedBasis,
    schedule: schedule::Schedule,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<GpuContext>>,
    #[cfg(feature = "gpu")]
    gpu_state: Option<GpuState>,
    #[cfg(feature = "gpu")]
    gpu_soft: bool,
    /// Classical bit of each measurement decided on the device since the last readback
    /// (`None` for a reset), while an instruction run defers its readbacks.
    #[cfg(feature = "gpu")]
    measure_defer: Option<crate::gpu::MeasureDefer>,
}

/// Kill switch for the native `QftBlock` FFT path and the QFT recognition that feeds it.
///
/// Set `PRISM_NO_QFT_BLOCK=1` (or `true`) to force textbook expansion for A/B runs.
#[inline]
fn qft_block_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !crate::env_knobs::bool_knob("PRISM_NO_QFT_BLOCK", false))
}

impl StatevectorBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            state: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            pending_norm: 1.0,
            batch_tables: kernels::BatchTableScratch::default(),
            limits: *limits,
            pinned: pinned::PinnedBasis::default(),
            schedule: schedule::Schedule::default(),
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_state: None,
            #[cfg(feature = "gpu")]
            gpu_soft: false,
            #[cfg(feature = "gpu")]
            measure_defer: None,
        }
    }
}
