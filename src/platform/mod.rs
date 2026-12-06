//! Hardware cache sizing, parallelism cutoffs, and numerical floor constants
//! shared across gate tiling, fusion staging, CPU backends, and GPU kernels.

pub(crate) mod cache;

/// Qubit count at which dense amplitude kernels switch to Rayon; the factored
/// backend applies it per sub-state, the density matrix backend to its
/// `2n`-qubit buffer.
///
/// On a four-core i7-6700K, one thread took 9% to 65% less time than Rayon on the
/// `auto/qft_like`, `auto/random_d10` and `auto/hea_l5` rows at 14 qubits, and 56% to
/// 100% more at 16.
/// Bracketed by `auto/random_d10`, `auto/qft_like` and `auto/hea_l5` (`14` and `16` rows).
///
/// Under miri the four parallelism floors here drop so the same kernels split
/// across real worker threads at sizes the interpreter can execute; a 15-qubit
/// pass with the race detector on runs minutes per gate. `tests/determinism.rs`
/// is the miri CI target that relies on this.
#[cfg(not(miri))]
pub(crate) const PARALLEL_THRESHOLD_QUBITS: usize = 15;
#[cfg(miri)]
pub(crate) const PARALLEL_THRESHOLD_QUBITS: usize = 8;

/// Minimum elements per Rayon task in amplitude loops.
#[cfg(all(feature = "parallel", not(miri)))]
pub(crate) const MIN_PAR_ELEMS: usize = 4096;
#[cfg(all(feature = "parallel", miri))]
pub(crate) const MIN_PAR_ELEMS: usize = 64;

/// Minimum iterations per Rayon task for index-driven loops whose
/// per-iteration work is heavier than one element (MCU, batch phase).
#[cfg(all(feature = "parallel", not(miri)))]
pub(crate) const MIN_PAR_ITERS: usize = 2048;
#[cfg(all(feature = "parallel", miri))]
pub(crate) const MIN_PAR_ITERS: usize = 32;

/// Element count above which a full-buffer reduction is worth Rayon fan-out.
/// Higher than [`PARALLEL_THRESHOLD_QUBITS`] because a reduction is one
/// lightweight streaming pass, so the fan-out only pays past `2^16`.
#[cfg(all(feature = "parallel", not(miri)))]
pub(crate) const MIN_PAR_REDUCE_ELEMS: usize = 1 << 16;
#[cfg(all(feature = "parallel", miri))]
pub(crate) const MIN_PAR_REDUCE_ELEMS: usize = 1 << 8;

/// Tableau size at which stabilizer row loops parallelize.
#[cfg(feature = "parallel")]
pub(crate) const MIN_QUBITS_FOR_PAR_GATES: usize = 128;

/// Minimum anticommuting rows before a measurement's rowmul pass parallelizes.
#[cfg(feature = "parallel")]
pub(crate) const MIN_ANTI_ROWS_FOR_PAR: usize = 4;

/// Floor on an outcome probability before `1/sqrt`, so an outcome that rounds
/// to zero does not divide by zero.
pub(crate) const NORM_CLAMP_MIN: f64 = 1e-30;

/// Tolerance for treating a phase as 1+0i in diagonal and controlled-phase skips.
/// Tighter than identity detection (1e-12) because phase errors accumulate
/// multiplicatively.
pub(crate) const PHASE_IS_ONE_EPS: f64 = 1e-15;
