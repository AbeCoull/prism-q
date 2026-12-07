//! Simulation backend trait and implementations.
//!
//! Each backend owns its state representation and applies instructions to it.
//!
//! # Backend contract
//!
//! 1. Call [`Backend::init`] before any [`Backend::apply`] calls.
//! 2. Call [`Backend::apply`] for each instruction in circuit order.
//! 3. Measurement is destructive, it collapses the state.
//! 4. Given the same circuit and RNG seed, results must be deterministic.
//!
//! # Performance requirements for implementors
//!
//! - Gate application must avoid heap allocation in the hot path.
//! - Prefer direct indexing over iterator chains for state access.
//! - Use `#[inline]` and `#[inline(always)]` on gate kernels.
//! - Document all `unsafe` blocks with safety invariants.
//!
//! # Optional methods and what declines them
//!
//! Several trait methods carry a default that reports the operation unsupported.
//! Which representations decline, and why they cannot answer:
//!
//! | Method | Declined by | Reason |
//! | --- | --- | --- |
//! | `apply_1q_matrix` | Stabilizer, FactoredStabilizer | A tableau stores a state by its stabilizer group, closed under Clifford conjugation. A general 2x2 has no image in that group, and a Kraus branch is not even unitary. |
//! | `reduced_density_matrix_1q` | Stabilizer, FactoredStabilizer | Derivable from a tableau, but the operator it feeds cannot be applied (row above), so the branch would be sampled and never used. |
//! | `export_statevector` | DensityMatrix | A mixture of pure states has no statevector. Read `DensityMatrixBackend::purity` or reduce the state instead. |
//! | `export_statevector` | FactoredStabilizer | Exports while one tableau covers every qubit; past that there is no joint tableau to expand. |
//! | `init_from_density_matrix` | Everything except DensityMatrix | The input is a dense `4^n` mixture, and every other representation holds a pure state. The density matrix takes the buffer as its own, uploading it when the mixture is device resident. |
//! | `init_from_amplitudes` | Everything except Statevector, DistributedStatevector, and DensityMatrix | The input is a dense `2^n` amplitude vector, and a tableau, a product state, or a factored register holds only the states its structure can express. MPS could decode one by sequential SVD, but the bond cap would truncate the state the caller supplied. The distributed statevector takes the full vector on every rank and keeps its own slice. |
//! | `schmidt_values` | DensityMatrix | A mixture has no Schmidt decomposition. Statevector, MPS, ProductState, Factored, Stabilizer, and FactoredStabilizer answer natively; Sparse, TensorNetwork, and DistributedStatevector answer from the smaller side's reduced density matrix, and `entanglement_entropy` follows wherever its default reads the spectrum. A stabilizer cut's spectrum is flat, so the two tableau backends build it from a rank and decline only past the dense export cap, where the `2^r` equal values no longer fit while the rank behind them still does. The factored backend declines there too: its list is the product of the spectra of the blocks the cut splits, while the entropy is their sum. |
//! | `overlap_sq` | DensityMatrix | The fidelity of two mixtures is not an inner product, and the dense route the default takes needs a statevector a mixture has none of. |
//!
//! [`Backend::reduced_density_matrix_1q`] and [`Backend::apply_1q_matrix`] are
//! two halves of one capability, sampling a non-Pauli branch and applying the
//! operator it selects, so their coverage is one set by construction. That set is
//! `BackendKind::supports_general_noise`. On the distributed statevector both are
//! collective, so its trajectories run one shot at a time, in shot order, on every
//! rank.

#[cfg(all(target_arch = "x86_64", any(kani, test)))]
pub(crate) mod avx2_model;
pub mod camps;
pub mod density_matrix;
#[cfg(feature = "distributed")]
pub mod distributed_statevector;
pub mod factored;
pub mod factored_stabilizer;
mod gemm;
#[cfg(feature = "parallel")]
pub(crate) mod hybrid;
pub(crate) use crate::limits::memory;
pub mod mpo;
pub mod mps;
#[cfg(all(target_arch = "aarch64", any(kani, test)))]
pub(crate) mod neon_model;
pub(crate) mod overlap;
pub(crate) mod pauli_eval;
pub(crate) mod probability;
pub mod product;
pub mod real_statevector;
pub(crate) mod reduced_density;
pub(crate) mod sampling;
pub(crate) mod schmidt;
pub(crate) mod simd;
pub mod sparse;
pub mod stabilizer;
pub mod statevector;
pub mod tensornetwork;
pub mod tn_bp;
pub(crate) mod word_ops;

use num_complex::Complex64;

use crate::circuit::Instruction;
use crate::error::Result;
use crate::metadata::{BondReport, Exactness, Placement, ResolvedBackend};
use crate::pauli::PauliTerm;
#[cfg(feature = "parallel")]
pub(crate) use crate::platform::{
    MIN_ANTI_ROWS_FOR_PAR, MIN_PAR_ELEMS, MIN_PAR_ITERS, MIN_PAR_REDUCE_ELEMS,
    MIN_QUBITS_FOR_PAR_GATES, PARALLEL_THRESHOLD_QUBITS,
};
pub(crate) use crate::platform::{NORM_CLAMP_MIN, PHASE_IS_ONE_EPS};

#[cfg(feature = "parallel")]
std::thread_local! {
    static SERIAL_KERNELS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is inside [`with_serial_kernels`].
#[cfg(feature = "parallel")]
#[inline(always)]
pub(crate) fn serial_kernels() -> bool {
    SERIAL_KERNELS.with(std::cell::Cell::get)
}

/// Qubit count from which statevector kernels split across workers on this thread:
/// [`PARALLEL_THRESHOLD_QUBITS`], or never inside [`with_serial_kernels`].
#[cfg(feature = "parallel")]
#[inline(always)]
pub(crate) fn kernel_parallel_qubits() -> usize {
    if serial_kernels() {
        usize::BITS as usize - 1
    } else {
        PARALLEL_THRESHOLD_QUBITS
    }
}

/// Run `f` with this thread's statevector and stabilizer kernels serial, for a task
/// that already holds one worker of a split run: a kernel join inside it could
/// otherwise steal another task onto this worker's stack.
#[cfg(feature = "parallel")]
pub(crate) fn with_serial_kernels<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SERIAL_KERNELS.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(SERIAL_KERNELS.with(|cell| cell.replace(true)));
    f()
}

/// `with_min_len` value giving each Rayon task at least [`MIN_PAR_ELEMS`]
/// elements when the parallel iterator yields chunks of `chunk_size`.
#[cfg(feature = "parallel")]
#[inline(always)]
pub(crate) fn chunk_min_len(chunk_size: usize) -> usize {
    (MIN_PAR_ELEMS / chunk_size).max(1)
}

/// Insert a zero bit at `bit_pos`, shifting all higher bits left by one.
///
/// Maps a compact iteration index to a state-vector index with a gap at
/// `bit_pos`. Chaining multiple calls (in ascending `bit_pos` order) creates
/// gaps at all controlled-gate qubit positions.
#[inline(always)]
pub(crate) fn insert_zero_bit(val: usize, bit_pos: usize) -> usize {
    let lo = val & ((1 << bit_pos) - 1);
    let hi = val >> bit_pos;
    (hi << (bit_pos + 1)) | lo
}

/// Wrapper to send a raw pointer across Rayon threads.
///
/// Callers must partition the state so each thread touches disjoint elements.
/// The mask-based index bijection establishes that for controlled-gate kernels.
#[cfg(feature = "parallel")]
#[derive(Copy, Clone)]
pub(crate) struct SendPtr(pub(crate) *mut Complex64);

#[cfg(feature = "parallel")]
// SAFETY: SendPtr is only used by kernels that partition the state into
// disjoint mutable indices before entering Rayon work.
unsafe impl Send for SendPtr {}
#[cfg(feature = "parallel")]
// SAFETY: Sharing the pointer wrapper is sound because mutation happens only
// through disjoint indices established by each caller's index bijection.
unsafe impl Sync for SendPtr {}

#[cfg(feature = "parallel")]
impl SendPtr {
    #[inline(always)]
    pub(crate) unsafe fn load(self, idx: usize) -> Complex64 {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { *self.0.add(idx) }
    }

    #[inline(always)]
    pub(crate) unsafe fn store(self, idx: usize, val: Complex64) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            *self.0.add(idx) = val;
        }
    }

    #[inline(always)]
    pub(crate) fn as_f64_ptr(self) -> *mut f64 {
        self.0 as *mut f64
    }

    #[inline(always)]
    pub(crate) fn as_complex_ptr(self) -> *mut Complex64 {
        self.0
    }
}

/// Raw pointer into a buffer that Rayon tasks write at disjoint elements.
///
/// Methods take `self` so a closure captures the whole wrapper, as with [`SendPtr`]. Each
/// caller states at its `unsafe` site why no two tasks reach the same element.
#[cfg(feature = "parallel")]
pub(crate) struct SendMutPtr<T>(pub(crate) *mut T);

#[cfg(feature = "parallel")]
impl<T> Clone for SendMutPtr<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "parallel")]
impl<T> Copy for SendMutPtr<T> {}

#[cfg(feature = "parallel")]
// SAFETY: every task writes through the pointer only at elements no other task
// touches, as each construction site states, and `T: Send` lets the values cross
// threads.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
#[cfg(feature = "parallel")]
// SAFETY: sharing the wrapper only copies the pointer; writes stay at the disjoint
// elements each construction site establishes.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

#[cfg(feature = "parallel")]
impl<T> SendMutPtr<T> {
    #[inline(always)]
    pub(crate) fn ptr(self) -> *mut T {
        self.0
    }

    /// Write `val` at element `idx`.
    ///
    /// # Safety
    ///
    /// `idx` must be in bounds, and no other thread may access that element concurrently.
    #[inline(always)]
    pub(crate) unsafe fn store(self, idx: usize, val: T) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            *self.0.add(idx) = val;
        }
    }
}

/// `sum |a|^2` over a dense amplitude buffer, SIMD per chunk and parallel above
/// [`MIN_PAR_REDUCE_ELEMS`].
pub(crate) fn state_norm_sqr(state: &[Complex64]) -> f64 {
    #[cfg(feature = "parallel")]
    if state.len() >= MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        return state
            .par_chunks(MIN_PAR_ELEMS)
            .map(simd::norm_sqr_sum)
            .sum();
    }
    simd::norm_sqr_sum(state)
}

#[cfg(test)]
mod norm_tests {
    use super::state_norm_sqr;
    use num_complex::Complex64;

    // Both sides of the reduction's parallel threshold against a scalar sum.
    #[test]
    fn state_norm_sqr_matches_scalar_sum_across_the_parallel_threshold() {
        for len in [1usize, 3, 4096, (1 << 16) - 1, 1 << 16, (1 << 17) + 5] {
            let state: Vec<Complex64> = (0..len)
                .map(|i| Complex64::new(0.001 * i as f64 - 0.5, 0.002 * i as f64 + 0.25))
                .collect();
            let scalar: f64 = state.iter().map(Complex64::norm_sqr).sum();
            let got = state_norm_sqr(&state);
            assert!(
                (got - scalar).abs() <= 1e-9 * scalar.max(1.0),
                "len {len}: expected {scalar}, got {got}"
            );
        }
    }
}

/// Tolerance on `| ||psi||^2 - 1 |` for a caller-supplied start state.
pub(crate) const INITIAL_STATE_NORM_EPS: f64 = 1e-9;

/// Reject a start state that is not a normalized amplitude vector over a whole
/// number of qubits.
///
/// An unnormalized vector is rejected rather than rescaled: the dense backends
/// carry a deferred normalization factor that a start state resets to 1, so
/// rescaling here would hide the caller's error inside that factor. Finiteness
/// is checked first, since a NaN amplitude makes the norm comparison itself
/// false.
pub(crate) fn validate_initial_amplitudes(amplitudes: &[Complex64]) -> Result<()> {
    let dim = amplitudes.len();
    if !dim.is_power_of_two() || dim < 2 {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!("start state length must be a power of 2 and >= 2, got {dim}"),
        });
    }
    if amplitudes
        .iter()
        .any(|a| !a.re.is_finite() || !a.im.is_finite())
    {
        return Err(crate::error::PrismError::InvalidParameter {
            message: "start state has a non-finite amplitude".to_string(),
        });
    }
    let norm_sqr = state_norm_sqr(amplitudes);
    if (norm_sqr - 1.0).abs() > INITIAL_STATE_NORM_EPS {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "start state must be normalized, squared norm is {norm_sqr}; scale the \
                 amplitudes by 1/sqrt of it"
            ),
        });
    }
    Ok(())
}

/// Tolerance on `|rho[i][j] - conj(rho[j][i])|` for a caller-supplied mixture,
/// scaled by the larger of the two magnitudes when that exceeds 1.
pub(crate) const INITIAL_MIXTURE_HERMITIAN_EPS: f64 = 1e-12;

/// Reject a start mixture that is not a Hermitian, unit-trace `4^n` buffer in
/// the density-matrix layout, returning `n` otherwise.
///
/// Positive semidefiniteness is not checked: it needs an eigendecomposition
/// the backend does not carry, and a mixture with a negative eigenvalue
/// evolves without complaint, so that check stays with the caller.
pub(crate) fn validate_initial_density_matrix(rho: &[Complex64]) -> Result<usize> {
    let len = rho.len();
    let exponent = len.trailing_zeros();
    if !len.is_power_of_two() || len < 4 || !exponent.is_multiple_of(2) {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "start density matrix length must be 4^n for n >= 1 qubits, got {len}"
            ),
        });
    }
    if rho.iter().any(|a| !a.re.is_finite() || !a.im.is_finite()) {
        return Err(crate::error::PrismError::InvalidParameter {
            message: "start density matrix has a non-finite entry".to_string(),
        });
    }
    let num_qubits = (exponent / 2) as usize;
    let dim = 1usize << num_qubits;
    for r in 0..dim {
        for c in r..dim {
            let upper = rho[r * dim + c];
            let lower = rho[c * dim + r];
            let scale = upper.norm().max(lower.norm()).max(1.0);
            if (upper - lower.conj()).norm() > INITIAL_MIXTURE_HERMITIAN_EPS * scale {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!(
                        "start density matrix is not Hermitian: entry ({r}, {c}) is {upper} \
                         but entry ({c}, {r}) conjugates to {}",
                        lower.conj()
                    ),
                });
            }
        }
    }
    let trace: f64 = (0..dim).map(|r| rho[r * dim + r].re).sum();
    if (trace - 1.0).abs() > INITIAL_STATE_NORM_EPS {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "start density matrix must have unit trace, trace is {trace}; scale the \
                 entries by 1/trace"
            ),
        });
    }
    Ok(num_qubits)
}

pub(crate) use memory::{
    check_state_allocation, dense_probability_len, dense_statevector_len, reserve_dense_output,
    stabilizer_cluster_error, statevector_probability_len, tensor_peak_error,
    tensor_probability_len, workspace_allocation_error,
};

/// Expand the gate forms `backend` has no native kernel for, `QftBlock` and
/// `PauliRot`, or on a backend with the `QftBlock` kernel fold expanded QFTs into
/// blocks. The stream stays borrowed when nothing changes.
pub(crate) fn expand_for_backend<'c>(
    backend: &dyn Backend,
    circuit: &'c crate::circuit::Circuit,
) -> std::borrow::Cow<'c, crate::circuit::Circuit> {
    use std::borrow::Cow;
    let expanded = if backend.supports_qft_block() {
        crate::circuit::recognize_qft_blocks(circuit)
    } else {
        crate::circuit::expand_qft_blocks(circuit)
    };
    if backend.supports_pauli_rotation() {
        return expanded;
    }
    match expanded {
        Cow::Borrowed(borrowed) => crate::circuit::expand_pauli_rotations(borrowed),
        Cow::Owned(owned) => {
            let rotations = crate::circuit::expand_pauli_rotations(&owned);
            if let Cow::Owned(expanded_rotations) = rotations {
                return Cow::Owned(expanded_rotations);
            }
            Cow::Owned(owned)
        }
    }
}

/// Fuse `circuit` against what `backend` accepts and how wide a buffer it
/// sweeps, the backend facts the pass pipeline is gated on.
pub(crate) fn fuse_for_backend<'a>(
    backend: &dyn Backend,
    circuit: &'a crate::circuit::Circuit,
) -> std::borrow::Cow<'a, crate::circuit::Circuit> {
    crate::circuit::fusion::fuse_circuit_for_backend(
        circuit,
        backend.supports_fused_gates(),
        backend.fusion_state_qubits(circuit.num_qubits),
        backend.fusion_profile(circuit.num_qubits),
        backend.uses_statevector_batching(),
    )
}

pub(crate) fn backend_metadata(backend: &dyn Backend) -> crate::metadata::RunMetadata {
    let mut metadata = crate::metadata::RunMetadata::new(
        backend.resolved(),
        backend.exactness(),
        backend.placement(),
    );
    metadata.bond = backend.bond_report();
    metadata
}

/// Whether independent runs of a `width`-qubit state on `family` should
/// split across Rayon workers: only below the width where that family's own
/// kernels go parallel, since each worker holds a state and a shot task nested
/// inside kernel joins can pile stolen frames onto one worker stack.
///
/// A tableau parallelizes its row loops only from `MIN_QUBITS_FOR_PAR_GATES`
/// qubits, and a product state parallelizes no gate, measurement or reset. A
/// density matrix counts at twice its width.
#[cfg(feature = "parallel")]
pub(crate) fn state_splits_across_workers(
    family: crate::metadata::ResolvedBackend,
    width: usize,
) -> bool {
    match family {
        crate::metadata::ResolvedBackend::Stabilizer
        | crate::metadata::ResolvedBackend::FactoredStabilizer => width < MIN_QUBITS_FOR_PAR_GATES,
        crate::metadata::ResolvedBackend::ProductState => true,
        crate::metadata::ResolvedBackend::DensityMatrix => 2 * width < PARALLEL_THRESHOLD_QUBITS,
        _ => width < PARALLEL_THRESHOLD_QUBITS,
    }
}

/// Whether `phase` equals `1+0i` within [`PHASE_IS_ONE_EPS`].
#[inline(always)]
pub(crate) fn is_phase_one(phase: Complex64) -> bool {
    (phase.re - 1.0).abs() < PHASE_IS_ONE_EPS && phase.im.abs() < PHASE_IS_ONE_EPS
}

/// Renormalization factor `1/sqrt(P(outcome))` after measurement collapse,
/// with the probability clamped to [`NORM_CLAMP_MIN`].
#[inline(always)]
pub(crate) fn measurement_inv_norm(outcome: bool, prob_one: f64) -> f64 {
    let prob_outcome = if outcome { prob_one } else { 1.0 - prob_one };
    1.0 / prob_outcome.clamp(NORM_CLAMP_MIN, 1.0).sqrt()
}

#[inline(always)]
/// A save point reached a backend, which means the runner did not split the
/// instruction stream at it.
///
/// Saves are serviced between segments by `sim`, using the backend's own export
/// methods, so no backend implements one. A route that cannot split (a compiled
/// sampler, a Pauli-propagation engine) declines the circuit before it runs, and
/// this is the message if one ever slips past that check.
pub(crate) fn save_not_applied(backend: &str, label: &str) -> crate::error::PrismError {
    crate::error::PrismError::IncompatibleBackend {
        backend: backend.to_string(),
        reason: format!(
            "save point `{label}` reached the backend; saves are recorded between              instruction segments, so this route does not support them"
        ),
    }
}

pub(crate) fn init_classical_bits(bits: &mut Vec<bool>, num: usize) {
    if bits.len() == num {
        bits.fill(false);
    } else {
        *bits = vec![false; num];
    }
}

/// Size the global Rayon pool to all logical cores unless `RAYON_NUM_THREADS` is
/// set. Hyperthreads hide memory latency once the state leaves L3: logical cores
/// measured 17% faster at 24 qubits.
///
/// Does nothing when the caller already runs inside a Rayon pool, as under
/// [`ThreadPool::install`](crate::ThreadPool::install). The `Once` is not
/// consumed on that path, so a later call from outside a pool still installs
/// the global pool. Otherwise only the first call takes effect.
#[cfg(feature = "parallel")]
pub(crate) fn init_thread_pool() {
    if rayon::current_thread_index().is_some() {
        return;
    }

    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        if std::env::var("RAYON_NUM_THREADS").is_err() {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()
                .ok();
        }
    });
}

#[cfg(all(test, feature = "parallel"))]
mod thread_pool_tests {
    // The global pool is process state, so this is the only case in the lib
    // test binary that may configure it. The scoped half lives in
    // `tests/thread_pool.rs`.
    #[test]
    fn init_thread_pool_sizes_the_global_pool() {
        let expected: usize = match std::env::var("RAYON_NUM_THREADS") {
            Ok(requested) => requested.parse().expect("RAYON_NUM_THREADS is a count"),
            Err(_) => std::thread::available_parallelism().map_or(1, |n| n.get()),
        };

        super::init_thread_pool();

        assert_eq!(rayon::current_num_threads(), expected);
    }
}

/// Buffer width for [`sorted_mcu_qubits`]. A dense state indexes amplitudes with a
/// `usize` shift, so it never holds more than 63 qubits and an `Mcu` on one never
/// names more than that many.
pub(crate) const MCU_QUBIT_BUF: usize = 64;

/// Write `controls` plus `target` into `buf` sorted ascending, returning the count.
#[inline(always)]
pub(crate) fn sorted_mcu_qubits(
    controls: &[usize],
    target: usize,
    buf: &mut [usize; MCU_QUBIT_BUF],
) -> usize {
    let n = controls.len() + 1;
    buf[..controls.len()].copy_from_slice(controls);
    buf[controls.len()] = target;
    buf[..n].sort_unstable();
    n
}

/// Packed measurement outcomes produced by [`Backend::sample_basis_states`].
///
/// Holds `num_qubits.div_ceil(64)` words per shot; bit `q % 64` of word
/// `q / 64` carries the outcome for qubit `q`. Packed rather than one index
/// per shot because MPS and the factored backend run past 64 qubits, which is
/// the regime the native samplers exist for.
#[derive(Debug, Clone)]
pub struct BasisSamples {
    /// Outcome words for all shots, `words_per_shot` consecutive words each.
    words: Vec<u64>,
    /// Words per shot, `num_qubits.div_ceil(64)` with a minimum of 1.
    words_per_shot: usize,
}

impl BasisSamples {
    pub(crate) fn new(num_shots: usize, num_qubits: usize) -> Self {
        let words_per_shot = num_qubits.div_ceil(64).max(1);
        Self {
            words: vec![0u64; num_shots * words_per_shot],
            words_per_shot,
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, shot: usize, qubit: usize) {
        self.words[shot * self.words_per_shot + qubit / 64] |= 1u64 << (qubit % 64);
    }

    /// Record a whole shot from a basis-state index, for backends that key
    /// their state by one. A `usize` index never spans more than one word.
    #[inline(always)]
    pub(crate) fn set_index(&mut self, shot: usize, index: usize) {
        self.words[shot * self.words_per_shot] = index as u64;
    }

    pub fn num_shots(&self) -> usize {
        self.words.len() / self.words_per_shot
    }

    /// Word storage, [`Self::words_per_shot`] consecutive words per shot, so a
    /// sampler filling shots in parallel can split it into disjoint chunks.
    pub(crate) fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    pub(crate) fn words_per_shot(&self) -> usize {
        self.words_per_shot
    }

    /// Measured outcome for `qubit` in `shot`, `true` for |1⟩.
    #[inline(always)]
    pub fn bit(&self, shot: usize, qubit: usize) -> bool {
        let word = self.words[shot * self.words_per_shot + qubit / 64];
        (word >> (qubit % 64)) & 1 == 1
    }

    /// Unpack qubits `0..num_bits` of every shot, one set bit at a time rather
    /// than one [`Self::bit`] call per qubit. Only correct when classical bit
    /// `i` carries qubit `i`; callers test that before choosing this path.
    pub(crate) fn to_shots(&self, num_bits: usize) -> Vec<Vec<bool>> {
        let mut shots = vec![vec![false; num_bits]; self.num_shots()];
        let live_words = num_bits.div_ceil(64).min(self.words_per_shot);
        // Only the word straddling `num_bits` is masked, which is not
        // necessarily the last live one: a register narrower than the classical
        // register runs out of words first, and every word it does hold is
        // wholly in range.
        let straddling_word = num_bits / 64;
        let tail = num_bits % 64;
        for (s, shot) in shots.iter_mut().enumerate() {
            let row = &self.words[s * self.words_per_shot..(s + 1) * self.words_per_shot];
            for (w, &word) in row[..live_words].iter().enumerate() {
                let mut bits = word;
                if tail != 0 && w == straddling_word {
                    bits &= (1u64 << tail) - 1;
                }
                let base = w * 64;
                while bits != 0 {
                    shot[base + bits.trailing_zeros() as usize] = true;
                    bits &= bits - 1;
                }
            }
        }
        shots
    }
}

pub(crate) mod sealed {
    pub trait Sealed {
        /// Caps the backend was built under.
        fn limits(&self) -> crate::limits::ResolvedLimits;

        /// Apply the no-jump branch of amplitude or phase damping at rate `gamma`,
        /// `diag(1, keep) / sqrt(1 - gamma p1)` with `keep = sqrt(1 - gamma) > 0`, to
        /// `qubit` in the pass that reads its `p1`, and return that `p1`. A branch norm
        /// `1 - gamma p1` at or below the trajectory's `JUMP_EPSILON` leaves the state
        /// as it was. `None`, with the state untouched, where no deferred norm can take
        /// the normalization.
        fn damp_no_jump(&mut self, _qubit: usize, _gamma: f64, _keep: f64) -> Option<f64> {
            None
        }

        /// Read P(1) while preparing the site for the damping branch's matrix.
        fn damping_probability(&mut self, _qubit: usize) -> Option<crate::error::Result<f64>> {
            None
        }

        /// Delimit a lookahead window starting at `start` in `instructions`,
        /// preparing layout relabeling upfront, and return its exclusive end
        /// index. Default returns `instructions.len()`.
        fn prepare_window(
            &mut self,
            instructions: &[crate::circuit::Instruction],
            _start: usize,
        ) -> usize {
            instructions.len()
        }

        /// Move `qubit` into a local position before a one-qubit Kraus read so
        /// the reduced density matrix read and branch apply share one exchange.
        fn prepare_kraus_1q(&mut self, _qubit: usize) {}

        /// Apply amplitude damping (`jump_moves_population`) or phase damping from the
        /// draw `r` with the branch chosen on the device, bit for bit as the trajectory
        /// chooses it on the host from the same reduction, so nothing is read back.
        /// `None`, with the state untouched, where the backend cannot.
        fn damp_on_device(
            &mut self,
            _qubit: usize,
            _gamma: f64,
            _keep: f64,
            _jump_moves_population: bool,
            _r: f64,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// [`Self::damp_on_device`] for thermal relaxation's five branches.
        fn thermal_on_device(
            &mut self,
            _qubit: usize,
            _branches: &crate::circuit::noise::ThermalBranches,
            _r: f64,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// [`Self::damp_on_device`] for a one-qubit Kraus channel, drawing the branch
        /// from `rng` only once accepted.
        fn kraus_on_device(
            &mut self,
            _qubit: usize,
            _kraus: &[crate::circuit::noise::Kraus1q],
            _rng: &mut rand_chacha::ChaCha8Rng,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// Leave the outcomes of measurements and resets on the device until the next
        /// [`Self::sync_deferred_measurements`], at most `capacity` of them between two
        /// syncs. Classical bits and the norm go stale meanwhile, so every read of either
        /// syncs first. A no-op where the backend decides each measurement on the host,
        /// or with a deferral already open.
        fn begin_deferred_measurements(&mut self, _capacity: usize) -> crate::error::Result<()> {
            Ok(())
        }

        /// Read back the deferred outcomes, leaving the deferral open.
        fn sync_deferred_measurements(&mut self) -> crate::error::Result<()> {
            Ok(())
        }

        /// Read back the deferred outcomes and close the deferral.
        fn end_deferred_measurements(&mut self) -> crate::error::Result<()> {
            Ok(())
        }

        /// Concrete MPS handle for trajectory loops that batch single-qubit
        /// layers and center-local projective jumps.
        fn as_mps_mut(&mut self) -> Option<&mut crate::backend::mps::MpsBackend> {
            None
        }

        /// Unravel a single-qubit Pauli channel with per-axis rates `(px, py, pz)`
        /// using a backend-specific Kraus decomposition, or return `None` for the
        /// standard unitary Pauli draw.
        fn depolarizing_1q_trajectory(
            &mut self,
            _qubit: usize,
            _px: f64,
            _py: f64,
            _pz: f64,
            _rng: &mut rand_chacha::ChaCha8Rng,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// Unravel a symmetric two-qubit depolarizing channel of total rate `p`
        /// using a backend-specific Kraus decomposition, or return `None` for the
        /// standard unitary 15-Pauli draw.
        fn depolarizing_2q_trajectory(
            &mut self,
            _q0: usize,
            _q1: usize,
            _p: f64,
            _rng: &mut rand_chacha::ChaCha8Rng,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// Whether host statevector batching and cache staging run after gate
        /// fusion. Backends that unpack batched payloads into individual
        /// operations disable this so their fused stream stays independent of
        /// host cache geometry and core count.
        fn uses_statevector_batching(&self) -> bool {
            true
        }

        /// Reset this backend's shot RNG to `seed` for buffer reuse across trajectory shots.
        ///
        /// Returns `true` when in-place reuse is supported; `false` instructs the caller to
        /// construct a fresh backend for the shot.
        fn reseed_for_shot(&mut self, _seed: u64) -> bool {
            false
        }
    }
}

/// Trait that all simulation backends must implement.
///
/// Sealed: only the crate's own backends implement it, so a method can be added
/// without a breaking release. Every method stays callable from outside.
pub trait Backend: sealed::Sealed {
    /// Backend name used in error messages and benchmark labels.
    fn name(&self) -> &'static str;

    /// Which engine this is, for the provenance attached to every result. The
    /// default names the backend by its [`Backend::name`].
    fn resolved(&self) -> ResolvedBackend {
        ResolvedBackend::Other(self.name())
    }

    /// Whether this representation can discard state weight, and how much it
    /// discarded on the run just executed. Called once per run, after the
    /// circuit has been applied; the default reports an exact representation.
    fn exactness(&self) -> Exactness {
        Exactness::Exact
    }

    /// Where the state lived during the run. The default reports the host; the
    /// statevector and the density matrix report a device when their buffer sits
    /// on one under the `gpu` feature.
    fn placement(&self) -> Placement {
        Placement::Host
    }

    /// Peak bond dimension the run kept against its cap, for a representation
    /// that has one. Called once per run, after the circuit has been applied;
    /// the default reports none.
    fn bond_report(&self) -> Option<BondReport> {
        None
    }

    /// Reset to |0...0⟩ with all classical bits cleared.
    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()>;

    /// Whether [`Backend::init_from_amplitudes`] can start this backend from a
    /// caller-supplied state.
    fn supports_initial_state(&self) -> bool {
        false
    }

    /// Initialize from a dense amplitude vector instead of |0...0⟩.
    ///
    /// `amplitudes` is indexed like [`Backend::export_statevector`] output, qubit
    /// 0 in the least significant bit, and its length sets the register width.
    /// Implementors validate it through `validate_initial_amplitudes`, so a
    /// length that is not a power of two, a non-finite amplitude, or a squared
    /// norm off unity returns `InvalidParameter` rather than starting a run on a
    /// state that is not a state. The default reports that the representation
    /// cannot hold an arbitrary one; see the module docs for what declines it.
    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let _ = (amplitudes, num_classical_bits);
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "initialization from a caller-supplied state".to_string(),
        })
    }

    /// Whether [`Backend::init_from_density_matrix`] can start this backend
    /// from a caller-supplied mixture.
    fn supports_initial_density_matrix(&self) -> bool {
        false
    }

    /// Initialize from a dense density matrix instead of |0...0⟩.
    ///
    /// `rho` is laid out like
    /// [`DensityMatrixBackend::density_matrix`](density_matrix::DensityMatrixBackend::density_matrix)
    /// output, row-major `2^n x 2^n` with qubit 0 in the least significant bit
    /// of both indices, and its length sets the register width. Implementors
    /// validate it through `validate_initial_density_matrix`, so a length that
    /// is not `4^n`, a non-finite entry, an entry pair off Hermitian by more
    /// than 1e-12, or a trace off unity by more than 1e-9 returns
    /// `InvalidParameter` naming the check. Positive semidefiniteness is not
    /// checked. The default reports that the representation holds only pure
    /// states; see the module docs for what declines it.
    fn init_from_density_matrix(
        &mut self,
        rho: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let _ = (rho, num_classical_bits);
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "initialization from a caller-supplied density matrix".to_string(),
        })
    }

    /// Apply a single instruction to the current state.
    ///
    /// Instructions arrive in circuit order. Backends may assume:
    /// - Qubit indices are valid (checked during circuit construction).
    /// - Gate arity matches target count.
    fn apply(&mut self, instruction: &Instruction) -> Result<()>;

    /// Classical bits by index, `true` for a measured |1⟩.
    fn classical_results(&self) -> &[bool];

    /// Set classical bit `bit`, as a dynamic program's classical write does.
    /// `bit` is in range, checked when the program was built.
    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()>;

    /// Probability of each basis state, length `2^n`. A backend that cannot
    /// expand its state returns `BackendUnsupported`.
    fn probabilities(&self) -> Result<Vec<f64>>;

    /// Per-block probabilities for a backend holding a product of independent
    /// sub-states, skipping the `2^n` Kronecker expansion
    /// [`Backend::probabilities`] would materialize.
    ///
    /// `None` means the caller takes [`Backend::probabilities`] instead, which
    /// is the right answer for a single block or a monolithic state. Each
    /// block's `probs` is indexed by its own qubits in ascending global order,
    /// matching the `mask` convention of [`crate::backend::probability::FactoredBlock`].
    fn block_probabilities(&self) -> Option<crate::backend::probability::Probabilities> {
        None
    }

    fn num_qubits(&self) -> usize;

    /// Apply instructions in order. The default loops over
    /// [`apply`](Backend::apply); the stabilizer backend overrides it to group
    /// gates by target word.
    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        for instruction in instructions {
            self.apply(instruction)?;
        }
        Ok(())
    }

    /// Execute a guarded region's body iff its condition holds.
    ///
    /// Every backend routes [`Instruction::Region`] here, so the branch
    /// semantics live in one place. The body reaches
    /// [`apply_instructions`](Backend::apply_instructions), which keeps any
    /// batching a backend overrides it with.
    fn apply_region(&mut self, region: &crate::circuit::GuardedRegion) -> Result<()> {
        let taken = region.condition().evaluate(self.classical_results());
        if taken {
            self.apply_instructions(region.body())
        } else {
            Ok(())
        }
    }

    /// Whether this backend accepts `Gate::Fused`; `sim` skips fusion when it
    /// returns `false`, as a tableau cannot decode a fused matrix.
    ///
    /// Returning `true` also accepts `MultiFused` and `Multi2q`, whose payload
    /// gate lists must be applied in the order they are stored. Fusion emits
    /// each list within one cache tier so the tiled kernels preserve that
    /// order; a backend that rewrites the payload's qubit indices can push
    /// gates across a tier boundary and get them silently reordered.
    fn supports_fused_gates(&self) -> bool {
        true
    }

    /// Width in qubits of the buffer this backend sweeps for an `n`-qubit
    /// circuit.
    ///
    /// The fusion floors are calibrated against the cost of one statevector
    /// pass, so `sim` gates them on this rather than on the circuit width. The
    /// two coincide everywhere except the density matrix, which holds an
    /// `n`-qubit mixture as a `2n`-qubit statevector.
    fn fusion_state_qubits(&self, num_qubits: usize) -> usize {
        num_qubits
    }

    /// Fusion pipeline for an `n`-qubit circuit on this backend. The statevector picks
    /// [`FusionProfile::Device`](crate::circuit::fusion::FusionProfile::Device) on a GPU
    /// that schedules its own tiles; every other backend keeps the host pipeline. Hidden
    /// with `circuit::fusion`.
    #[doc(hidden)]
    fn fusion_profile(&self, num_qubits: usize) -> crate::circuit::fusion::FusionProfile {
        let _ = num_qubits;
        crate::circuit::fusion::FusionProfile::Host
    }

    /// Whether this backend has a native `Gate::QftBlock` kernel, on which `sim` folds
    /// expanded QFTs into blocks. Only the statevector does, on the host or the device;
    /// others receive the textbook gates.
    fn supports_qft_block(&self) -> bool {
        false
    }

    /// Whether this backend has a native `Gate::PauliRot` kernel. Only the host
    /// CPU statevector does; others receive the CNOT-ladder lowering from
    /// `circuit::expand_pauli_rotations`.
    fn supports_pauli_rotation(&self) -> bool {
        false
    }

    /// Export the state as a dense `2^n` amplitude vector, used for backend
    /// handoffs such as the temporal Clifford split. See the module docs for
    /// what declines it.
    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "statevector export".to_string(),
        })
    }

    /// P(qubit = |1⟩) without collapsing the state, for state-dependent noise
    /// channels. The default reads [`Backend::reduced_density_matrix_1q`].
    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        let rho = self.reduced_density_matrix_1q(qubit)?;
        Ok(rho[1][1].re.clamp(0.0, 1.0))
    }

    /// One-qubit reduced density matrix `[[p0, r*], [r, p1]]` with
    /// `r = <1|rho|0>`, without collapsing the state. Feeds Kraus channels whose
    /// branch weights depend on coherence; see the module docs for what
    /// declines it.
    fn reduced_density_matrix_1q(&self, _qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "reduced_density_matrix_1q".to_string(),
        })
    }

    /// Whether this backend can run a [`NoiseChannel::Kraus2q`](crate::circuit::noise::NoiseChannel)
    /// branch, which needs both [`Backend::reduced_density_matrix_2q`] and a
    /// `Gate::Fused2q` kernel for the branch operator, a general operator on the
    /// pair. The missing kernel is what holds the two tableau backends and the
    /// product state out. Checked before a shot starts, so an incapable backend
    /// is named at dispatch rather than part way through a trajectory.
    fn supports_two_qubit_kraus(&self) -> bool {
        false
    }

    /// Two-qubit reduced density matrix, without collapsing the state.
    ///
    /// Indexed `rho[t][t']` with `t = 2 * bit(q0) + bit(q1)`, the packing
    /// [`crate::gates::Gate::matrix_4x4`] uses, so `q0` is the high bit.
    ///
    /// # Panics
    ///
    /// Implementations index the two qubits as distinct bit positions, so
    /// `q0 == q1` panics rather than returning a block read from overlapping
    /// amplitudes.
    /// The default reads the pair out of [`Backend::reduced_density_matrix`],
    /// so a representation with a partial trace answers without writing a
    /// second kernel, and one without it declines here as it does there.
    fn reduced_density_matrix_2q(&mut self, q0: usize, q1: usize) -> Result<[[Complex64; 4]; 4]> {
        assert_ne!(q0, q1, "reduced_density_matrix_2q needs distinct qubits");
        let rho = self.reduced_density_matrix(&[q1, q0])?;
        let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (t, row) in out.iter_mut().enumerate() {
            for (tp, entry) in row.iter_mut().enumerate() {
                *entry = rho[t * 4 + tp];
            }
        }
        Ok(out)
    }

    /// Reset a qubit to |0⟩.
    ///
    /// The contract is the reset channel `rho -> |0><0| (x) tr_q rho`: the
    /// qubit is traced out and replaced by |0⟩, leaving the rest of the
    /// register in the mixture the trace produces. Projecting onto |0⟩ and
    /// renormalizing is not equivalent. The two agree only when the qubit is
    /// unentangled; when it is entangled, projection also collapses its
    /// partners into the branch correlated with the |0⟩ outcome. On a Bell
    /// pair, resetting qubit 1 leaves ⟨Z0⟩ = 0 under the channel and
    /// ⟨Z0⟩ = 1 under projection.
    ///
    /// A backend holding a single pure state cannot represent the mixture, so
    /// it implements one trajectory of the channel: sample the measurement
    /// outcome, collapse onto it, and apply X when the outcome is 1. Averaged
    /// over shots that reproduces the channel. Backends holding a mixed state
    /// (density matrix) apply the channel directly.
    fn reset(&mut self, _qubit: usize) -> Result<()> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "reset".to_string(),
        })
    }

    /// Whether [`Backend::sample_basis_states`] draws from this backend's own
    /// representation.
    ///
    /// `false` routes shot and count queries through the dense probability
    /// vector, which caps them at the machine's dense-output budget. Backends
    /// holding a polynomial-size representation override both this and
    /// [`Backend::sample_basis_states`].
    fn supports_native_sampling(&self) -> bool {
        false
    }

    /// Draw `num_shots` computational-basis outcomes from the current state.
    ///
    /// Seeded from `seed` alone rather than from the backend's own RNG, so a
    /// shot request replays exactly. Does not collapse the state. The default
    /// reports that the backend has no native sampler.
    ///
    /// Takes `&mut self` because a backend may have to reorganize its own
    /// storage before it can draw: the distributed backend restores its qubit
    /// map, which is a collective. The represented state is unchanged either
    /// way.
    fn sample_basis_states(&mut self, _num_shots: usize, _seed: u64) -> Result<BasisSamples> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "native basis-state sampling".to_string(),
        })
    }

    /// Whether [`Backend::pauli_expectations`] evaluates observables on this
    /// backend's own representation.
    fn supports_pauli_expectation(&self) -> bool {
        false
    }

    /// Exact `⟨ψ|P_k|ψ⟩` for each joint Pauli observable `P_k`.
    ///
    /// Each observable lists one factor per non-identity qubit; omitted qubits
    /// carry identity. Normalization independent, so implementors divide by
    /// `⟨ψ|ψ⟩` rather than assuming a unit-norm state. Duplicate factors on one
    /// qubit are rejected.
    fn pauli_expectations(&self, _observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "Pauli expectation values".to_string(),
        })
    }

    /// Schmidt values of the state across the cut between `subsystem` and its
    /// complement: descending, numerically zero values dropped, squares summing
    /// to 1 whatever norm the representation carries.
    ///
    /// `subsystem` must be non-empty, leave its complement non-empty, and name
    /// no qubit twice (`schmidt::validate_subsystem`); its order is irrelevant.
    /// Takes `&mut self` because the MPS answer walks its orthogonality center
    /// to the cut. The represented state is unchanged. The one-SVD and
    /// statevector routes resolve values down to the `1e-14` floor; the
    /// reduced-density route, which an MPS takes for a subsystem that is not
    /// contiguous in chain order, works from the squared spectrum and resolves
    /// them down to about `1e-7` of the largest. The default reports that the
    /// representation offers no spectrum; see the module docs for what
    /// declines it.
    fn schmidt_values(&mut self, _subsystem: &[usize]) -> Result<Vec<f64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "Schmidt values".to_string(),
        })
    }

    /// Entanglement entropy of `subsystem` in nats: `-sum p ln p` over
    /// `p = s^2 / sum s^2` for the [`Backend::schmidt_values`] `s`, which is
    /// where the default reads it from.
    fn entanglement_entropy(&mut self, subsystem: &[usize]) -> Result<f64> {
        let values = self.schmidt_values(subsystem)?;
        Ok(schmidt::entropy_of_schmidt_values(&values))
    }

    /// Reduced density matrix of `subsystem`, row major with side `2^k` for
    /// `k` qubits: `rho[t * 2^k + t']` is `<t|rho|t'>`, where bit `i` of `t`
    /// is the state of `subsystem[i]`, so `subsystem[0]` is the lowest bit as
    /// `q[0]` is in a basis index. Trace one whatever norm the representation
    /// carries; Hermitian to rounding.
    ///
    /// `subsystem` must be non-empty and name no qubit twice
    /// (`schmidt::validate_qubit_set`); the whole register is allowed, and on a
    /// mixture returns the state itself. The `4^k` entries are priced as a
    /// `2k`-qubit statevector against the dense export cap
    /// (`reduced_density::reduced_density_side`). Takes `&mut self` as
    /// [`Backend::schmidt_values`] does. The default reports that the
    /// representation offers no partial trace; see the module docs for what
    /// declines it.
    fn reduced_density_matrix(&mut self, _subsystem: &[usize]) -> Result<Vec<Complex64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "reduced density matrix".to_string(),
        })
    }

    /// The concrete backend behind a `&dyn Backend`, so [`Backend::overlap_sq`]
    /// can recognize its own representation on the other side of the inner
    /// product. An implementor that wants the fast paths writes `Some(self)`;
    /// the default hides the concrete type, which costs only the dense route.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// `|<self|other>|^2` over the two normalized states: 1 for the same state
    /// up to phase, 0 for orthogonal ones.
    ///
    /// The modulus squared rather than the amplitude, since a tableau keeps no
    /// global phase and every MPS truncation moves one, so this is the only
    /// number all the representations agree on. Widths that disagree report
    /// `InvalidParameter`. Normalization divides by `<self|self><other|other>`
    /// on every route, so an unnormalized chain or a pruned sparse map answers
    /// the same as a unit-norm state.
    ///
    /// The default exports both states under the dense export cap, which is
    /// how far a pair of unlike representations is served; an override that
    /// finds its own kind through [`Backend::as_any`] answers at any width.
    /// See the module docs for what declines it.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits(),
        )
    }

    /// Apply a 2×2 Kraus branch to one qubit. The matrix need not be unitary: a
    /// jump branch is a projector scaled by `1/sqrt(p_jump)`, and the no-jump
    /// branch renormalizes.
    ///
    /// The default builds a `Gate::Fused` and dispatches via `apply`, which
    /// heap-allocates once per call inside a gate-application path, so every
    /// backend that can reach this method overrides it. See the module docs for
    /// what declines it.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        use crate::circuit::smallvec;
        self.apply(&crate::circuit::Instruction::Gate {
            gate: crate::gates::Gate::Fused(Box::new(*matrix)),
            targets: smallvec![qubit],
        })
    }
}

// Inputs whose image keeps every bit: the top bit of `val` is clear and `bit_pos + 1` is
// still a valid shift.
#[cfg(kani)]
mod insert_zero_bit_proofs {
    use super::insert_zero_bit;

    const BITS: usize = usize::BITS as usize;

    fn any_in_range() -> (usize, usize) {
        let val: usize = kani::any();
        let bit_pos: usize = kani::any();
        kani::assume(bit_pos < BITS - 1);
        kani::assume(val >> (BITS - 1) == 0);
        (val, bit_pos)
    }

    #[kani::proof]
    fn insert_zero_bit_clears_the_bit_and_removes_back() {
        let (val, bit_pos) = any_in_range();
        let out = insert_zero_bit(val, bit_pos);
        assert_eq!((out >> bit_pos) & 1, 0);
        let low = (1usize << bit_pos) - 1;
        assert_eq!((out & low) | ((out >> (bit_pos + 1)) << bit_pos), val);
    }

    #[kani::proof]
    fn insert_zero_bit_is_strictly_monotone() {
        let (a, bit_pos) = any_in_range();
        let b: usize = kani::any();
        kani::assume(b >> (BITS - 1) == 0);
        kani::assume(a < b);
        assert!(insert_zero_bit(a, bit_pos) < insert_zero_bit(b, bit_pos));
    }
}

#[cfg(kani)]
mod basis_samples_proofs {
    use super::BasisSamples;

    #[kani::proof]
    fn basis_samples_bit_index_in_bounds_and_disjoint() {
        let num_shots: usize = kani::any();
        let num_qubits: usize = kani::any();
        kani::assume((1..=256).contains(&num_shots));
        kani::assume((1..=256).contains(&num_qubits));

        let words_per_shot = num_qubits.div_ceil(64).max(1);
        let total_words = num_shots * words_per_shot;

        let s1: usize = kani::any();
        let s2: usize = kani::any();
        let q1: usize = kani::any();
        let q2: usize = kani::any();
        kani::assume(s1 < num_shots && s2 < num_shots);
        kani::assume(q1 < num_qubits && q2 < num_qubits);

        let w1 = s1 * words_per_shot + q1 / 64;
        let b1 = q1 % 64;
        let w2 = s2 * words_per_shot + q2 / 64;
        let b2 = q2 % 64;

        assert!(w1 < total_words && w2 < total_words);
        assert!(b1 < 64 && b2 < 64);
        assert_eq!((w1, b1) == (w2, b2), (s1, q1) == (s2, q2));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn basis_samples_set_bit_roundtrip() {
        let num_shots: usize = kani::any();
        let num_qubits: usize = kani::any();
        kani::assume((1..=2).contains(&num_shots));
        kani::assume((1..=130).contains(&num_qubits));

        let s1: usize = kani::any();
        let s2: usize = kani::any();
        let q1: usize = kani::any();
        let q2: usize = kani::any();
        kani::assume(s1 < num_shots && s2 < num_shots);
        kani::assume(q1 < num_qubits && q2 < num_qubits);

        let mut samples = BasisSamples::new(num_shots, num_qubits);
        samples.set(s1, q1);
        assert!(samples.bit(s1, q1));
        assert_eq!(samples.bit(s2, q2), (s1, q1) == (s2, q2));
    }
}

// Rust mirrors of the CUDA device index helpers in `src/gpu/kernels/dense.cu`
// (`expand_2q`, `insert_zero_bits`, and `apply_multi_1q_tiled`'s pair map).
// Lives outside `src/gpu/` so `cargo kani --no-default-features` proves it
// without CUDA.
#[cfg(any(kani, test))]
mod gpu_index_proofs {
    use super::insert_zero_bit;

    /// Mirror of `expand_2q` in `src/gpu/kernels/dense.cu`.
    fn gpu_expand_2q(k: u64, q0: u32, q1: u32) -> u64 {
        let lo_q = q0.min(q1);
        let hi_q = q0.max(q1);
        let lo_mask = (1u64 << lo_q) - 1;
        let lo = k & lo_mask;
        let mid_hi = (k >> lo_q) << 1;
        let base = (mid_hi << lo_q) | lo;
        let hi_mask = (1u64 << hi_q) - 1;
        let low = base & hi_mask;
        let high = base >> hi_q;
        (high << (hi_q + 1)) | low
    }

    /// Mirror of `insert_zero_bits` in `src/gpu/kernels/dense.cu`.
    fn gpu_insert_zero_bits(mut idx: u64, sorted: &[u32]) -> u64 {
        for &bit in sorted {
            let mask_lo = (1u64 << bit) - 1;
            let lo = idx & mask_lo;
            let hi = idx >> bit;
            idx = (hi << (bit + 1)) | lo;
        }
        idx
    }

    /// Mirror of the tiled 1q pair index in `apply_multi_1q_tiled` (`src/gpu/kernels/dense.cu`).
    fn gpu_tiled_1q_pair(k: u32, t: u32) -> (u32, u32) {
        let mask = (1u32 << t) - 1;
        let i0 = ((k & !mask) << 1) | (k & mask);
        let i1 = i0 | (1u32 << t);
        (i0, i1)
    }

    #[cfg(kani)]
    #[kani::proof]
    fn gpu_expand_2q_matches_chained_insert_zero_bit() {
        let n: u32 = kani::any();
        kani::assume((2..=60).contains(&n));
        let q0: u32 = kani::any();
        let q1: u32 = kani::any();
        kani::assume(q0 < n && q1 < n && q0 != q1);

        let pairs = 1u64 << (n - 2);
        let k1: u64 = kani::any();
        let k2: u64 = kani::any();
        kani::assume(k1 < pairs && k2 < pairs);

        let idx1 = gpu_expand_2q(k1, q0, q1);
        let idx2 = gpu_expand_2q(k2, q0, q1);
        let lo = q0.min(q1) as usize;
        let hi = q0.max(q1) as usize;
        let chained = insert_zero_bit(insert_zero_bit(k1 as usize, lo), hi) as u64;

        assert_eq!(idx1, chained);
        assert_eq!((idx1 >> q0) & 1, 0);
        assert_eq!((idx1 >> q1) & 1, 0);
        let b0 = 1u64 << q0;
        let b1 = 1u64 << q1;
        assert!((idx1 | b0 | b1) < (1u64 << n));
        assert_eq!(idx1 == idx2, k1 == k2);
    }

    #[cfg(kani)]
    fn remove_zero_bit_u64(val: u64, bit: u32) -> u64 {
        let mask = (1u64 << bit) - 1;
        (val & mask) | ((val >> (bit + 1)) << bit)
    }

    #[cfg(kani)]
    fn prove_gpu_insert_zero_bits<const K: usize>() {
        let n: u32 = kani::any();
        kani::assume((K as u32) <= n && n <= 60);

        let mut sorted = [0u32; K];
        let mut mask = 0u64;
        for i in 0..K {
            sorted[i] = kani::any();
            kani::assume(sorted[i] < n);
            if i > 0 {
                kani::assume(sorted[i - 1] < sorted[i]);
            }
            mask |= 1u64 << sorted[i];
        }

        let iters = 1u64 << (n - K as u32);
        let k: u64 = kani::any();
        kani::assume(k < iters);

        let idx = gpu_insert_zero_bits(k, &sorted);
        let mut chained = k as usize;
        for &bit in &sorted {
            chained = insert_zero_bit(chained, bit as usize);
        }

        assert_eq!(idx, chained as u64);
        assert_eq!(idx & mask, 0);
        assert!((idx | mask) < (1u64 << n));

        // Exact left inverse proves injectivity across all thread indices `k`.
        let mut recovered = idx;
        for i in (0..K).rev() {
            recovered = remove_zero_bit_u64(recovered, sorted[i]);
        }
        assert_eq!(recovered, k);
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(3)]
    fn gpu_insert_zero_bits_k1() {
        prove_gpu_insert_zero_bits::<1>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(4)]
    fn gpu_insert_zero_bits_k2() {
        prove_gpu_insert_zero_bits::<2>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(5)]
    fn gpu_insert_zero_bits_k3() {
        prove_gpu_insert_zero_bits::<3>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(6)]
    fn gpu_insert_zero_bits_k4() {
        prove_gpu_insert_zero_bits::<4>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(7)]
    fn gpu_insert_zero_bits_k5() {
        prove_gpu_insert_zero_bits::<5>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(7)]
    fn gpu_insert_zero_bits_k5_ozaki_pad_and_offset() {
        let n: u32 = kani::any();
        kani::assume((5..=60).contains(&n));
        let mut mask: u64 = 0;
        for _ in 0..5 {
            let bit: u32 = kani::any();
            kani::assume(bit < n);
            mask |= 1u64 << bit;
        }
        let orig = mask;
        let mut padded = mask;
        for q in 0..5 {
            if padded.count_ones() == 5 {
                break;
            }
            padded |= 1u64 << q;
        }
        assert_eq!(padded.count_ones(), 5);
        assert_eq!(padded & orig, orig);

        let mut qs = [0u32; 5];
        let mut m = padded;
        for slot in &mut qs {
            let q = m.trailing_zeros();
            assert!(q < n);
            *slot = q;
            m &= m - 1;
        }
        for i in 1..5 {
            assert!(qs[i - 1] < qs[i]);
        }

        let groups = 1u64 << (n - 5);
        let g: u64 = kani::any();
        let k1: u32 = kani::any();
        let k2: u32 = kani::any();
        kani::assume(g < groups && k1 < 32 && k2 < 32);

        let base = gpu_insert_zero_bits(g, &qs);
        let mut off1 = 0u64;
        let mut off2 = 0u64;
        for i in 0..5 {
            if ((k1 >> i) & 1) != 0 {
                off1 |= 1u64 << qs[i];
            }
            if ((k2 >> i) & 1) != 0 {
                off2 |= 1u64 << qs[i];
            }
        }
        let idx1 = base | off1;
        let idx2 = base | off2;
        assert!(idx1 < (1u64 << n) && idx2 < (1u64 << n));
        assert_eq!(idx1 == idx2, k1 == k2);
    }

    #[cfg(kani)]
    #[kani::proof]
    fn gpu_tiled_1q_pair_partitions_tile() {
        let tile_bits: u32 = kani::any();
        kani::assume((1..=12).contains(&tile_bits));
        let t: u32 = kani::any();
        kani::assume(t < tile_bits);

        let half = 1u32 << (tile_bits - 1);
        let k1: u32 = kani::any();
        let k2: u32 = kani::any();
        kani::assume(k1 < half && k2 < half);

        let (i0, i1) = gpu_tiled_1q_pair(k1, t);
        let (j0, j1) = gpu_tiled_1q_pair(k2, t);
        let tile_size = 1u32 << tile_bits;

        assert_eq!(i0, insert_zero_bit(k1 as usize, t as usize) as u32);
        assert!(i0 < i1 && i1 < tile_size);
        assert_eq!((i0 >> t) & 1, 0);
        assert_eq!((i1 >> t) & 1, 1);
        if k1 != k2 {
            assert_ne!(i0, j0);
            assert_ne!(i0, j1);
            assert_ne!(i1, j0);
            assert_ne!(i1, j1);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn gpu_expand_2q_is_exhaustive_bijection() {
            for n in 2u32..=6 {
                let dim = 1usize << n;
                let pairs = 1u64 << (n - 2);
                for q0 in 0..n {
                    for q1 in 0..n {
                        if q0 == q1 {
                            continue;
                        }
                        let mut seen = vec![false; dim];
                        for k in 0..pairs {
                            let idx = gpu_expand_2q(k, q0, q1);
                            let chained = insert_zero_bit(
                                insert_zero_bit(k as usize, q0.min(q1) as usize),
                                q0.max(q1) as usize,
                            ) as u64;
                            assert_eq!(idx, chained);
                            for c in [
                                idx,
                                idx | (1u64 << q0),
                                idx | (1u64 << q1),
                                idx | (1u64 << q0) | (1u64 << q1),
                            ] {
                                let ci = c as usize;
                                assert!(ci < dim);
                                assert!(!seen[ci]);
                                seen[ci] = true;
                            }
                        }
                        assert!(seen.iter().all(|&s| s));
                    }
                }
            }
        }

        #[test]
        fn gpu_insert_zero_bits_matches_chained_up_to_5_bits() {
            for n in 1u32..=6 {
                for mask in 1u32..(1u32 << n) {
                    if mask.count_ones() > 5 {
                        continue;
                    }
                    let sorted: Vec<u32> = (0..n).filter(|&b| (mask >> b) & 1 == 1).collect();
                    let count = sorted.len() as u32;
                    let iters = 1u64 << (n - count);
                    for k in 0..iters {
                        let got = gpu_insert_zero_bits(k, &sorted);
                        let expected = sorted
                            .iter()
                            .fold(k as usize, |acc, &b| insert_zero_bit(acc, b as usize))
                            as u64;
                        assert_eq!(got, expected);
                        assert_eq!(got & u64::from(mask), 0);
                        assert!((got | u64::from(mask)) < (1u64 << n));
                    }
                }
            }
        }

        #[test]
        fn gpu_tiled_1q_pair_partitions_every_tile_width() {
            for tile_bits in 1u32..=11 {
                let tile_size = 1usize << tile_bits;
                let half = 1u32 << (tile_bits - 1);
                for t in 0..tile_bits {
                    let mut seen = vec![false; tile_size];
                    for k in 0..half {
                        let (i0, i1) = gpu_tiled_1q_pair(k, t);
                        assert!(i0 < i1 && (i1 as usize) < tile_size);
                        assert!(!seen[i0 as usize] && !seen[i1 as usize]);
                        seen[i0 as usize] = true;
                        seen[i1 as usize] = true;
                    }
                    assert!(seen.iter().all(|&s| s));
                }
            }
        }
    }
}
