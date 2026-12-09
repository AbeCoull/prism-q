//! Rayon thread-local controls, raw pointer wrappers, and parallel reduction helpers.

use num_complex::Complex64;

use super::simd;
#[cfg(feature = "parallel")]
use crate::platform::{
    MIN_PAR_ELEMS, MIN_PAR_REDUCE_ELEMS, MIN_QUBITS_FOR_PAR_GATES, PARALLEL_THRESHOLD_QUBITS,
};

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

/// Whether independent runs of a `width`-qubit state on `family` should
/// split across Rayon workers: only where that family's own gate kernels do
/// not go parallel, since each worker holds a state and a shot task nested
/// inside kernel joins can pile stolen frames onto one worker stack.
///
/// A tableau parallelizes its row loops only from `MIN_QUBITS_FOR_PAR_GATES`
/// qubits. Backends whose inner gate loops stay serial (`ProductState`,
/// `Sparse`, `Mps`, `Mpo`, `Camps`, `Factored`, `TensorNetwork`, and
/// `TensorNetworkBp`) keep outer shot and trajectory parallelism enabled at
/// every width (with [`with_serial_kernels`] suppressing nested inner joins).
/// A density matrix counts at twice its width.
#[cfg(feature = "parallel")]
pub(crate) fn state_splits_across_workers(
    family: crate::metadata::ResolvedBackend,
    width: usize,
) -> bool {
    use crate::metadata::ResolvedBackend;
    match family {
        ResolvedBackend::Stabilizer | ResolvedBackend::FactoredStabilizer => {
            width < MIN_QUBITS_FOR_PAR_GATES
        }
        ResolvedBackend::ProductState
        | ResolvedBackend::Sparse
        | ResolvedBackend::Mps
        | ResolvedBackend::Mpo
        | ResolvedBackend::Camps
        | ResolvedBackend::Factored
        | ResolvedBackend::TensorNetwork
        | ResolvedBackend::TensorNetworkBp => true,
        ResolvedBackend::DensityMatrix => 2 * width < PARALLEL_THRESHOLD_QUBITS,
        ResolvedBackend::Statevector | ResolvedBackend::RealStatevector => {
            width < PARALLEL_THRESHOLD_QUBITS
        }
        ResolvedBackend::Distributed => false,
        ResolvedBackend::CubicPhase
        | ResolvedBackend::OrbitQuotient
        | ResolvedBackend::StabilizerRank
        | ResolvedBackend::StochasticPauli
        | ResolvedBackend::DeterministicPauli
        | ResolvedBackend::PauliPath
        | ResolvedBackend::CompiledStabilizer
        | ResolvedBackend::Decomposed
        | ResolvedBackend::Other(_) => width < PARALLEL_THRESHOLD_QUBITS,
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

    #[test]
    fn state_splits_across_workers_enables_serial_gate_backends_above_15q() {
        use crate::metadata::ResolvedBackend;

        for family in [
            ResolvedBackend::ProductState,
            ResolvedBackend::Sparse,
            ResolvedBackend::Mps,
            ResolvedBackend::Mpo,
            ResolvedBackend::Camps,
            ResolvedBackend::Factored,
            ResolvedBackend::TensorNetwork,
            ResolvedBackend::TensorNetworkBp,
        ] {
            assert!(
                super::state_splits_across_workers(family, 15),
                "{family:?} should split across workers at 15q"
            );
            assert!(
                super::state_splits_across_workers(family, 64),
                "{family:?} should split across workers at 64q"
            );
        }

        assert!(super::state_splits_across_workers(
            ResolvedBackend::Statevector,
            14
        ));
        assert!(!super::state_splits_across_workers(
            ResolvedBackend::Statevector,
            15
        ));
        assert!(!super::state_splits_across_workers(
            ResolvedBackend::RealStatevector,
            15
        ));
        assert!(!super::state_splits_across_workers(
            ResolvedBackend::DensityMatrix,
            8
        ));
        assert!(!super::state_splits_across_workers(
            ResolvedBackend::Distributed,
            8
        ));
    }
}
