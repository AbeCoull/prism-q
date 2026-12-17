//! GPU execution context that CPU backends attach to route their hot kernels to a CUDA
//! device, plus the device statevector and tableau types.
//!
//! Device statevectors are `2 * 2^n` interleaved (re, im) `f64` values, the layout of
//! `num_complex::Complex64` and CUDA's `double2`, so neither side converts.

pub(crate) mod cublas;
pub(crate) mod cusolver;
pub(crate) mod device;
pub(crate) mod kernels;
pub(crate) mod memory;
pub(crate) mod nvrtc;
pub(crate) mod real_state;
pub(crate) mod real_tiles;
pub(crate) mod tiles;

use std::sync::Arc;

use num_complex::Complex64;

use crate::error::Result;

pub(crate) use self::device::GpuDevice;
pub(crate) use self::memory::GpuBuffer;

#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

/// Discover and initialize a CUDA toolkit shared library (such as cuBLAS or cuSOLVER)
/// from the default loader search path or, on Windows, from `%CUDA_PATH%\bin[\x64]`.
pub(crate) fn load_cuda_library<T>(
    names: &[&str],
    init: impl Fn(libloading::Library) -> Option<T>,
) -> Option<T> {
    for &name in names {
        // SAFETY: loading a CUDA toolkit shared library runs only its library
        // initializers and asks nothing of this process.
        if let Ok(lib) = unsafe { libloading::Library::new(name) }
            && let Some(api) = init(lib)
        {
            return Some(api);
        }
    }
    #[cfg(windows)]
    if let Some(cuda_path) = std::env::var_os("CUDA_PATH") {
        let root = std::path::PathBuf::from(cuda_path);
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        for sub in ["bin\\x64", "bin"] {
            for &name in names {
                let candidate = root.join(sub).join(name);
                if candidate.is_file()
                    // SAFETY: loading from an explicit `CUDA_PATH` file uses DLL search
                    // flags so sibling toolkit libraries resolve from the same directory.
                    && let Ok(win_lib) = unsafe {
                        libloading::os::windows::Library::load_with_flags(
                            candidate.as_os_str(),
                            flags,
                        )
                    }
                    && let Some(api) = init(win_lib.into())
                {
                    return Some(api);
                }
            }
        }
    }
    None
}

/// Default for `PRISM_GPU_MIN_QUBITS`: below this many qubits,
/// [`crate::BackendKind::StatevectorGpu`] builds a host `StatevectorBackend` instead.
///
/// Measured at 14 on a GTX 1080 Ti, where smaller states fit in L3 and PCIe round trips
/// and launch latency dominate.
pub const MIN_QUBITS_DEFAULT: usize = 14;

/// Whether a CUDA device is present and usable in this process.
///
/// Safe to call without a [`GpuContext`] and without the `cudarc` dynamic
/// library loaded. Returns `false` if detection fails for any reason.
pub fn is_available() -> bool {
    GpuContext::is_available()
}

/// Whether NVRTC, which compiles the kernels when no cached image matches, loads in this
/// process from a CUDA 12 or CUDA 13 toolkit (`nvrtc64_120_0.dll`, `nvrtc64_130_0.dll`,
/// `libnvrtc.so.12`, `libnvrtc.so.13`).
pub fn nvrtc_available() -> bool {
    device::nvrtc_present()
}

/// Whether a cuSOLVER shared library loads in this process for optional GPU SVD offload.
pub fn cusolver_available() -> bool {
    cusolver::present()
}

/// Whether a cuBLAS shared library loads in this process for optional GPU GEMM offload.
pub fn cublas_available() -> bool {
    cublas::present()
}

/// Default for `PRISM_GPU_MPS_SVD_MIN_ELEMS`: complex matrices smaller than this stay on
/// the host even when an [`MpsBackend`](crate::backend::mps::MpsBackend) attaches a
/// [`GpuContext`].
pub const MPS_SVD_MIN_ELEMS_DEFAULT: usize = 256 * 256;

pub(crate) fn mps_svd_min_elems() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_knob("PRISM_GPU_MPS_SVD_MIN_ELEMS", MPS_SVD_MIN_ELEMS_DEFAULT, 1)
    })
}

fn min_qubits_override() -> Option<usize> {
    static CACHED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| crate::env_knobs::usize_override("PRISM_GPU_MIN_QUBITS", 0))
}

/// Statevector GPU crossover in qubits, read from `PRISM_GPU_MIN_QUBITS` once per process.
pub fn min_qubits() -> usize {
    min_qubits_override().unwrap_or(MIN_QUBITS_DEFAULT)
}

/// Real statevector GPU crossover in qubits (`AutoGpu` promotion floor). Honors
/// `PRISM_GPU_MIN_QUBITS` when set, defaulting to `tiles::MIN_QUBITS` (18).
pub(crate) fn real_min_qubits() -> usize {
    min_qubits_override().unwrap_or(tiles::MIN_QUBITS)
}

/// Default for `PRISM_GPU_BTS_MIN_SHOTS`: smaller batches stay on the CPU BTS sampler
/// even with a GPU context attached, skipping the launch and transfer setup.
pub const BTS_MIN_SHOTS_DEFAULT: usize = 131_072;

/// Default for `PRISM_GPU_BTS_MIN_RANK`. Low-rank samplers such as GHZ or independent H
/// layers run faster on the CPU even at large shot counts, since each shot expands from a
/// few random bits.
pub const BTS_MIN_RANK_DEFAULT: usize = 4;

/// Default for `PRISM_GPU_BTS_MIN_WEIGHT_FACTOR`. The GPU path requires
/// `total_weight >= num_measurements * factor`, which filters out parity maps too sparse
/// to cover the launch overhead.
pub const BTS_MIN_WEIGHT_FACTOR_DEFAULT: usize = 2;

pub(crate) fn bts_min_shots() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_knob("PRISM_GPU_BTS_MIN_SHOTS", BTS_MIN_SHOTS_DEFAULT, 0)
    })
}

pub(crate) fn bts_min_rank() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_knob("PRISM_GPU_BTS_MIN_RANK", BTS_MIN_RANK_DEFAULT, 1)
    })
}

pub(crate) fn bts_min_weight_factor() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_knob(
            "PRISM_GPU_BTS_MIN_WEIGHT_FACTOR",
            BTS_MIN_WEIGHT_FACTOR_DEFAULT,
            1,
        )
    })
}

/// Default for `PRISM_STABILIZER_GPU_MIN_QUBITS`: the width from which the device tableau
/// beats the host on dense Clifford layers, a GHZ state measured in full and a dense
/// measure-all alike. A circuit with measurements or resets outside runs stays on the
/// host at any width.
pub const STABILIZER_MIN_QUBITS_DEFAULT: usize = 1_000;

/// Stabilizer GPU crossover in qubits, read from `PRISM_STABILIZER_GPU_MIN_QUBITS` once
/// per process.
pub fn stabilizer_min_qubits() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_knob(
            "PRISM_STABILIZER_GPU_MIN_QUBITS",
            STABILIZER_MIN_QUBITS_DEFAULT,
            0,
        )
    })
}

/// Device bytes a GPU statevector needs per amplitude: 16 for the interleaved complex
/// buffer and 1 of margin for the measurement partials and launcher metadata, plus 8 for
/// the probabilities scratch without `parallel`. With `parallel`, probabilities from 19
/// qubits square chunk by chunk into the pinned staging slots, and the scratch below that
/// is at most 2 MiB. The soft `Auto` gate and the hard explicit gate both budget with it.
#[cfg(feature = "parallel")]
pub(crate) const STATEVECTOR_BYTES_PER_AMPLITUDE: usize = 17;
#[cfg(not(feature = "parallel"))]
pub(crate) const STATEVECTOR_BYTES_PER_AMPLITUDE: usize = 25;

/// Device bytes a GPU real statevector needs per amplitude: 8 for the `f64` buffer and 1
/// of margin for measurement partials and launcher metadata, plus 8 for probabilities
/// scratch without `parallel`.
#[cfg(feature = "parallel")]
pub(crate) const REAL_STATEVECTOR_BYTES_PER_AMPLITUDE: usize = 9;
#[cfg(not(feature = "parallel"))]
pub(crate) const REAL_STATEVECTOR_BYTES_PER_AMPLITUDE: usize = 17;

/// Device handle and compiled kernel module, shared across backends and simulations
/// through an `Arc` so the device initializes once.
///
/// `launcher_scratch`, `cusolver_session`, and `cublas_session` are declared before
/// `device` so their device allocations and library handles drop while the underlying
/// `CudaContext` is still alive.
pub struct GpuContext {
    launcher_scratch: std::sync::Mutex<kernels::LauncherScratch>,
    cusolver_session: std::sync::Mutex<Option<Option<cusolver::CuSolverSession>>>,
    cublas_session: std::sync::Mutex<Option<Option<cublas::CublasSession>>>,
    device: Arc<GpuDevice>,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl GpuContext {
    /// Initialise the context for the given CUDA device ordinal.
    ///
    /// Compiles the kernel module at construction. Subsequent calls reuse the cached image.
    pub fn new(device_id: usize) -> Result<Arc<Self>> {
        let device = Arc::new(GpuDevice::new(device_id)?);
        Ok(Arc::new(Self {
            launcher_scratch: std::sync::Mutex::new(kernels::LauncherScratch::default()),
            cusolver_session: std::sync::Mutex::new(None),
            cublas_session: std::sync::Mutex::new(None),
            device,
        }))
    }

    pub fn is_available() -> bool {
        GpuDevice::is_available()
    }

    /// Product name of the device bound to this context.
    pub fn device_name(&self) -> Result<String> {
        self.device.name()
    }

    /// Total VRAM on the device bound to this context.
    pub fn vram_bytes(&self) -> Result<usize> {
        self.device.vram_bytes()
    }

    /// Free VRAM currently available on the device bound to this context.
    ///
    /// Reflects allocations by all processes sharing the device, not only those
    /// made through this `GpuContext`.
    pub fn vram_available(&self) -> Result<usize> {
        self.device.vram_available()
    }

    /// Maximum qubit count for a dense Complex64 statevector in the currently
    /// free VRAM of this device.
    pub fn max_qubits_for_statevector(&self) -> Result<usize> {
        self.device.max_qubits_for_statevector()
    }

    /// Whether the currently-available VRAM can hold a dense Complex64
    /// statevector for `num_qubits` qubits.
    ///
    /// Counts only the amplitude buffer at 16 bytes per amplitude;
    /// `fits_statevector_with_scratch` also budgets the measurement scratch, and the
    /// probabilities scratch without `parallel`.
    pub fn fits_statevector(&self, num_qubits: usize) -> Result<bool> {
        if num_qubits >= usize::BITS as usize - 4 {
            return Ok(false);
        }
        self.fits_bytes(num_qubits, 16)
    }

    /// Whether the currently-available VRAM holds a dense statevector for
    /// `num_qubits` plus the reduction scratch `GpuState` keeps live.
    ///
    /// Budgets 17 bytes per amplitude: 16 for amplitudes and 1 of margin for the
    /// measurement partials (`ceil(2^n / 512)` f64) and launcher metadata. Without
    /// `parallel` it adds 8 for the probabilities scratch, which builds with `parallel`
    /// replace from 19 qubits by squaring into pinned host memory chunk by chunk.
    /// This is the fail-fast gate for the `Auto` GPU statevector leaf; the backend's
    /// soft mode ([`StatevectorBackend::with_gpu_auto`](crate::backend::statevector::StatevectorBackend::with_gpu_auto))
    /// catches any transient allocation that slips past it.
    pub fn fits_statevector_with_scratch(&self, num_qubits: usize) -> Result<bool> {
        if num_qubits >= usize::BITS as usize - 5 {
            return Ok(false);
        }
        self.fits_bytes(num_qubits, STATEVECTOR_BYTES_PER_AMPLITUDE)
    }

    /// Maximum qubit count for an `f64` real statevector in the currently free VRAM.
    pub fn max_qubits_for_real_statevector(&self) -> Result<usize> {
        self.device.max_qubits_for_real_statevector()
    }

    /// Whether currently available VRAM holds an `f64` real statevector (8 bytes per
    /// amplitude) for `num_qubits` qubits.
    pub fn fits_real_statevector(&self, num_qubits: usize) -> Result<bool> {
        if num_qubits >= usize::BITS as usize - 3 {
            return Ok(false);
        }
        self.fits_bytes(num_qubits, 8)
    }

    /// Whether currently available VRAM holds an `f64` real statevector plus reduction
    /// scratch (9 bytes/amplitude with `parallel`, 17 without).
    pub fn fits_real_statevector_with_scratch(&self, num_qubits: usize) -> Result<bool> {
        #[cfg(feature = "parallel")]
        const SHIFT_GUARD: usize = usize::BITS as usize - 4;
        #[cfg(not(feature = "parallel"))]
        const SHIFT_GUARD: usize = usize::BITS as usize - 5;
        if num_qubits >= SHIFT_GUARD {
            return Ok(false);
        }
        self.fits_bytes(num_qubits, REAL_STATEVECTOR_BYTES_PER_AMPLITUDE)
    }

    /// Free VRAM, synchronizing the stream once if the initial read falls short of
    /// `needed` so queued asynchronous frees from dropped buffers are reclaimed.
    fn vram_available_for(&self, needed: usize) -> Result<usize> {
        let free = self.vram_available()?;
        if needed <= free {
            return Ok(free);
        }
        let _ = self.synchronize();
        self.vram_available()
    }

    fn fits_bytes(&self, num_qubits: usize, bytes_per_amplitude: usize) -> Result<bool> {
        let bytes = (1usize << num_qubits)
            .checked_mul(bytes_per_amplitude)
            .ok_or_else(|| crate::error::PrismError::InvalidParameter {
                message: format!("num_qubits={num_qubits} overflows usize"),
            })?;
        Ok(bytes <= self.vram_available_for(bytes)?)
    }

    /// Fail with a [`ResourceKind::DeviceBytes`](crate::error::ResourceKind::DeviceBytes)
    /// limit when `needed` bytes exceed the free VRAM. `None` (a byte count that
    /// overflows) and a context that cannot report free memory both pass, leaving the
    /// allocation's own error authoritative.
    pub(crate) fn require_device_bytes(
        &self,
        backend: &str,
        operation: String,
        needed: Option<usize>,
    ) -> Result<()> {
        let Some(needed) = needed else {
            return Ok(());
        };
        let Ok(free) = self.vram_available_for(needed) else {
            return Ok(());
        };
        if needed > free {
            return Err(crate::error::PrismError::ResourceLimit(Box::new(
                crate::error::ResourceLimit {
                    backend: backend.to_string(),
                    operation,
                    resource: crate::error::ResourceKind::DeviceBytes,
                    required: needed as u128,
                    limit: free as u128,
                    env_var: None,
                    knob: None,
                    limit_source: crate::limits::LimitSource::Detected,
                },
            )));
        }
        Ok(())
    }

    /// Whether the currently-available VRAM holds a stabilizer tableau for
    /// `num_qubits`.
    ///
    /// The tableau stores `(2n+1)` rows of `2 * ceil(n/64)` u64 words plus one
    /// phase byte per row; the fixed measurement scratch is negligible. Used as
    /// the fail-closed gate for the `Auto` GPU stabilizer leaf.
    pub fn fits_tableau(&self, num_qubits: usize) -> Result<bool> {
        let total_rows = num_qubits.checked_mul(2).and_then(|r| r.checked_add(1));
        let num_words = num_qubits.div_ceil(64).max(1);
        let xz_words = total_rows.and_then(|rows| rows.checked_mul(2 * num_words));
        let bytes = xz_words
            .and_then(|w| w.checked_mul(8))
            .and_then(|b| b.checked_add(total_rows.unwrap_or(usize::MAX)));
        match bytes {
            Some(bytes) => Ok(bytes <= self.vram_available_for(bytes)?),
            None => Ok(false),
        }
    }

    /// Whether currently available VRAM holds a spectral density matrix of `num_qubits`
    /// qubits and up to `max_rank` retained eigenkets plus sector scratch.
    pub fn fits_spectral_dm(&self, num_qubits: usize, max_rank: usize) -> Result<bool> {
        if max_rank == 0 || num_qubits == 0 || num_qubits >= usize::BITS as usize - 6 {
            return Ok(false);
        }
        let Some(ket_bytes) = (1usize << num_qubits)
            .checked_mul(max_rank)
            .and_then(|n| n.checked_mul(16))
        else {
            return Ok(false);
        };
        // Primary ket slab plus packed input and output sector buffers (3x ket slab).
        let Some(needed) = ket_bytes.checked_mul(3) else {
            return Ok(false);
        };
        Ok(needed <= self.vram_available_for(needed)?)
    }

    /// Block until every kernel queued on this context's stream has finished.
    ///
    /// Launches are asynchronous, so a caller timing device work must call
    /// this before reading the clock; a readback synchronizes on its own.
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .stream()?
            .synchronize()
            .map_err(|e| driver_err("synchronize", e))
    }

    /// Totals since this context opened; difference two reads to census one run.
    #[cfg(feature = "bench-internal")]
    pub fn pass_census(&self) -> GpuPassCensus {
        self.device.census()
    }

    pub(crate) fn device(&self) -> &GpuDevice {
        &self.device
    }

    pub(crate) fn launcher_scratch(&self) -> std::sync::MutexGuard<'_, kernels::LauncherScratch> {
        self.launcher_scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Compute a thin complex SVD `A = U * diag(S) * VT` on the device when cuSOLVER is
    /// available. Returns `Ok(false)` when cuSOLVER is unavailable or rejects the input,
    /// leaving the caller to fall back to the host path.
    pub(crate) fn try_svd_complex(
        &self,
        a: &[Complex64],
        m: usize,
        n: usize,
        u_out: &mut Vec<Complex64>,
        s_out: &mut Vec<f64>,
        vt_out: &mut Vec<Complex64>,
    ) -> Result<bool> {
        let mut slot = self
            .cusolver_session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let session = slot.get_or_insert_with(|| cusolver::CuSolverSession::try_new(&self.device));
        let Some(session) = session.as_mut() else {
            return Ok(false);
        };
        session.svd_complex_into(&self.device, a, m, n, u_out, s_out, vt_out)
    }

    /// Run column-major complex GEMM on device pointers through cuBLAS when available.
    ///
    /// # Safety
    /// Pointers and leading dimensions must satisfy [`cublas::CublasSession::zgemm_device`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn try_zgemm_device(
        &self,
        op_a: cublas::CublasOp,
        op_b: cublas::CublasOp,
        m: i32,
        n: i32,
        k: i32,
        alpha: Complex64,
        a_ptr: u64,
        lda: i32,
        b_ptr: u64,
        ldb: i32,
        beta: Complex64,
        c_ptr: u64,
        ldc: i32,
    ) -> Result<bool> {
        let mut slot = self
            .cublas_session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let session = slot.get_or_insert_with(|| cublas::CublasSession::try_new(&self.device));
        let Some(session) = session.as_ref() else {
            return Ok(false);
        };
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            session.zgemm_device(
                op_a, op_b, m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc,
            )
        }
    }

    /// Run strided batched INT8->INT32 GEMM on device pointers through cuBLAS when available.
    ///
    /// # Safety
    /// Pointers and leading dimensions must satisfy
    /// [`cublas::CublasSession::igemm_strided_batched`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn try_igemm_strided_batched(
        &self,
        op_a: cublas::CublasOp,
        op_b: cublas::CublasOp,
        m: i32,
        n: i32,
        k: i32,
        a_ptr: u64,
        lda: i32,
        stride_a: i64,
        b_ptr: u64,
        ldb: i32,
        stride_b: i64,
        c_ptr: u64,
        ldc: i32,
        stride_c: i64,
        batch_count: i32,
    ) -> Result<bool> {
        let mut slot = self
            .cublas_session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let session = slot.get_or_insert_with(|| cublas::CublasSession::try_new(&self.device));
        let Some(session) = session.as_ref() else {
            return Ok(false);
        };
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            session.igemm_strided_batched(
                op_a,
                op_b,
                m,
                n,
                k,
                a_ptr,
                lda,
                stride_a,
                b_ptr,
                ldb,
                stride_b,
                c_ptr,
                ldc,
                stride_c,
                batch_count,
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn stub_for_tests() -> Arc<Self> {
        Arc::new(Self {
            device: Arc::new(GpuDevice::stub_for_tests()),
            launcher_scratch: std::sync::Mutex::new(kernels::LauncherScratch::default()),
            cusolver_session: std::sync::Mutex::new(None),
            cublas_session: std::sync::Mutex::new(None),
        })
    }
}

/// Statevector kernel launches and host copies on one [`GpuContext`]'s stream;
/// `bench-internal` only, not stable API.
#[cfg(feature = "bench-internal")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPassCensus {
    pub launches: u64,
    /// Sweeps over the state; a finalize over block partials is a launch with none.
    pub passes: u64,
    /// Readbacks to the host, each of which waits for every queued kernel to finish.
    pub drains: u64,
    /// Uploads from the host, which return without waiting for the stream.
    pub uploads: u64,
    /// Launches of the dense 4x4 kernel, a subset of `launches`.
    pub dense_2q: u64,
    /// Launches of the mixed shared-memory tile kernel, a subset of `launches`.
    pub tiles: u64,
}

#[cfg(feature = "bench-internal")]
impl std::ops::Sub for GpuPassCensus {
    type Output = Self;

    fn sub(self, earlier: Self) -> Self {
        Self {
            launches: self.launches - earlier.launches,
            passes: self.passes - earlier.passes,
            drains: self.drains - earlier.drains,
            uploads: self.uploads - earlier.uploads,
            dense_2q: self.dense_2q - earlier.dense_2q,
            tiles: self.tiles - earlier.tiles,
        }
    }
}

/// `pending_norm` threshold above which the deferred normalization factor is folded
/// into device amplitudes so repeated measurement collapses never overflow or underflow.
pub(crate) const MAX_PENDING_NORM: f64 = 1e32;

/// Maximum measurements batched in the device measure log before a host readback.
pub(crate) const MEASURE_LOG_MAX_BATCH: usize = 128;

/// Active bounded deferred measurement batch on the device, shared by complex and real
/// GPU statevector backends.
#[derive(Debug)]
pub(crate) struct MeasureDefer {
    pending: Vec<Option<usize>>,
    capacity: usize,
}

impl MeasureDefer {
    pub(crate) fn new(requested_capacity: usize) -> Self {
        let capacity = requested_capacity.clamp(1, MEASURE_LOG_MAX_BATCH);
        Self {
            pending: Vec::with_capacity(capacity),
            capacity,
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub(crate) fn is_full(&self) -> bool {
        self.pending.len() >= self.capacity
    }

    pub(crate) fn push(&mut self, classical_bit: Option<usize>) -> usize {
        let slot = self.pending.len();
        self.pending.push(classical_bit);
        slot
    }

    pub(crate) fn drain_into(&mut self, classical_bits: &mut [bool], outcomes: Vec<bool>) {
        for (bit, outcome) in self.pending.drain(..).zip(outcomes) {
            if let Some(bit) = bit {
                classical_bits[bit] = outcome;
            }
        }
    }
}

/// Device statevector of `2 * 2^num_qubits` interleaved (re, im) f64s.
///
/// As on the CPU statevector backend, measurement collapse accumulates into
/// `pending_norm`, applied at `export_statevector` or `probabilities` time.
#[derive(Debug)]
pub(crate) struct GpuState {
    context: Arc<GpuContext>,
    buffer: GpuBuffer<f64>,
    num_qubits: usize,
    pending_norm: f64,
    /// The `2^n` probabilities, reused across `probabilities()` calls. With `parallel` it
    /// is allocated only below the staged readback threshold.
    probs_scratch: std::cell::RefCell<Option<GpuBuffer<f64>>>,
    /// Measurements decided on the device: the pending norm at index 0, then one outcome
    /// per slot, read back once per run of deferred measurements.
    measure_log: Option<GpuBuffer<f64>>,
    /// Whether `measure_log[0]` holds the pending norm, from the first logged measurement
    /// until its readback; `pending_norm` is stale meanwhile.
    norm_in_log: bool,
}

impl GpuState {
    /// Allocate a fresh |0…0⟩ state on the device bound to `context`.
    ///
    /// Rejects `num_qubits` at or above `usize::BITS - 4`, the bound
    /// [`GpuContext::fits_statevector`] uses, where the 16 bytes per amplitude
    /// overflow `usize`.
    pub(crate) fn new(context: Arc<GpuContext>, num_qubits: usize) -> Result<Self> {
        if num_qubits >= usize::BITS as usize - 4 {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("num_qubits={num_qubits} overflows addressable memory"),
            });
        }
        let len = 2usize << num_qubits;
        let buffer = GpuBuffer::<f64>::alloc_zeros(context.device(), len)?;
        let mut state = Self {
            context: context.clone(),
            buffer,
            num_qubits,
            pending_norm: 1.0,
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        };
        kernels::dense::launch_set_initial_state(&context, &mut state)?;
        Ok(state)
    }

    /// Reset an existing device buffer of equal width to `|0...0>` in place without
    /// freeing or reallocating device memory.
    pub(crate) fn reset_to_zero(&mut self) -> Result<()> {
        let ctx = self.context.clone();
        self.reset_all_zeros()?;
        kernels::dense::launch_set_initial_state(&ctx, self)
    }

    /// Zero all amplitudes and reset deferred norm metadata in place without reallocating.
    pub(crate) fn reset_all_zeros(&mut self) -> Result<()> {
        let ctx = self.context.clone();
        self.buffer.zero(ctx.device())?;
        self.pending_norm = 1.0;
        self.norm_in_log = false;
        Ok(())
    }

    /// Allocate a zero-initialized complex device buffer without setting amplitude 0 to 1.
    pub(crate) fn alloc_zeros(context: Arc<GpuContext>, num_qubits: usize) -> Result<Self> {
        if num_qubits >= usize::BITS as usize - 4 {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("num_qubits={num_qubits} overflows addressable memory"),
            });
        }
        let len = 2usize << num_qubits;
        let buffer = GpuBuffer::<f64>::alloc_zeros(context.device(), len)?;
        Ok(Self {
            context,
            buffer,
            num_qubits,
            pending_norm: 1.0,
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        })
    }

    /// Allocate a device state initialized from host amplitudes. The slice
    /// length must be a power of two of at least 2; callers validate before
    /// converting.
    pub(crate) fn from_host_amplitudes(
        context: Arc<GpuContext>,
        amps: &[Complex64],
    ) -> Result<Self> {
        debug_assert!(amps.len().is_power_of_two() && amps.len() >= 2);
        let num_qubits = amps.len().trailing_zeros() as usize;
        let buffer = GpuBuffer::<f64>::from_host(context.device(), complex_as_interleaved(amps))?;
        Ok(Self {
            context,
            buffer,
            num_qubits,
            pending_norm: 1.0,
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        })
    }

    /// A second device state holding a copy of this one's amplitudes and pending norm.
    pub(crate) fn duplicate(&self) -> Result<Self> {
        let device = self.context.device();
        let mut buffer = GpuBuffer::<f64>::alloc_zeros(device, self.buffer.len())?;
        buffer.copy_from_device(device, &self.buffer)?;
        Ok(Self {
            context: self.context.clone(),
            buffer,
            num_qubits: self.num_qubits,
            pending_norm: self.pending_norm(),
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        })
    }

    pub(crate) fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Multiplicative norm correction deferred from measurement collapse.
    pub(crate) fn pending_norm(&self) -> f64 {
        debug_assert!(
            !self.norm_in_log,
            "pending norm read while the measure log holds it"
        );
        self.pending_norm
    }

    /// Read the amplitudes with `pending_norm` applied. The readback buffer becomes the
    /// returned vector without a conversion copy. With `parallel`, from 18 qubits (4 MiB)
    /// the bytes pass through the device's pinned staging slots on the way in.
    pub(crate) fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let mut raw = vec![0.0_f64; self.buffer.len()];
        self.buffer.copy_to_host(self.context.device(), &mut raw)?;
        let mut out = interleaved_into_complex(raw);
        let norm = self.pending_norm();
        if norm != 1.0 {
            scale_in_place(&mut out, norm, self.num_qubits);
        }
        Ok(out)
    }

    /// Compute per-basis-state probabilities with `pending_norm²` scaling, squared on the
    /// device. Only `2^n` f64s cross PCIe (vs `2·2^n` for raw amplitudes).
    pub(crate) fn probabilities(&self) -> Result<Vec<f64>> {
        kernels::dense::launch_compute_probabilities(&self.context, self)
    }

    pub(crate) fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    pub(crate) fn buffer(&self) -> &GpuBuffer<f64> {
        &self.buffer
    }

    pub(crate) fn buffer_mut(&mut self) -> &mut GpuBuffer<f64> {
        &mut self.buffer
    }

    pub(crate) fn set_pending_norm(&mut self, norm: f64) {
        self.pending_norm = norm;
    }

    pub(crate) fn scale_pending_norm(&mut self, factor: f64) {
        self.pending_norm *= factor;
    }

    /// Fold `pending_norm` into device amplitudes when repeated collapses push it above
    /// [`MAX_PENDING_NORM`].
    pub(crate) fn fold_pending_norm_if_large(&mut self) -> Result<()> {
        let ctx = self.context.clone();
        kernels::real_dense::fold_pending_norm_if_large_common(
            &ctx,
            &mut self.buffer,
            &mut self.pending_norm,
        )
    }

    /// Cached probabilities buffer, `None` until the first caller allocates it. The caller
    /// grows it when `num_qubits` has increased.
    pub(crate) fn probs_scratch(&self) -> std::cell::RefMut<'_, Option<GpuBuffer<f64>>> {
        self.probs_scratch.borrow_mut()
    }
}

/// View complex amplitudes as their interleaved `[re, im, re, im, ...]` f64s.
pub(crate) fn complex_as_interleaved(values: &[Complex64]) -> &[f64] {
    // SAFETY: `Complex64` is `repr(C)` of two `f64` with no padding, so `values` covers
    // exactly `2 * values.len()` initialized f64s at 8-byte alignment, borrowed for the
    // lifetime of the returned slice.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<f64>(), 2 * values.len()) }
}

/// Mutable view of complex amplitudes as interleaved `[re, im, re, im, ...]` f64s.
#[cfg(feature = "distributed")]
pub(crate) fn complex_as_interleaved_mut(values: &mut [Complex64]) -> &mut [f64] {
    // SAFETY: same layout as `complex_as_interleaved`; the mutable borrow is exclusive.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<f64>(), 2 * values.len()) }
}

/// Reinterpret an interleaved `[re, im, re, im, ...]` vector as complex amplitudes
/// without copying. `raw.len()` must be even.
fn interleaved_into_complex(raw: Vec<f64>) -> Vec<Complex64> {
    let len = raw.len() / 2;
    assert_eq!(raw.len(), 2 * len, "interleaved buffer has an odd length");
    let ptr = Box::into_raw(raw.into_boxed_slice()) as *mut f64;
    // SAFETY: `Complex64` is `repr(C)` of two `f64`, so `len` of them occupy exactly the
    // `2 * len` f64s behind `ptr` at the same 8-byte alignment, and every pair is an
    // initialized value. The boxed slice has length equal to its capacity, so the vector
    // built here owns an allocation whose layout (`16 * len` bytes, align 8) matches the
    // one it will free, and the box was consumed by `into_raw` so nothing else frees it.
    unsafe { Vec::from_raw_parts(ptr.cast::<Complex64>(), len, len) }
}

/// Multiply every amplitude by the real `factor`, in parallel above the statevector
/// threshold so a 27 qubit export does not serialize a 2 GiB pass.
fn scale_in_place(amps: &mut [Complex64], factor: f64, num_qubits: usize) {
    let scale_chunk = |chunk: &mut [Complex64]| {
        for a in chunk {
            a.re *= factor;
            a.im *= factor;
        }
    };
    #[cfg(feature = "parallel")]
    if num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
        use rayon::prelude::*;
        amps.par_chunks_mut(crate::platform::MIN_PAR_ELEMS)
            .for_each(scale_chunk);
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = num_qubits;
    scale_chunk(amps);
}

fn driver_err(op: &str, err: impl std::fmt::Display) -> crate::error::PrismError {
    crate::error::PrismError::BackendUnsupported {
        backend: "gpu".to_string(),
        operation: format!("{op}: {err}"),
    }
}

pub(crate) fn alloc_driver_err(
    device: Option<&GpuDevice>,
    op: &str,
    required_bytes: usize,
    err: cudarc::driver::DriverError,
) -> crate::error::PrismError {
    if err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        let limit = device.and_then(|d| d.vram_available().ok()).unwrap_or(0) as u128;
        return crate::error::PrismError::ResourceLimit(Box::new(crate::error::ResourceLimit {
            backend: "gpu".to_string(),
            operation: op.to_string(),
            resource: crate::error::ResourceKind::DeviceBytes,
            required: required_bytes as u128,
            limit,
            env_var: None,
            knob: None,
            limit_source: crate::limits::LimitSource::Detected,
        }));
    }
    driver_err(op, err)
}

/// Device stabilizer tableau.
///
/// The `xz` and `phase` buffers mirror the CPU tableau layout in
/// [`crate::backend::stabilizer::StabilizerBackend`]:
///
/// - `xz`: `(2n+1)` rows × `2 * num_words` u64s per row. Word ordering per row is
///   X-bits in `[0, num_words)` then Z-bits in `[num_words, 2*num_words)`.
/// - `phase`: `(2n+1)` bytes, one per row (0 = +1, 1 = -1).
///
/// `num_words = ceil(n / 64)`. The scratch row at index `2n` is reserved for
/// measurement computations.
#[derive(Debug)]
pub(crate) struct GpuTableau {
    context: Arc<GpuContext>,
    xz: GpuBuffer<u64>,
    phase: GpuBuffer<u8>,
    measure_pivot: GpuBuffer<i32>,
    measure_outcome: GpuBuffer<u8>,
    measure_run: Option<MeasureRunBuffers>,
    num_qubits: usize,
    num_words: usize,
}

/// Device state of a measurement run, allocated on the first run and grown only when
/// a longer run needs it. `run` holds the u32 layout `stabilizer.cu` documents under
/// "Measurement runs"; `mask` and `acc` hold one word per row half.
#[derive(Debug)]
pub(crate) struct MeasureRunBuffers {
    pub(crate) run: GpuBuffer<u32>,
    pub(crate) mask: GpuBuffer<u64>,
    pub(crate) acc: GpuBuffer<u64>,
}

impl GpuTableau {
    /// Allocate a fresh identity tableau on the device bound to `context`.
    pub(crate) fn new(context: Arc<GpuContext>, num_qubits: usize) -> Result<Self> {
        let num_words = num_qubits.div_ceil(64);
        let total_rows = 2 * num_qubits + 1;
        let xz_len = total_rows * 2 * num_words.max(1);
        let phase_len = total_rows;

        let xz = GpuBuffer::<u64>::alloc_zeros(context.device(), xz_len)?;
        let phase = GpuBuffer::<u8>::alloc_zeros(context.device(), phase_len)?;
        let measure_pivot = GpuBuffer::<i32>::alloc_zeros(context.device(), 1)?;
        let measure_outcome = GpuBuffer::<u8>::alloc_zeros(context.device(), 1)?;

        let mut tableau = Self {
            context: context.clone(),
            xz,
            phase,
            measure_pivot,
            measure_outcome,
            measure_run: None,
            num_qubits,
            num_words,
        };
        kernels::stabilizer::launch_set_initial_tableau(&context, &mut tableau)?;
        Ok(tableau)
    }

    pub(crate) fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Number of u64 words per bit-packed row half (ceil(n / 64)).
    pub(crate) fn num_words(&self) -> usize {
        self.num_words
    }

    pub(crate) fn xz_mut(&mut self) -> &mut GpuBuffer<u64> {
        &mut self.xz
    }

    pub(crate) fn xz_phase_mut(&mut self) -> (&mut GpuBuffer<u64>, &mut GpuBuffer<u8>) {
        (&mut self.xz, &mut self.phase)
    }

    /// The second buffer is the pivot sentinel scratch `stab_measure_find_pivot` writes.
    pub(crate) fn xz_pivot_mut(&mut self) -> (&mut GpuBuffer<u64>, &mut GpuBuffer<i32>) {
        (&mut self.xz, &mut self.measure_pivot)
    }

    /// The third buffer is the one-byte deterministic outcome scratch.
    pub(crate) fn xz_phase_outcome_mut(
        &mut self,
    ) -> (&mut GpuBuffer<u64>, &mut GpuBuffer<u8>, &mut GpuBuffer<u8>) {
        (&mut self.xz, &mut self.phase, &mut self.measure_outcome)
    }

    /// Make the measurement run buffers hold at least `run_len` words, keeping the
    /// current allocation when it already does.
    pub(crate) fn ensure_measure_run(&mut self, run_len: usize) -> Result<()> {
        let device = self.context.device();
        match &mut self.measure_run {
            Some(bufs) if bufs.run.len() >= run_len => {}
            Some(bufs) => bufs.run = GpuBuffer::alloc_zeros(device, run_len)?,
            None => {
                self.measure_run = Some(MeasureRunBuffers {
                    run: GpuBuffer::alloc_zeros(device, run_len)?,
                    mask: GpuBuffer::alloc_zeros(device, self.num_words.max(1))?,
                    acc: GpuBuffer::alloc_zeros(device, self.num_words.max(1))?,
                });
            }
        }
        Ok(())
    }

    /// Borrow the rows, phases and measurement run buffers together.
    ///
    /// # Panics
    /// When [`Self::ensure_measure_run`] has not run on this tableau.
    pub(crate) fn xz_phase_run_mut(
        &mut self,
    ) -> (
        &mut GpuBuffer<u64>,
        &mut GpuBuffer<u8>,
        &mut MeasureRunBuffers,
    ) {
        let run = self
            .measure_run
            .as_mut()
            .expect("ensure_measure_run allocates the run buffers first");
        (&mut self.xz, &mut self.phase, run)
    }

    pub(crate) fn total_rows(&self) -> usize {
        2 * self.num_qubits + 1
    }

    /// Copy the tableau to host in the CPU `StabilizerBackend` layout, reading each phase
    /// byte as `b != 0`.
    pub(crate) fn copy_to_host(&self) -> Result<(Vec<u64>, Vec<bool>)> {
        let device = self.context.device();
        let mut xz = vec![0u64; self.xz.len()];
        self.xz.copy_to_host(device, &mut xz)?;
        let mut phase_bytes = vec![0u8; self.phase.len()];
        self.phase.copy_to_host(device, &mut phase_bytes)?;
        let phase = phase_bytes.iter().map(|&b| b != 0).collect();
        Ok((xz, phase))
    }

    /// Upload host `xz` and `phase` buffers, in the `copy_to_host` layout,
    /// into the device tableau.
    pub(crate) fn copy_from_host(&mut self, xz: &[u64], phase: &[bool]) -> Result<()> {
        let device = self.context.device();
        self.xz.copy_from_host(device, xz)?;
        let phase_bytes: Vec<u8> = phase.iter().map(|&b| u8::from(b)).collect();
        self.phase.copy_from_host(device, &phase_bytes)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;
