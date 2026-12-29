//! Dynamic cuBLAS loader for optional GPU complex GEMM and batched INT8 Tensor Core GEMM.
//!
//! Loaded at run time from CUDA 13, 12, or 11 toolkit libraries so builds with `gpu`
//! enabled link and run on hosts without cuBLAS, falling back to device kernels when the
//! library is absent.

use std::ffi::{c_int, c_longlong, c_void};
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaStream};
use num_complex::Complex64;

use crate::error::Result;

use super::device::GpuDevice;
use super::{driver_err, load_cuda_library};

type HandleRaw = *mut c_void;
type Status = c_int;

const SUCCESS: Status = 0;

/// Matrix transpose option matching `cublasOperation_t`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CublasOp {
    None = 0,
    Transpose = 1,
    ConjTranspose = 2,
}

/// `cuDoubleComplex` scalar argument. cuBLAS reads it with aligned loads, so passing a
/// pointer to 8-byte aligned data crashes on some stack layouts.
#[repr(C, align(16))]
struct CublasComplex([f64; 2]);

const CUDA_R_8I: c_int = 3;
const CUDA_R_32I: c_int = 10;
const CUBLAS_COMPUTE_32I: c_int = 72;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

#[cfg(windows)]
const LIBRARY_NAMES: &[&str] = &["cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"];
#[cfg(not(windows))]
const LIBRARY_NAMES: &[&str] = &[
    "libcublas.so.13",
    "libcublas.so.12",
    "libcublas.so.11",
    "libcublas.so",
];

struct Api {
    _library: libloading::Library,
    create: unsafe extern "C" fn(*mut HandleRaw) -> Status,
    destroy: unsafe extern "C" fn(HandleRaw) -> Status,
    set_stream: unsafe extern "C" fn(HandleRaw, *mut c_void) -> Status,
    zgemm: unsafe extern "C" fn(
        HandleRaw,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        *const c_void,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
    ) -> Status,
    dgemm: unsafe extern "C" fn(
        HandleRaw,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f64,
        *const f64,
        c_int,
        *const f64,
        c_int,
        *const f64,
        *mut f64,
        c_int,
    ) -> Status,
    gemm_strided_batched_ex: unsafe extern "C" fn(
        HandleRaw,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        c_longlong,
        *const c_void,
        c_int,
        c_int,
        c_longlong,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_longlong,
        c_int,
        c_int,
        c_int,
    ) -> Status,
}

// SAFETY: `Api` holds only immutable function pointers into `_library` and the loaded
// library handle itself; cuBLAS entry points are thread-safe across distinct handles.
unsafe impl Send for Api {}
// SAFETY: same as `Send` above; no interior mutable state exists in `Api`.
unsafe impl Sync for Api {}

impl Api {
    fn from_library(library: libloading::Library) -> Option<Self> {
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: each symbol matches the documented cuBLAS C ABI across CUDA 11,
                // 12, and 13, and the function pointer lives no longer than `_library`.
                *unsafe { library.get($name) }.ok()?
            };
        }
        Some(Api {
            create: symbol!(b"cublasCreate_v2\0"),
            destroy: symbol!(b"cublasDestroy_v2\0"),
            set_stream: symbol!(b"cublasSetStream_v2\0"),
            zgemm: symbol!(b"cublasZgemm_v2\0"),
            dgemm: symbol!(b"cublasDgemm_v2\0"),
            gemm_strided_batched_ex: symbol!(b"cublasGemmStridedBatchedEx\0"),
            _library: library,
        })
    }

    fn discover() -> Option<Self> {
        load_cuda_library(LIBRARY_NAMES, Self::from_library)
    }
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(Api::discover).as_ref()
}

/// Whether a cuBLAS shared library is discoverable in this process.
pub(crate) fn present() -> bool {
    api().is_some()
}

struct OwnedHandle {
    api: &'static Api,
    raw: HandleRaw,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
}

// SAFETY: `OwnedHandle` is guarded by a `Mutex` inside `GpuContext`, so only one thread
// drives cuBLAS calls through it at a time, and `ctx` keeps the CUDA context alive and
// bound for destruction.
unsafe impl Send for OwnedHandle {}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            let _ = self.stream.synchronize();
            // SAFETY: `self.raw` came from `cublasCreate_v2` on `self.ctx`, which is
            // bound above, `self.stream` has drained any queued cuBLAS work, and `ctx`
            // stays live until after `destroy` returns.
            let _ = unsafe { (self.api.destroy)(self.raw) };
        }
    }
}

/// Reusable cuBLAS handle bound to one `GpuDevice`'s stream.
pub(crate) struct CublasSession {
    handle: OwnedHandle,
}

impl CublasSession {
    pub(crate) fn try_new(device: &GpuDevice) -> Option<Self> {
        let api = api()?;
        let stream = Arc::clone(device.stream().ok()?);
        let ctx = Arc::clone(stream.context());
        ctx.bind_to_thread().ok()?;
        let mut raw: HandleRaw = std::ptr::null_mut();
        // SAFETY: `cublasCreate_v2` writes the new handle into `raw` on the active CUDA
        // context bound above.
        if unsafe { (api.create)(&mut raw) } != SUCCESS || raw.is_null() {
            return None;
        }
        let handle = OwnedHandle {
            api,
            raw,
            stream,
            ctx,
        };
        // SAFETY: `handle.raw` is live and `handle.stream.cu_stream()` is a valid
        // `CUstream` on the same CUDA context.
        if unsafe { (api.set_stream)(handle.raw, handle.stream.cu_stream() as *mut c_void) }
            != SUCCESS
        {
            return None;
        }
        Some(Self { handle })
    }

    /// Column-major complex `C = alpha * op(A) * op(B) + beta * C` on device pointers.
    ///
    /// # Safety
    /// `a_ptr`, `b_ptr`, and `c_ptr` must be valid device addresses in this session's
    /// CUDA context covering the column-major matrices described by `(op_a, op_b, m, n, k,
    /// lda, ldb, ldc)`, with `c_ptr` disjoint from `a_ptr` and `b_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn zgemm_device(
        &self,
        op_a: CublasOp,
        op_b: CublasOp,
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
        self.handle
            .ctx
            .bind_to_thread()
            .map_err(|e| driver_err("cublas bind", e))?;
        let alpha_val = CublasComplex([alpha.re, alpha.im]);
        let beta_val = CublasComplex([beta.re, beta.im]);
        // SAFETY: same contract as the enclosing unsafe fn.
        let status = unsafe {
            (self.handle.api.zgemm)(
                self.handle.raw,
                op_a as c_int,
                op_b as c_int,
                m as c_int,
                n as c_int,
                k as c_int,
                (&raw const alpha_val).cast(),
                a_ptr as *const c_void,
                lda as c_int,
                b_ptr as *const c_void,
                ldb as c_int,
                (&raw const beta_val).cast(),
                c_ptr as *mut c_void,
                ldc as c_int,
            )
        };
        Ok(status == SUCCESS)
    }

    /// Strided batched INT8->INT32 Tensor Core GEMM `C_b = op(A_b) * op(B_b)`.
    ///
    /// # Safety
    /// `a_ptr`, `b_ptr`, and `c_ptr` must be valid device addresses in this session's
    /// CUDA context covering `batch_count` strided matrices with dimensions `(m, n, k)`
    /// and leading dimensions `(lda, ldb, ldc)` matching `op_a` and `op_b`, with `c_ptr`
    /// disjoint from `a_ptr` and `b_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn igemm_strided_batched(
        &self,
        op_a: CublasOp,
        op_b: CublasOp,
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
        self.handle
            .ctx
            .bind_to_thread()
            .map_err(|e| driver_err("cublas bind", e))?;
        let alpha: i32 = 1;
        let beta: i32 = 0;
        // SAFETY: same contract as the enclosing unsafe fn.
        let status = unsafe {
            (self.handle.api.gemm_strided_batched_ex)(
                self.handle.raw,
                op_a as c_int,
                op_b as c_int,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha as *const i32).cast(),
                a_ptr as *const c_void,
                CUDA_R_8I,
                lda as c_int,
                stride_a as c_longlong,
                b_ptr as *const c_void,
                CUDA_R_8I,
                ldb as c_int,
                stride_b as c_longlong,
                (&beta as *const i32).cast(),
                c_ptr as *mut c_void,
                CUDA_R_32I,
                ldc as c_int,
                stride_c as c_longlong,
                batch_count as c_int,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        Ok(status == SUCCESS)
    }

    /// Column-major real `C = alpha * op(A) * op(B) + beta * C` on device pointers.
    ///
    /// # Safety
    /// `a_ptr`, `b_ptr`, and `c_ptr` must be valid device addresses in this session's
    /// CUDA context covering the column-major `f64` matrices described by `(op_a, op_b,
    /// m, n, k, lda, ldb, ldc)`, with `c_ptr` disjoint from `a_ptr` and `b_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn dgemm_device(
        &self,
        op_a: CublasOp,
        op_b: CublasOp,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a_ptr: u64,
        lda: i32,
        b_ptr: u64,
        ldb: i32,
        beta: f64,
        c_ptr: u64,
        ldc: i32,
    ) -> Result<bool> {
        self.handle
            .ctx
            .bind_to_thread()
            .map_err(|e| driver_err("cublas bind", e))?;
        // SAFETY: same contract as the enclosing unsafe fn.
        let status = unsafe {
            (self.handle.api.dgemm)(
                self.handle.raw,
                op_a as c_int,
                op_b as c_int,
                m as c_int,
                n as c_int,
                k as c_int,
                &alpha,
                a_ptr as *const f64,
                lda as c_int,
                b_ptr as *const f64,
                ldb as c_int,
                &beta,
                c_ptr as *mut f64,
                ldc as c_int,
            )
        };
        Ok(status == SUCCESS)
    }
}

impl super::GpuContext {
    /// Run real double-precision GEMM on device pointers through cuBLAS when available.
    ///
    /// # Safety
    /// Pointers and leading dimensions must satisfy [`CublasSession::dgemm_device`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn try_dgemm_device(
        &self,
        op_a: CublasOp,
        op_b: CublasOp,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a_ptr: u64,
        lda: i32,
        b_ptr: u64,
        ldb: i32,
        beta: f64,
        c_ptr: u64,
        ldc: i32,
    ) -> Result<bool> {
        let mut slot = self
            .cublas_session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let session = slot.get_or_insert_with(|| CublasSession::try_new(&self.device));
        let Some(session) = session.as_ref() else {
            return Ok(false);
        };
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            session.dgemm_device(
                op_a, op_b, m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc,
            )
        }
    }
}
