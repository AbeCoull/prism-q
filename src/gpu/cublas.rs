//! Dynamic cuBLAS loader for optional GPU complex GEMM and batched INT8 Tensor Core GEMM.
//!
//! Loaded at run time from CUDA 13, 12, or 11 toolkit libraries so builds with `gpu`
//! enabled link and run on hosts without cuBLAS, falling back to device kernels when the
//! library is absent.

use std::ffi::{c_int, c_longlong, c_void};
#[cfg(windows)]
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaStream};
use num_complex::Complex64;

use crate::error::Result;

use super::device::GpuDevice;
use super::driver_err;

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

const CUDA_R_8I: c_int = 3;
const CUDA_R_32I: c_int = 10;
const CUBLAS_COMPUTE_32I: c_int = 70;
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

#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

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
            gemm_strided_batched_ex: symbol!(b"cublasGemmStridedBatchedEx\0"),
            _library: library,
        })
    }

    fn load_path(path: &std::ffi::OsStr) -> Option<Self> {
        // SAFETY: loading cuBLAS runs only its library initializers and asks nothing of
        // this process.
        let library = unsafe { libloading::Library::new(path) }.ok()?;
        Self::from_library(library)
    }

    #[cfg(windows)]
    fn load_path_with_dir(path: &std::ffi::OsStr) -> Option<Self> {
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        // SAFETY: loading cuBLAS from an explicit `CUDA_PATH` file uses DLL search flags
        // so sibling `cublasLt` resolves from the same directory.
        let win_lib =
            unsafe { libloading::os::windows::Library::load_with_flags(path, flags) }.ok()?;
        Self::from_library(win_lib.into())
    }

    fn discover() -> Option<Self> {
        for &name in LIBRARY_NAMES {
            if let Some(api) = Self::load_path(std::ffi::OsStr::new(name)) {
                return Some(api);
            }
        }
        #[cfg(windows)]
        if let Some(cuda_path) = std::env::var_os("CUDA_PATH") {
            let root = PathBuf::from(cuda_path);
            for sub in ["bin\\x64", "bin"] {
                for &name in LIBRARY_NAMES {
                    let candidate = root.join(sub).join(name);
                    if candidate.is_file()
                        && let Some(api) = Self::load_path_with_dir(candidate.as_os_str())
                    {
                        return Some(api);
                    }
                }
            }
        }
        None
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
        let alpha_val = [alpha.re, alpha.im];
        let beta_val = [beta.re, beta.im];
        // SAFETY: same contract as the enclosing unsafe fn.
        let status = unsafe {
            (self.handle.api.zgemm)(
                self.handle.raw,
                op_a as c_int,
                op_b as c_int,
                m as c_int,
                n as c_int,
                k as c_int,
                alpha_val.as_ptr().cast(),
                a_ptr as *const c_void,
                lda as c_int,
                b_ptr as *const c_void,
                ldb as c_int,
                beta_val.as_ptr().cast(),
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
}
