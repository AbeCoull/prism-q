//! Dynamic cuSOLVER loader for optional GPU complex SVD offload.
//!
//! Loaded at run time from CUDA 12 or CUDA 11/13 toolkit libraries so builds with
//! `gpu` enabled still link and run on hosts without cuSOLVER, falling back to the
//! CPU SVD path whenever the library is absent or a call fails.

use std::ffi::{c_char, c_int, c_void};
#[cfg(windows)]
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, DevicePtrMut};
use num_complex::Complex64;

use crate::error::Result;

use super::device::GpuDevice;
use super::driver_err;
use super::memory::GpuBuffer;

type HandleRaw = *mut c_void;
type Status = c_int;

const SUCCESS: Status = 0;

#[cfg(windows)]
const LIBRARY_NAMES: &[&str] = &[
    "cusolver64_12.dll",
    "cusolver64_13.dll",
    "cusolver64_11.dll",
];
#[cfg(not(windows))]
const LIBRARY_NAMES: &[&str] = &[
    "libcusolver.so.12",
    "libcusolver.so.13",
    "libcusolver.so.11",
    "libcusolver.so",
];

struct Api {
    _library: libloading::Library,
    create: unsafe extern "C" fn(*mut HandleRaw) -> Status,
    destroy: unsafe extern "C" fn(HandleRaw) -> Status,
    set_stream: unsafe extern "C" fn(HandleRaw, *mut c_void) -> Status,
    zgesvd_buffer_size: unsafe extern "C" fn(HandleRaw, c_int, c_int, *mut c_int) -> Status,
    zgesvd: unsafe extern "C" fn(
        HandleRaw,
        c_char,
        c_char,
        c_int,
        c_int,
        *mut c_void,
        c_int,
        *mut f64,
        *mut c_void,
        c_int,
        *mut c_void,
        c_int,
        *mut c_void,
        c_int,
        *mut f64,
        *mut c_int,
    ) -> Status,
}

// SAFETY: `Api` holds only immutable function pointers into `_library` and the loaded
// library handle itself; cuSOLVER entry points are thread-safe to invoke across handles.
unsafe impl Send for Api {}
// SAFETY: same as `Send` above; no interior mutable state exists in `Api`.
unsafe impl Sync for Api {}

impl Api {
    fn load_path(path: &std::ffi::OsStr) -> Option<Self> {
        // SAFETY: loading cuSOLVER runs only its library initializers and asks nothing
        // of this process.
        let library = unsafe { libloading::Library::new(path) }.ok()?;
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: each symbol matches the documented cuSOLVER C ABI across CUDA
                // 11, 12, and 13, and the function pointer lives no longer than `_library`.
                *unsafe { library.get($name) }.ok()?
            };
        }
        Some(Api {
            create: symbol!(b"cusolverDnCreate\0"),
            destroy: symbol!(b"cusolverDnDestroy\0"),
            set_stream: symbol!(b"cusolverDnSetStream\0"),
            zgesvd_buffer_size: symbol!(b"cusolverDnZgesvd_bufferSize\0"),
            zgesvd: symbol!(b"cusolverDnZgesvd\0"),
            _library: library,
        })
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
                        && let Some(api) = Self::load_path(candidate.as_os_str())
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

/// Whether a cuSOLVER shared library is discoverable in this process.
pub(crate) fn present() -> bool {
    api().is_some()
}

struct OwnedHandle {
    api: &'static Api,
    raw: HandleRaw,
    ctx: Arc<CudaContext>,
}

// SAFETY: `OwnedHandle` is guarded by a `Mutex` inside `GpuContext`, so only one thread
// drives cuSOLVER calls through it at a time, and `ctx` keeps the CUDA context alive
// and bound for destruction.
unsafe impl Send for OwnedHandle {}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            // SAFETY: `self.raw` came from `cusolverDnCreate` on `self.ctx`, which is
            // bound above and stays live until after `destroy` returns.
            let _ = unsafe { (self.api.destroy)(self.raw) };
        }
    }
}

/// Reusable cuSOLVER handle and grow-only device scratch buffers for complex SVD.
pub(crate) struct CuSolverSession {
    handle: OwnedHandle,
    d_a: Option<GpuBuffer<f64>>,
    d_s: Option<GpuBuffer<f64>>,
    d_u: Option<GpuBuffer<f64>>,
    d_vt: Option<GpuBuffer<f64>>,
    d_work: Option<GpuBuffer<f64>>,
    d_rwork: Option<GpuBuffer<f64>>,
    d_info: Option<GpuBuffer<i32>>,
    host_scratch: Vec<Complex64>,
    host_vt_cm: Vec<Complex64>,
}

impl CuSolverSession {
    pub(crate) fn try_new(device: &GpuDevice) -> Option<Self> {
        let api = api()?;
        let stream = device.stream().ok()?;
        let ctx = Arc::clone(stream.context());
        ctx.bind_to_thread().ok()?;
        let mut raw: HandleRaw = std::ptr::null_mut();
        // SAFETY: `cusolverDnCreate` writes the new handle into `raw` on the active
        // CUDA context bound above.
        if unsafe { (api.create)(&mut raw) } != SUCCESS || raw.is_null() {
            return None;
        }
        let handle = OwnedHandle { api, raw, ctx };
        // SAFETY: `handle.raw` is live and `stream.cu_stream()` is a valid `CUstream` on the
        // same CUDA context.
        if unsafe { (api.set_stream)(handle.raw, stream.cu_stream() as *mut c_void) } != SUCCESS {
            return None;
        }
        Some(Self {
            handle,
            d_a: None,
            d_s: None,
            d_u: None,
            d_vt: None,
            d_work: None,
            d_rwork: None,
            d_info: None,
            host_scratch: Vec::new(),
            host_vt_cm: Vec::new(),
        })
    }

    fn ensure_f64<'a>(
        slot: &'a mut Option<GpuBuffer<f64>>,
        device: &GpuDevice,
        min_len: usize,
    ) -> Result<&'a mut GpuBuffer<f64>> {
        let len = min_len.max(1);
        let needs_alloc = slot.as_ref().is_none_or(|b| b.len() < len);
        if needs_alloc {
            *slot = Some(GpuBuffer::alloc_zeros(device, len)?);
        }
        Ok(slot.as_mut().expect("buffer allocated above"))
    }

    fn ensure_i32<'a>(
        slot: &'a mut Option<GpuBuffer<i32>>,
        device: &GpuDevice,
        min_len: usize,
    ) -> Result<&'a mut GpuBuffer<i32>> {
        let len = min_len.max(1);
        let needs_alloc = slot.as_ref().is_none_or(|b| b.len() < len);
        if needs_alloc {
            *slot = Some(GpuBuffer::alloc_zeros(device, len)?);
        }
        Ok(slot.as_mut().expect("buffer allocated above"))
    }

    /// Compute the thin SVD `A = U * diag(S) * VT` of column-major `a` (`m` by `n`) on the
    /// device, writing column-major `U` (`m` by `k`), descending `S` (`k`), and row-major
    /// `VT` (`k` by `n`). Returns `Ok(false)` if cuSOLVER rejects the input or fails to
    /// converge so the caller can fall back to CPU SVD.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn svd_complex_into(
        &mut self,
        device: &GpuDevice,
        a: &[Complex64],
        m: usize,
        n: usize,
        u_out: &mut Vec<Complex64>,
        s_out: &mut Vec<f64>,
        vt_out: &mut Vec<Complex64>,
    ) -> Result<bool> {
        let k = m.min(n);
        if k == 0 {
            u_out.clear();
            s_out.clear();
            vt_out.clear();
            return Ok(true);
        }

        // cusolverDnZgesvd requires nrows >= ncols; transpose-conjugate wide matrices.
        let transposed = m < n;
        let (rows, cols) = if transposed { (n, m) } else { (m, n) };
        let (Ok(rows_i), Ok(cols_i)) = (c_int::try_from(rows), c_int::try_from(cols)) else {
            return Ok(false);
        };

        let stream = device.stream()?;
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver_err("cusolver_svd bind_to_thread", e))?;
        let api = self.handle.api;
        let mut lwork: c_int = 0;
        // SAFETY: `handle.raw` is valid on the context bound above and `rows_i >= cols_i > 0`.
        let status =
            unsafe { (api.zgesvd_buffer_size)(self.handle.raw, rows_i, cols_i, &mut lwork) };
        if status != SUCCESS || lwork < 0 {
            return Ok(false);
        }
        let lwork_cplx = lwork as usize;

        let a_src: &[Complex64] = if transposed {
            self.host_scratch
                .resize(rows * cols, Complex64::new(0.0, 0.0));
            for col in 0..n {
                for row in 0..m {
                    self.host_scratch[row * n + col] = a[col * m + row].conj();
                }
            }
            &self.host_scratch[..rows * cols]
        } else {
            &a[..rows * cols]
        };

        let a_f64_len = rows * cols * 2;
        let u_f64_len = rows * cols * 2;
        let vt_f64_len = cols * cols * 2;
        let work_f64_len = lwork_cplx.max(1) * 2;

        let d_a = Self::ensure_f64(&mut self.d_a, device, a_f64_len)?;
        let d_s = Self::ensure_f64(&mut self.d_s, device, cols)?;
        let d_u = Self::ensure_f64(&mut self.d_u, device, u_f64_len)?;
        let d_vt = Self::ensure_f64(&mut self.d_vt, device, vt_f64_len)?;
        let d_work = Self::ensure_f64(&mut self.d_work, device, work_f64_len)?;
        let d_rwork = Self::ensure_f64(&mut self.d_rwork, device, cols)?;
        let d_info = Self::ensure_i32(&mut self.d_info, device, 1)?;

        stream
            .memcpy_htod(
                complex_as_f64(a_src),
                &mut d_a.raw_mut().slice_mut(0..a_f64_len),
            )
            .map_err(|e| driver_err("cusolver_svd htod", e))?;

        let svd_status = {
            let (a_ptr, _g_a) = d_a.raw_mut().device_ptr_mut(stream);
            let (s_ptr, _g_s) = d_s.raw_mut().device_ptr_mut(stream);
            let (u_ptr, _g_u) = d_u.raw_mut().device_ptr_mut(stream);
            let (vt_ptr, _g_vt) = d_vt.raw_mut().device_ptr_mut(stream);
            let (work_ptr, _g_w) = d_work.raw_mut().device_ptr_mut(stream);
            let (rwork_ptr, _g_rw) = d_rwork.raw_mut().device_ptr_mut(stream);
            let (info_ptr, _g_info) = d_info.raw_mut().device_ptr_mut(stream);
            // SAFETY: every pointer targets a live device allocation on this stream sized at
            // least as large as `cusolverDnZgesvd` requires for `(rows_i, cols_i)` with
            // `jobu = 'S'`, `jobvt = 'S'`, and `lwork` queried from `zgesvd_buffer_size`.
            unsafe {
                (api.zgesvd)(
                    self.handle.raw,
                    b'S' as c_char,
                    b'S' as c_char,
                    rows_i,
                    cols_i,
                    a_ptr as *mut c_void,
                    rows_i,
                    s_ptr as *mut f64,
                    u_ptr as *mut c_void,
                    rows_i,
                    vt_ptr as *mut c_void,
                    cols_i,
                    work_ptr as *mut c_void,
                    lwork,
                    rwork_ptr as *mut f64,
                    info_ptr as *mut c_int,
                )
            }
        };
        if svd_status != SUCCESS {
            return Ok(false);
        }

        let mut info = [0i32; 1];
        stream
            .memcpy_dtoh(&d_info.raw().slice(0..1), &mut info)
            .map_err(|e| driver_err("cusolver_svd devInfo dtoh", e))?;
        if info[0] != 0 {
            return Ok(false);
        }

        s_out.resize(k, 0.0);
        stream
            .memcpy_dtoh(&d_s.raw().slice(0..k), &mut s_out[..k])
            .map_err(|e| driver_err("cusolver_svd S dtoh", e))?;
        if !s_out.iter().all(|x| x.is_finite()) {
            return Ok(false);
        }

        u_out.resize(m * k, Complex64::new(0.0, 0.0));
        vt_out.resize(k * n, Complex64::new(0.0, 0.0));

        if !transposed {
            // U is column-major m x k; VT from cuSOLVER is column-major k x n.
            stream
                .memcpy_dtoh(
                    &d_u.raw().slice(0..u_f64_len),
                    complex_as_f64_mut(&mut u_out[..m * k]),
                )
                .map_err(|e| driver_err("cusolver_svd U dtoh", e))?;
            self.host_vt_cm.resize(k * n, Complex64::new(0.0, 0.0));
            stream
                .memcpy_dtoh(
                    &d_vt.raw().slice(0..vt_f64_len),
                    complex_as_f64_mut(&mut self.host_vt_cm[..k * n]),
                )
                .map_err(|e| driver_err("cusolver_svd VT dtoh", e))?;
            for col in 0..n {
                for row in 0..k {
                    vt_out[row * n + col] = self.host_vt_cm[col * k + row];
                }
            }
        } else {
            // Decomposed A^H = U_adj (n x m) * S * VT_adj (m x m), so A = VT_adj^H * S * U_adj^H.
            // Column-major U = VT_adj^H has U[col * m + row] = conj(VT_adj_cm[row * m + col]).
            self.host_vt_cm.resize(k * k, Complex64::new(0.0, 0.0));
            stream
                .memcpy_dtoh(
                    &d_vt.raw().slice(0..vt_f64_len),
                    complex_as_f64_mut(&mut self.host_vt_cm[..k * k]),
                )
                .map_err(|e| driver_err("cusolver_svd VT_adj dtoh", e))?;
            for col in 0..k {
                for row in 0..k {
                    u_out[col * k + row] = self.host_vt_cm[row * k + col].conj();
                }
            }
            // Row-major VT = U_adj^H has VT[row * n + col] = conj(U_adj_cm[row * n + col]).
            stream
                .memcpy_dtoh(
                    &d_u.raw().slice(0..u_f64_len),
                    complex_as_f64_mut(&mut vt_out[..k * n]),
                )
                .map_err(|e| driver_err("cusolver_svd U_adj dtoh", e))?;
            for z in &mut vt_out[..k * n] {
                *z = z.conj();
            }
        }

        let finite = |z: &Complex64| z.re.is_finite() && z.im.is_finite();
        Ok(u_out.iter().all(finite) && vt_out.iter().all(finite))
    }
}

fn complex_as_f64(slice: &[Complex64]) -> &[f64] {
    // SAFETY: `Complex64` is `#[repr(C)] { re: f64, im: f64 }`, matching two contiguous `f64`
    // values with identical alignment.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<f64>(), slice.len() * 2) }
}

fn complex_as_f64_mut(slice: &mut [Complex64]) -> &mut [f64] {
    // SAFETY: `Complex64` is `#[repr(C)] { re: f64, im: f64 }`, matching two contiguous `f64`
    // values with identical alignment; mutable borrow preserves exclusive access.
    unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f64>(), slice.len() * 2) }
}
