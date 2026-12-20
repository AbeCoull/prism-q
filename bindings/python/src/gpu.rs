//! Opaque handle to a CUDA execution context. The class exists in every build;
//! without the `gpu` feature its constructor raises `PrismError`, so the Python API
//! does not change between wheels.

use pyo3::prelude::*;

use crate::error::{PyPrismError, PyPrismResult};

/// Handle to one CUDA device and its compiled kernel module, passed to the
/// `BackendKind` GPU constructors. Construction is the point where a missing or
/// unusable device is reported; reuse one handle across simulations to compile
/// kernels once.
#[pyclass(name = "GpuContext", module = "prism_q", frozen)]
pub struct PyGpuContext {
    device_id: usize,
    #[cfg(feature = "gpu")]
    pub(crate) inner: std::sync::Arc<prism_q::gpu::GpuContext>,
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn unsupported() -> PyPrismError {
    PyPrismError(prism_q::PrismError::IncompatibleBackend {
        backend: "gpu".into(),
        reason: "this build was built without GPU support; rebuild the bindings with the \
                 `gpu` feature"
            .into(),
    })
}

/// Point a failure at the CUDA extras when NVRTC is among what is missing.
#[cfg(feature = "gpu")]
fn with_nvrtc_hint(err: prism_q::PrismError) -> PyErr {
    let err = match err {
        prism_q::PrismError::IncompatibleBackend { backend, reason }
            if !prism_q::gpu::nvrtc_available() =>
        {
            prism_q::PrismError::IncompatibleBackend {
                backend,
                reason: format!(
                    "{reason}. `pip install \"prism-q[cuda12]\"` or `pip install \"prism-q[cuda13]\"` provides NVRTC"
                ),
            }
        }
        other => other,
    };
    PyPrismError(err).into()
}

#[cfg(feature = "gpu")]
fn preload_linalg(py: Python<'_>) {
    let _ = py
        .import("prism_q._cuda")
        .and_then(|module| module.call_method0("preload_linalg"));
}

#[cfg(feature = "gpu")]
pub(crate) fn open_gpu_context(
    py: Python<'_>,
    device_id: usize,
) -> PyResult<std::sync::Arc<prism_q::gpu::GpuContext>> {
    let open = || py.detach(|| prism_q::gpu::GpuContext::new(device_id));
    let inner = match open() {
        Ok(inner) => inner,
        Err(err) => {
            if prism_q::gpu::nvrtc_available()
                || py
                    .import("prism_q._cuda")?
                    .call_method0("preload_nvrtc")?
                    .is_none()
            {
                return Err(with_nvrtc_hint(err));
            }
            open().map_err(with_nvrtc_hint)?
        }
    };
    preload_linalg(py);
    Ok(inner)
}

#[pymethods]
impl PyGpuContext {
    #[new]
    #[pyo3(signature = (device_id = 0))]
    fn new(py: Python<'_>, device_id: usize) -> PyResult<Self> {
        #[cfg(feature = "gpu")]
        {
            let inner = open_gpu_context(py, device_id)?;
            Ok(Self { device_id, inner })
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, device_id);
            Err(unsupported().into())
        }
    }

    /// Product name of the device, as the driver reports it.
    #[getter]
    fn device_name(&self) -> PyPrismResult<String> {
        #[cfg(feature = "gpu")]
        {
            Ok(self.inner.device_name()?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            Err(unsupported())
        }
    }

    /// Total VRAM on the device in bytes.
    fn vram_bytes(&self, py: Python<'_>) -> PyPrismResult<usize> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.vram_bytes())?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Free VRAM currently available on the device in bytes.
    fn vram_available(&self, py: Python<'_>) -> PyPrismResult<usize> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.vram_available())?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Maximum qubit count for a dense complex128 statevector in free VRAM.
    fn max_qubits_for_statevector(&self, py: Python<'_>) -> PyPrismResult<usize> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.max_qubits_for_statevector())?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Maximum qubit count for a real float64 statevector in free VRAM.
    fn max_qubits_for_real_statevector(&self, py: Python<'_>) -> PyPrismResult<usize> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.max_qubits_for_real_statevector())?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Whether free VRAM holds a complex128 statevector for `num_qubits` qubits.
    fn fits_statevector(&self, py: Python<'_>, num_qubits: usize) -> PyPrismResult<bool> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.fits_statevector(num_qubits))?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, num_qubits);
            Err(unsupported())
        }
    }

    /// Whether free VRAM holds a complex128 statevector plus reduction scratch for
    /// `num_qubits` qubits.
    fn fits_statevector_with_scratch(
        &self,
        py: Python<'_>,
        num_qubits: usize,
    ) -> PyPrismResult<bool> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.fits_statevector_with_scratch(num_qubits))?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, num_qubits);
            Err(unsupported())
        }
    }

    /// Whether free VRAM holds a real float64 statevector for `num_qubits` qubits.
    fn fits_real_statevector(&self, py: Python<'_>, num_qubits: usize) -> PyPrismResult<bool> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.fits_real_statevector(num_qubits))?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, num_qubits);
            Err(unsupported())
        }
    }

    /// Whether free VRAM holds a real float64 statevector plus reduction scratch for
    /// `num_qubits` qubits.
    fn fits_real_statevector_with_scratch(
        &self,
        py: Python<'_>,
        num_qubits: usize,
    ) -> PyPrismResult<bool> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.fits_real_statevector_with_scratch(num_qubits))?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, num_qubits);
            Err(unsupported())
        }
    }

    /// Whether free VRAM holds a stabilizer tableau for `num_qubits` qubits.
    fn fits_tableau(&self, py: Python<'_>, num_qubits: usize) -> PyPrismResult<bool> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.fits_tableau(num_qubits))?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, num_qubits);
            Err(unsupported())
        }
    }

    /// Whether free VRAM holds a spectral density matrix for `num_qubits` qubits and
    /// `max_rank` retained eigenkets plus scratch.
    fn fits_spectral_dm(
        &self,
        py: Python<'_>,
        num_qubits: usize,
        max_rank: usize,
    ) -> PyPrismResult<bool> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.fits_spectral_dm(num_qubits, max_rank))?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (py, num_qubits, max_rank);
            Err(unsupported())
        }
    }

    /// Block until every kernel queued on this context's CUDA stream has finished.
    fn synchronize(&self, py: Python<'_>) -> PyPrismResult<()> {
        #[cfg(feature = "gpu")]
        {
            Ok(py.detach(|| self.inner.synchronize())?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Whether this build has the `gpu` feature, independent of any device
    /// being present. Distinguishes a wheel without CUDA support from a host
    /// without a card.
    #[staticmethod]
    fn is_supported() -> bool {
        cfg!(feature = "gpu")
    }

    /// Whether this build has the `gpu` feature and a usable CUDA device.
    #[staticmethod]
    fn is_available(py: Python<'_>) -> bool {
        #[cfg(feature = "gpu")]
        {
            py.detach(prism_q::gpu::is_available)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            false
        }
    }

    /// Whether a cuBLAS shared library loads in this process for optional GPU GEMM offload.
    #[staticmethod]
    fn cublas_available(py: Python<'_>) -> bool {
        #[cfg(feature = "gpu")]
        {
            preload_linalg(py);
            py.detach(prism_q::gpu::cublas_available)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            false
        }
    }

    /// Whether a cuSOLVER shared library loads in this process for optional GPU SVD offload.
    #[staticmethod]
    fn cusolver_available(py: Python<'_>) -> bool {
        #[cfg(feature = "gpu")]
        {
            preload_linalg(py);
            py.detach(prism_q::gpu::cusolver_available)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = py;
            false
        }
    }

    fn __repr__(&self) -> String {
        format!("GpuContext(device_id={})", self.device_id)
    }
}

/// Result of `gpu_info`: `device` is set when the device opened, `reason` when not.
#[pyclass(name = "GpuInfo", module = "prism_q", frozen, get_all)]
pub struct PyGpuInfo {
    available: bool,
    device: Option<String>,
    reason: Option<String>,
}

#[pymethods]
impl PyGpuInfo {
    fn __repr__(&self) -> String {
        match (&self.device, &self.reason) {
            (Some(device), _) => format!("GpuInfo(available=True, device={device:?})"),
            (None, Some(reason)) => format!("GpuInfo(available=False, reason={reason:?})"),
            (None, None) => "GpuInfo(available=False)".to_string(),
        }
    }
}

/// Open CUDA device `device_id` and report its name, or why it cannot be used.
///
/// Opening compiles the kernels through NVRTC unless an image cached by an earlier run
/// matches, so a missing NVRTC shows here rather than at the first GPU run.
#[pyfunction]
#[pyo3(signature = (device_id = 0))]
pub fn gpu_info(py: Python<'_>, device_id: usize) -> PyResult<PyGpuInfo> {
    Ok(match PyGpuContext::new(py, device_id) {
        Ok(context) => PyGpuInfo {
            available: true,
            device: Some(context.device_name()?),
            reason: None,
        },
        Err(err) => PyGpuInfo {
            available: false,
            device: None,
            reason: Some(err.value(py).str()?.to_string()),
        },
    })
}
