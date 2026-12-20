//! PyO3 bindings for low-rank spectral density matrix evolution and noisy adjoint gradients.

use std::sync::Mutex;

use num_complex::Complex64;
use numpy::{PyArray1, PyArray2};
use prism_q::engines::spectral_dm::{
    SpectralDmGradient, SpectralDmOptions, SpectralDmReport, SpectralDmState,
    run_spectral_dm_gradient as core_run_spectral_dm_gradient,
};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PySlice, PyTuple};

use crate::circuit::PyCircuit;
use crate::error::PyPrismResult;
use crate::gate::{PyGate, extract_2x2, extract_4x4};
use crate::gpu::PyGpuContext;
use crate::noise::{PyNoiseChannel, PyNoiseModel};
use crate::numpy_util::{ComplexVec, complex_matrix, f64_array};
use crate::parameter::PyParameters;
use crate::sim::{Hamiltonian, PauliString, check_text_width, parse_observables};

/// Configuration for `SpectralDmState` evolution and compression.
#[pyclass(name = "SpectralDmOptions", module = "prism_q", from_py_object)]
#[derive(Clone, Copy)]
pub struct PySpectralDmOptions {
    pub(crate) inner: SpectralDmOptions,
}

#[pymethods]
impl PySpectralDmOptions {
    #[new]
    #[pyo3(signature = (max_rank = 32, eigen_cutoff = 1e-14, fuse_unitary_runs = true))]
    fn new(max_rank: usize, eigen_cutoff: f64, fuse_unitary_runs: bool) -> Self {
        Self {
            inner: SpectralDmOptions {
                max_rank,
                eigen_cutoff,
                fuse_unitary_runs,
            },
        }
    }

    #[getter]
    fn max_rank(&self) -> usize {
        self.inner.max_rank
    }

    #[setter]
    fn set_max_rank(&mut self, max_rank: usize) {
        self.inner.max_rank = max_rank;
    }

    #[getter]
    fn eigen_cutoff(&self) -> f64 {
        self.inner.eigen_cutoff
    }

    #[setter]
    fn set_eigen_cutoff(&mut self, eigen_cutoff: f64) {
        self.inner.eigen_cutoff = eigen_cutoff;
    }

    #[getter]
    fn fuse_unitary_runs(&self) -> bool {
        self.inner.fuse_unitary_runs
    }

    #[setter]
    fn set_fuse_unitary_runs(&mut self, fuse_unitary_runs: bool) {
        self.inner.fuse_unitary_runs = fuse_unitary_runs;
    }

    fn __repr__(&self) -> String {
        format!(
            "SpectralDmOptions(max_rank={}, eigen_cutoff={}, fuse_unitary_runs={})",
            self.inner.max_rank,
            self.inner.eigen_cutoff,
            if self.inner.fuse_unitary_runs {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// Diagnostic summary of a `SpectralDmState`.
#[pyclass(name = "SpectralDmReport", module = "prism_q", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PySpectralDmReport {
    inner: SpectralDmReport,
}

impl From<SpectralDmReport> for PySpectralDmReport {
    fn from(inner: SpectralDmReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySpectralDmReport {
    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn max_rank_seen(&self) -> usize {
        self.inner.max_rank_seen
    }

    #[getter]
    fn trace(&self) -> f64 {
        self.inner.trace
    }

    #[getter]
    fn purity(&self) -> f64 {
        self.inner.purity
    }

    #[getter]
    fn discarded_trace(&self) -> f64 {
        self.inner.discarded_trace
    }

    #[getter]
    fn compression_steps(&self) -> usize {
        self.inner.compression_steps
    }

    fn __repr__(&self) -> String {
        format!(
            "SpectralDmReport(rank={}, max_rank_seen={}, trace={:.6}, purity={:.6}, discarded_trace={:.3e})",
            self.inner.rank,
            self.inner.max_rank_seen,
            self.inner.trace,
            self.inner.purity,
            self.inner.discarded_trace
        )
    }
}

#[derive(FromPyObject)]
enum Index<'py> {
    Int(isize),
    Slice(Bound<'py, PySlice>),
}

/// Expectation value, noisy reverse-mode gradient, and spectral truncation report.
/// Unpacks as `(value, gradient)`.
#[pyclass(name = "SpectralDmGradient", module = "prism_q", frozen)]
pub struct PySpectralDmGradient {
    value: f64,
    gradient: Vec<f64>,
    report: SpectralDmReport,
}

impl From<SpectralDmGradient> for PySpectralDmGradient {
    fn from(res: SpectralDmGradient) -> Self {
        Self {
            value: res.value,
            gradient: res.gradient,
            report: res.report,
        }
    }
}

#[pymethods]
impl PySpectralDmGradient {
    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.gradient.clone())
    }

    #[getter]
    fn report(&self) -> PySpectralDmReport {
        PySpectralDmReport::from(self.report)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        (self.value, self.gradient(py))
            .into_pyobject(py)?
            .try_iter()
    }

    fn __len__(&self) -> usize {
        2
    }

    fn __getitem__<'py>(&self, py: Python<'py>, index: Index<'py>) -> PyResult<Bound<'py, PyAny>> {
        match index {
            Index::Int(0 | -2) => Ok(self.value.into_pyobject(py)?.into_any()),
            Index::Int(1 | -1) => Ok(self.gradient(py).into_any()),
            Index::Int(_) => Err(PyIndexError::new_err(
                "SpectralDmGradient index out of range; it unpacks as (value, gradient)",
            )),
            Index::Slice(slice) => {
                let pair = PyTuple::new(
                    py,
                    [
                        self.value.into_pyobject(py)?.into_any(),
                        self.gradient(py).into_any(),
                    ],
                )?;
                pair.as_any().get_item(slice)
            }
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SpectralDmGradient(value={}, num_params={}, rank={}, discarded_trace={:.3e})",
            self.value,
            self.gradient.len(),
            self.report.rank,
            self.report.discarded_trace
        )
    }
}

/// Low-rank spectral representation of an n-qubit mixed state.
#[pyclass(name = "SpectralDmState", module = "prism_q")]
pub struct PySpectralDmState {
    inner: Mutex<SpectralDmState>,
}

impl PySpectralDmState {
    fn locked(&self) -> std::sync::MutexGuard<'_, SpectralDmState> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PySpectralDmState {
    /// Allocate a pure `|0...0>` spectral density matrix on `num_qubits` qubits.
    #[new]
    #[pyo3(signature = (num_qubits, options = None, gpu_context = None))]
    fn new(
        py: Python<'_>,
        num_qubits: usize,
        options: Option<&PySpectralDmOptions>,
        gpu_context: Option<&PyGpuContext>,
    ) -> PyPrismResult<Self> {
        let opts = options.map_or_else(SpectralDmOptions::default, |o| o.inner);
        let state = match gpu_context {
            Some(ctx) => {
                #[cfg(feature = "gpu")]
                {
                    let arc = ctx.inner.clone();
                    py.detach(|| SpectralDmState::new_with_gpu(num_qubits, opts, arc))?
                }
                #[cfg(not(feature = "gpu"))]
                {
                    let _ = (py, ctx);
                    return Err(crate::gpu::unsupported());
                }
            }
            None => py.detach(|| SpectralDmState::new(num_qubits, opts))?,
        };
        Ok(Self {
            inner: Mutex::new(state),
        })
    }

    /// Initialize from a normalized `2^num_qubits` pure state vector.
    #[staticmethod]
    #[pyo3(signature = (num_qubits, amplitudes, options = None, gpu_context = None))]
    fn from_pure_state(
        py: Python<'_>,
        num_qubits: usize,
        amplitudes: ComplexVec,
        options: Option<&PySpectralDmOptions>,
        gpu_context: Option<&PyGpuContext>,
    ) -> PyPrismResult<Self> {
        let opts = options.map_or_else(SpectralDmOptions::default, |o| o.inner);
        let state = match gpu_context {
            Some(ctx) => {
                #[cfg(feature = "gpu")]
                {
                    let arc = ctx.inner.clone();
                    py.detach(|| {
                        SpectralDmState::from_pure_state_with_gpu(
                            num_qubits,
                            &amplitudes,
                            opts,
                            arc,
                        )
                    })?
                }
                #[cfg(not(feature = "gpu"))]
                {
                    let _ = (py, ctx);
                    return Err(crate::gpu::unsupported());
                }
            }
            None => {
                py.detach(|| SpectralDmState::from_pure_state(num_qubits, &amplitudes, opts))?
            }
        };
        Ok(Self {
            inner: Mutex::new(state),
        })
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.locked().num_qubits()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.locked().rank()
    }

    #[getter]
    fn discarded_trace(&self) -> f64 {
        self.locked().discarded_trace()
    }

    #[getter]
    fn trace(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.locked().trace())
    }

    #[getter]
    fn purity(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.locked().purity())
    }

    #[getter]
    fn report(&self, py: Python<'_>) -> PySpectralDmReport {
        PySpectralDmReport::from(py.detach(|| self.locked().report()))
    }

    /// Apply a unitary gate to every spectral eigenket.
    fn apply_gate(&self, py: Python<'_>, gate: &PyGate, targets: Vec<usize>) -> PyPrismResult<()> {
        let g = gate.0.clone();
        Ok(py.detach(|| self.locked().apply_gate(&g, &targets))?)
    }

    /// Apply a deterministic reset channel on `qubit`.
    fn apply_reset(&self, py: Python<'_>, qubit: usize) -> PyPrismResult<()> {
        Ok(py.detach(|| self.locked().apply_reset(qubit))?)
    }

    /// Apply a CPTP `NoiseChannel` on `targets`.
    fn apply_channel(
        &self,
        py: Python<'_>,
        targets: Vec<usize>,
        channel: &PyNoiseChannel,
    ) -> PyPrismResult<()> {
        let ch = channel.0.clone();
        Ok(py.detach(|| self.locked().apply_channel(&targets, &ch))?)
    }

    /// Apply a single-qubit Kraus channel from a list of 2x2 complex matrices.
    fn apply_1q_kraus(
        &self,
        py: Python<'_>,
        qubit: usize,
        kraus: Vec<Bound<'_, PyAny>>,
    ) -> PyPrismResult<()> {
        let ops: Vec<[[Complex64; 2]; 2]> = kraus
            .iter()
            .map(extract_2x2)
            .collect::<PyPrismResult<_>>()?;
        Ok(py.detach(|| self.locked().apply_1q_kraus(qubit, &ops))?)
    }

    /// Apply a two-qubit Kraus channel from a list of 4x4 complex matrices.
    fn apply_2q_kraus(
        &self,
        py: Python<'_>,
        q0: usize,
        q1: usize,
        kraus: Vec<Bound<'_, PyAny>>,
    ) -> PyPrismResult<()> {
        let ops: Vec<[[Complex64; 4]; 4]> = kraus
            .iter()
            .map(extract_4x4)
            .collect::<PyPrismResult<_>>()?;
        Ok(py.detach(|| self.locked().apply_2q_kraus(q0, q1, &ops))?)
    }

    /// Evolve the state through `circuit` under optional CPTP `noise`.
    #[pyo3(signature = (circuit, noise = None))]
    fn evolve(
        &self,
        py: Python<'_>,
        circuit: &PyCircuit,
        noise: Option<&PyNoiseModel>,
    ) -> PyPrismResult<()> {
        let c = circuit.inner().clone();
        let n = noise.map(|m| m.inner.clone());
        Ok(py.detach(|| self.locked().evolve(&c, n.as_ref()))?)
    }

    /// Computational basis diagonal `P(x)` as a 1-D `float64` array.
    fn probabilities<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let probs = py.detach(|| self.locked().probabilities())?;
        Ok(f64_array(py, probs))
    }

    /// Expectation `Tr(rho_tilde P)` for one Pauli string.
    fn pauli_expectation(&self, py: Python<'_>, pauli: PauliString) -> PyPrismResult<f64> {
        let n = self.locked().num_qubits();
        check_text_width(pauli.text_width(), n)?;
        let terms = pauli.terms()?;
        Ok(py.detach(|| self.locked().pauli_expectation(&terms))?)
    }

    /// Expectations `Tr(rho_tilde P_k)` for a list of Pauli strings.
    fn pauli_expectations<'py>(
        &self,
        py: Python<'py>,
        observables: Vec<PauliString>,
    ) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let n = self.locked().num_qubits();
        let max_width = observables
            .iter()
            .map(PauliString::text_width)
            .max()
            .unwrap_or(0);
        check_text_width(max_width, n)?;
        let parsed = parse_observables(observables)?;
        let vals = py.detach(|| self.locked().pauli_expectations(&parsed))?;
        Ok(f64_array(py, vals))
    }

    /// Expectation `Tr(rho_tilde H)` for a weighted `PauliObservable` or term list.
    fn observable_expectation<'py>(
        &self,
        py: Python<'py>,
        observable: Hamiltonian<'py>,
    ) -> PyPrismResult<f64> {
        let n = self.locked().num_qubits();
        observable.check_width(n)?;
        let obs = observable.observable()?;
        Ok(py.detach(|| self.locked().observable_expectation(&obs))?)
    }

    /// Materialize the dense `(2^n, 2^n)` `complex128` density matrix.
    fn export_density_matrix<'py>(
        &self,
        py: Python<'py>,
    ) -> PyPrismResult<Bound<'py, PyArray2<Complex64>>> {
        let (dim, flat) = py.detach(|| {
            let guard = self.locked();
            let dim = 1usize << guard.num_qubits();
            guard.export_density_matrix().map(|flat| (dim, flat))
        })?;
        complex_matrix(py, dim, dim, flat)
    }

    fn __repr__(&self) -> String {
        let guard = self.locked();
        format!(
            "SpectralDmState(num_qubits={}, rank={}, discarded_trace={:.3e})",
            guard.num_qubits(),
            guard.rank(),
            guard.discarded_trace()
        )
    }
}

/// Compute `Tr(rho_tilde H)` and its reverse-mode adjoint gradient on a spectral density matrix.
#[pyfunction]
#[pyo3(signature = (circuit, hamiltonian, parameters, noise = None, options = None, gpu_context = None))]
pub fn run_spectral_dm_gradient<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    hamiltonian: Hamiltonian<'py>,
    parameters: &PyParameters,
    noise: Option<&PyNoiseModel>,
    options: Option<&PySpectralDmOptions>,
    gpu_context: Option<&PyGpuContext>,
) -> PyPrismResult<PySpectralDmGradient> {
    hamiltonian.check_width(circuit.0.num_qubits)?;
    let observable = hamiltonian.observable()?;
    let opts = options.map_or_else(SpectralDmOptions::default, |o| o.inner);
    let noise_model = noise.map(|n| &n.inner);
    let result = match gpu_context {
        Some(ctx) => {
            #[cfg(feature = "gpu")]
            {
                let arc = ctx.inner.clone();
                py.detach(|| {
                    prism_q::engines::spectral_dm::run_spectral_dm_gradient_with_gpu(
                        &circuit.0,
                        noise_model,
                        &observable,
                        &parameters.0,
                        opts,
                        arc,
                    )
                })?
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = ctx;
                return Err(crate::gpu::unsupported());
            }
        }
        None => py.detach(|| {
            core_run_spectral_dm_gradient(&circuit.0, noise_model, &observable, &parameters.0, opts)
        })?,
    };
    Ok(PySpectralDmGradient::from(result))
}
