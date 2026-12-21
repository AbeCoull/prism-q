//! PyO3 bindings for compiled Pauli-DAG reverse-mode automatic differentiation.

use numpy::PyArray1;
use prism_q::{
    PauliDagAd, PauliDagGradient, PauliDagOptions,
    run_noisy_expectation_gradient as core_run_noisy_expectation_gradient,
};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PySlice, PyTuple};

use crate::circuit::PyCircuit;
use crate::error::PyPrismResult;
use crate::noise::PyNoiseModel;
use crate::numpy_util::{F64Vec, f64_array};
use crate::parameter::PyParameters;
use crate::sim::Hamiltonian;

/// Configuration for compiling a Pauli-DAG automatic differentiation arena.
#[pyclass(name = "PauliDagOptions", module = "prism_q", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyPauliDagOptions {
    pub(crate) inner: PauliDagOptions,
}

#[pymethods]
impl PyPauliDagOptions {
    #[new]
    #[pyo3(signature = (max_terms = 4096, prune_threshold = 1e-12))]
    fn new(max_terms: usize, prune_threshold: f64) -> Self {
        Self {
            inner: PauliDagOptions {
                max_terms,
                prune_threshold,
            },
        }
    }

    #[getter]
    fn max_terms(&self) -> usize {
        self.inner.max_terms
    }

    #[setter]
    fn set_max_terms(&mut self, max_terms: usize) {
        self.inner.max_terms = max_terms;
    }

    #[getter]
    fn prune_threshold(&self) -> f64 {
        self.inner.prune_threshold
    }

    #[setter]
    fn set_prune_threshold(&mut self, prune_threshold: f64) {
        self.inner.prune_threshold = prune_threshold;
    }

    /// Return a copy with `max_terms` set (`0` selects exact untruncated compilation).
    fn with_max_terms(&self, max_terms: usize) -> Self {
        Self {
            inner: self.inner.with_max_terms(max_terms),
        }
    }

    /// Return a copy with `prune_threshold` set.
    fn with_prune_threshold(&self, prune_threshold: f64) -> Self {
        Self {
            inner: self.inner.with_prune_threshold(prune_threshold),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PauliDagOptions(max_terms={}, prune_threshold={})",
            self.inner.max_terms, self.inner.prune_threshold
        )
    }
}

#[derive(FromPyObject)]
enum Index<'py> {
    Int(isize),
    Slice(Bound<'py, PySlice>),
}

/// Expectation value, gradient, and truncation diagnostics from a Pauli-DAG evaluation.
#[pyclass(name = "PauliDagGradient", module = "prism_q", frozen)]
pub struct PyPauliDagGradient {
    value: f64,
    gradient: Vec<f64>,
    peak_terms: usize,
    l1_discarded: f64,
    l2_discarded: f64,
    exact: bool,
}

impl From<PauliDagGradient> for PyPauliDagGradient {
    fn from(result: PauliDagGradient) -> Self {
        Self {
            value: result.value,
            gradient: result.gradient,
            peak_terms: result.peak_terms,
            l1_discarded: result.l1_discarded,
            l2_discarded: result.l2_discarded,
            exact: result.exact,
        }
    }
}

#[pymethods]
impl PyPauliDagGradient {
    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    /// `d<H>/dtheta` per parameter slot as a `float64` array.
    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.gradient.clone())
    }

    #[getter]
    fn peak_terms(&self) -> usize {
        self.peak_terms
    }

    #[getter]
    fn l1_discarded(&self) -> f64 {
        self.l1_discarded
    }

    #[getter]
    fn l2_discarded(&self) -> f64 {
        self.l2_discarded
    }

    #[getter]
    fn exact(&self) -> bool {
        self.exact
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
                "PauliDagGradient index out of range; it unpacks as (value, gradient)",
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
            "PauliDagGradient(value={}, num_params={}, peak_terms={}, exact={})",
            self.value,
            self.gradient.len(),
            self.peak_terms,
            if self.exact { "True" } else { "False" }
        )
    }
}

/// Compiled reusable flat-arena Pauli-DAG for O(1)-pass reverse-mode expectation gradients.
#[pyclass(name = "PauliDagAd", module = "prism_q", frozen)]
pub struct PyPauliDagAd {
    inner: PauliDagAd,
}

#[pymethods]
impl PyPauliDagAd {
    /// Compile `circuit`, `hamiltonian`, `parameters`, and optional `noise` into an AD arena.
    #[staticmethod]
    #[pyo3(signature = (circuit, hamiltonian, parameters, noise = None, options = None))]
    fn compile<'py>(
        py: Python<'py>,
        circuit: &PyCircuit,
        hamiltonian: Hamiltonian<'py>,
        parameters: &PyParameters,
        noise: Option<&PyNoiseModel>,
        options: Option<&PyPauliDagOptions>,
    ) -> PyPrismResult<Self> {
        hamiltonian.check_width(circuit.0.num_qubits)?;
        let observable = hamiltonian.observable()?;
        let opts = options.map_or_else(PauliDagOptions::default, |o| o.inner);
        let noise_model = noise.map(|n| &n.inner);
        let dag = py.detach(|| {
            PauliDagAd::compile(&circuit.0, &observable, &parameters.0, noise_model, &opts)
        })?;
        Ok(Self { inner: dag })
    }

    /// Evaluate `<H>` and its gradient at `values`.
    fn evaluate(&self, py: Python<'_>, values: F64Vec) -> PyPrismResult<PyPauliDagGradient> {
        let result = py.detach(|| self.inner.evaluate(&values))?;
        Ok(PyPauliDagGradient::from(result))
    }

    /// Evaluate `<H>` and its gradient at the template circuit's compiled angles.
    fn evaluate_at_template(&self, py: Python<'_>) -> PyPauliDagGradient {
        let result = py.detach(|| self.inner.evaluate_at_template());
        PyPauliDagGradient::from(result)
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.inner.num_params()
    }

    #[getter]
    fn peak_terms(&self) -> usize {
        self.inner.peak_terms()
    }

    #[getter]
    fn l1_discarded(&self) -> f64 {
        self.inner.l1_discarded()
    }

    #[getter]
    fn l2_discarded(&self) -> f64 {
        self.inner.l2_discarded()
    }

    #[getter]
    fn is_exact(&self) -> bool {
        self.inner.is_exact()
    }

    fn __repr__(&self) -> String {
        format!(
            "PauliDagAd(num_params={}, peak_terms={}, is_exact={})",
            self.inner.num_params(),
            self.inner.peak_terms(),
            if self.inner.is_exact() {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// Compile and evaluate `<H>` and its gradient under `noise` at the circuit's current angles.
#[pyfunction]
#[pyo3(signature = (circuit, hamiltonian, parameters, noise, options = None))]
pub fn run_noisy_expectation_gradient<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    hamiltonian: Hamiltonian<'py>,
    parameters: &PyParameters,
    noise: &PyNoiseModel,
    options: Option<&PyPauliDagOptions>,
) -> PyPrismResult<PyPauliDagGradient> {
    hamiltonian.check_width(circuit.0.num_qubits)?;
    let observable = hamiltonian.observable()?;
    let opts = options.map_or_else(PauliDagOptions::default, |o| o.inner);
    let result = py.detach(|| {
        core_run_noisy_expectation_gradient(
            &circuit.0,
            &observable,
            &parameters.0,
            &noise.inner,
            &opts,
        )
    })?;
    Ok(PyPauliDagGradient::from(result))
}
