//! PyO3 bindings for trigonometric TCI surrogates over a `PreparedCircuit`.

use numpy::PyArray1;
use prism_q::engines::surrogate::{SurrogateOptions, SurrogateReport, TrigonometricSurrogate};
use pyo3::prelude::*;

use crate::error::PyPrismResult;
use crate::numpy_util::{F64Vec, f64_array};
use crate::parameter::binding_rows;

/// Controls for compiling a `TrigonometricSurrogate`.
#[pyclass(name = "SurrogateOptions", module = "prism_q", from_py_object)]
#[derive(Clone)]
pub struct PySurrogateOptions {
    pub(crate) inner: SurrogateOptions,
}

#[pymethods]
impl PySurrogateOptions {
    #[new]
    #[pyo3(signature = (
        tolerance = 1e-6,
        max_bond_dim = 24,
        max_sweeps = 6,
        max_oracle_calls = 50_000,
        max_degree_per_param = 8,
        degrees = None,
        allow_unconverged = false,
    ))]
    fn new(
        tolerance: f64,
        max_bond_dim: usize,
        max_sweeps: usize,
        max_oracle_calls: usize,
        max_degree_per_param: usize,
        degrees: Option<Vec<usize>>,
        allow_unconverged: bool,
    ) -> Self {
        Self {
            inner: SurrogateOptions {
                tolerance,
                max_bond_dim,
                max_sweeps,
                max_oracle_calls,
                max_degree_per_param,
                degrees,
                allow_unconverged,
            },
        }
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }

    #[setter]
    fn set_tolerance(&mut self, tolerance: f64) {
        self.inner.tolerance = tolerance;
    }

    #[getter]
    fn max_bond_dim(&self) -> usize {
        self.inner.max_bond_dim
    }

    #[setter]
    fn set_max_bond_dim(&mut self, max_bond_dim: usize) {
        self.inner.max_bond_dim = max_bond_dim;
    }

    #[getter]
    fn max_sweeps(&self) -> usize {
        self.inner.max_sweeps
    }

    #[setter]
    fn set_max_sweeps(&mut self, max_sweeps: usize) {
        self.inner.max_sweeps = max_sweeps;
    }

    #[getter]
    fn max_oracle_calls(&self) -> usize {
        self.inner.max_oracle_calls
    }

    #[setter]
    fn set_max_oracle_calls(&mut self, max_oracle_calls: usize) {
        self.inner.max_oracle_calls = max_oracle_calls;
    }

    #[getter]
    fn max_degree_per_param(&self) -> usize {
        self.inner.max_degree_per_param
    }

    #[setter]
    fn set_max_degree_per_param(&mut self, max_degree_per_param: usize) {
        self.inner.max_degree_per_param = max_degree_per_param;
    }

    #[getter]
    fn degrees(&self) -> Option<Vec<usize>> {
        self.inner.degrees.clone()
    }

    #[setter]
    fn set_degrees(&mut self, degrees: Option<Vec<usize>>) {
        self.inner.degrees = degrees;
    }

    #[getter]
    fn allow_unconverged(&self) -> bool {
        self.inner.allow_unconverged
    }

    #[setter]
    fn set_allow_unconverged(&mut self, allow_unconverged: bool) {
        self.inner.allow_unconverged = allow_unconverged;
    }

    fn with_tolerance(&self, tolerance: f64) -> Self {
        Self {
            inner: self.inner.clone().with_tolerance(tolerance),
        }
    }

    fn with_max_bond_dim(&self, max_bond_dim: usize) -> Self {
        Self {
            inner: self.inner.clone().with_max_bond_dim(max_bond_dim),
        }
    }

    fn with_max_sweeps(&self, max_sweeps: usize) -> Self {
        Self {
            inner: self.inner.clone().with_max_sweeps(max_sweeps),
        }
    }

    fn with_max_oracle_calls(&self, max_oracle_calls: usize) -> Self {
        Self {
            inner: self.inner.clone().with_max_oracle_calls(max_oracle_calls),
        }
    }

    fn with_max_degree_per_param(&self, max_degree_per_param: usize) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_max_degree_per_param(max_degree_per_param),
        }
    }

    fn with_degrees(&self, degrees: Vec<usize>) -> Self {
        Self {
            inner: self.inner.clone().with_degrees(degrees),
        }
    }

    fn with_allow_unconverged(&self, allow: bool) -> Self {
        Self {
            inner: self.inner.clone().with_allow_unconverged(allow),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SurrogateOptions(tolerance={}, max_bond_dim={}, max_sweeps={}, max_oracle_calls={}, allow_unconverged={})",
            self.inner.tolerance,
            self.inner.max_bond_dim,
            self.inner.max_sweeps,
            self.inner.max_oracle_calls,
            if self.inner.allow_unconverged {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// Compilation diagnostics for a `TrigonometricSurrogate`.
#[pyclass(name = "SurrogateReport", module = "prism_q", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySurrogateReport {
    inner: SurrogateReport,
}

impl From<SurrogateReport> for PySurrogateReport {
    fn from(inner: SurrogateReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySurrogateReport {
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.num_params
    }

    #[getter]
    fn grid_dims(&self) -> Vec<usize> {
        self.inner.grid_dims.clone()
    }

    #[getter]
    fn param_order(&self) -> Vec<usize> {
        self.inner.param_order.clone()
    }

    #[getter]
    fn oracle_calls(&self) -> usize {
        self.inner.oracle_calls
    }

    #[getter]
    fn max_bond_dim(&self) -> usize {
        self.inner.max_bond_dim
    }

    #[getter]
    fn sweeps(&self) -> usize {
        self.inner.sweeps
    }

    #[getter]
    fn residual(&self) -> f64 {
        self.inner.residual
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "SurrogateReport(num_params={}, oracle_calls={}, max_bond_dim={}, residual={:.3e}, converged={})",
            self.inner.num_params,
            self.inner.oracle_calls,
            self.inner.max_bond_dim,
            self.inner.residual,
            if self.inner.converged {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// Compiled trigonometric tensor train surrogate for `E(theta)` and its analytic gradient.
#[pyclass(name = "TrigonometricSurrogate", module = "prism_q", frozen)]
pub struct PyTrigonometricSurrogate {
    pub(crate) inner: TrigonometricSurrogate,
}

impl From<TrigonometricSurrogate> for PyTrigonometricSurrogate {
    fn from(inner: TrigonometricSurrogate) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyTrigonometricSurrogate {
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.num_params()
    }

    #[getter]
    fn report(&self) -> PySurrogateReport {
        PySurrogateReport::from(self.inner.report().clone())
    }

    /// Evaluate the surrogate expectation value at `values`.
    fn eval(&self, py: Python<'_>, values: F64Vec) -> PyPrismResult<f64> {
        Ok(py.detach(|| self.inner.eval(&values))?)
    }

    /// Evaluate the surrogate expectation value on each row of `bindings`.
    fn eval_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let rows = binding_rows(bindings)?;
        let out = py.detach(|| self.inner.eval_many(&rows))?;
        Ok(f64_array(py, out))
    }

    /// Evaluate `E(values)` and its analytic gradient as `(value, gradient)`.
    fn eval_and_grad<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
    ) -> PyPrismResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let (val, grad) = py.detach(|| self.inner.eval_and_grad(&values))?;
        Ok((val, f64_array(py, grad)))
    }

    fn __repr__(&self) -> String {
        let r = self.inner.report();
        format!(
            "TrigonometricSurrogate(num_params={}, max_bond_dim={}, converged={})",
            self.inner.num_params(),
            r.max_bond_dim,
            if r.converged { "True" } else { "False" }
        )
    }
}
