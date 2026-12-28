//! PyO3 bindings for expectations compiled by Pauli quotient propagation.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use prism_q::engines::unified_pauli::quotient::{
    CompiledPauliQuotient, PauliQuotientReport, QuotientOrdering,
};
use pyo3::prelude::*;

use crate::error::{PyPrismResult, invalid};
use crate::numpy_util::{F64Vec, f64_array, f64_matrix};
use crate::parameter::binding_rows;

pub(crate) fn parse_ordering(name: &str) -> PyPrismResult<QuotientOrdering> {
    match name {
        "auto" => Ok(QuotientOrdering::Auto),
        "original" => Ok(QuotientOrdering::Original),
        "greedy" => Ok(QuotientOrdering::Greedy),
        "wavefront" => Ok(QuotientOrdering::Wavefront),
        "beam" => Ok(QuotientOrdering::Beam),
        _ => Err(invalid(format!(
            "unknown ordering {name:?}, expected 'auto', 'original', 'greedy', 'wavefront' or 'beam'"
        ))),
    }
}

/// Sizes and costs of a `CompiledPauliQuotient`. Widths are bounds, times are in seconds.
#[pyclass(name = "PauliQuotientReport", module = "prism_q", frozen, get_all)]
pub struct PyPauliQuotientReport {
    num_qubits: usize,
    num_params: usize,
    observable_terms: usize,
    vanishing_terms: usize,
    reordered_terms: usize,
    rotations: usize,
    flip_rank: usize,
    original_width: u32,
    width: u32,
    peak_terms: usize,
    built_nodes: usize,
    built_edges: usize,
    nodes: usize,
    edges: usize,
    live_values: usize,
    graph_bytes: usize,
    value_workspace_bytes: usize,
    gradient_workspace_bytes: usize,
    ordering_time: f64,
    propagation_time: f64,
    compile_time: f64,
    text: String,
}

impl From<&PauliQuotientReport> for PyPauliQuotientReport {
    fn from(r: &PauliQuotientReport) -> Self {
        Self {
            num_qubits: r.num_qubits,
            num_params: r.num_params,
            observable_terms: r.observable_terms,
            vanishing_terms: r.vanishing_terms,
            reordered_terms: r.reordered_terms,
            rotations: r.rotations,
            flip_rank: r.flip_rank,
            original_width: r.original_width,
            width: r.width,
            peak_terms: r.peak_terms,
            built_nodes: r.built_nodes,
            built_edges: r.built_edges,
            nodes: r.nodes,
            edges: r.edges,
            live_values: r.live_values,
            graph_bytes: r.graph_bytes,
            value_workspace_bytes: r.value_workspace_bytes,
            gradient_workspace_bytes: r.gradient_workspace_bytes,
            ordering_time: r.ordering_time.as_secs_f64(),
            propagation_time: r.propagation_time.as_secs_f64(),
            compile_time: r.compile_time.as_secs_f64(),
            text: r.to_string(),
        }
    }
}

#[pymethods]
impl PyPauliQuotientReport {
    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        format!(
            "PauliQuotientReport(original_width={}, width={}, peak_terms={}, edges={})",
            self.original_width, self.width, self.peak_terms, self.edges
        )
    }
}

/// `<H>` as a graph over the parameters, from `PreparedCircuit.compile_pauli_quotient`.
///
/// Exact at every binding.
#[pyclass(name = "CompiledPauliQuotient", module = "prism_q", frozen)]
pub struct PyCompiledPauliQuotient {
    pub(crate) inner: Arc<CompiledPauliQuotient>,
}

#[pymethods]
impl PyCompiledPauliQuotient {
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.num_params()
    }

    #[getter]
    fn report(&self) -> PyPauliQuotientReport {
        self.inner.report().into()
    }

    /// `<H>` at `values`.
    fn eval(&self, py: Python<'_>, values: F64Vec) -> PyPrismResult<f64> {
        Ok(py.detach(|| self.inner.eval(&values))?)
    }

    /// `<H>` at each row of `bindings`.
    fn eval_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let rows = binding_rows(bindings)?;
        let out = py.detach(|| self.inner.eval_many(&rows))?;
        Ok(f64_array(py, out))
    }

    /// `(value, gradient)` at `values`.
    fn eval_and_grad<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
    ) -> PyPrismResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let (value, gradient) = py.detach(|| self.inner.eval_and_grad(&values))?;
        Ok((value, f64_array(py, gradient)))
    }

    /// Values and a matrix with one gradient per row of `bindings`.
    #[allow(clippy::type_complexity)]
    fn eval_and_grad_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
    ) -> PyPrismResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let rows = binding_rows(bindings)?;
        let out = py.detach(|| self.inner.eval_and_grad_many(&rows))?;
        let (values, gradients): (Vec<f64>, Vec<Vec<f64>>) = out.into_iter().unzip();
        let count = values.len();
        let gradients = f64_matrix(py, count, self.inner.num_params(), gradients.concat())?;
        Ok((f64_array(py, values), gradients))
    }

    fn __repr__(&self) -> String {
        let report = self.inner.report();
        format!(
            "CompiledPauliQuotient(num_params={}, width={}, edges={})",
            report.num_params, report.width, report.edges
        )
    }
}
