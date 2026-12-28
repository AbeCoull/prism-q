//! `prism_q.graphs` submodule: simple graphs and their readers.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{PyArray2, PyUntypedArray};
use prism_q::graphs::Graph;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::error::{PyPrismResult, invalid};
use crate::numpy_util::{F64Vec, u64_matrix};

/// Simple undirected graph on the vertices `0..num_vertices`.
#[pyclass(name = "Graph", module = "prism_q.graphs", frozen)]
pub struct PyGraph(pub(crate) Arc<Graph>);

#[pymethods]
impl PyGraph {
    #[new]
    #[pyo3(signature = (num_vertices, edges, weights = None))]
    fn new(
        num_vertices: usize,
        edges: &Bound<'_, PyAny>,
        weights: Option<F64Vec>,
    ) -> PyPrismResult<Self> {
        let graph = Graph::new(num_vertices, edge_list(edges)?)?;
        let graph = match weights {
            Some(weights) => graph.with_weights(weights.0)?,
            None => graph,
        };
        Ok(Self(Arc::new(graph)))
    }

    #[getter]
    fn num_vertices(&self) -> usize {
        self.0.num_vertices()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.0.num_edges()
    }

    /// Matrix with one row per edge in input order, smaller endpoint first.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<u64>>> {
        let flat = self
            .0
            .edges()
            .iter()
            .flat_map(|&(u, v)| [u64::from(u), u64::from(v)])
            .collect();
        u64_matrix(py, self.0.num_edges(), 2, flat)
    }

    #[getter]
    fn weights(&self) -> Option<Vec<f64>> {
        self.0.weights().map(<[f64]>::to_vec)
    }

    fn neighbors(&self, vertex: usize) -> PyPrismResult<Vec<u32>> {
        if vertex >= self.0.num_vertices() {
            return Err(invalid(format!(
                "vertex {vertex} is outside a graph with {} vertices",
                self.0.num_vertices()
            )));
        }
        Ok(self.0.neighbors(vertex).to_vec())
    }

    fn __repr__(&self) -> String {
        format!(
            "Graph(num_vertices={}, num_edges={})",
            self.0.num_vertices(),
            self.0.num_edges()
        )
    }
}

/// Pairs from a sequence, or from an integer array with two columns.
fn edge_list(edges: &Bound<'_, PyAny>) -> PyPrismResult<Vec<(usize, usize)>> {
    let list = match edges.cast::<PyUntypedArray>() {
        Ok(array) => array.call_method0("tolist"),
        Err(_) => Ok(edges.clone()),
    };
    list.and_then(|list| list.extract::<Vec<[usize; 2]>>())
        .map(|pairs| pairs.into_iter().map(|[u, v]| (u, v)).collect())
        .map_err(|err| invalid(format!("edges must be pairs of vertex indices: {err}")))
}

/// Read an unweighted edge list from a CSV file under a `u,v` header, zero based.
///
/// `num_vertices` defaults to one past the largest endpoint.
#[pyfunction]
#[pyo3(signature = (path, num_vertices = None))]
fn from_csv(py: Python<'_>, path: PathBuf, num_vertices: Option<usize>) -> PyResult<PyGraph> {
    let text = std::fs::read_to_string(path)?;
    let graph = py
        .detach(|| Graph::from_csv(&text, num_vertices))
        .map_err(|err| PyErr::from(crate::error::PyPrismError(err)))?;
    Ok(PyGraph(Arc::new(graph)))
}

/// Draw a simple `degree`-regular graph.
#[pyfunction]
#[pyo3(signature = (num_vertices, degree, seed = 42))]
fn random_regular(
    py: Python<'_>,
    num_vertices: usize,
    degree: usize,
    seed: u64,
) -> PyPrismResult<PyGraph> {
    let graph = py.detach(|| Graph::random_regular(num_vertices, degree, seed))?;
    Ok(PyGraph(Arc::new(graph)))
}

pub fn register_graphs(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "graphs")?;
    m.add_class::<PyGraph>()?;
    m.add_function(wrap_pyfunction!(from_csv, &m)?)?;
    m.add_function(wrap_pyfunction!(random_regular, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
