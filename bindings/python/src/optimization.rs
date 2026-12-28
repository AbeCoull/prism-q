//! `prism_q.optimization` submodule: MaxCut from QAOA correlations or classical starts.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use prism_q::engines::chronos::{ChronosOptions, ChronosRoute};
use prism_q::optimization::{
    self, ClassicalStart, CutAssignment, CutBound, MaxCut, MaxCutOptions, MaxCutSolution,
    MaxCutSolver, SearchSchedule, SpectralCertificate, Termination,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use crate::error::{PyPrismResult, invalid};
use crate::graphs::PyGraph;
use crate::numpy_util::{F64Vec, f64_array};

fn parse_route(name: &str) -> PyPrismResult<ChronosRoute> {
    match name {
        "auto" => Ok(ChronosRoute::Auto),
        "folded" => Ok(ChronosRoute::Folded),
        "parity" => Ok(ChronosRoute::Parity),
        "quotient" => Ok(ChronosRoute::Quotient),
        _ => Err(invalid(format!(
            "unknown route {name:?}, expected 'auto', 'folded', 'parity' or 'quotient'"
        ))),
    }
}

fn search_options(
    refinement: &str,
    candidates: usize,
    seed: u64,
    compute_upper_bound: bool,
    time_limit: Option<f64>,
) -> PyPrismResult<MaxCutOptions> {
    let mut schedule = SearchSchedule::default();
    match refinement {
        "hybrid" => {}
        "annealing" => {
            schedule.forest_updates = 0;
            schedule.finalists = 0;
        }
        "greedy" => {
            schedule.sweeps = 0;
            schedule.forest_updates = 0;
            schedule.finalists = 0;
        }
        _ => {
            return Err(invalid(format!(
                "unknown refinement {refinement:?}, expected 'hybrid', 'annealing' or 'greedy'"
            )));
        }
    }
    schedule.time_limit = time_limit
        .map(Duration::try_from_secs_f64)
        .transpose()
        .map_err(|err| invalid(format!("time_limit: {err}")))?;
    let options = MaxCutOptions::default()
        .with_candidates(candidates)
        .with_schedule(schedule)
        .with_seed(seed);
    Ok(if compute_upper_bound {
        options.with_upper_bound()
    } else {
        options
    })
}

/// Maximum cut of an unweighted graph.
#[pyclass(name = "MaxCut", module = "prism_q.optimization", frozen)]
pub struct PyMaxCut(MaxCut);

#[pymethods]
impl PyMaxCut {
    #[new]
    fn new(graph: &PyGraph) -> PyPrismResult<Self> {
        Ok(Self(MaxCut::new(prism_q::graphs::Graph::clone(&graph.0))?))
    }

    #[getter]
    fn graph(&self) -> PyGraph {
        PyGraph(Arc::new(self.0.graph().clone()))
    }

    /// Compile the exact edge correlations of a QAOA circuit with `qaoa_depth` layers.
    #[pyo3(signature = (engine = "chronos", qaoa_depth = 1, *, route = "auto", group_cones = true, order_restarts = None, max_message_bits = None))]
    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        py: Python<'_>,
        engine: &str,
        qaoa_depth: usize,
        route: &str,
        group_cones: bool,
        order_restarts: Option<usize>,
        max_message_bits: Option<u32>,
    ) -> PyPrismResult<PyMaxCutSolver> {
        if engine != "chronos" {
            return Err(invalid(format!(
                "unknown engine {engine:?}, expected 'chronos'"
            )));
        }
        let mut options = ChronosOptions::default()
            .with_route(parse_route(route)?)
            .with_group_cones(group_cones);
        if let Some(restarts) = order_restarts {
            options = options.with_order_restarts(restarts);
        }
        if let Some(bits) = max_message_bits {
            options = options.with_max_message_bits(bits);
        }
        let problem = self.0.clone();
        let solver = py.detach(|| problem.compile(qaoa_depth, &options))?;
        Ok(PyMaxCutSolver(Mutex::new(solver)))
    }

    /// Search from starting cuts that use the graph alone, `"spectral"` or `"random"`.
    #[pyo3(signature = (start = "spectral", *, refinement = "hybrid", candidates = 32, seed = 42, compute_upper_bound = false, time_limit = None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_classical(
        &self,
        py: Python<'_>,
        start: &str,
        refinement: &str,
        candidates: usize,
        seed: u64,
        compute_upper_bound: bool,
        time_limit: Option<f64>,
    ) -> PyPrismResult<PyMaxCutSolution> {
        let start = match start {
            "spectral" => ClassicalStart::Spectral,
            "random" => ClassicalStart::Random,
            _ => {
                return Err(invalid(format!(
                    "unknown start {start:?}, expected 'spectral' or 'random'"
                )));
            }
        };
        let options = search_options(
            refinement,
            candidates,
            seed,
            compute_upper_bound,
            time_limit,
        )?;
        let solution = py.detach(|| self.0.solve_classical(start, &options))?;
        Ok(PyMaxCutSolution(solution))
    }

    fn __repr__(&self) -> String {
        let graph = self.0.graph();
        format!(
            "MaxCut(num_vertices={}, num_edges={})",
            graph.num_vertices(),
            graph.num_edges()
        )
    }
}

/// `MaxCut` with the correlations of one QAOA depth compiled, reusable at any angles.
#[pyclass(name = "MaxCutSolver", module = "prism_q.optimization", frozen)]
pub struct PyMaxCutSolver(Mutex<MaxCutSolver>);

impl PyMaxCutSolver {
    fn with<T: Send>(&self, py: Python<'_>, run: impl FnOnce(&mut MaxCutSolver) -> T + Send) -> T {
        py.detach(|| run(&mut self.0.lock().unwrap_or_else(|e| e.into_inner())))
    }
}

#[pymethods]
impl PyMaxCutSolver {
    #[getter]
    fn depth(&self, py: Python<'_>) -> usize {
        self.with(py, |solver| solver.compiled().depth())
    }

    /// Sizes, costs and times in seconds of the compiled cones.
    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.with(py, |solver| solver.report().clone());
        let out = PyDict::new(py);
        out.set_item("depth", r.depth)?;
        out.set_item("observables", r.observables)?;
        out.set_item("evaluations", r.evaluations)?;
        out.set_item("cycle_ranks", r.cycle_ranks)?;
        out.set_item("largest_cone", r.largest_cone)?;
        out.set_item("folded", r.folded)?;
        out.set_item("parity", r.parity)?;
        out.set_item("quotient", r.quotient)?;
        out.set_item("width", r.width)?;
        out.set_item("work", r.work)?;
        out.set_item("workspace_bytes", r.workspace_bytes)?;
        out.set_item("extraction_time", r.extraction_time.as_secs_f64())?;
        out.set_item("grouping_time", r.grouping_time.as_secs_f64())?;
        out.set_item("planning_time", r.planning_time.as_secs_f64())?;
        Ok(out)
    }

    /// Probability of each edge, in graph order, of being cut by one measurement.
    fn cut_probabilities<'py>(
        &self,
        py: Python<'py>,
        beta: F64Vec,
        gamma: F64Vec,
    ) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let correlations = self.with(py, |solver| solver.correlations(&beta, &gamma))?;
        Ok(f64_array(py, correlations.cut_probabilities()))
    }

    /// Mean cut of the QAOA state. Not the score of any assignment.
    fn expected_cut(&self, py: Python<'_>, beta: F64Vec, gamma: F64Vec) -> PyPrismResult<f64> {
        Ok(self.with(py, |solver| solver.compiled().expected_cut(&beta, &gamma))?)
    }

    /// `(value, d/dbeta, d/dgamma)` of `expected_cut`.
    #[allow(clippy::type_complexity)]
    fn expected_cut_and_gradient<'py>(
        &self,
        py: Python<'py>,
        beta: F64Vec,
        gamma: F64Vec,
    ) -> PyPrismResult<(f64, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (value, by_beta, by_gamma) = self.with(py, |solver| {
            solver.compiled().expected_cut_and_gradient(&beta, &gamma)
        })?;
        Ok((value, f64_array(py, by_beta), f64_array(py, by_gamma)))
    }

    /// Round the correlations at these angles into starting cuts and search from them.
    #[pyo3(signature = (beta, gamma, *, decoding = "spectral", refinement = "hybrid", candidates = 32, seed = 42, compute_upper_bound = false, time_limit = None))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        py: Python<'_>,
        beta: F64Vec,
        gamma: F64Vec,
        decoding: &str,
        refinement: &str,
        candidates: usize,
        seed: u64,
        compute_upper_bound: bool,
        time_limit: Option<f64>,
    ) -> PyPrismResult<PyMaxCutSolution> {
        if decoding != "spectral" {
            return Err(invalid(format!(
                "unknown decoding {decoding:?}, expected 'spectral'"
            )));
        }
        let options = search_options(
            refinement,
            candidates,
            seed,
            compute_upper_bound,
            time_limit,
        )?;
        let solution = self.with(py, |solver| solver.solve(&beta, &gamma, &options))?;
        Ok(PyMaxCutSolution(solution))
    }
}

/// A cut found by heuristic search, with what is known about it.
#[pyclass(name = "MaxCutSolution", module = "prism_q.optimization", frozen)]
pub struct PyMaxCutSolution(MaxCutSolution);

#[pymethods]
impl PyMaxCutSolution {
    /// Side, 0 or 1, of every vertex.
    #[getter]
    fn assignment<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        self.0.assignment.sides().to_vec().into_pyarray(py)
    }

    /// Edges cut by `assignment`, an exact count.
    #[getter]
    fn objective(&self) -> u64 {
        self.0.cut_size
    }

    /// Proven upper bound on the maximum cut, the number of edges when none was computed.
    #[getter]
    fn upper_bound(&self) -> u64 {
        self.0.upper_bound()
    }

    /// Fraction of the maximum cut the assignment is proven to reach.
    #[getter]
    fn guaranteed_ratio(&self) -> f64 {
        self.0.guaranteed_ratio()
    }

    #[getter]
    fn is_proven_optimal(&self) -> bool {
        self.0.is_proven_optimal()
    }

    /// Mean cut of the QAOA state, `None` for a classical start.
    #[getter]
    fn expected_cut(&self) -> Option<f64> {
        self.0.expected_cut
    }

    /// Cut probability of each edge of the QAOA state, `None` for a classical start.
    #[getter]
    fn cut_probabilities<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        let correlations = self.0.correlations.as_ref()?;
        Some(f64_array(py, correlations.cut_probabilities()))
    }

    /// Integers that prove `upper_bound`, `None` when only the number of edges is proven.
    #[getter]
    fn certificate<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.0.bound {
            Some(CutBound::Certified(c)) => certificate_dict(py, c).map(Some),
            Some(CutBound::NotAvailable(_)) | None => Ok(None),
        }
    }

    /// Search record: seed, winning start, termination, the score of every candidate after
    /// each stage, and times in seconds.
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (solution, search) = (&self.0, &self.0.search);
        let out = PyDict::new(py);
        out.set_item("seed", search.seed)?;
        out.set_item("winner", search.winner)?;
        let termination = match solution.termination() {
            Termination::Completed => "completed",
            Termination::TimeLimit => "time_limit",
            _ => "other",
        };
        out.set_item("termination", termination)?;
        out.set_item("bipartite", solution.bipartite)?;
        out.set_item("eigenvectors_converged", solution.eigenvectors_converged)?;
        if let Some(CutBound::NotAvailable(reason)) = &solution.bound {
            out.set_item("upper_bound_unavailable", reason)?;
        }
        let mut candidates = Vec::with_capacity(search.candidates.len());
        for c in &search.candidates {
            let row = PyDict::new(py);
            row.set_item("initial", c.initial)?;
            row.set_item("greedy", c.greedy)?;
            row.set_item("annealed", c.annealed)?;
            row.set_item("forest", c.forest)?;
            row.set_item("restarted", c.restarted)?;
            candidates.push(row);
        }
        out.set_item("candidates", candidates)?;
        let times = PyDict::new(py);
        for (name, time) in [
            ("correlations", solution.timings.correlations),
            ("starts", solution.timings.starts),
            ("greedy", search.timings.greedy),
            ("annealing", search.timings.annealing),
            ("forest", search.timings.forest),
            ("restarts", search.timings.restarts),
            ("verification", solution.timings.verification),
            ("bound", solution.timings.bound),
        ] {
            times.set_item(name, time.as_secs_f64())?;
        }
        out.set_item("times", times)?;
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!(
            "MaxCutSolution(objective={}, upper_bound={})",
            self.0.cut_size,
            self.0.upper_bound()
        )
    }
}

fn certificate_dict<'py>(
    py: Python<'py>,
    certificate: &SpectralCertificate,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("num_vertices", certificate.num_vertices)?;
    out.set_item("degree", certificate.degree)?;
    out.set_item("trace", certificate.trace)?;
    out.set_item("r_numerator", certificate.r_numerator)?;
    out.set_item("r_denominator", certificate.r_denominator)?;
    out.set_item("bound", certificate.bound)?;
    Ok(out)
}

/// Count the cut edges of `sides` again and return the number left uncut.
///
/// Raises when the cut differs from `claimed`.
#[pyfunction]
fn verify_cut(graph: &PyGraph, sides: &Bound<'_, PyAny>, claimed: u64) -> PyPrismResult<u64> {
    let sides = match sides.cast::<PyArray1<u8>>() {
        Ok(array) => array.readonly().as_array().to_vec(),
        Err(_) => sides
            .extract::<Vec<u8>>()
            .map_err(|err| invalid(format!("sides must be a sequence of 0 and 1: {err}")))?,
    };
    let assignment = CutAssignment::new(sides)?;
    Ok(optimization::verify_cut(&graph.0, &assignment, claimed)?)
}

pub fn register_optimization(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "optimization")?;
    m.add_class::<PyMaxCut>()?;
    m.add_class::<PyMaxCutSolver>()?;
    m.add_class::<PyMaxCutSolution>()?;
    m.add_function(wrap_pyfunction!(verify_cut, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
