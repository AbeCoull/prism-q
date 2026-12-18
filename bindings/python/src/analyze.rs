//! Python bindings for the circuit feasibility analyzer.

use std::collections::BTreeMap;

use prism_q::{
    AnalysisOptions, AnalysisReport, BackendCandidate, BackendResourceEstimate, ByteSize,
    CircuitStructure, FeasibilityAssessment, LimitSource, MemoryEstimateKind, PlannedExactness,
    Query, Recommendation, ResolvedCap, ResourceReport, SizedMemoryEstimate,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::circuit::PyCircuit;
use crate::error::{PyPrismError, PyPrismResult};
use crate::plan::{PyPlan, PyQuery};

fn exactness_name(exactness: PlannedExactness) -> &'static str {
    match exactness {
        PlannedExactness::Exact => "exact",
        PlannedExactness::Approximate { .. } => "approximate",
        PlannedExactness::Estimated { .. } => "estimated",
        _ => "unknown",
    }
}

fn estimate_kind_name(kind: MemoryEstimateKind) -> &'static str {
    match kind {
        MemoryEstimateKind::Exact => "exact",
        MemoryEstimateKind::UpperBound => "upper_bound",
        _ => "unknown",
    }
}

fn limit_source_name(source: LimitSource) -> &'static str {
    match source {
        LimitSource::Detected => "detected",
        LimitSource::Env => "env",
        LimitSource::ProcessDefault => "process_default",
        LimitSource::Request => "request",
        _ => "unknown",
    }
}

fn placement_name(placement: prism_q::Placement) -> &'static str {
    if placement == prism_q::Placement::Device {
        "device"
    } else {
        "host"
    }
}

fn sized_estimate_dict(py: Python<'_>, est: SizedMemoryEstimate) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", estimate_kind_name(est.kind))?;
    d.set_item("display", est.size.to_string())?;
    d.set_item("log2_bytes", est.size.log2_bytes())?;
    match est.size {
        ByteSize::Exact(b) => {
            d.set_item("size_kind", "exact")?;
            d.set_item("bytes", b)?;
            d.set_item("multiplier", py.None())?;
            d.set_item("exponent", py.None())?;
        }
        ByteSize::PowerOfTwo {
            multiplier,
            exponent,
        } => {
            d.set_item("size_kind", "power_of_two")?;
            d.set_item("bytes", py.None())?;
            d.set_item("multiplier", multiplier)?;
            d.set_item("exponent", exponent)?;
        }
        _ => {
            d.set_item("size_kind", "unknown")?;
            d.set_item("bytes", py.None())?;
            d.set_item("multiplier", py.None())?;
            d.set_item("exponent", py.None())?;
        }
    }
    Ok(d.unbind())
}

fn cap_dict(py: Python<'_>, cap: ResolvedCap) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("value", cap.value)?;
    d.set_item("source", limit_source_name(cap.source))?;
    Ok(d.unbind())
}

fn escape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

/// Structured feasibility verdict with reason codes.
#[pyclass(name = "FeasibilityAssessment", module = "prism_q")]
pub(crate) struct PyFeasibilityAssessment(pub(crate) FeasibilityAssessment);

#[pymethods]
impl PyFeasibilityAssessment {
    #[getter]
    fn status(&self) -> &'static str {
        self.0.status.as_str()
    }

    #[getter]
    fn is_feasible(&self) -> bool {
        self.0.status == prism_q::Feasibility::Feasible
    }

    #[getter]
    fn runtime_dependent(&self) -> bool {
        self.0.runtime_dependent
    }

    #[getter]
    fn exactness(&self) -> &'static str {
        exactness_name(self.0.exactness)
    }

    #[getter]
    fn reasons(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        self.0
            .reasons
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("code", r.code.as_str())?;
                d.set_item("message", &r.message)?;
                Ok(d.unbind())
            })
            .collect()
    }

    fn __str__(&self) -> String {
        self.0.status.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "FeasibilityAssessment(status={:?}, exactness={:?}, runtime_dependent={})",
            self.0.status.as_str(),
            exactness_name(self.0.exactness),
            self.0.runtime_dependent
        )
    }
}

/// Structural statistics and routing properties of a circuit.
#[pyclass(name = "CircuitStructure", module = "prism_q")]
pub(crate) struct PyCircuitStructure(pub(crate) CircuitStructure);

#[pymethods]
impl PyCircuitStructure {
    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits
    }
    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.0.num_classical_bits
    }
    #[getter]
    fn instruction_count(&self) -> usize {
        self.0.instruction_count
    }
    #[getter]
    fn gate_count(&self) -> usize {
        self.0.gate_count
    }
    #[getter]
    fn depth(&self) -> usize {
        self.0.depth
    }
    #[getter]
    fn single_qubit_gates(&self) -> usize {
        self.0.single_qubit_gates
    }
    #[getter]
    fn two_qubit_gates(&self) -> usize {
        self.0.two_qubit_gates
    }
    #[getter]
    fn multi_qubit_gates(&self) -> usize {
        self.0.multi_qubit_gates
    }
    #[getter]
    fn gate_histogram(&self) -> BTreeMap<String, usize> {
        self.0.gate_histogram.clone()
    }
    #[getter]
    fn measurement_count(&self) -> usize {
        self.0.measurement_count
    }
    #[getter]
    fn reset_count(&self) -> usize {
        self.0.reset_count
    }
    #[getter]
    fn conditional_count(&self) -> usize {
        self.0.conditional_count
    }
    #[getter]
    fn guarded_region_count(&self) -> usize {
        self.0.guarded_region_count
    }
    #[getter]
    fn save_point_count(&self) -> usize {
        self.0.save_point_count
    }
    #[getter]
    fn parameterized_gate_count(&self) -> usize {
        self.0.parameterized_gate_count
    }
    #[getter]
    fn linked_parameter_count(&self) -> Option<usize> {
        self.0.linked_parameter_count
    }
    #[getter]
    fn max_gate_width(&self) -> usize {
        self.0.max_gate_width
    }
    #[getter]
    fn is_clifford_only(&self) -> bool {
        self.0.is_clifford_only
    }
    #[getter]
    fn clifford_gate_count(&self) -> usize {
        self.0.clifford_gate_count
    }
    #[getter]
    fn non_clifford_gate_count(&self) -> usize {
        self.0.non_clifford_gate_count
    }
    #[getter]
    fn clifford_gate_fraction(&self) -> f64 {
        self.0.clifford_gate_fraction
    }
    #[getter]
    fn t_gate_count(&self) -> usize {
        self.0.t_gate_count
    }
    #[getter]
    fn tdg_gate_count(&self) -> usize {
        self.0.tdg_gate_count
    }
    #[getter]
    fn lowered_t_count(&self) -> Option<usize> {
        self.0.lowered_t_count
    }
    #[getter]
    fn is_clifford_plus_t(&self) -> bool {
        self.0.is_clifford_plus_t
    }
    #[getter]
    fn is_real_eligible(&self) -> bool {
        self.0.is_real_eligible
    }
    #[getter]
    fn diagonal_gate_count(&self) -> usize {
        self.0.diagonal_gate_count
    }
    #[getter]
    fn diagonal_gate_fraction(&self) -> f64 {
        self.0.diagonal_gate_fraction
    }
    #[getter]
    fn is_sparse_friendly(&self) -> bool {
        self.0.is_sparse_friendly
    }
    #[getter]
    fn is_product_state_eligible(&self) -> bool {
        self.0.is_product_state_eligible
    }
    #[getter]
    fn has_entangling_gates(&self) -> bool {
        self.0.has_entangling_gates
    }
    #[getter]
    fn has_dynamic_ops(&self) -> bool {
        self.0.has_dynamic_ops
    }
    #[getter]
    fn has_mid_circuit_measurements(&self) -> bool {
        self.0.has_mid_circuit_measurements
    }
    #[getter]
    fn has_terminal_measurements_only(&self) -> bool {
        self.0.has_terminal_measurements_only
    }
    #[getter]
    fn has_noise(&self) -> bool {
        self.0.has_noise
    }
    #[getter]
    fn has_initial_state(&self) -> bool {
        self.0.has_initial_state
    }
    #[getter]
    fn max_interaction_distance(&self) -> usize {
        self.0.max_interaction_distance
    }
    #[getter]
    fn is_nearest_neighbor(&self) -> bool {
        self.0.is_nearest_neighbor
    }
    #[getter]
    fn is_1d_reorderable(&self) -> bool {
        self.0.is_1d_reorderable
    }
    #[getter]
    fn interaction_component_count(&self) -> usize {
        self.0.interaction_component_count
    }
    #[getter]
    fn interaction_largest_component(&self) -> usize {
        self.0.interaction_largest_component
    }
    #[getter]
    fn interaction_component_sizes(&self) -> Vec<usize> {
        self.0.interaction_component_sizes.clone()
    }
    #[getter]
    fn independent_component_count(&self) -> usize {
        self.0.independent_component_count
    }
    #[getter]
    fn independent_largest_component(&self) -> usize {
        self.0.independent_largest_component
    }
    #[getter]
    fn independent_component_sizes(&self) -> Vec<usize> {
        self.0.independent_component_sizes.clone()
    }
    #[getter]
    fn can_decompose_independently(&self) -> bool {
        self.0.can_decompose_independently
    }
    #[getter]
    fn independence_blockers(&self) -> Vec<&'static str> {
        self.0
            .independence_blockers
            .iter()
            .map(|b| b.as_str())
            .collect()
    }
    #[getter]
    fn log2_support_bound(&self) -> Option<usize> {
        self.0.log2_support_bound
    }
    #[getter]
    fn exact_1d_mps_bond(&self) -> Option<usize> {
        self.0.exact_1d_mps_bond
    }

    fn __repr__(&self) -> String {
        format!(
            "CircuitStructure(qubits={}, gates={}, depth={}, clifford={})",
            self.0.num_qubits, self.0.gate_count, self.0.depth, self.0.is_clifford_only
        )
    }
}

/// Resource breakdown for one execution backend and placement.
#[pyclass(name = "BackendResourceEstimate", module = "prism_q")]
pub(crate) struct PyBackendResourceEstimate(pub(crate) BackendResourceEstimate);

#[pymethods]
impl PyBackendResourceEstimate {
    #[getter]
    fn backend(&self) -> String {
        format!("{:?}", self.0.backend)
    }
    #[getter]
    fn placement(&self) -> &'static str {
        placement_name(self.0.placement)
    }
    #[getter]
    fn state_storage(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.state_storage)
    }
    #[getter]
    fn workspace(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.workspace)
    }
    #[getter]
    fn output_allocation(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.output_allocation)
    }
    #[getter]
    fn sampling_buffers(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.sampling_buffers)
    }
    #[getter]
    fn host_memory(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.host_memory)
    }
    #[getter]
    fn device_memory(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.device_memory)
    }
    #[getter]
    fn per_rank_memory(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.per_rank_memory)
    }
    #[getter]
    fn communication_buffers(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.communication_buffers)
    }
    #[getter]
    fn total_estimated(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        sized_estimate_dict(py, self.0.total_estimated)
    }
    #[getter]
    fn runtime_dependent(&self) -> bool {
        self.0.runtime_dependent
    }
    #[getter]
    fn notes(&self) -> Vec<String> {
        self.0.notes.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "BackendResourceEstimate(backend={:?}, state_storage={:?})",
            format!("{:?}", self.0.backend),
            self.0.state_storage.to_string()
        )
    }
}

/// Complete resource estimation report for an analyzed request.
#[pyclass(name = "ResourceReport", module = "prism_q")]
pub(crate) struct PyResourceReport(pub(crate) ResourceReport);

#[pymethods]
impl PyResourceReport {
    #[getter]
    fn planner_peak_memory(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("bytes", self.0.planner_peak_memory.bytes)?;
        d.set_item("kind", estimate_kind_name(self.0.planner_peak_memory.kind))?;
        Ok(d.unbind())
    }

    #[getter]
    fn selected_route(&self) -> PyBackendResourceEstimate {
        PyBackendResourceEstimate(self.0.selected_route.clone())
    }

    #[getter]
    fn reference(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "complex_statevector",
            sized_estimate_dict(py, self.0.reference.complex_statevector)?,
        )?;
        d.set_item(
            "real_statevector",
            sized_estimate_dict(py, self.0.reference.real_statevector)?,
        )?;
        d.set_item(
            "density_matrix",
            sized_estimate_dict(py, self.0.reference.density_matrix)?,
        )?;
        d.set_item(
            "stabilizer_tableau",
            sized_estimate_dict(py, self.0.reference.stabilizer_tableau)?,
        )?;
        d.set_item(
            "product_state",
            sized_estimate_dict(py, self.0.reference.product_state)?,
        )?;
        Ok(d.unbind())
    }

    #[getter]
    fn limits(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        let l = &self.0.limits;
        d.set_item("memory_budget_bytes", l.memory_budget_bytes)?;
        d.set_item("statevector_qubits", cap_dict(py, l.statevector_qubits)?)?;
        d.set_item(
            "density_matrix_qubits",
            cap_dict(py, l.density_matrix_qubits)?,
        )?;
        d.set_item("probability_qubits", cap_dict(py, l.probability_qubits)?)?;
        d.set_item("export_qubits", cap_dict(py, l.export_qubits)?)?;
        d.set_item("sparse_qubits", cap_dict(py, l.sparse_qubits)?)?;
        d.set_item(
            "mps_workspace_qubits",
            cap_dict(py, l.mps_workspace_qubits)?,
        )?;
        d.set_item("tn_peak_qubits", cap_dict(py, l.tn_peak_qubits)?)?;
        d.set_item("tn_slices", cap_dict(py, l.tn_slices)?)?;
        d.set_item("auto_mps_bond_dim", cap_dict(py, l.auto_mps_bond_dim)?)?;
        Ok(d.unbind())
    }

    #[getter]
    fn exclusions(&self) -> Vec<String> {
        self.0.exclusions.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ResourceReport(selected={:?}, dense_state={:?})",
            self.0.selected_route.state_storage.to_string(),
            self.0.reference.complex_statevector.size.to_string()
        )
    }
}

/// Evaluation of one explicit candidate backend in detailed analysis mode.
#[pyclass(name = "BackendCandidate", module = "prism_q")]
pub(crate) struct PyBackendCandidate(pub(crate) BackendCandidate);

#[pymethods]
impl PyBackendCandidate {
    #[getter]
    fn backend(&self) -> String {
        format!("{:?}", self.0.backend)
    }
    #[getter]
    fn eligible(&self) -> bool {
        self.0.eligible
    }
    #[getter]
    fn selected(&self) -> bool {
        self.0.selected
    }
    #[getter]
    fn auto_eligible(&self) -> bool {
        self.0.auto_eligible
    }
    #[getter]
    fn placement(&self) -> &'static str {
        placement_name(self.0.placement)
    }
    #[getter]
    fn exactness(&self) -> &'static str {
        exactness_name(self.0.exactness)
    }
    #[getter]
    fn hardware_requirement(&self) -> &'static str {
        self.0.hardware_requirement.as_str()
    }
    #[getter]
    fn rejection_reason(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.0.rejection_reason.as_ref().map(|r| {
            let err: PyErr = PyPrismError(r.error.clone()).into();
            err.value(py).clone().unbind().into_any()
        })
    }
    #[getter]
    fn configuration(&self) -> Option<String> {
        self.0.configuration.clone()
    }
    #[getter]
    fn uncertainty(&self) -> Option<String> {
        self.0.uncertainty.clone()
    }
    #[getter]
    fn resources(&self) -> PyBackendResourceEstimate {
        PyBackendResourceEstimate(self.0.resources.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "BackendCandidate(backend={:?}, eligible={}, selected={})",
            format!("{:?}", self.0.backend),
            self.0.eligible,
            self.0.selected
        )
    }
}

/// Deterministic recommendation with supporting evidence and explicit tradeoffs.
#[pyclass(name = "Recommendation", module = "prism_q")]
pub(crate) struct PyRecommendation(pub(crate) Recommendation);

#[pymethods]
impl PyRecommendation {
    #[getter]
    fn code(&self) -> &'static str {
        self.0.code.as_str()
    }
    #[getter]
    fn summary(&self) -> &str {
        &self.0.summary
    }
    #[getter]
    fn evidence(&self) -> &str {
        &self.0.evidence
    }
    #[getter]
    fn action(&self) -> &str {
        &self.0.action
    }
    #[getter]
    fn tradeoff(&self) -> Option<&str> {
        self.0.tradeoff.as_deref()
    }

    fn __str__(&self) -> String {
        format!("[{}] {}", self.0.code.as_str(), self.0.summary)
    }

    fn __repr__(&self) -> String {
        format!(
            "Recommendation(code={:?}, summary={:?})",
            self.0.code.as_str(),
            self.0.summary
        )
    }
}

/// Complete circuit feasibility, structure, plan, resource, and recommendation report.
#[pyclass(name = "AnalysisReport", module = "prism_q")]
pub(crate) struct PyAnalysisReport(pub(crate) AnalysisReport);

#[pymethods]
impl PyAnalysisReport {
    #[getter]
    fn mode(&self) -> &'static str {
        self.0.mode.as_str()
    }

    #[getter]
    fn query(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        let q = &self.0.query;
        d.set_item("kind", q.kind.as_str())?;
        d.set_item("num_shots", q.num_shots)?;
        d.set_item("num_observables", q.num_observables)?;
        d.set_item("subsystem_size", q.subsystem_size)?;
        d.set_item("num_parameters", q.num_parameters)?;
        d.set_item("num_snapshots", q.num_snapshots)?;
        Ok(d.unbind())
    }

    #[getter]
    fn feasibility(&self) -> PyFeasibilityAssessment {
        PyFeasibilityAssessment(self.0.feasibility.clone())
    }

    #[getter]
    fn structure(&self) -> PyCircuitStructure {
        PyCircuitStructure(self.0.structure.clone())
    }

    #[getter]
    fn plan(&self) -> PyPlan {
        PyPlan(self.0.plan.clone())
    }

    #[getter]
    fn resources(&self) -> PyResourceReport {
        PyResourceReport(self.0.resources.clone())
    }

    #[getter]
    fn candidates(&self) -> Vec<PyBackendCandidate> {
        self.0
            .candidates
            .iter()
            .cloned()
            .map(PyBackendCandidate)
            .collect()
    }

    #[getter]
    fn recommendations(&self) -> Vec<PyRecommendation> {
        self.0
            .recommendations
            .iter()
            .cloned()
            .map(PyRecommendation)
            .collect()
    }

    /// Return the full detailed text report.
    fn format_detailed(&self) -> String {
        self.0.display_detailed().to_string()
    }

    /// Serialize the report to an RFC-8259 JSON string.
    fn to_json(&self) -> String {
        self.0.to_json()
    }

    /// Convert the report to a nested Python dictionary matching the JSON schema.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let json = py.import("json")?;
        let parsed = json.call_method1("loads", (self.0.to_json(),))?;
        Ok(parsed.unbind())
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "AnalysisReport(feasibility={:?}, backend={:?}, qubits={}, gates={})",
            self.0.feasibility.status.as_str(),
            format!("{:?}", self.0.plan.backend),
            self.0.structure.num_qubits,
            self.0.structure.gate_count
        )
    }

    fn _repr_html_(&self) -> String {
        let s = &self.0.structure;
        let p = &self.0.plan;
        let f = &self.0.feasibility;
        let r = &self.0.resources;
        let mut html = String::with_capacity(1024);
        html.push_str("<div style=\"font-family:monospace;border:1px solid #d0d7de;border-radius:6px;padding:12px;max-width:680px;\">");
        html.push_str(
            "<div style=\"font-weight:bold;margin-bottom:8px;\">PRISM-Q Circuit Analysis</div>",
        );
        html.push_str("<table style=\"border-collapse:collapse;width:100%;font-size:13px;\">");
        let rows = [
            (
                "Qubits / Gates / Depth",
                format!("{} / {} / {}", s.num_qubits, s.gate_count, s.depth),
            ),
            (
                "Clifford",
                if s.is_clifford_only {
                    "Yes".into()
                } else {
                    "No".into()
                },
            ),
            ("Query", self.0.query.to_string()),
            ("Feasibility", f.status.to_string()),
            (
                "Selected backend",
                format!("{:?} ({:?})", p.backend, p.rule),
            ),
            ("Accuracy", exactness_name(p.exactness).to_string()),
            ("Placement", placement_name(p.placement).to_string()),
            (
                "Dense state storage",
                r.reference.complex_statevector.size.to_string(),
            ),
            (
                "Selected route storage",
                r.selected_route.state_storage.to_string(),
            ),
        ];
        for (label, value) in rows {
            html.push_str("<tr><td style=\"padding:3px 8px;color:#57606a;\">");
            html.push_str(&escape_html(label));
            html.push_str("</td><td style=\"padding:3px 8px;\">");
            html.push_str(&escape_html(&value));
            html.push_str("</td></tr>");
        }
        html.push_str("</table>");
        if !self.0.recommendations.is_empty() {
            html.push_str("<div style=\"margin-top:8px;font-weight:bold;\">Recommendations</div><ul style=\"margin:4px 0 0 18px;padding:0;\">");
            for rec in &self.0.recommendations {
                html.push_str("<li><code>");
                html.push_str(&escape_html(rec.code.as_str()));
                html.push_str("</code>: ");
                html.push_str(&escape_html(&rec.summary));
                html.push_str("</li>");
            }
            html.push_str("</ul>");
        }
        html.push_str("</div>");
        html
    }
}

/// Analyze a circuit's simulation feasibility, structure, resource needs, and recommendations.
#[pyfunction]
#[pyo3(signature = (circuit, query = None, *, detailed = false))]
pub(crate) fn analyze(
    py: Python<'_>,
    circuit: &PyCircuit,
    query: Option<&PyQuery>,
    detailed: bool,
) -> PyPrismResult<PyAnalysisReport> {
    let sim = crate::sim::simulate(circuit);
    sim.analyze_inner(py, query, run_options(detailed))
}

pub(crate) fn run_options(detailed: bool) -> AnalysisOptions {
    if detailed {
        AnalysisOptions::detailed()
    } else {
        AnalysisOptions::lightweight()
    }
}

pub(crate) fn default_query<'a>() -> Query<'a> {
    Query::Run
}
