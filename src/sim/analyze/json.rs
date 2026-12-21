//! RFC-8259 JSON serialization for [`AnalysisReport`] with no external serializer dependency.

use std::fmt::Write;

use crate::limits::LimitSource;
use crate::metadata::{Placement, RouteRule};
use crate::sim::{MemoryEstimate, MemoryEstimateKind, Plan, PlannedExactness};

use super::AnalysisReport;
use super::candidates::BackendCandidate;
use super::resources::{BackendResourceEstimate, ByteSize, ResolvedCap, SizedMemoryEstimate};

fn push_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn push_opt_str(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => push_escaped(out, s),
        None => out.push_str("null"),
    }
}

fn push_opt_usize(out: &mut String, v: Option<usize>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u128(out: &mut String, v: Option<u128>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn estimate_kind_str(kind: MemoryEstimateKind) -> &'static str {
    match kind {
        MemoryEstimateKind::Exact => "exact",
        MemoryEstimateKind::UpperBound => "upper_bound",
        MemoryEstimateKind::Unknown => "unknown",
    }
}

fn placement_str(placement: Placement) -> &'static str {
    match placement {
        Placement::Host => "host",
        Placement::Device => "device",
    }
}

fn limit_source_str(source: LimitSource) -> &'static str {
    match source {
        LimitSource::Detected => "detected",
        LimitSource::Env => "env",
        LimitSource::ProcessDefault => "process_default",
        LimitSource::Request => "request",
    }
}

fn push_exactness(out: &mut String, exactness: PlannedExactness) {
    out.push('{');
    match exactness {
        PlannedExactness::Exact => {
            out.push_str("\"kind\":\"exact\",\"bound_reported\":false,\"samples\":null");
        }
        PlannedExactness::Approximate { bound_reported } => {
            let _ = write!(
                out,
                "\"kind\":\"approximate\",\"bound_reported\":{bound_reported},\"samples\":null"
            );
        }
        PlannedExactness::Estimated { samples } => {
            let _ = write!(
                out,
                "\"kind\":\"estimated\",\"bound_reported\":false,\"samples\":{samples}"
            );
        }
    }
    out.push('}');
}

fn push_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(n) => push_f64(out, n),
        None => out.push_str("null"),
    }
}

fn rule_name(rule: RouteRule) -> String {
    let mut snake = String::new();
    for (i, c) in format!("{rule:?}").chars().enumerate() {
        if c.is_uppercase() && i != 0 {
            snake.push('_');
        }
        snake.extend(c.to_lowercase());
    }
    snake
}

fn push_sized_estimate(out: &mut String, est: SizedMemoryEstimate) {
    out.push_str("{\"kind\":");
    push_escaped(out, estimate_kind_str(est.kind));
    match est.size {
        ByteSize::Exact(b) => {
            let _ = write!(
                out,
                ",\"size_kind\":\"exact\",\"bytes\":{b},\"multiplier\":null,\"exponent\":null"
            );
        }
        ByteSize::PowerOfTwo {
            multiplier,
            exponent,
        } => {
            let _ = write!(
                out,
                ",\"size_kind\":\"power_of_two\",\"bytes\":null,\"multiplier\":{multiplier},\"exponent\":{exponent}"
            );
        }
        ByteSize::Unknown => {
            out.push_str(
                ",\"size_kind\":\"unknown\",\"bytes\":null,\"multiplier\":null,\"exponent\":null",
            );
        }
    }
    out.push_str(",\"display\":");
    push_escaped(out, &est.size.to_string());
    out.push_str(",\"log2_bytes\":");
    push_opt_f64(out, est.size.log2_bytes());
    out.push('}');
}

fn push_planner_memory(out: &mut String, est: MemoryEstimate) {
    out.push_str("{\"bytes\":");
    push_opt_u128(out, est.bytes);
    out.push_str(",\"kind\":");
    push_escaped(out, estimate_kind_str(est.kind));
    out.push('}');
}

fn push_cap(out: &mut String, cap: ResolvedCap) {
    let _ = write!(out, "{{\"value\":{},\"source\":", cap.value);
    push_escaped(out, limit_source_str(cap.source));
    out.push('}');
}

fn push_str_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped(out, item);
    }
    out.push(']');
}

fn push_usize_array(out: &mut String, items: &[usize]) {
    out.push('[');
    for (i, &item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{item}");
    }
    out.push(']');
}

fn push_backend_resources(out: &mut String, r: &BackendResourceEstimate) {
    out.push_str("{\"backend\":");
    push_escaped(out, &format!("{:?}", r.backend));
    out.push_str(",\"placement\":");
    push_escaped(out, placement_str(r.placement));
    out.push_str(",\"state_storage\":");
    push_sized_estimate(out, r.state_storage);
    out.push_str(",\"workspace\":");
    push_sized_estimate(out, r.workspace);
    out.push_str(",\"output_allocation\":");
    push_sized_estimate(out, r.output_allocation);
    out.push_str(",\"sampling_buffers\":");
    push_sized_estimate(out, r.sampling_buffers);
    out.push_str(",\"host_memory\":");
    push_sized_estimate(out, r.host_memory);
    out.push_str(",\"device_memory\":");
    push_sized_estimate(out, r.device_memory);
    out.push_str(",\"per_rank_memory\":");
    push_sized_estimate(out, r.per_rank_memory);
    out.push_str(",\"communication_buffers\":");
    push_sized_estimate(out, r.communication_buffers);
    out.push_str(",\"total_estimated\":");
    push_sized_estimate(out, r.total_estimated);
    let _ = write!(
        out,
        ",\"runtime_dependent\":{},\"notes\":",
        r.runtime_dependent
    );
    push_str_array(out, &r.notes);
    out.push('}');
}

fn push_plan(out: &mut String, p: &Plan) {
    out.push_str("{\"backend\":");
    push_escaped(out, &format!("{:?}", p.backend));
    out.push_str(",\"engine\":");
    match p.engine {
        Some(e) => push_escaped(out, &format!("{e:?}")),
        None => out.push_str("null"),
    }
    out.push_str(",\"placement\":");
    push_escaped(out, placement_str(p.placement));
    out.push_str(",\"rule\":");
    push_escaped(out, &rule_name(p.rule));
    out.push_str(",\"peak_memory\":");
    push_planner_memory(out, p.peak_memory);
    out.push_str(",\"exactness\":");
    push_exactness(out, p.exactness);
    out.push_str(",\"would_fail\":");
    match &p.would_fail {
        Some(err) => push_escaped(out, &err.to_string()),
        None => out.push_str("null"),
    }
    out.push_str(",\"units_per_shot\":");
    push_opt_u64(out, p.units_per_shot);
    out.push_str(",\"alternatives\":[");
    for (i, (backend, reason)) in p.alternatives.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"backend\":");
        push_escaped(out, &format!("{backend:?}"));
        out.push_str(",\"reason\":");
        push_escaped(out, &reason.error.to_string());
        out.push('}');
    }
    out.push_str("],\"fallbacks\":[");
    for (i, fb) in p.fallbacks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"backend\":");
        push_escaped(out, &format!("{:?}", fb.backend));
        out.push_str(",\"rule\":");
        push_escaped(out, &rule_name(fb.rule));
        out.push_str(",\"placement\":");
        push_escaped(out, placement_str(fb.placement));
        out.push_str(",\"exactness\":");
        push_exactness(out, fb.exactness);
        out.push_str(",\"would_fail\":");
        match &fb.would_fail {
            Some(err) => push_escaped(out, &err.to_string()),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("],\"evaluations\":[");
    for (i, eval) in p.evaluations.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_plan(out, eval);
    }
    out.push_str("]}");
}

fn push_candidate(out: &mut String, c: &BackendCandidate) {
    out.push_str("{\"backend\":");
    push_escaped(out, &format!("{:?}", c.backend));
    let _ = write!(
        out,
        ",\"eligible\":{},\"selected\":{},\"auto_eligible\":{},\"placement\":",
        c.eligible, c.selected, c.auto_eligible
    );
    push_escaped(out, placement_str(c.placement));
    out.push_str(",\"exactness\":");
    push_exactness(out, c.exactness);
    out.push_str(",\"hardware_requirement\":");
    push_escaped(out, c.hardware_requirement.as_str());
    out.push_str(",\"rejection_reason\":");
    match &c.rejection_reason {
        Some(r) => push_escaped(out, &r.error.to_string()),
        None => out.push_str("null"),
    }
    out.push_str(",\"configuration\":");
    push_opt_str(out, c.configuration.as_deref());
    out.push_str(",\"uncertainty\":");
    push_opt_str(out, c.uncertainty.as_deref());
    out.push_str(",\"resources\":");
    push_backend_resources(out, &c.resources);
    out.push('}');
}

pub(super) fn serialize_report_json(report: &AnalysisReport) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"mode\":");
    push_escaped(&mut out, report.mode.as_str());
    out.push_str(",\"query\":{\"kind\":");
    push_escaped(&mut out, report.query.kind.as_str());
    out.push_str(",\"num_shots\":");
    push_opt_usize(&mut out, report.query.num_shots);
    out.push_str(",\"num_observables\":");
    push_opt_usize(&mut out, report.query.num_observables);
    out.push_str(",\"subsystem_size\":");
    push_opt_usize(&mut out, report.query.subsystem_size);
    out.push_str(",\"num_parameters\":");
    push_opt_usize(&mut out, report.query.num_parameters);
    out.push_str(",\"num_snapshots\":");
    push_opt_usize(&mut out, report.query.num_snapshots);
    out.push_str("},\"feasibility\":{\"status\":");
    push_escaped(&mut out, report.feasibility.status.as_str());
    let _ = write!(
        &mut out,
        ",\"runtime_dependent\":{},\"exactness\":",
        report.feasibility.runtime_dependent
    );
    push_exactness(&mut out, report.feasibility.exactness);
    out.push_str(",\"reasons\":[");
    for (i, reason) in report.feasibility.reasons.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"code\":");
        push_escaped(&mut out, reason.code.as_str());
        out.push_str(",\"message\":");
        push_escaped(&mut out, &reason.message);
        out.push('}');
    }
    out.push_str("]},\"structure\":{");
    let s = &report.structure;
    let _ = write!(
        &mut out,
        "\"num_qubits\":{},\"num_classical_bits\":{},\"instruction_count\":{},\"gate_count\":{},\"depth\":{},\"single_qubit_gates\":{},\"two_qubit_gates\":{},\"multi_qubit_gates\":{},\"gate_histogram\":{{",
        s.num_qubits,
        s.num_classical_bits,
        s.instruction_count,
        s.gate_count,
        s.depth,
        s.single_qubit_gates,
        s.two_qubit_gates,
        s.multi_qubit_gates
    );
    for (i, (k, v)) in s.gate_histogram.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped(&mut out, k);
        let _ = write!(&mut out, ":{v}");
    }
    let _ = write!(
        &mut out,
        "}},\"measurement_count\":{},\"reset_count\":{},\"conditional_count\":{},\"guarded_region_count\":{},\"save_point_count\":{},\"parameterized_gate_count\":{},\"linked_parameter_count\":",
        s.measurement_count,
        s.reset_count,
        s.conditional_count,
        s.guarded_region_count,
        s.save_point_count,
        s.parameterized_gate_count
    );
    push_opt_usize(&mut out, s.linked_parameter_count);
    let _ = write!(
        &mut out,
        ",\"max_gate_width\":{},\"is_clifford_only\":{},\"clifford_gate_count\":{},\"non_clifford_gate_count\":{},\"clifford_gate_fraction\":",
        s.max_gate_width, s.is_clifford_only, s.clifford_gate_count, s.non_clifford_gate_count
    );
    push_f64(&mut out, s.clifford_gate_fraction);
    let _ = write!(
        &mut out,
        ",\"t_gate_count\":{},\"tdg_gate_count\":{},\"lowered_t_count\":",
        s.t_gate_count, s.tdg_gate_count
    );
    push_opt_usize(&mut out, s.lowered_t_count);
    let _ = write!(
        &mut out,
        ",\"is_clifford_plus_t\":{},\"is_real_eligible\":{},\"diagonal_gate_count\":{},\"diagonal_gate_fraction\":",
        s.is_clifford_plus_t, s.is_real_eligible, s.diagonal_gate_count
    );
    push_f64(&mut out, s.diagonal_gate_fraction);
    let _ = write!(
        &mut out,
        ",\"is_sparse_friendly\":{},\"is_product_state_eligible\":{},\"has_entangling_gates\":{},\"has_dynamic_ops\":{},\"has_mid_circuit_measurements\":{},\"has_terminal_measurements_only\":{},\"has_noise\":{},\"has_initial_state\":{},\"max_interaction_distance\":{},\"is_nearest_neighbor\":{},\"is_1d_reorderable\":{},\"interaction_component_count\":{},\"interaction_largest_component\":{},\"interaction_component_sizes\":",
        s.is_sparse_friendly,
        s.is_product_state_eligible,
        s.has_entangling_gates,
        s.has_dynamic_ops,
        s.has_mid_circuit_measurements,
        s.has_terminal_measurements_only,
        s.has_noise,
        s.has_initial_state,
        s.max_interaction_distance,
        s.is_nearest_neighbor,
        s.is_1d_reorderable,
        s.interaction_component_count,
        s.interaction_largest_component
    );
    push_usize_array(&mut out, &s.interaction_component_sizes);
    let _ = write!(
        &mut out,
        ",\"independent_component_count\":{},\"independent_largest_component\":{},\"independent_component_sizes\":",
        s.independent_component_count, s.independent_largest_component
    );
    push_usize_array(&mut out, &s.independent_component_sizes);
    let _ = write!(
        &mut out,
        ",\"can_decompose_independently\":{},\"independence_blockers\":[",
        s.can_decompose_independently
    );
    for (i, b) in s.independence_blockers.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped(&mut out, b.as_str());
    }
    out.push_str("],\"log2_support_bound\":");
    push_opt_usize(&mut out, s.log2_support_bound);
    out.push_str(",\"exact_1d_mps_bond\":");
    push_opt_usize(&mut out, s.exact_1d_mps_bond);
    out.push_str("},\"plan\":");
    push_plan(&mut out, &report.plan);
    out.push_str(",\"resources\":{\"planner_peak_memory\":");
    push_planner_memory(&mut out, report.resources.planner_peak_memory);
    out.push_str(",\"selected_route\":");
    push_backend_resources(&mut out, &report.resources.selected_route);
    out.push_str(",\"reference\":{\"complex_statevector\":");
    push_sized_estimate(&mut out, report.resources.reference.complex_statevector);
    out.push_str(",\"real_statevector\":");
    push_sized_estimate(&mut out, report.resources.reference.real_statevector);
    out.push_str(",\"density_matrix\":");
    push_sized_estimate(&mut out, report.resources.reference.density_matrix);
    out.push_str(",\"stabilizer_tableau\":");
    push_sized_estimate(&mut out, report.resources.reference.stabilizer_tableau);
    out.push_str(",\"product_state\":");
    push_sized_estimate(&mut out, report.resources.reference.product_state);
    out.push_str("},\"limits\":{\"memory_budget_bytes\":");
    push_opt_u64(&mut out, report.resources.limits.memory_budget_bytes);
    out.push_str(",\"statevector_qubits\":");
    push_cap(&mut out, report.resources.limits.statevector_qubits);
    out.push_str(",\"density_matrix_qubits\":");
    push_cap(&mut out, report.resources.limits.density_matrix_qubits);
    out.push_str(",\"probability_qubits\":");
    push_cap(&mut out, report.resources.limits.probability_qubits);
    out.push_str(",\"export_qubits\":");
    push_cap(&mut out, report.resources.limits.export_qubits);
    out.push_str(",\"sparse_qubits\":");
    push_cap(&mut out, report.resources.limits.sparse_qubits);
    out.push_str(",\"mps_workspace_qubits\":");
    push_cap(&mut out, report.resources.limits.mps_workspace_qubits);
    out.push_str(",\"tn_peak_qubits\":");
    push_cap(&mut out, report.resources.limits.tn_peak_qubits);
    out.push_str(",\"tn_slices\":");
    push_cap(&mut out, report.resources.limits.tn_slices);
    out.push_str(",\"auto_mps_bond_dim\":");
    push_cap(&mut out, report.resources.limits.auto_mps_bond_dim);
    out.push_str("},\"exclusions\":");
    push_str_array(&mut out, &report.resources.exclusions);
    out.push_str("},\"candidates\":[");
    for (i, c) in report.candidates.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_candidate(&mut out, c);
    }
    out.push_str("],\"recommendations\":[");
    for (i, rec) in report.recommendations.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"code\":");
        push_escaped(&mut out, rec.code.as_str());
        out.push_str(",\"summary\":");
        push_escaped(&mut out, &rec.summary);
        out.push_str(",\"evidence\":");
        push_escaped(&mut out, &rec.evidence);
        out.push_str(",\"action\":");
        push_escaped(&mut out, &rec.action);
        out.push_str(",\"tradeoff\":");
        push_opt_str(&mut out, rec.tradeoff.as_deref());
        out.push('}');
    }
    out.push_str("]}");
    out
}
