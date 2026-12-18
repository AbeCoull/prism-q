import json

import pytest

import prism_q as pq
from prism_q import (
    AnalysisReport,
    BackendKind,
    Circuit,
    CircuitBuilder,
    Limits,
    NoiseModel,
    PrismError,
    Query,
    circuits,
    simulate,
)


def test_top_level_and_builder_analyze_match_plan():
    ghz = circuits.ghz(1000)
    report = pq.analyze(ghz)
    assert isinstance(report, AnalysisReport)
    assert report.mode == "lightweight"
    assert report.plan == simulate(ghz).plan(Query.run())
    assert report.feasibility.status == "feasible"
    assert report.feasibility.is_feasible is True
    assert report.feasibility.exactness == "exact"
    assert report.structure.num_qubits == 1000
    assert report.structure.gate_count == 1000
    assert report.structure.is_clifford_only is True
    assert report.plan.backend == "Stabilizer"
    assert report.resources.reference["complex_statevector"]["size_kind"] == "power_of_two"
    assert report.resources.reference["complex_statevector"]["exponent"] == 1004
    assert report.resources.reference["complex_statevector"]["display"] == "2^1004 bytes"
    assert report.resources.selected_route.output_allocation["bytes"] == 0
    assert report.resources.selected_route.host_memory["size_kind"] == "exact"
    assert report.resources.selected_route.host_memory["bytes"] == (
        report.resources.selected_route.state_storage["bytes"]
    )
    assert "2^1004 bytes" in str(report)
    assert "PRISM-Q Circuit Analysis" in str(report)
    assert "AnalysisReport(" in repr(report)


def test_configured_request_require_exact_and_limits():
    ansatz = circuits.hardware_efficient_ansatz(24, 3)
    req = simulate(ansatz).limits(Limits(max_statevector_qubits=16)).require_exact()
    report = req.analyze(Query.marginals())
    assert report.plan == req.plan(Query.marginals())
    assert report.feasibility.status == "infeasible"
    assert report.feasibility.is_feasible is False
    codes = {r["code"] for r in report.feasibility.reasons}
    assert "exactness_constraint_violated" in codes
    rec_codes = {r.code for r in report.recommendations}
    assert "relax_exactness_requirement" in rec_codes


def test_detailed_mode_candidates_dict_json_and_html():
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    light = pq.analyze(bell)
    assert light.candidates == []

    detailed = pq.analyze(bell, detailed=True)
    assert detailed.mode == "detailed"
    assert detailed.plan == light.plan
    assert len(detailed.candidates) > 0
    selected = [c for c in detailed.candidates if c.selected]
    assert len(selected) == 1
    assert selected[0].backend == "Stabilizer"
    assert selected[0].eligible is True

    prod_candidates = [c for c in detailed.candidates if c.backend == "ProductState"]
    assert len(prod_candidates) == 1
    assert prod_candidates[0].eligible is False
    assert isinstance(prod_candidates[0].rejection_reason, PrismError)

    raw_json = detailed.to_json()
    parsed = json.loads(raw_json)
    as_dict = detailed.to_dict()
    assert parsed == as_dict
    assert as_dict["feasibility"]["status"] == "feasible"
    assert as_dict["structure"]["gate_histogram"] == {"cx": 1, "h": 1}
    assert (
        as_dict["resources"]["reference"]["complex_statevector"]
        == detailed.resources.reference["complex_statevector"]
    )
    assert as_dict["plan"]["rule"] == detailed.plan.rule
    assert "alternatives" in as_dict["plan"]

    detailed_text = detailed.format_detailed()
    assert "Candidate Backends" in detailed_text
    assert "Resource Breakdown" in detailed_text

    html = detailed._repr_html_()
    assert "<table" in html
    assert "PRISM-Q Circuit Analysis" in html


def test_invalid_query_raises_and_wide_pauli_matches_plan():
    circuit = CircuitBuilder(2).h(0).cx(0, 1).build()
    req = simulate(circuit)
    with pytest.raises(PrismError):
        req.analyze(Query.reduced_density_matrix([9]))

    wide_query = Query.expectation(["ZIII"])
    plan = req.plan(wide_query)
    report = req.analyze(wide_query)
    assert report.plan == plan
    assert report.feasibility.status == "infeasible"
    assert report.recommendations == []


def test_disconnected_vs_noisy_and_parameterized_circuits():
    disc = circuits.independent_bell_pairs(10)
    rep = pq.analyze(disc)
    assert rep.structure.interaction_component_count == 10
    assert rep.structure.independent_component_count == 10
    assert rep.structure.can_decompose_independently is True

    noisy_circuit = CircuitBuilder(3, 3).h(0).cx(0, 1).cx(1, 2).measure_all().build()
    model = NoiseModel.uniform_depolarizing(noisy_circuit, 0.01)
    noisy_req = simulate(noisy_circuit).noise(model)
    noisy_rep = noisy_req.analyze(Query.run())
    assert noisy_rep.plan == noisy_req.plan(Query.run())
    assert noisy_rep.structure.has_noise is True
    assert noisy_rep.feasibility.status == "infeasible"

    dm_req = simulate(noisy_circuit).backend(BackendKind.density_matrix()).noise(model)
    dm_rep = dm_req.analyze(Query.run())
    assert dm_rep.plan == dm_req.plan(Query.run())
    assert dm_rep.feasibility.status == "feasible"

    param_c, params = CircuitBuilder(2).ry(0.3, 0).param(0).cx(0, 1).build_parametric()
    gq = Query.gradient([(1.0, [(0, "Z")])], params)
    g_rep = simulate(param_c).analyze(gq)
    assert g_rep.plan == simulate(param_c).plan(gq)
    assert g_rep.structure.parameterized_gate_count == 1
    assert g_rep.structure.linked_parameter_count == 1


def test_empty_and_oversized_probabilities():
    empty = Circuit(0, 0)
    rep = pq.analyze(empty)
    assert rep.feasibility.status == "feasible"
    assert rep.structure.num_qubits == 0

    c = CircuitBuilder(4).h(0).t(0).cx(0, 1).cx(1, 2).cx(2, 3).build()
    req = simulate(c).backend(BackendKind.statevector()).limits(Limits(max_probability_qubits=2))
    rep = req.analyze(Query.run())
    assert rep.plan == req.plan(Query.run())
    assert rep.feasibility.status == "infeasible"
    assert any(r.code == "use_marginals_instead_of_full_probabilities" for r in rep.recommendations)
