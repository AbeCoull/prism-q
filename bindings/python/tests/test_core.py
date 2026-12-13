import math
import importlib

import numpy as np
import pytest

import prism_q
from prism_q import CircuitBuilder, PauliObservable, circuits, parse_qasm, run_qasm, simulate

BELL_QASM = """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""


def test_version_is_string():
    assert isinstance(prism_q.__version__, str)
    assert prism_q.__version__.count(".") == 2


def test_bell_state_probabilities():
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    out = simulate(bell).seed(42).run()
    probs = out.probabilities
    assert isinstance(probs, np.ndarray)
    assert probs.dtype == np.float64
    assert probs.shape == (4,)
    assert math.isclose(probs[0], 0.5, abs_tol=1e-9)
    assert math.isclose(probs[3], 0.5, abs_tol=1e-9)
    assert math.isclose(probs[1], 0.0, abs_tol=1e-9)


def test_builder_is_chainable_and_counts_gates():
    circuit = CircuitBuilder(3).h(0).cx(0, 1).cx(1, 2).build()
    assert circuit.num_qubits == 3
    assert circuit.gate_count() == 3
    assert circuit.is_clifford_only()


def test_build_is_non_destructive():
    builder = CircuitBuilder(2).h(0).cx(0, 1)
    c1 = builder.build()
    c2 = builder.build()
    assert c1.num_qubits == 2 and c1.gate_count() == 2
    assert c2.num_qubits == 2 and c2.gate_count() == 2
    c3 = builder.t(0).build()
    assert c3.gate_count() == 3


def test_parse_qasm_and_shots_counts():
    circuit = parse_qasm(BELL_QASM)
    result = simulate(circuit).seed(7).shots(1000)
    assert result.num_shots == 1000
    assert result.num_classical_bits == 2
    counts = result.counts()
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 1000


def test_sample_counts():
    circuit = parse_qasm(BELL_QASM)
    cr = simulate(circuit).seed(3).sample_counts(500)
    counts = cr.counts()
    assert sum(counts.values()) == 500
    assert set(counts) <= {"00", "11"}


def test_run_qasm_helper():
    qasm = "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];"
    out = run_qasm(qasm, 42)
    probs = out.probabilities
    assert math.isclose(probs[0], 0.5, abs_tol=1e-9)
    assert math.isclose(probs[3], 0.5, abs_tol=1e-9)


def test_statevector_is_complex128():
    sv = simulate(circuits.ghz(3)).seed(1).state_vector()
    assert sv.dtype == np.complex128
    assert sv.shape == (8,)
    assert math.isclose(abs(sv[0]) ** 2, 0.5, abs_tol=1e-9)
    assert math.isclose(abs(sv[7]) ** 2, 0.5, abs_tol=1e-9)


def test_statevector_honours_the_selected_backend():
    # A backend holding no pure state declines rather than being replaced by
    # one that does.
    ghz = circuits.ghz(2)
    sv = simulate(ghz).seed(1).backend(prism_q.BackendKind.stabilizer()).state_vector()
    assert math.isclose(abs(sv[0]) ** 2, 0.5, abs_tol=1e-9)
    with pytest.raises(prism_q.PrismError) as backend:
        simulate(ghz).seed(1).backend(prism_q.BackendKind.density_matrix()).state_vector()
    assert backend.value.kind == "backend_unsupported"

    # A noise model declines for the same reason from the other direction: a
    # mixture has no one pure state to export.
    noise = prism_q.NoiseModel.uniform_depolarizing(ghz, 0.1)
    with pytest.raises(prism_q.PrismError) as mixed:
        simulate(ghz).seed(1).noise(noise).state_vector()
    assert mixed.value.kind


def test_shots_is_a_bool_matrix():
    bell = parse_qasm(BELL_QASM)
    result = simulate(bell).seed(1).shots(16)
    shots = result.shots
    assert shots.dtype == np.bool_
    assert shots.shape == (16, 2)
    # Both classical bits agree in every shot of a Bell pair.
    assert np.array_equal(shots[:, 0], shots[:, 1])


def test_errors_carry_a_kind():
    with pytest.raises(prism_q.PrismError) as excinfo:
        parse_qasm("OPENQASM 3.0;\nqubit[1] q;\nnosuchgate q[0];")
    assert excinfo.value.kind == "unsupported_construct"

    with pytest.raises(prism_q.PrismError) as excinfo:
        simulate(circuits.ghz(2)).seed(1).backend(
            prism_q.BackendKind.density_matrix()
        ).state_vector()
    assert excinfo.value.kind == "backend_unsupported"


def test_timing_folds_with_zero_length_gates():
    timed = parse_qasm(
        "OPENQASM 3.0;\nqubit[2] q;\nstretch s;\n"
        "box[90ns] { delay[s] q[0]; x q[0]; delay[2 * s] q[0]; }\n"
        "rx(durationof({ delay[s] q[1]; }) / 10ns) q[1];"
    )
    plain = parse_qasm("OPENQASM 3.0;\nqubit[2] q;\nx q[0];\nrx(3) q[1];")
    np.testing.assert_allclose(
        simulate(timed).seed(1).state_vector(), simulate(plain).seed(1).state_vector()
    )

    with pytest.raises(prism_q.PrismError) as excinfo:
        parse_qasm("OPENQASM 3.0;\nqubit[1] q;\nstretch s;\nrx(s / 1ns) q[0];")
    assert excinfo.value.kind == "unsupported_construct"


def test_marginals():
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    marginals = simulate(bell).seed(1).marginals()
    assert len(marginals) == 2
    for p0, p1 in marginals:
        assert math.isclose(p0, 0.5, abs_tol=1e-9)
        assert math.isclose(p1, 0.5, abs_tol=1e-9)


def test_cu_accepts_nested_list_and_numpy():
    xmat_list = [[0, 1], [1, 0]]
    c1 = CircuitBuilder(2).h(0).cu(xmat_list, 0, 1).build()
    xmat_np = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    c2 = CircuitBuilder(2).h(0).cu(xmat_np, 0, 1).build()
    p1 = simulate(c1).seed(1).run().probabilities
    p2 = simulate(c2).seed(1).run().probabilities
    np.testing.assert_allclose(p1, p2, atol=1e-12)
    assert math.isclose(p1[0], 0.5, abs_tol=1e-9)
    assert math.isclose(p1[3], 0.5, abs_tol=1e-9)


@pytest.mark.parametrize(
    "prep, expected_index",
    [
        ([0, 1], 0b111),
        ([0], 0b001),
    ],
)
def test_mcu_toffoli(prep, expected_index):
    xmat = [[0, 1], [1, 0]]
    builder = CircuitBuilder(3)
    for q in prep:
        builder.x(q)
    circuit = builder.mcu(xmat, [0, 1], 2).build()
    probs = simulate(circuit).seed(1).run().probabilities
    assert math.isclose(probs[expected_index], 1.0, abs_tol=1e-9)


def test_invalid_matrix_shape_raises():
    with pytest.raises(prism_q.PrismError):
        prism_q.Gate.cu([[1, 0, 0], [0, 1, 0]])


def test_prebuilt_circuits_smoke():
    assert circuits.qft(4).num_qubits == 4
    assert circuits.qaoa(4, 2, seed=1).num_qubits == 4
    assert circuits.hardware_efficient_ansatz(4, 2, seed=1).num_qubits == 4
    assert circuits.w_state(3).num_qubits == 3
    assert circuits.clifford_t(4, 4, t_fraction=0.2, seed=1).num_qubits == 4


def test_circuits_submodule_is_importable():
    mod = importlib.import_module("prism_q.circuits")
    assert mod.ghz(2).num_qubits == 2


def test_invalid_programmatic_indices_raise_prism_error():
    with pytest.raises(prism_q.PrismError):
        CircuitBuilder(1).h(2)
    with pytest.raises(prism_q.PrismError):
        prism_q.Circuit(1).add_gate(prism_q.Gate.h(), [2])
    with pytest.raises(prism_q.PrismError):
        CircuitBuilder(1, 0).measure(0, 0)


@pytest.mark.parametrize("gate", [
    lambda b: b.cx(0, 0),
    lambda b: b.swap(1, 1),
    lambda b: b.rzz(0.1, 0, 0),
    lambda b: b.mcu([[0, 1], [1, 0]], [1, 0], 0),
    lambda b: b.gate(prism_q.Gate.cx(), [0, 0]),
])
def test_builder_rejects_repeated_gate_targets(gate):
    with pytest.raises(prism_q.PrismError, match="named twice"):
        gate(CircuitBuilder(2))


def test_initial_state_evolves_from_the_given_amplitudes():
    # H (cos(pi/8)|0> + sin(pi/8)|1>) has p(0) = (1 + sin(pi/4))/2.
    theta = math.pi / 8
    start = np.array([math.cos(theta), math.sin(theta)], dtype=np.complex128)
    circuit = CircuitBuilder(1).h(0).build()

    probs = simulate(circuit).initial_state(start).seed(42).run().probabilities
    assert math.isclose(probs[0], (1 + 1 / math.sqrt(2)) / 2, abs_tol=1e-12)
    assert math.isclose(probs[1], (1 - 1 / math.sqrt(2)) / 2, abs_tol=1e-12)

    amps = simulate(circuit).initial_state([1.0, 0.0]).seed(42).state_vector()
    assert math.isclose(abs(amps[0]), 1 / math.sqrt(2), abs_tol=1e-12)


def test_initial_state_validation_and_backend_limits():
    circuit = CircuitBuilder(2).cx(0, 1).build()
    with pytest.raises(prism_q.PrismError):
        simulate(circuit).initial_state([1.0, 0.0]).seed(42).run()
    with pytest.raises(prism_q.PrismError):
        simulate(circuit).initial_state([1.0, 1.0, 0.0, 0.0]).seed(42).run()
    with pytest.raises(prism_q.PrismError):
        (
            simulate(circuit)
            .backend(prism_q.BackendKind.stabilizer())
            .initial_state([1.0, 0.0, 0.0, 0.0])
            .seed(42)
            .run()
        )


def test_weighted_expectation_matches_per_string_values():
    circuit = circuits.hardware_efficient_ansatz(6, 2, 42)
    hamiltonian = [
        (0.5, [(0, "Z")]),
        (-1.25, [(1, "Z"), (3, "Z")]),
        (2.0, [(0, "X"), (2, "X")]),
        (0.75, [(1, "Y"), (4, "Y")]),
        (0.25, []),
    ]
    result = simulate(circuit).seed(42).expectation(PauliObservable(hamiltonian))
    values = simulate(circuit).seed(42).expectation([t for _, t in hamiltonian]).values
    weighted = sum(c * v for (c, _), v in zip(hamiltonian, values))
    assert result.mean == pytest.approx(weighted, abs=1e-12)
    assert result.variance is not None
    assert result.group_variances is not None
    assert result.variance == pytest.approx(sum(result.group_variances), abs=1e-12)
    assert result.metadata.backend == "Statevector"


def test_weighted_expectation_variance_matches_hand_value():
    # |+>: Var(2 Z0) = 4 and Var(X0) = 0 in two commuting groups; forced onto
    # the statevector so the Clifford route cannot serve it.
    from prism_q import BackendKind

    plus = CircuitBuilder(1).h(0).build()
    result = (
        simulate(plus)
        .backend(BackendKind.statevector())
        .seed(42)
        .expectation(PauliObservable([(2.0, [(0, "Z")]), (1.0, [(0, "X")])]))
    )
    assert result.mean == pytest.approx(1.0, abs=1e-12)
    assert result.variance == pytest.approx(4.0, abs=1e-12)
    assert len(result.group_variances) == 2


def test_weighted_expectation_clifford_route_has_no_variance():
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    result = (
        simulate(bell)
        .seed(42)
        .expectation(PauliObservable([(2.0, [(0, "Z"), (1, "Z")]), (-1.0, [(0, "X"), (1, "X")])]))
    )
    assert result.mean == pytest.approx(1.0, abs=1e-12)
    assert result.variance is None
    assert result.group_variances is None


def test_subset_probability_shows_what_marginals_cannot():
    circuit = prism_q.parse_qasm(
        "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncnot q[0], q[1];"
    )
    sim = prism_q.simulate(circuit).seed(42)
    assert np.allclose([p for p, _ in sim.marginals()], [0.5, 0.5])
    joint = prism_q.simulate(circuit).seed(42).probabilities_of([0, 1])
    assert np.allclose(joint, [0.5, 0.0, 0.0, 0.5])

    # A Bell pair is symmetric under a transposition, so the target order shows
    # only on a state that is not.
    asymmetric = prism_q.parse_qasm("OPENQASM 3.0;\nqubit[2] q;\nx q[0];")
    sim = prism_q.simulate(asymmetric).seed(42)
    assert np.allclose(sim.probabilities_of([0, 1]), [0.0, 1.0, 0.0, 0.0])
    swapped = prism_q.simulate(asymmetric).seed(42).probabilities_of([1, 0])
    # qubits[0] is the lowest bit, so naming the pair the other way transposes.
    assert np.allclose(swapped, [0.0, 0.0, 1.0, 0.0])


def test_reduced_density_matrix_and_entropy_of_a_bell_pair():
    circuit = prism_q.parse_qasm(
        "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncnot q[0], q[1];"
    )
    reduced = prism_q.simulate(circuit).seed(42).reduced_density_matrix([0])
    assert reduced.qubits == [0]
    assert reduced.matrix.shape == (2, 2)
    assert np.allclose(reduced.matrix, np.eye(2) * 0.5)
    assert np.isclose(reduced.purity, 0.5)
    assert reduced.metadata.is_exact

    result = prism_q.simulate(circuit).seed(42).entanglement_entropy([0])
    assert np.isclose(result.entropy, math.log(2))
    assert np.allclose(sorted(result.schmidt_values), [2**-0.5, 2**-0.5])


def test_overlap_of_two_states():
    bell = prism_q.parse_qasm(
        "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncnot q[0], q[1];"
    )
    plus = prism_q.parse_qasm("OPENQASM 3.0;\nqubit[2] q;\nh q[0];\nh q[1];")

    same = prism_q.simulate(bell).seed(42).overlap(prism_q.simulate(bell).seed(42))
    assert np.isclose(same.fidelity, 1.0)
    assert same.left.is_exact and same.right.is_exact

    # |Bell> and |++> share the |00> and |11> halves, each with amplitude 1/2.
    mixed = prism_q.simulate(bell).seed(42).overlap(prism_q.simulate(plus).seed(42))
    assert np.isclose(mixed.fidelity, 0.5)


def test_expectation_names_its_backend():
    circuit = prism_q.parse_qasm(
        "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncnot q[0], q[1];"
    )
    observables = [[(0, "Z"), (1, "Z")], [(0, "X")]]
    reported = prism_q.simulate(circuit).seed(42).expectation(observables)

    assert isinstance(reported, prism_q.ExpectationResult)
    assert np.allclose(reported.values, [1.0, 0.0])
    assert reported.metadata.backend
    assert reported.metadata.is_exact


def test_observable_variance_is_the_operator_spread():
    # ry(pi/4)|0> is the +1 eigenstate of (X + Z)/sqrt(2), so the operator has
    # no spread while measuring X and Z in separate groups reads 1/2 each.
    circuit = prism_q.parse_qasm(
        f"OPENQASM 3.0;\nqubit[1] q;\nry({math.pi / 4}) q[0];"
    )
    terms = [(1.0, [(0, "X")]), (1.0, [(0, "Z")])]
    operator = prism_q.simulate(circuit).seed(42).observable_variance(terms)
    grouped = (
        prism_q.simulate(circuit)
        .backend(prism_q.BackendKind.statevector())
        .seed(42)
        .expectation(PauliObservable(terms))
    )
    assert np.isclose(operator.variance, 0.0, atol=1e-9)
    assert np.isclose(grouped.variance, 1.0)
    assert np.isclose(operator.mean, grouped.mean)


def test_measurement_map_lists_every_written_bit():
    circuit = prism_q.parse_qasm(
        "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nh q[0];\nc = measure q;"
    )
    assert circuit.measurement_map() == [(0, 0), (1, 1)]


STANDARD_GATES_QASM = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
ccx q[0], q[1], q[2];
cy q[0], q[1];
ch q[1], q[2];
crx(0.3) q[0], q[2];
cry(-0.7) q[2], q[1];
crz(1.1) q[1], q[0];
u(0.4, -1.2, 2.5) q[1];
rxx(0.6) q[0], q[2];
ryy(-0.9) q[2], q[1];
iswap q[0], q[1];
cswap q[2], q[0], q[1];
"""


def test_builder_standard_gates_lower_as_the_parser_does():
    built = (
        CircuitBuilder(3)
        .ccx(0, 1, 2)
        .cy(0, 1)
        .ch(1, 2)
        .crx(0.3, 0, 2)
        .cry(-0.7, 2, 1)
        .crz(1.1, 1, 0)
        .u(0.4, -1.2, 2.5, 1)
        .rxx(0.6, 0, 2)
        .ryy(-0.9, 2, 1)
        .iswap(0, 1)
        .cswap(2, 0, 1)
        .build()
    )
    parsed = parse_qasm(STANDARD_GATES_QASM)
    assert built.gate_count() == parsed.gate_count()
    assert _pickled(built) == _pickled(parsed)


def _pickled(circuit):
    return circuit.__reduce__()[1][0]


def test_builder_standard_gates_reject_bad_qubits():
    with pytest.raises(prism_q.PrismError):
        CircuitBuilder(2).ccx(0, 1, 2)
    with pytest.raises(prism_q.PrismError):
        CircuitBuilder(2).rxx(0.1, 1, 1)
    with pytest.raises(prism_q.PrismError):
        CircuitBuilder(3).cswap(0, 1, 1)


def test_rxx_and_ryy_are_bindable():
    builder = CircuitBuilder(2).rxx(0.2, 0, 1).param(0).ryy(0.3, 0, 1).param(1)
    assert builder.parameter_links() == [(0, 0), (1, 1)]


def test_build_parametric_returns_the_circuit_and_its_parameters():
    builder = CircuitBuilder(2).ry(0.3, 0).param(0).cx(0, 1).rz(0.7, 1).param(1)
    circuit, params = builder.build_parametric()
    assert isinstance(params, prism_q.Parameters)
    assert params.links() == builder.parameter_links() == [(0, 0), (2, 1)]
    assert params.values(circuit) == [0.3, 0.7]
    assert circuit.gate_count() == builder.build().gate_count() == 3
    assert not hasattr(builder, "trainable")


def test_run_qasm_seed_defaults_to_42():
    default = run_qasm(BELL_QASM)
    explicit = run_qasm(BELL_QASM, 42)
    assert default.classical_bits == explicit.classical_bits


def test_marginals_carry_metadata_and_read_as_a_list():
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    result = simulate(bell).seed(1).marginals()
    assert isinstance(result, prism_q.MarginalsResult)
    assert result.metadata.is_exact
    assert len(result) == 2
    assert list(result) == result.marginals
    assert result[-1] == result[1]
    with pytest.raises(IndexError):
        result[2]


def test_thread_pool_runs_a_call_on_its_workers():
    pool = prism_q.ThreadPool(2)
    assert pool.num_threads == 2
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    probabilities = pool.install(lambda c: simulate(c).seed(42).run().probabilities, bell)
    assert np.allclose(probabilities, [0.5, 0.0, 0.0, 0.5])
    assert pool.install(sum, [1, 2], start=3) == 6
    with pytest.raises(ZeroDivisionError):
        pool.install(lambda: 1 / 0)


def test_prism_error_resource_fields_are_none_outside_resource_limits():
    with pytest.raises(prism_q.PrismError) as excinfo:
        parse_qasm("OPENQASM 3.0; qubit[1] q; nope q[0];")
    error = excinfo.value
    assert error.kind != "resource_limit"
    assert (error.resource, error.required, error.limit, error.env_var) == (None,) * 4
    assert (error.knob, error.limit_source) == (None, None)


def test_a_request_limit_names_its_knob_and_source():
    from prism_q import BackendKind, Limits

    request = (
        simulate(circuits.ghz(6))
        .backend(BackendKind.statevector())
        .limits(Limits(max_statevector_qubits=4))
    )
    with pytest.raises(prism_q.PrismError) as excinfo:
        request.run()
    error = excinfo.value
    assert error.kind == "resource_limit"
    assert (error.required, error.limit) == (6, 4)
    assert error.knob == "max_statevector_qubits"
    assert error.limit_source == "request"
    assert error.env_var is None
    assert "set by this request's limits" in str(error)


def test_set_default_limits_applies_without_a_restart():
    from prism_q import BackendKind, Limits, default_limits, set_default_limits

    def run():
        return simulate(circuits.ghz(6)).backend(BackendKind.statevector()).seed(42).run()

    run()
    try:
        set_default_limits(Limits(max_statevector_qubits=4))
        assert default_limits() == Limits(max_statevector_qubits=4)
        with pytest.raises(prism_q.PrismError) as excinfo:
            run()
        assert excinfo.value.limit_source == "process_default"
        assert excinfo.value.knob == "max_statevector_qubits"
    finally:
        set_default_limits(Limits())
    assert default_limits() == Limits()
    run()


def test_limits_reports_the_fields_it_sets():
    from prism_q import Limits

    limits = Limits(memory_budget_bytes=1 << 30, auto_mps_bond_dim=64, min_fidelity_estimate=0.5)
    assert limits.memory_budget_bytes == 1 << 30
    assert limits.max_statevector_qubits is None
    assert limits.min_fidelity_estimate == 0.5
    assert Limits().min_fidelity_estimate is None
    assert (
        repr(limits)
        == "Limits(memory_budget_bytes=1073741824, auto_mps_bond_dim=64, min_fidelity_estimate=0.5)"
    )


def test_limits_min_fidelity_estimate_validation_and_mps_abort():
    from prism_q import BackendKind, Limits

    assert Limits(min_fidelity_estimate=0.0).min_fidelity_estimate == 0.0
    assert Limits(min_fidelity_estimate=1.0).min_fidelity_estimate == 1.0

    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(prism_q.PrismError) as excinfo:
            Limits(min_fidelity_estimate=bad)
        assert excinfo.value.kind == "invalid_parameter"

    circuit = circuits.independent_random_blocks(1, 10, 24, 42)
    with pytest.raises(prism_q.PrismError) as excinfo:
        (
            simulate(circuit)
            .backend(BackendKind.mps(2))
            .limits(Limits(min_fidelity_estimate=0.5))
            .seed(42)
            .run()
        )
    assert excinfo.value.kind == "incompatible_backend"


def test_circuit_depth_counts_layers():
    circuit = CircuitBuilder(3).h(0).h(1).cx(0, 1).h(2).measure_all().build()
    assert circuit.depth() == 3


def test_circuit_compose_and_inverse():
    u = (
        CircuitBuilder(3)
        .h(0)
        .rx(0.4, 1)
        .ry(-0.3, 2)
        .cx(0, 1)
        .rzz(0.7, 1, 2)
        .t(0)
        .build()
    )
    inv = u.inverse()
    round_trip = u.compose(inv)
    sv = simulate(round_trip).seed(42).state_vector()
    assert abs(abs(sv[0]) ** 2 - 1.0) < 1e-12

    via_builder = CircuitBuilder(3).compose(u).compose(inv).build()
    sv2 = simulate(via_builder).seed(42).state_vector()
    assert abs(abs(sv2[0]) ** 2 - 1.0) < 1e-12

    measured = CircuitBuilder(1, 1).h(0).measure_all().build()
    with pytest.raises(prism_q.PrismError):
        measured.inverse()


def test_pauli_observable_operators_and_add_term():
    from prism_q import PauliObservable

    a = PauliObservable([(1.0, "ZI")])
    b = PauliObservable([(0.5, "IZ"), (0.25, "ZZ")])
    assert len(a) == 1
    assert len(a + b) == 3
    assert len(a - a) == 1
    assert abs((a - a).terms()[0][0]) < 1e-15
    assert (-a).terms()[0][0] == -1.0
    assert (2.5 * a).terms()[0][0] == 2.5
    assert (a * 2.5).terms()[0][0] == 2.5
    with pytest.raises(prism_q.PrismError):
        _ = a * float("nan")

    built = PauliObservable()
    assert len(built) == 0
    chained = built.add_term(1.0, "ZI").add_term(0.5, "ZI").add_term(-0.25, "XX")
    assert chained is built
    assert len(built) == 2
    assert dict((tuple(f), c) for c, f in built.terms())[((0, "Z"),)] == 1.5


def test_expectation_result_reports_std_errors_only_when_sampled():
    from prism_q import BackendKind

    circuit = CircuitBuilder(2).h(0).t(0).cx(0, 1).build()
    observables = [[(0, "Z")], [(0, "X"), (1, "X")]]
    exact = simulate(circuit).seed(3).expectation(observables)
    assert exact.std_errors is None
    sampled = (
        simulate(circuit)
        .backend(BackendKind.stochastic_pauli(num_samples=500))
        .seed(3)
        .expectation(observables)
    )
    assert sampled.std_errors.shape == (2,)
    assert np.all(sampled.std_errors >= 0.0)


def test_pauli_strings_put_qubit_zero_first():
    # x q[0] flips qubit 0 only, so Z reads -1 in the first character and +1 in
    # the second, the order count keys use.
    flipped = CircuitBuilder(2).x(0).build()
    values = simulate(flipped).seed(42).expectation(["ZI", "IZ", "ZZ", "II", ""]).values
    assert values == pytest.approx([-1.0, 1.0, -1.0, 1.0, 1.0], abs=1e-12)


def test_pauli_strings_match_factor_lists():
    circuit = circuits.hardware_efficient_ansatz(4, 2, 42)
    strings = ["ZIII", "IZIZ", "XIXI", "iyiy", "XYZI"]
    factors = [
        [(0, "Z")],
        [(1, "Z"), (3, "Z")],
        [(0, "X"), (2, "X")],
        [(1, "Y"), (3, "Y")],
        [(0, "X"), (1, "Y"), (2, "Z")],
    ]
    from_strings = simulate(circuit).seed(42).expectation(strings).values
    from_factors = simulate(circuit).seed(42).expectation(factors).values
    assert from_strings == pytest.approx(from_factors, abs=1e-12)

    mixed = simulate(circuit).seed(42).expectation(["ZIII", [(1, "Z"), (3, "Z")]]).values
    assert mixed == pytest.approx(from_factors[:2], abs=1e-12)


def test_weighted_pauli_strings_build_the_same_observable():
    circuit = circuits.hardware_efficient_ansatz(3, 2, 42)
    held = prism_q.PauliObservable([(0.5, "ZZI"), (-1.0, "IXX"), (0.25, "III")])
    factors = prism_q.PauliObservable(
        [(0.5, [(0, "Z"), (1, "Z")]), (-1.0, [(1, "X"), (2, "X")]), (0.25, [])]
    )
    assert held.terms() == factors.terms()
    by_terms = simulate(circuit).seed(42).expectation(PauliObservable([(0.5, "ZZI"), (-1.0, "IXX")]))
    by_held = simulate(circuit).seed(42).expectation(held)
    assert by_held.mean == pytest.approx(by_terms.mean + 0.25, abs=1e-12)


def test_pauli_string_with_an_unknown_letter_is_rejected():
    circuit = CircuitBuilder(2).h(0).build()
    with pytest.raises(prism_q.PrismError, match="position 1"):
        simulate(circuit).seed(42).expectation(["ZW"])


def test_expectation_rejects_weighted_terms_outside_an_observable():
    circuit = CircuitBuilder(1).h(0).build()
    with pytest.raises(TypeError, match="PauliObservable"):
        simulate(circuit).seed(42).expectation([(1.0, "Z")])
    with pytest.raises(TypeError, match=r"\[\[\(0, \"Z\"\)\]\]"):
        simulate(circuit).seed(42).expectation([(0, "Z")])


def test_pauli_string_longer_than_the_register_is_rejected():
    circuit = CircuitBuilder(2).h(0).cx(0, 1).build()
    sim = simulate(circuit).seed(42)
    assert sim.expectation(["ZZ", "Z"]).values == pytest.approx([1.0, 0.0], abs=1e-12)
    for too_long in (["ZIII"], ["IIZ"]):
        with pytest.raises(prism_q.PrismError, match="3 characters|4 characters"):
            sim.expectation(too_long)
    with pytest.raises(prism_q.PrismError, match="2 qubits"):
        sim.expectation(PauliObservable([(1.0, "ZII")]))
    with pytest.raises(prism_q.PrismError, match="2 qubits"):
        sim.observable_variance([(1.0, "IIX")])
    params = CircuitBuilder(2).ry(0.3, 0).param(0).cx(0, 1).build_parametric()[1]
    with pytest.raises(prism_q.PrismError, match="2 qubits"):
        sim.expectation_gradient([(1.0, "ZIZ")], params)
    prepared = prism_q.PreparedCircuit(circuit, prism_q.Parameters(0))
    with pytest.raises(prism_q.PrismError, match="2 qubits"):
        prepared.expectation([], ["XXX"])


def test_expectation_result_reads_as_its_values():
    circuit = CircuitBuilder(2).x(0).build()
    result = simulate(circuit).seed(42).expectation(["ZI", "IZ", "ZZ"])
    assert len(result) == 3
    assert result[0] == pytest.approx(-1.0) and result[-1] == pytest.approx(-1.0)
    assert list(result) == pytest.approx([-1.0, 1.0, -1.0])
    with pytest.raises(IndexError):
        result[3]
    array = np.asarray(result)
    assert array.dtype == np.float64 and array.shape == (3,)
    assert np.array_equal(array, result.values)
    assert np.asarray(result, dtype=np.float32).dtype == np.float32


def test_expectation_result_slices_to_an_array():
    circuit = CircuitBuilder(2).x(0).build()
    result = simulate(circuit).seed(42).expectation(["ZI", "IZ", "ZZ"])
    head = result[0:1]
    assert isinstance(head, np.ndarray) and head.dtype == np.float64
    assert np.array_equal(head, result.values[0:1])
    assert np.array_equal(result[::-1], result.values[::-1])
    assert result[5:].shape == (0,)
