import math
import pickle

import numpy as np
import pytest

from prism_q import (
    CircuitBuilder,
    CompiledPauliQuotient,
    ExpectationGradient,
    Parameters,
    PauliObservable,
    PreparedCircuit,
    PrismError,
    simulate,
)


def test_single_rx_gradient_matches_analytic():
    # Rx(theta)|0>, <Z> = cos theta, d/dtheta = -sin theta.
    theta = 0.6
    builder = CircuitBuilder(1)
    builder.rx(theta, 0).param(0)
    circuit = builder.build()
    params = builder.parameters()

    hamiltonian = [(1.0, [(0, "Z")])]
    value, grad = simulate(circuit).seed(42).expectation_gradient(hamiltonian, params)

    assert isinstance(grad, np.ndarray)
    assert grad.dtype == np.float64
    assert grad.shape == (1,)
    assert math.isclose(value, math.cos(theta), abs_tol=1e-9)
    assert math.isclose(grad[0], -math.sin(theta), abs_tol=1e-9)


def test_two_parameter_circuit_matches_finite_difference():
    builder = CircuitBuilder(2)
    builder.h(0).rz(0.9, 0).param(0).cx(0, 1).ry(0.4, 1).param(1)
    circuit = builder.build()
    params = builder.parameters()
    assert len(params.links()) == 2

    ham = [(1.0, [(0, "Z"), (1, "Z")])]
    value, grad = simulate(circuit).seed(42).expectation_gradient(ham, params)
    assert grad.shape == (2,)

    # Central finite difference on each slot through the forward run().
    def expval(shifted):
        out = simulate(shifted).seed(42).state_vector()
        # <Z0 Z1> from amplitudes: sign is (-1)^(bit0 xor bit1).
        probs = np.abs(out) ** 2
        signs = np.array([1.0 if bin(i).count("1") % 2 == 0 else -1.0 for i in range(len(out))])
        return float(np.sum(probs * signs))

    eps = 1e-5
    for slot, (theta0, rebuild) in enumerate(
        [
            (0.9, lambda t: _build(t, 0.4)),
            (0.4, lambda t: _build(0.9, t)),
        ]
    ):
        plus = expval(rebuild(theta0 + eps))
        minus = expval(rebuild(theta0 - eps))
        fd = (plus - minus) / (2 * eps)
        assert math.isclose(grad[slot], fd, abs_tol=1e-5)


def _build(rz_theta, ry_theta):
    b = CircuitBuilder(2)
    b.h(0).rz(rz_theta, 0).cx(0, 1).ry(ry_theta, 1)
    return b.build()


def test_invalid_axis_is_rejected():
    builder = CircuitBuilder(1)
    builder.rx(0.3, 0).param(0)
    circuit = builder.build()
    params = builder.parameters()
    try:
        simulate(circuit).seed(42).expectation_gradient([(1.0, [(0, "W")])], params)
        assert False, "expected an error for invalid axis"
    except Exception:
        pass

def test_parameter_shift_matches_the_adjoint_gradient():
    builder = CircuitBuilder(2)
    builder.h(0).rz(0.9, 0).param(0).cx(0, 1).ry(0.4, 1).param(1)
    circuit = builder.build()
    params = builder.parameters()

    hamiltonian = [(1.0, [(0, "Z"), (1, "Z")]), (0.5, [(1, "X")])]
    value, grad = simulate(circuit).seed(42).expectation_gradient(hamiltonian, params)
    shift_value, shift_grad = (
        simulate(circuit).seed(42).expectation_gradient_shift(hamiltonian, params)
    )

    assert math.isclose(value, shift_value, abs_tol=1e-9)
    assert np.allclose(grad, shift_grad, atol=1e-9)


def test_parameter_shift_reads_a_noisy_mixture_on_the_density_matrix():
    from prism_q import BackendKind, NoiseModel

    def circuit(theta):
        return CircuitBuilder(2).ry(theta, 0).param(0).cx(0, 1).rx(0.4, 1).build()

    def noisy_value(theta):
        c = circuit(theta)
        noise = NoiseModel.uniform_depolarizing(c, 0.05)
        sim = simulate(c).backend(BackendKind.density_matrix()).noise(noise).seed(42)
        return sim.expectation([[(0, "Z"), (1, "Z")]]).values[0]

    theta = 0.7
    template = circuit(theta)
    noise = NoiseModel.uniform_depolarizing(template, 0.05)
    hamiltonian = [(1.0, [(0, "Z"), (1, "Z")])]
    value, grad = (
        simulate(template)
        .backend(BackendKind.density_matrix())
        .noise(noise)
        .seed(42)
        .expectation_gradient_shift(hamiltonian, Parameters.all_rotations(template))
    )
    step = 1e-5
    finite = (noisy_value(theta + step) - noisy_value(theta - step)) / (2 * step)
    assert math.isclose(value, noisy_value(theta), abs_tol=1e-10)
    assert math.isclose(grad[0], finite, abs_tol=1e-6)


def test_parameter_shift_under_noise_needs_the_mixture():
    import pytest
    from prism_q import NoiseModel, PrismError

    template = CircuitBuilder(1).ry(0.3, 0).param(0).build()
    noise = NoiseModel.uniform_depolarizing(template, 0.05)
    with pytest.raises(PrismError):
        simulate(template).noise(noise).seed(42).expectation_gradient_shift(
            [(1.0, [(0, "Z")])], Parameters.all_rotations(template)
        )


def test_parameter_shift_honours_the_initial_state():
    theta = 0.9
    template = CircuitBuilder(1).ry(theta, 0).param(0).build()
    value, grad = (
        simulate(template)
        .initial_state([0, 1])
        .seed(42)
        .expectation_gradient_shift([(1.0, [(0, "Z")])], Parameters.all_rotations(template))
    )
    assert math.isclose(value, -math.cos(theta), abs_tol=1e-12)
    assert math.isclose(grad[0], math.sin(theta), abs_tol=1e-9)


def test_gradient_result_names_its_fields_and_unpacks():
    theta = 0.6
    builder = CircuitBuilder(1)
    builder.rx(theta, 0).param(0)
    circuit = builder.build()
    params = builder.parameters()

    result = simulate(circuit).seed(42).expectation_gradient([(1.0, "Z")], params)
    assert isinstance(result, ExpectationGradient)
    assert math.isclose(result.value, math.cos(theta), abs_tol=1e-9)
    assert result.gradient.shape == (1,)
    assert math.isclose(result.gradient[0], -math.sin(theta), abs_tol=1e-9)

    value, grad = result
    assert value == result.value
    assert np.array_equal(grad, result.gradient)

    shift = simulate(circuit).seed(42).expectation_gradient_shift([(1.0, "Z")], params)
    assert isinstance(shift, ExpectationGradient)
    assert np.allclose(shift.gradient, result.gradient, atol=1e-9)


def test_gradient_result_indexes_and_pickles_as_the_pair():
    builder = CircuitBuilder(2).ry(0.3, 0).param(0).cx(0, 1).rz(0.7, 1).param(1)
    circuit, params = builder.build_parametric()
    result = simulate(circuit).seed(42).expectation_gradient([(1.0, "ZZ")], params)

    assert len(result) == 2
    assert result[0] == result[-2] == result.value
    assert np.array_equal(result[1], result.gradient)
    assert np.array_equal(result[-1], result.gradient)
    for index in (2, -3):
        with pytest.raises(IndexError):
            result[index]

    restored = pickle.loads(pickle.dumps(result))
    assert isinstance(restored, ExpectationGradient)
    assert restored.value == result.value
    assert np.array_equal(restored.gradient, result.gradient)
    value, grad = restored
    assert value == result.value
    assert np.array_equal(grad, result.gradient)


def test_gradient_result_slices_as_the_pair():
    builder = CircuitBuilder(2).ry(0.3, 0).param(0).cx(0, 1).rz(0.7, 1).param(1)
    circuit, params = builder.build_parametric()
    result = simulate(circuit).seed(42).expectation_gradient([(1.0, "ZZ")], params)

    whole = result[:]
    assert isinstance(whole, tuple) and len(whole) == 2
    assert whole[0] == result.value
    assert np.array_equal(whole[1], result.gradient)
    tail = result[1:]
    assert len(tail) == 1 and np.array_equal(tail[0], result.gradient)
    assert result[:1] == (result.value,)
    assert result[5:] == ()


def _prepared_ansatz():
    builder = CircuitBuilder(3)
    for q in range(3):
        builder.ry(0.2 + 0.1 * q, q).param(q)
    builder.cx(0, 1).cx(1, 2)
    for q in range(3):
        builder.rz(0.3, q).param(3 + q % 2)
    circuit, params = builder.build_parametric()
    return circuit, params


PREPARED_HAMILTONIAN = [(1.0, "ZZI"), (0.5, [(2, "X")]), (-0.3, [(0, "Y"), (2, "Z")])]


def test_prepared_gradient_matches_the_bound_simulation():
    from prism_q import PauliObservable, PreparedCircuit

    circuit, params = _prepared_ansatz()
    prepared = PreparedCircuit(circuit, params)
    values = [0.4, -0.7, 1.1, 0.2, -0.5]
    bound = params.bind(circuit, values)
    for hamiltonian in (PREPARED_HAMILTONIAN, PauliObservable(PREPARED_HAMILTONIAN)):
        for method in ("expectation_gradient", "expectation_gradient_shift"):
            result = getattr(prepared, method)(values, hamiltonian, seed=42)
            assert isinstance(result, ExpectationGradient)
            assert result.gradient.shape == (params.num_slots,)
            want = getattr(simulate(bound).seed(42), method)(hamiltonian, params)
            assert math.isclose(result.value, want.value, abs_tol=1e-10)
            np.testing.assert_allclose(result.gradient, want.gradient, atol=1e-10)


def test_prepared_gradient_many_returns_value_and_gradient_arrays():
    from prism_q import PreparedCircuit

    circuit, params = _prepared_ansatz()
    prepared = PreparedCircuit(circuit, params)
    points = np.array([[0.1 * (p + k) for k in range(5)] for p in range(4)])
    for method in ("expectation_gradient", "expectation_gradient_shift"):
        values, gradients = getattr(prepared, method + "_many")(
            points, PREPARED_HAMILTONIAN, seed=42
        )
        assert values.dtype == gradients.dtype == np.float64
        assert values.shape == (4,)
        assert gradients.shape == (4, params.num_slots)
        for row, point in enumerate(points):
            single = getattr(prepared, method)(list(point), PREPARED_HAMILTONIAN, seed=42)
            assert values[row] == single.value
            assert np.array_equal(gradients[row], single.gradient)


def test_prepared_gradient_rejects_a_short_binding_and_a_wide_observable():
    from prism_q import PreparedCircuit, PrismError

    circuit, params = _prepared_ansatz()
    prepared = PreparedCircuit(circuit, params)
    with pytest.raises(PrismError):
        prepared.expectation_gradient([0.1], PREPARED_HAMILTONIAN)
    with pytest.raises(PrismError, match="3 qubits"):
        prepared.expectation_gradient([0.1] * 5, [(1.0, "ZZZZ")])


def test_gradient_takes_parameters_not_links():
    circuit, params = _prepared_ansatz()
    with pytest.raises(TypeError):
        simulate(circuit).seed(42).expectation_gradient(PREPARED_HAMILTONIAN, params.links())


def test_pauli_dag_ad_and_run_noisy_gradient_match_density_matrix():
    from prism_q import (
        BackendKind,
        GateFilter,
        NoiseBuilder,
        NoiseChannel,
        PauliDagAd,
        PauliDagGradient,
        PauliDagOptions,
        PauliObservable,
        PrismError,
        run_noisy_expectation_gradient,
    )

    builder = CircuitBuilder(3)
    builder.ry(0.35, 0).param(0)
    builder.rx(0.6, 1).param(1)
    builder.rz(0.45, 2).param(2)
    builder.cx(0, 1).cx(1, 2)
    builder.rzz(0.5, 0, 2).param(3)
    builder.p(0.25, 1).param(1)
    circuit, params = builder.build_parametric()

    noise = (
        NoiseBuilder()
        .after_gates(GateFilter.all().arity(1), NoiseChannel.amplitude_damping(0.04))
        .after_gates_joint(GateFilter.all().arity(2), NoiseChannel.two_qubit_depolarizing(0.03))
        .build(circuit)
    )
    hamiltonian = PauliObservable([(1.0, "ZZI"), (0.4, "IXZ"), (-0.25, "YII")])
    exact_opts = PauliDagOptions().with_max_terms(0)

    one_shot = run_noisy_expectation_gradient(circuit, hamiltonian, params, noise, exact_opts)
    assert isinstance(one_shot, PauliDagGradient)
    assert one_shot.exact is True
    assert one_shot.l1_discarded == 0.0
    assert one_shot.l2_discarded == 0.0
    assert one_shot.peak_terms >= 1
    unpacked_val, unpacked_grad = one_shot
    assert unpacked_val == one_shot.value
    assert np.array_equal(unpacked_grad, one_shot.gradient)

    dag = PauliDagAd.compile(circuit, hamiltonian, params, noise=noise, options=exact_opts)
    assert dag.num_params == params.num_slots
    assert dag.is_exact is True
    assert dag.l1_discarded == 0.0
    assert dag.l2_discarded == 0.0

    at_template = dag.evaluate_at_template()
    assert math.isclose(at_template.value, one_shot.value, abs_tol=1e-13)
    np.testing.assert_allclose(at_template.gradient, one_shot.gradient, atol=1e-13)

    # Verify re-evaluation at new parameters against DensityMatrix central finite differences.
    new_theta = [0.85, -0.4, 1.15, -0.7]
    reeval = dag.evaluate(new_theta)

    def dm_expectation(values):
        bound = params.bind(circuit, values)
        res = (
            simulate(bound)
            .backend(BackendKind.density_matrix())
            .noise(noise)
            .seed(42)
            .expectation(hamiltonian)
        )
        return res.mean

    assert math.isclose(reeval.value, dm_expectation(new_theta), abs_tol=1e-12)
    eps = 1e-6
    for slot in range(params.num_slots):
        plus = list(new_theta)
        minus = list(new_theta)
        plus[slot] += eps
        minus[slot] -= eps
        fd = (dm_expectation(plus) - dm_expectation(minus)) / (2.0 * eps)
        assert math.isclose(reeval.gradient[slot], fd, abs_tol=1e-7)

    with pytest.raises(PrismError):
        dag.evaluate([0.1])


def test_prepared_adjoint_vjp_jacobian_and_initial_state():
    from prism_q import (
        Circuit,
        ExpectationJacobian,
        ExpectationVjp,
        Gate,
        Parameters,
        PauliObservable,
        PreparedAdjoint,
        PreparedCircuit,
    )

    c = Circuit(2)
    c.add_gate(Gate.h(), [0])
    c.add_gate(Gate.ry(0.0), [0])
    c.add_gate(Gate.cx(), [0, 1])
    c.add_gate(Gate.ry(0.0), [1])

    params = Parameters(2)
    params.link(1, 0)
    params.link_affine(3, 1, 1.5, -0.25)

    obs_z0 = PauliObservable([(1.0, "ZI")])
    obs_z1 = PauliObservable([(1.0, "IZ")])
    obs_zz = PauliObservable([(1.0, "ZZ"), (-0.5, "XI")])

    init = np.array([0.5, 0.5j, -0.5, 0.5], dtype=np.complex128)
    prepared = PreparedCircuit(c, params).initial_state(init)
    adj = prepared.prepare_adjoint(obs_zz)
    assert isinstance(adj, PreparedAdjoint)
    assert adj.num_params == 2
    assert adj.has_cached_prefix is True
    assert adj.is_real is False

    pt = [0.6, -0.4]
    bound = params.bind(c, pt)
    want = simulate(bound).initial_state(init).seed(42).expectation_gradient_shift(obs_zz, params)
    got_adj = adj.evaluate(pt)
    assert math.isclose(got_adj.value, want.value, abs_tol=1e-10)
    np.testing.assert_allclose(got_adj.gradient, want.gradient, atol=1e-10)

    batch_vals, batch_grads = adj.evaluate_many([pt, [-0.3, 0.9]])
    assert batch_vals.shape == (2,)
    assert batch_grads.shape == (2, 2)
    assert math.isclose(batch_vals[0], want.value, abs_tol=1e-10)
    np.testing.assert_allclose(batch_grads[0], want.gradient, atol=1e-10)

    cots = [0.8, -1.2]
    vjp = prepared.expectation_vjp(pt, [obs_z0, obs_z1], cots, seed=42)
    assert isinstance(vjp, ExpectationVjp)
    vjp_vals, vjp_grad = vjp
    jac = prepared.expectation_jacobian(pt, [obs_z0, obs_z1], seed=42)
    assert isinstance(jac, ExpectationJacobian)
    jac_vals, jac_mat = jac
    assert jac_mat.shape == (2, 2)

    g0 = simulate(bound).initial_state(init).seed(42).expectation_gradient(obs_z0, params)
    g1 = simulate(bound).initial_state(init).seed(42).expectation_gradient(obs_z1, params)
    np.testing.assert_allclose(vjp_vals, [g0.value, g1.value], atol=1e-11)
    np.testing.assert_allclose(jac_vals, [g0.value, g1.value], atol=1e-11)
    np.testing.assert_allclose(jac_mat[0], g0.gradient, atol=1e-11)
    np.testing.assert_allclose(jac_mat[1], g1.gradient, atol=1e-11)
    np.testing.assert_allclose(vjp_grad, cots[0] * g0.gradient + cots[1] * g1.gradient, atol=1e-11)

    sim_vjp = (
        simulate(bound).initial_state(init).seed(42).expectation_vjp([obs_z0, obs_z1], cots, params)
    )
    sim_jac = (
        simulate(bound).initial_state(init).seed(42).expectation_jacobian([obs_z0, obs_z1], params)
    )
    np.testing.assert_allclose(sim_vjp.gradient, vjp_grad, atol=1e-12)
    np.testing.assert_allclose(sim_jac.jacobian, jac_mat, atol=1e-12)


def test_surrogate_and_spectral_dm_bindings():
    from prism_q import (
        BackendKind,
        GateFilter,
        NoiseBuilder,
        NoiseChannel,
        PauliObservable,
        PreparedCircuit,
        SpectralDmGradient,
        SpectralDmOptions,
        SpectralDmState,
        SurrogateOptions,
        TrigonometricSurrogate,
        run_spectral_dm_gradient,
    )

    builder = CircuitBuilder(2)
    builder.ry(0.3, 0).param(0)
    builder.cx(0, 1)
    builder.rz(0.5, 1).param(1)
    circuit, params = builder.build_parametric()
    ham = PauliObservable([(1.0, "ZZ"), (0.4, "XI")])

    prepared = PreparedCircuit(circuit, params)
    surr = prepared.compile_surrogate(ham, SurrogateOptions(tolerance=1e-8), seed=42)
    assert isinstance(surr, TrigonometricSurrogate)
    assert surr.num_params == 2
    assert surr.report.converged is True

    pt = [0.7, -0.4]
    val, grad = surr.eval_and_grad(pt)
    exact = prepared.expectation_gradient(pt, ham, seed=42)
    assert math.isclose(surr.eval(pt), exact.value, abs_tol=1e-6)
    assert math.isclose(val, exact.value, abs_tol=1e-6)
    np.testing.assert_allclose(grad, exact.gradient, atol=1e-5)
    vals = surr.eval_many([pt, [0.1, 0.2]])
    assert vals.shape == (2,)
    assert math.isclose(vals[0], val, abs_tol=1e-12)

    noise = (
        NoiseBuilder()
        .after_gates(GateFilter.all().arity(1), NoiseChannel.depolarizing(0.05))
        .build(circuit)
    )
    opts = SpectralDmOptions(max_rank=16, eigen_cutoff=1e-14)
    state = SpectralDmState(2, opts)
    state.evolve(circuit, noise)
    assert state.num_qubits == 2
    assert state.rank >= 1
    assert math.isclose(state.trace, 1.0, abs_tol=1e-12)
    assert state.export_density_matrix().shape == (4, 4)

    dm_res = (
        simulate(circuit)
        .backend(BackendKind.density_matrix())
        .noise(noise)
        .seed(42)
        .expectation(ham)
    )
    assert math.isclose(state.observable_expectation(ham), dm_res.mean, abs_tol=1e-11)

    sdm_grad = run_spectral_dm_gradient(circuit, ham, params, noise=noise, options=opts)
    assert isinstance(sdm_grad, SpectralDmGradient)
    assert math.isclose(sdm_grad.value, dm_res.mean, abs_tol=1e-11)
    shift = (
        simulate(circuit)
        .backend(BackendKind.density_matrix())
        .noise(noise)
        .seed(42)
        .expectation_gradient_shift(ham, params)
    )
    np.testing.assert_allclose(sdm_grad.gradient, shift.gradient, atol=1e-9)


def test_compiled_pauli_quotient_matches_the_adjoint_gradient():
    n = 6
    builder = CircuitBuilder(n)
    slot = 0
    for _ in range(2):
        for q in range(n):
            builder.rx(0.3, q).param(slot)
            slot += 1
        for q in range(n - 1):
            builder.rzz(0.2, q, q + 1).param(slot)
            slot += 1
    circuit, params = builder.build_parametric()
    ham = PauliObservable([(1.0, "Z" * n), (0.5, "IZZIII")])
    prepared = PreparedCircuit(circuit, params)
    compiled = prepared.compile_pauli_quotient(ham, expected_evaluations=100)
    assert isinstance(compiled, CompiledPauliQuotient)
    assert compiled.num_params == slot

    bindings = np.random.default_rng(42).uniform(-3, 3, (9, slot))
    values, gradients = compiled.eval_and_grad_many(bindings)
    np.testing.assert_allclose(compiled.eval_many(bindings), values, atol=1e-12)
    for row, value, gradient in zip(bindings, values, gradients):
        want = prepared.expectation_gradient(row, ham)
        assert math.isclose(value, want.value, abs_tol=1e-10)
        np.testing.assert_allclose(gradient, want.gradient, atol=1e-10)
    assert math.isclose(compiled.eval(bindings[0]), values[0], abs_tol=1e-12)
    np.testing.assert_allclose(compiled.eval_and_grad(bindings[1])[1], gradients[1])

    report = compiled.report
    assert report.width <= report.original_width
    assert "exact" in str(report)
    for ordering in ("original", "greedy", "wavefront", "beam"):
        other = prepared.compile_pauli_quotient(ham, ordering=ordering)
        assert math.isclose(other.eval(bindings[0]), values[0], abs_tol=1e-12)
    with pytest.raises(PrismError) as err:
        prepared.compile_pauli_quotient(ham, ordering="original", max_terms=1)
    assert err.value.kind == "resource_limit"
    with pytest.raises(PrismError):
        prepared.compile_pauli_quotient(ham, ordering="fastest")
    with pytest.raises(PrismError):
        compiled.eval([0.0])
