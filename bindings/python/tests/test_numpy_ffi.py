import math

import numpy as np
import pytest

from prism_q import (
    BackendKind,
    CircuitBuilder,
    Gate,
    NoiseChannel,
    NoiseModel,
    PauliDagAd,
    PauliDagOptions,
    PauliObservable,
    PreparedCircuit,
    PrismError,
    SpectralDmOptions,
    SpectralDmState,
    SurrogateOptions,
    simulate,
)


def _norm_state_2q():
    raw = np.array([0.5, 0.5j, -0.5, 0.5], dtype=np.complex128)
    return raw / np.linalg.norm(raw)


def _real_state_2q():
    raw = np.array([0.5, 0.5, -0.5, 0.5], dtype=np.float64)
    return raw / np.linalg.norm(raw)


def _strided(arr):
    padded = np.empty(len(arr) * 2, dtype=arr.dtype)
    padded[::2] = arr
    padded[1::2] = 0
    view = padded[::2]
    assert not view.flags["C_CONTIGUOUS"]
    return view


def test_simulation_initial_state_accepts_contiguous_strided_and_fallback_inputs():
    circuit = CircuitBuilder(2).h(0).cx(0, 1).build()
    base_c = _norm_state_2q()
    expected_c = simulate(circuit).initial_state(base_c).seed(42).state_vector()

    for variant in (
        _strided(base_c),
        base_c[::-1][::-1],
        base_c.astype(np.complex64),
        base_c.tolist(),
        tuple(base_c.tolist()),
    ):
        got = simulate(circuit).initial_state(variant).seed(42).state_vector()
        np.testing.assert_allclose(got, expected_c, atol=1e-6)

    base_r = _real_state_2q()
    expected_r = simulate(circuit).initial_state(base_r).seed(42).state_vector()
    for variant in (
        _strided(base_r),
        base_r.astype(np.float32),
        base_r.tolist(),
        tuple(base_r.tolist()),
    ):
        got = simulate(circuit).initial_state(variant).seed(42).state_vector()
        np.testing.assert_allclose(got, expected_r, atol=1e-6)

    # Integer arrays promote cleanly through the fallback path.
    int_basis = np.array([0, 1, 0, 0], dtype=np.int64)
    got_int = simulate(circuit).initial_state(int_basis).seed(42).state_vector()
    expected_int = simulate(circuit).initial_state([0.0, 1.0, 0.0, 0.0]).seed(42).state_vector()
    np.testing.assert_allclose(got_int, expected_int, atol=1e-12)

    for bad in (42, "not-a-state", np.zeros((2, 2), dtype=np.complex128)):
        with pytest.raises(TypeError):
            simulate(circuit).initial_state(bad)


def test_simulation_initial_density_matrix_accepts_contiguous_strided_and_real_arrays():
    circuit = CircuitBuilder(1).h(0).build()
    rho_c = np.array([[0.7, 0.1 - 0.2j], [0.1 + 0.2j, 0.3]], dtype=np.complex128)
    expected_c = (
        simulate(circuit)
        .backend(BackendKind.density_matrix())
        .initial_density_matrix(rho_c)
        .seed(42)
        .run()
        .probabilities
    )
    rho_f = np.asfortranarray(rho_c)
    assert not rho_f.flags["C_CONTIGUOUS"]
    for variant in (rho_f, rho_c.tolist()):
        got = (
            simulate(circuit)
            .backend(BackendKind.density_matrix())
            .initial_density_matrix(variant)
            .seed(42)
            .run()
            .probabilities
        )
        np.testing.assert_allclose(got, expected_c, atol=1e-12)

    rho_r = np.array([[0.75, 0.25], [0.25, 0.25]], dtype=np.float64)
    expected_r = (
        simulate(circuit)
        .backend(BackendKind.density_matrix())
        .initial_density_matrix(rho_r.astype(np.complex128))
        .seed(42)
        .run()
        .probabilities
    )
    for variant in (rho_r, np.asfortranarray(rho_r)):
        got = (
            simulate(circuit)
            .backend(BackendKind.density_matrix())
            .initial_density_matrix(variant)
            .seed(42)
            .run()
            .probabilities
        )
        np.testing.assert_allclose(got, expected_r, atol=1e-12)


def test_prepared_circuit_and_parameters_accept_numpy_and_sequence_vectors():
    builder = CircuitBuilder(2, 2)
    builder.ry(0.2, 0).param(0)
    builder.cx(0, 1)
    builder.rz(0.3, 1).param(1)
    circuit, params = builder.build_parametric()
    ham = PauliObservable([(1.0, "ZZ"), (0.5, "XI")])
    obs_z0 = PauliObservable([(1.0, "ZI")])
    obs_z1 = PauliObservable([(1.0, "IZ")])

    init = _norm_state_2q()
    prepared_c = PreparedCircuit(circuit, params).initial_state(init)
    prepared_strided = PreparedCircuit(circuit, params).initial_state(_strided(init))
    prepared_list = PreparedCircuit(circuit, params).initial_state(init.tolist())

    theta = np.array([0.7, -0.4], dtype=np.float64)
    expected_probs = prepared_c.run(theta, seed=42).probabilities
    np.testing.assert_allclose(
        prepared_strided.run(_strided(theta), seed=42).probabilities, expected_probs, atol=1e-12
    )
    np.testing.assert_allclose(
        prepared_list.run(tuple(theta.tolist()), seed=42).probabilities, expected_probs, atol=1e-12
    )

    adjoint = prepared_c.prepare_adjoint(ham)
    expected_grad = adjoint.evaluate(theta)
    cotangents = np.array([0.6, -1.2], dtype=np.float64)
    expected_vjp = prepared_c.expectation_vjp(theta, [obs_z0, obs_z1], cotangents, seed=42)
    expected_jac = prepared_c.expectation_jacobian(theta, [obs_z0, obs_z1], seed=42)

    for vec in (
        theta,
        _strided(theta),
        theta.astype(np.float32),
        theta.tolist(),
        tuple(theta.tolist()),
    ):
        bound_p = params.bind(circuit, vec)
        bound_prep = prepared_c.bind(vec)
        assert bound_p.to_qasm() == bound_prep.to_qasm()

        grad_p = prepared_c.expectation_gradient(vec, ham, seed=42)
        grad_s = prepared_c.expectation_gradient_shift(vec, ham, seed=42)
        grad_adj = adjoint.evaluate(vec)
        assert math.isclose(grad_p.value, expected_grad.value, abs_tol=1e-6)
        assert math.isclose(grad_s.value, expected_grad.value, abs_tol=1e-6)
        assert math.isclose(grad_adj.value, expected_grad.value, abs_tol=1e-6)
        np.testing.assert_allclose(grad_p.gradient, expected_grad.gradient, atol=1e-5)
        np.testing.assert_allclose(grad_adj.gradient, expected_grad.gradient, atol=1e-5)

        vjp = prepared_c.expectation_vjp(vec, [obs_z0, obs_z1], _strided(cotangents), seed=42)
        np.testing.assert_allclose(vjp.gradient, expected_vjp.gradient, atol=1e-5)

        jac = prepared_c.expectation_jacobian(vec, [obs_z0, obs_z1], seed=42)
        np.testing.assert_allclose(jac.jacobian, expected_jac.jacobian, atol=1e-5)

    sim_vjp_arr = (
        simulate(params.bind(circuit, theta))
        .initial_state(init)
        .seed(42)
        .expectation_vjp([obs_z0, obs_z1], _strided(cotangents), params)
    )
    np.testing.assert_allclose(sim_vjp_arr.gradient, expected_vjp.gradient, atol=1e-12)

    # Surrogate eval and eval_and_grad accept contiguous, strided, and sequence inputs.
    surr = PreparedCircuit(circuit, params).compile_surrogate(
        ham, SurrogateOptions(tolerance=1e-8), seed=42
    )
    want_val, want_grad = surr.eval_and_grad(theta)
    for vec in (_strided(theta), theta.tolist(), tuple(theta.tolist())):
        assert math.isclose(surr.eval(vec), want_val, abs_tol=1e-12)
        val, grad = surr.eval_and_grad(vec)
        assert math.isclose(val, want_val, abs_tol=1e-12)
        np.testing.assert_allclose(grad, want_grad, atol=1e-12)

    # Invalid parameter types raise TypeError.
    for bad in (123, "angles", np.zeros((2, 2))):
        with pytest.raises(TypeError):
            params.bind(circuit, bad)
        with pytest.raises(TypeError):
            prepared_c.run(bad)
        with pytest.raises(TypeError):
            adjoint.evaluate(bad)


def test_spectral_dm_from_pure_state_accepts_numpy_and_sequences():
    opts = SpectralDmOptions(max_rank=8, eigen_cutoff=1e-14)
    base_c = _norm_state_2q()
    ref = SpectralDmState.from_pure_state(2, base_c, opts).probabilities()

    for variant in (
        _strided(base_c),
        base_c.astype(np.complex64),
        base_c.tolist(),
        tuple(base_c.tolist()),
    ):
        probs = SpectralDmState.from_pure_state(2, variant, opts).probabilities()
        np.testing.assert_allclose(probs, ref, atol=1e-6)

    base_r = _real_state_2q()
    ref_r = SpectralDmState.from_pure_state(2, base_r, opts).probabilities()
    for variant in (_strided(base_r), base_r.tolist()):
        probs = SpectralDmState.from_pure_state(2, variant, opts).probabilities()
        np.testing.assert_allclose(probs, ref_r, atol=1e-12)

    with pytest.raises(TypeError):
        SpectralDmState.from_pure_state(2, 123, opts)


def test_pauli_dag_ad_evaluate_accepts_numpy_and_sequences():
    builder = CircuitBuilder(2)
    builder.ry(0.25, 0).param(0)
    builder.cx(0, 1)
    builder.rz(0.5, 1).param(1)
    circuit, params = builder.build_parametric()
    noise = NoiseModel.uniform_depolarizing(circuit, 0.02)
    ham = PauliObservable([(1.0, "ZZ"), (0.3, "XI")])
    dag = PauliDagAd.compile(circuit, ham, params, noise=noise, options=PauliDagOptions(max_terms=0))

    theta = np.array([0.4, -0.8], dtype=np.float64)
    ref = dag.evaluate(theta)
    for vec in (_strided(theta), theta.astype(np.float32), theta.tolist(), tuple(theta.tolist())):
        got = dag.evaluate(vec)
        assert math.isclose(got.value, ref.value, abs_tol=1e-6)
        np.testing.assert_allclose(got.gradient, ref.gradient, atol=1e-5)

    with pytest.raises(TypeError):
        dag.evaluate("not-a-vector")


def test_2x2_and_4x4_matrix_extraction_accepts_contiguous_strided_real_and_sequences():
    y_mat = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    x_real = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    x_int = np.array([[0, 1], [1, 0]], dtype=np.int64)

    # 2x2: Gate.cu, Gate.mcu, NoiseChannel.custom, SpectralDmState.apply_1q_kraus
    for mat in (
        y_mat,
        np.asfortranarray(y_mat),
        y_mat.tolist(),
        x_real,
        np.asfortranarray(x_real),
        x_int,
        ((0, 1), (1, 0)),
    ):
        gate = Gate.cu(mat)
        assert gate.num_qubits == 2
        assert Gate.mcu(mat, 2).num_qubits == 3
        ch = NoiseChannel.custom([mat])
        assert ch.num_qubits == 1
        state = SpectralDmState(1)
        state.apply_1q_kraus(0, [mat])
        assert math.isclose(state.trace, 1.0, abs_tol=1e-12)

    # Verify non-symmetric Fortran-order 2x2 is NOT accidentally transposed!
    s_gate = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    phase_rot = np.array([[0.0, 1.0], [1.0j, 0.0]], dtype=np.complex128)
    for mat in (s_gate, phase_rot):
        c_order = CircuitBuilder(2).x(0).cu(mat, 0, 1).build()
        f_order = CircuitBuilder(2).x(0).cu(np.asfortranarray(mat), 0, 1).build()
        np.testing.assert_allclose(
            simulate(c_order).seed(42).state_vector(),
            simulate(f_order).seed(42).state_vector(),
            atol=1e-12,
        )

    # 4x4: NoiseChannel.custom_2q, SpectralDmState.apply_2q_kraus
    swap_c = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
    )
    cnot_asym = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1j], [0, 0, 1, 0]], dtype=np.complex128
    )
    for mat in (
        swap_c,
        np.asfortranarray(swap_c),
        swap_c.real.copy(),
        np.asfortranarray(swap_c.real),
        swap_c.real.astype(np.int64),
        swap_c.tolist(),
    ):
        ch2 = NoiseChannel.custom_2q([mat])
        assert ch2.num_qubits == 2

    # Non-symmetric Fortran-order 4x4 must preserve exact entry ordering.
    s_c = SpectralDmState(2)
    s_c.apply_gate(Gate.x(), [0])
    s_c.apply_2q_kraus(0, 1, [cnot_asym])

    s_f = SpectralDmState(2)
    s_f.apply_gate(Gate.x(), [0])
    s_f.apply_2q_kraus(0, 1, [np.asfortranarray(cnot_asym)])
    np.testing.assert_allclose(s_c.export_density_matrix(), s_f.export_density_matrix(), atol=1e-12)

    # Wrong shapes and invalid inputs raise PrismError.
    for bad_2x2 in (np.eye(3, dtype=np.complex128), np.eye(3, dtype=np.float64), [1, 2], "bad"):
        with pytest.raises(PrismError):
            Gate.cu(bad_2x2)
    for bad_4x4 in (np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.float64), [[1, 0]]):
        with pytest.raises(PrismError):
            NoiseChannel.custom_2q([bad_4x4])
