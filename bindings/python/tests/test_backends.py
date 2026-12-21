import math

import numpy as np
import pytest

from prism_q import BackendKind, CircuitBuilder, PrismError, StabilizerBackend, circuits, simulate


def _bell():
    return CircuitBuilder(2).h(0).cx(0, 1).build()


def test_explicit_statevector_backend_matches_auto():
    bell = _bell()
    auto = simulate(bell).seed(1).run().probabilities
    sv = simulate(bell).backend(BackendKind.statevector()).seed(1).run().probabilities
    np.testing.assert_allclose(auto, sv, atol=1e-12)


def test_stabilizer_backend_on_clifford():
    ghz = circuits.ghz(4)
    probs = simulate(ghz).backend(BackendKind.stabilizer()).seed(1).run().probabilities
    assert math.isclose(probs[0], 0.5, abs_tol=1e-9)
    assert math.isclose(probs[-1], 0.5, abs_tol=1e-9)


def test_mps_backend_with_bond_dim():
    bell = _bell()
    probs = simulate(bell).backend(BackendKind.mps(max_bond_dim=8)).seed(1).run().probabilities
    assert math.isclose(probs[0], 0.5, abs_tol=1e-9)
    assert math.isclose(probs[3], 0.5, abs_tol=1e-9)


def test_backendkind_repr_includes_params():
    assert "256" in repr(BackendKind.mps(256))
    assert "Auto" in repr(BackendKind.auto())


def test_sparse_backend_runs():
    ghz = circuits.ghz(3)
    probs = simulate(ghz).backend(BackendKind.sparse()).seed(1).run().probabilities
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-9)


@pytest.mark.parametrize(
    "backend",
    [
        BackendKind.stochastic_pauli(4000),
        BackendKind.deterministic_pauli(0.0, 4096),
        BackendKind.deterministic_pauli_budget(4096),
    ],
)
def test_pauli_backends_return_valid_marginals(backend):
    circuit = CircuitBuilder(2).h(0).t(0).cx(0, 1).build()
    marginals = simulate(circuit).backend(backend).seed(1).marginals()
    assert len(marginals) == 2
    for p0, p1 in marginals:
        assert 0.0 <= p0 <= 1.0
        assert math.isclose(p0 + p1, 1.0, abs_tol=1e-6)


def _clifford_halves(n, bits):
    prefix = CircuitBuilder(n, bits)
    for q in range(n):
        prefix.h(q)
    for q in range(n - 1):
        prefix.cx(q, q + 1)
    suffix = CircuitBuilder(n, bits)
    for q in range(bits):
        suffix.h(q).measure(q, q)
    return prefix.build(), suffix.build()


def test_stabilizer_tableau_round_trip_resumes_the_run():
    prefix, suffix = _clifford_halves(6, 4)

    whole = StabilizerBackend(seed=7)
    whole.run(prefix)
    expected = whole.apply(suffix)

    prep = StabilizerBackend(seed=7)
    prep.run(prefix)
    words, phases = prep.export_tableau()
    assert words.dtype == np.uint64
    assert phases.dtype == np.bool_

    resumed = StabilizerBackend(seed=7)
    resumed.import_tableau(6, words, phases, num_classical_bits=4)
    assert resumed.num_qubits == 6
    assert resumed.apply(suffix) == expected


def test_stabilizer_import_rejects_a_short_word_array():
    prep = StabilizerBackend(seed=7)
    prep.run(circuits.ghz(4))
    words, phases = prep.export_tableau()
    with pytest.raises(PrismError) as excinfo:
        prep.import_tableau(4, words[:-1], phases)
    assert excinfo.value.kind == "invalid_parameter"


def test_pauli_path_matches_the_density_matrix_under_noise():
    from prism_q import NoiseModel

    circuit = CircuitBuilder(3).h(0).cx(0, 1).rz(0.3, 1).cx(1, 2).ry(0.2, 2).build()
    noise = NoiseModel.uniform_depolarizing(circuit, 0.02)
    observables = [[(0, "Z"), (2, "Z")], [(1, "X")]]
    exact = (
        simulate(circuit)
        .backend(BackendKind.density_matrix())
        .noise(noise)
        .seed(1)
        .expectation(observables).values
    )
    path = (
        simulate(circuit)
        .backend(BackendKind.pauli_path(max_terms=0))
        .noise(noise)
        .seed(1)
        .expectation(observables).values
    )
    assert np.allclose(path, exact, atol=1e-10)


def test_tensor_network_tci_backend_sampling_and_needle_guard():
    from prism_q import Limits

    def _grid(measure: bool):
        rng = np.random.default_rng(42)
        b = CircuitBuilder(12)
        for layer in range(2):
            for q in range(12):
                b.ry(float(rng.uniform(0.0, math.pi)), q)
                b.rz(float(rng.uniform(0.0, 2.0 * math.pi)), q)
            if layer % 2 == 0:
                for r in range(3):
                    for c in range(3):
                        b.cz(r * 4 + c, r * 4 + c + 1)
            else:
                for r in range(2):
                    for c in range(4):
                        b.cz(r * 4 + c, (r + 1) * 4 + c)
        for q in range(12):
            b.ry(float(rng.uniform(0.0, math.pi)), q)
        if measure:
            b.measure_all()
        return b.build()

    unmeasured = _grid(False)
    sv_probs = simulate(unmeasured).backend(BackendKind.statevector()).seed(42).run().probabilities
    measured = _grid(True)

    kind = BackendKind.tensor_network_tci(max_bond_dim=48, tolerance=1e-4)
    assert "TensorNetworkTci" in repr(kind)
    res = (
        simulate(measured)
        .backend(kind)
        .limits(Limits(max_probability_qubits=8))
        .seed(42)
        .shots(4000)
    )
    assert res.metadata.backend == "TensorNetwork"
    assert not res.metadata.is_exact
    assert res.metadata.fidelity_lower_bound is not None
    assert res.metadata.fidelity_lower_bound > 0.99

    counts = res.counts()
    total = sum(counts.values())
    assert total == 4000
    for q in range(12):
        exact_p1 = sum(p for idx, p in enumerate(sv_probs) if (idx >> q) & 1)
        emp_p1 = sum(cnt for bits, cnt in counts.items() if bits[q] == "1") / total
        assert abs(emp_p1 - exact_p1) < 0.04

    with pytest.raises(PrismError):
        simulate(measured).backend(kind).require_exact().seed(42).shots(32)

    with pytest.raises(PrismError):
        simulate(measured).backend(BackendKind.tensor_network_tci(0, 1e-4)).seed(42).shots(32)

    # Hidden computational-basis needle rejected by the norm guard.
    nb = CircuitBuilder(16)
    secret = 0b1011001001110100
    for q in range(16):
        if (secret >> q) & 1:
            nb.x(q)
    for q in range(15):
        nb.cz(q, q + 1)
    nb.measure_all()
    with pytest.raises(PrismError):
        (
            simulate(nb.build())
            .backend(BackendKind.tensor_network_tci(max_bond_dim=16, tolerance=1e-4))
            .limits(Limits(max_probability_qubits=8))
            .seed(42)
            .shots(256)
        )

