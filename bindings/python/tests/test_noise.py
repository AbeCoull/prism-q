import numpy as np
import pytest

import prism_q
from prism_q import (
    BackendKind,
    CircuitBuilder,
    DeviceCalibration,
    GateCalibration,
    NoiseChannel,
    NoiseModel,
    QubitCalibration,
    parse_qasm,
    simulate,
)

BELL_QASM = """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""


def test_uniform_depolarizing_introduces_errors():
    circuit = parse_qasm(BELL_QASM)
    model = NoiseModel.uniform_depolarizing(circuit, 0.1)
    counts = simulate(circuit).seed(2).noise(model).shots(4000).counts()
    assert set(counts) == {"00", "01", "10", "11"}
    leaked = counts.get("01", 0) + counts.get("10", 0)
    assert leaked > 0


def test_empty_model_add_event_and_validate():
    circuit = parse_qasm(BELL_QASM)
    model = NoiseModel.empty(circuit)
    model.add_event(0, NoiseChannel.depolarizing(0.05), [0])
    model.validate()
    assert model.is_pauli_only()
    counts = simulate(circuit).seed(1).noise(model).shots(2000).counts()
    assert sum(counts.values()) == 2000


def test_amplitude_damping_is_not_pauli_only():
    circuit = parse_qasm(BELL_QASM)
    model = NoiseModel.with_amplitude_damping(circuit, 0.1)
    assert not model.is_pauli_only()
    counts = simulate(circuit).seed(1).noise(model).shots(1000).counts()
    assert sum(counts.values()) == 1000


def test_device_calibration_parses_and_lowers():
    circuit = parse_qasm(BELL_QASM)
    calibration = DeviceCalibration.parse(
        "qubit 0 t1=120e-6 t2=80e-6 p01=0.02 p10=0.03\n"
        "qubit 1 t1=95e-6 t2=110e-6\n"
        "gate1q time=35e-9 error=3e-4\n"
        "gate2q time=300e-9 error=8e-3\n"
    )
    assert calibration.num_qubits == 2
    model = calibration.to_noise_model(circuit)
    model.validate()
    assert not model.is_pauli_only()
    counts = simulate(circuit).seed(1).noise(model).shots(1000).counts()
    assert sum(counts.values()) == 1000

    preset = DeviceCalibration.superconducting_transmon(2)
    preset.to_noise_model(circuit).validate()
    with pytest.raises(prism_q.PrismError) as info:
        DeviceCalibration.parse("qubit 0 t1=1e-4 t2=5e-4\n")
    assert "line 1" in str(info.value)


def test_device_calibration_programmatic_api():
    q0 = QubitCalibration(120e-6, 80e-6, 0.02, 0.03)
    q1 = QubitCalibration(95e-6, 110e-6)
    g1 = GateCalibration(35e-9, 3e-4)
    g2 = GateCalibration(300e-9, 8e-3)
    pair_override = GateCalibration(450e-9, 1.5e-2)

    cal = DeviceCalibration([q0, q1], g1, g2)
    assert cal.num_qubits == 2
    assert cal.qubit(0) == q0
    assert cal.qubit(1) == QubitCalibration(95e-6, 110e-6, 0.0, 0.0)
    assert cal.qubits() == [q0, q1]
    assert cal.gate1q() == g1
    assert cal.gate2q() == g2
    assert cal.gate2q_on(0, 1) == g2
    assert cal.gate2q_on(1, 0) == g2

    with_override = cal.with_pair(0, 1, pair_override)
    assert cal.gate2q_on(0, 1) == g2
    assert with_override.gate2q_on(0, 1) == pair_override
    assert with_override.gate2q_on(1, 0) == pair_override

    # Tuple shorthand works for qubits, gates, and pairs.
    from_tuples = DeviceCalibration(
        [(120e-6, 80e-6, 0.02, 0.03), (95e-6, 110e-6)],
        (35e-9, 3e-4),
        (300e-9, 8e-3),
    ).with_pair(1, 0, (450e-9, 1.5e-2))
    assert from_tuples.qubits() == with_override.qubits()
    assert from_tuples.gate1q() == with_override.gate1q()
    assert from_tuples.gate2q() == with_override.gate2q()
    assert from_tuples.gate2q_on(0, 1) == pair_override

    parsed = DeviceCalibration.parse(
        "qubit 0 t1=120e-6 t2=80e-6 p01=0.02 p10=0.03\n"
        "qubit 1 t1=95e-6 t2=110e-6\n"
        "gate1q time=35e-9 error=3e-4\n"
        "gate2q time=300e-9 error=8e-3\n"
        "gate2q 0 1 time=450e-9 error=1.5e-2\n"
    )
    assert parsed.qubits() == with_override.qubits()
    assert parsed.gate2q_on(0, 1) == pair_override

    circuit = parse_qasm(BELL_QASM)
    with_override.to_noise_model(circuit).validate()
    with_override.to_scheduled_noise_model(circuit).validate()

    # Bounds and validation checks.
    with pytest.raises(prism_q.PrismError):
        cal.qubit(2)
    with pytest.raises(prism_q.PrismError):
        cal.with_pair(0, 0, pair_override)
    with pytest.raises(prism_q.PrismError):
        cal.with_pair(0, 2, pair_override)
    with pytest.raises(prism_q.PrismError):
        with_override.with_pair(1, 0, pair_override)
    with pytest.raises(prism_q.PrismError):
        DeviceCalibration([QubitCalibration(1e-4, 5e-4)], g1, g2)


def test_readout_error_applies():
    circuit = parse_qasm(BELL_QASM)
    model = NoiseModel.empty(circuit)
    model.with_readout_error(0.1, 0.1)
    counts = simulate(circuit).seed(1).noise(model).shots(2000).counts()
    assert sum(counts.values()) == 2000


@pytest.mark.parametrize("terminal", ["run", "marginals", "state_vector"])
def test_noise_rejected_on_backends_without_a_mixture(terminal):
    # Auto dispatch never selects the density matrix, so no mixture exists here.
    bell = CircuitBuilder(2).h(0).cx(0, 1).build()
    model = NoiseModel.uniform_depolarizing(bell, 0.01)
    sim = simulate(bell).noise(model)
    with pytest.raises(prism_q.PrismError):
        getattr(sim, terminal)()


def test_custom_kraus_channel_runs():
    circuit = parse_qasm(BELL_QASM)
    identity = [[1.0, 0.0], [0.0, 1.0]]
    channel = NoiseChannel.custom([identity])
    model = NoiseModel.empty(circuit)
    model.add_event(0, channel, [0])
    model.validate()
    assert not model.is_pauli_only()
    counts = simulate(circuit).seed(1).noise(model).shots(1000).counts()
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 1000


def test_custom_kraus_requires_operator():
    with pytest.raises(prism_q.PrismError):
        NoiseChannel.custom([])


def test_add_event_out_of_range_raises():
    circuit = parse_qasm(BELL_QASM)
    model = NoiseModel.empty(circuit)
    with pytest.raises(prism_q.PrismError):
        model.add_event(9999, NoiseChannel.depolarizing(0.05), [0])


def _zz_dephasing(p):
    identity = np.eye(4)
    zz = np.diag([1.0, -1.0, -1.0, 1.0])
    return NoiseChannel.custom_2q([np.sqrt(1 - p) * identity, np.sqrt(p) * zz])


def test_two_qubit_kraus_channel_is_exact_on_the_density_matrix():
    circuit = CircuitBuilder(2).h(0).h(1).build()
    model = NoiseModel.empty(circuit)
    model.add_event(1, _zz_dephasing(0.1), [0, 1])
    model.validate()
    values = (
        simulate(circuit)
        .seed(1)
        .noise(model)
        .backend(BackendKind.density_matrix()).expectation([[(0, "X")], [(0, "X"), (1, "X")]]).values
    )
    assert values[0] == pytest.approx(0.8, abs=1e-12)
    assert values[1] == pytest.approx(1.0, abs=1e-12)


def test_two_qubit_kraus_channel_samples_on_trajectories():
    circuit = CircuitBuilder(2, 2).h(0).h(1).h(0).measure_all().build()
    model = NoiseModel.empty(circuit)
    model.add_event(1, _zz_dephasing(0.5), [0, 1])
    counts = simulate(circuit).seed(3).noise(model).sample_counts(4000).counts()
    flipped = counts.get("10", 0) + counts.get("11", 0)
    assert 1700 < flipped < 2300


def test_two_qubit_kraus_channel_shape_and_completeness():
    channel = _zz_dephasing(0.1)
    assert channel.num_qubits == 2
    assert NoiseChannel.depolarizing(0.1).num_qubits == 1
    assert repr(channel) == "NoiseChannel.custom_2q(2 operators)"
    with pytest.raises(prism_q.PrismError):
        NoiseChannel.custom_2q([])
    with pytest.raises(prism_q.PrismError):
        NoiseChannel.custom_2q([np.eye(2)])
    circuit = CircuitBuilder(2).h(0).build()
    model = NoiseModel.empty(circuit)
    model.add_event(0, NoiseChannel.custom_2q([0.5 * np.eye(4)]), [0, 1])
    with pytest.raises(prism_q.PrismError):
        model.validate()


def test_chain_complex_and_analytic_marginals_match_sampling():
    circuit = CircuitBuilder(2, 2).x(0).cx(0, 1).measure_all().build()
    model = NoiseModel.uniform_depolarizing(circuit, 0.03)
    analytic = prism_q.noisy_marginals_analytical(circuit, model)
    sampled = prism_q.CompiledSampler(circuit, seed=5, noise=model).marginals(200_000)
    np.testing.assert_allclose(analytic, sampled, atol=5e-3)

    complex_ = prism_q.ErrorChainComplex(circuit, model)
    np.testing.assert_allclose(complex_.noisy_marginals([1.0, 1.0]), analytic, atol=1e-12)
    assert complex_.boundary_dim >= 0 and complex_.homology_dim >= 0
    with pytest.raises(prism_q.PrismError):
        complex_.noisy_marginals([1.0])


def test_chain_complex_rejects_a_model_for_another_circuit():
    circuit = CircuitBuilder(2, 2).h(0).cx(0, 1).measure_all().build()
    other = CircuitBuilder(1, 1).h(0).build()
    model = NoiseModel.uniform_depolarizing(other, 0.01)
    with pytest.raises(prism_q.PrismError):
        prism_q.ErrorChainComplex(circuit, model)
    with pytest.raises(prism_q.PrismError):
        prism_q.noisy_marginals_analytical(circuit, model)


def test_noise_model_with_readout_error_returns_self():
    circuit = CircuitBuilder(1, 1).x(0).measure_all().build()
    model = NoiseModel.empty(circuit)
    chained = model.with_readout_error(0.05, 0.05)
    assert chained is model
    model.validate()
