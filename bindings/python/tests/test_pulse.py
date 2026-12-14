import math

import numpy as np
import pytest

import prism_q
from prism_q import (
    BackendKind,
    CircuitBuilder,
    Gate,
    NoiseModel,
    PrismError,
    QecNoise,
    QecProgram,
    pulse,
    simulate,
)

NS = 1e-9
ALPHA = -300e6
CR_CONTROL = 5.0e9
CR_TARGET = 4.9e9
CR_G = 3e6
CR_AMP = 20e6

# Independent converged RK4 reference from tests/pulse_compile.rs:399-416.
CR_REFERENCE = np.array(
    [
        [
            complex(-0.09241354409501537, 0.8727471050250205),
            complex(-0.4704834829878449, -0.09075847941779797),
            complex(0.011019034492715437, 0.0029045027726422655),
            complex(-0.006153633569781442, -0.0035631059515619746),
        ],
        [
            complex(-0.4704834829878451, -0.090758479417797),
            complex(-0.23941836626047852, 0.8437103529528273),
            complex(-0.01308763543761673, -0.022661058320949005),
            complex(0.0080296526735693, 0.022149306516092253),
        ],
        [
            complex(0.011062605325827772, -0.0027338655623372395),
            complex(-0.02234977072729477, -0.013612402947709618),
            complex(-0.31327665893330126, 0.4090395454035984),
            complex(0.7122076066366814, 0.47590970287374296),
        ],
        [
            complex(-0.007108565503035023, -0.00017671056069147234),
            complex(0.01766562637054872, 0.015588224598653555),
            complex(0.7122076066366833, 0.47590970287374074),
            complex(-0.25746033891506004, 0.44651855909232147),
        ],
    ],
    dtype=np.complex128,
)


def _cr_schedule():
    sched = pulse.Schedule(NS)
    sched.set_frequency(0, 0.0, CR_TARGET).play(
        0,
        0.0,
        300.0 * NS,
        pulse.Envelope.gaussian_square(CR_AMP, 10.0 * NS, 260.0 * NS),
    ).shift_phase(0, 300.0 * NS, 0.5)
    return sched


def test_pulse_submodule_importable_and_feature_flagged():
    from prism_q import pulse as imported_pulse

    assert imported_pulse is pulse
    assert pulse.MAX_DIMENSION == 4096
    if not pulse.is_supported():
        with pytest.raises(PrismError) as err:
            pulse.Transmon(5e9, ALPHA, 3)
        assert err.value.kind == "incompatible_backend"


@pytest.mark.skipif(not pulse.is_supported(), reason="built without unstable-pulse")
def test_pulse_rabi_and_idle_relaxation_match_analytic():
    # Resonant Rabi oscillation matches sin^2(pi * amp * t) to < 1e-12.
    dev = pulse.Device([pulse.Transmon(5e9, ALPHA, 2)])
    sched = pulse.Schedule(NS)
    sched.play(0, 0.0, 200.0 * NS, pulse.Envelope.constant(10e6))
    pops = pulse.evolve(dev, sched, [1.0 + 0.0j, 0.0 + 0.0j], substeps=1)
    assert pops.shape == (200, 2)
    t = np.arange(1, 201) * NS
    expected_p1 = np.sin(np.pi * 10e6 * t) ** 2
    np.testing.assert_allclose(pops[:, 1], expected_p1, atol=1e-12)

    # Idle relaxation matches analytic T1/T2 fidelity and Pauli rates to < 1e-12.
    t1, t2, dur = 10e-6, 6e-6, 100.0 * NS
    open_dev = pulse.Device([pulse.Transmon(5e9, ALPHA, 3)]).relaxation(0, t1, t2)
    idle = pulse.Schedule(NS)
    idle.play(0, 0.0, dur, pulse.Envelope.constant(0.0))
    compiled = pulse.compile(open_dev, idle, substeps=4)
    e1 = math.exp(-dur / t1)
    e2 = math.exp(-dur / t2)
    assert abs(compiled.average_fidelity(Gate.id()) - (0.5 + e1 / 6.0 + e2 / 3.0)) < 1e-12
    expected_rates = np.array(
        [0.25 * (1.0 - e1), 0.25 * (1.0 - e1), 0.25 * (1.0 + e1 - 2.0 * e2)]
    )
    np.testing.assert_allclose(compiled.pauli_rates(Gate.id()), expected_rates, atol=1e-12)


@pytest.mark.skipif(not pulse.is_supported(), reason="built without unstable-pulse")
def test_pulse_two_transmon_cross_resonance_end_to_end():
    t0 = pulse.Transmon(CR_CONTROL, ALPHA, 3)
    t1 = pulse.Transmon(CR_TARGET, ALPHA, 3)
    dev = pulse.Device([t0, t1]).couple(0, 1, CR_G)
    assert dev.dimension == 9
    assert len(dev.sites) == 2

    sched = _cr_schedule()
    closed = pulse.compile(dev, sched, substeps=4)

    unitary = closed.unitary()
    subspace = closed.subspace()
    prop = closed.propagator()
    assert unitary.shape == (4, 4)
    assert subspace.shape == (4, 4)
    assert prop.shape == (9, 9)

    # Matches converged RK4 reference from tests/pulse_compile.rs within 1e-8.
    assert np.max(np.abs(unitary - CR_REFERENCE)) < 1e-8
    ref_gate = Gate.unitary(CR_REFERENCE)
    assert abs(closed.average_fidelity(ref_gate) - 0.999_828_892_521_845_1) < 1e-9

    # Exact 1e-12 agreement between compiled subspace/propagator and evolve() populations.
    # Device basis order is n0 + 3 * n1, so |1, 0> is index 1 and |0, 1> is index 3.
    psi0 = np.zeros(9, dtype=np.complex128)
    psi0[1] = 1.0  # control=1, target=0 -> Gate.unitary index 2 (site 0 MSB)
    pops = pulse.evolve(dev, sched, psi0.tolist(), substeps=4)
    final_pops = pops[-1]
    prop_pops = np.abs(prop @ psi0) ** 2
    np.testing.assert_allclose(final_pops, prop_pops, atol=1e-12)
    # Computational states in device basis: |00>=0, |01>=3, |10>=1, |11>=4.
    comp_from_evolve = np.array([final_pops[0], final_pops[3], final_pops[1], final_pops[4]])
    comp_from_subspace = np.abs(subspace[:, 2]) ** 2
    np.testing.assert_allclose(comp_from_evolve, comp_from_subspace, atol=1e-12)
    assert abs((1.0 - comp_from_evolve.sum()) - closed.leakage_from([1, 0])) < 1e-12

    # Leakage values match Rust reference.
    leak = closed.leakage()
    assert leak.shape == (2, 2)
    assert abs(leak[0, 1] - 2.824_659_026_518_732e-4) < 1e-5 * 2.824_659_026_518_732e-4
    assert abs(closed.leakage_from([1, 0]) - 3.649_351_957_900_827e-4) < 1e-5 * 3.649_351_957_900_827e-4
    assert abs(closed.leakage_from([0, 1]) - 1.006_936_401_850_813_1e-6) < 1e-5 * 1.006_936_401_850_813_1e-6
    assert abs(closed.leakage_from([1, 1]) - 3.183_691_757_525_039_5e-4) < 1e-5 * 3.183_691_757_525_039_5e-4

    # Open-system CR with T1/T2 produces valid NoiseChannel + 15 Pauli rates.
    open_dev = dev.relaxation(0, 40e-6, 30e-6).relaxation(1, 50e-6, 35e-6)
    open_cr = pulse.compile(open_dev, sched, substeps=4)
    ideal = Gate.unitary(unitary)
    channel = open_cr.error_after(ideal)
    assert channel.num_qubits == 2
    rates = open_cr.pauli_rates(ideal)
    assert rates.shape == (15,)
    assert np.all(rates >= 0.0)
    assert open_cr.average_fidelity(ideal) < closed.average_fidelity(ideal)

    # Hand off compiled unitary + Kraus error channel into Circuit + DensityMatrix and QecProgram.
    circuit = CircuitBuilder(2).h(0).gate(ideal, [0, 1]).build()
    model = NoiseModel.empty(circuit)
    model.add_event(1, channel, [0, 1])
    model.validate()
    dm_out = simulate(circuit).backend(BackendKind.density_matrix()).noise(model).seed(42).run()
    assert abs(dm_out.probabilities.sum() - 1.0) < 1e-12

    qec = QecProgram(2)
    qec.noise(QecNoise.pauli_channel_2(rates.tolist()), [0, 1])


@pytest.mark.skipif(not pulse.is_supported(), reason="built without unstable-pulse")
def test_pulse_validation_raises_prism_error():
    dev = pulse.Device([pulse.Transmon(5e9, ALPHA, 2)])
    sched = pulse.Schedule(NS)
    sched.play(0, 0.0, 10.0 * NS, pulse.Envelope.constant(1e6))
    with pytest.raises(PrismError):
        dev.couple(0, 0, 1e6)
    with pytest.raises(PrismError):
        dev.relaxation(5, 10e-6, 5e-6)
    with pytest.raises(PrismError):
        pulse.compile(dev, sched, substeps=0)
    with pytest.raises(PrismError):
        pulse.evolve(dev, sched, [1.0 + 0.0j], substeps=1)
    compiled = pulse.compile(dev, sched, substeps=1)
    with pytest.raises(PrismError):
        compiled.leakage_from([0, 0])
    with pytest.raises(PrismError):
        compiled.error_after(Gate.cx())
