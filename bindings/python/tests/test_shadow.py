import math
import pytest

import prism_q as pq


def _ghz(n: int) -> pq.Circuit:
    b = pq.CircuitBuilder(n)
    b.h(0)
    for q in range(n - 1):
        b.cx(q, q + 1)
    return b.build()


def test_local_pauli_shadow_end_to_end():
    c = _ghz(4)
    shadow = (
        pq.simulate(c)
        .seed(42)
        .classical_shadows(pq.ShadowEnsemble.local_pauli(), 12000)
    )
    assert shadow.num_qubits == 4
    assert shadow.num_snapshots == 12000
    assert shadow.ensemble_name == "local_pauli"
    assert shadow.metadata.backend == "Stabilizer"

    zz = shadow.estimate_pauli("ZZII", num_batches=11)
    assert abs(zz.median_of_means - 1.0) < 0.08
    assert zz.shadow_norm_bound > 0.0

    batch = shadow.estimate_paulis(["ZIII", "ZZII"], num_batches=11)
    assert len(batch) == 2
    assert abs(batch[0].median_of_means) < 0.08
    assert abs(batch[1].median_of_means - 1.0) < 0.08

    obs = pq.PauliObservable([(0.5, "IIII"), (1.0, "ZZII")])
    est_obs = shadow.estimate_observable(obs, num_batches=11)
    assert abs(est_obs.median_of_means - 1.5) < 0.10

    rdm = shadow.estimate_reduced_density_matrix([0, 1])
    assert rdm.matrix.shape == (4, 4)
    assert abs(rdm.purity - 0.5) < 0.08

    pur = shadow.estimate_purity([0], num_batches=9)
    assert abs(pur.median_of_means - 0.5) < 0.08

    renyi = shadow.estimate_renyi2_entropy([0], num_batches=9)
    assert abs(renyi.median_of_means - math.log(2.0)) < 0.20

    shadow2 = (
        pq.simulate(c)
        .seed(99)
        .classical_shadows(pq.ShadowEnsemble.local_pauli(), 8000)
    )
    ov = shadow.estimate_overlap(shadow2, subsystem=[0, 1], num_batches=9)
    assert abs(ov.median_of_means - 0.5) < 0.10


def test_global_clifford_fidelity_and_stabilizer_overlap():
    c = _ghz(4)
    rc = pq.circuits.random_clifford(4, seed=7)
    assert rc.num_qubits == 4

    stab_ghz = pq.StabilizerBackend(0)
    stab_ghz.run(c)
    stab_rand = pq.StabilizerBackend.random_clifford(4, seed=11)
    inv_rand = stab_rand.invert_tableau()
    assert inv_rand.num_qubits == 4
    assert abs(pq.stabilizer_overlap_sq(stab_ghz, stab_ghz) - 1.0) < 1e-12

    shadow = (
        pq.simulate(c)
        .seed(123)
        .classical_shadows(pq.ShadowEnsemble.global_clifford(), 3000)
    )
    assert shadow.ensemble_name == "global_clifford"
    shadow.prepare_tableaux()

    f_stab = shadow.estimate_fidelity_stabilizer(stab_ghz, num_batches=11)
    assert abs(f_stab.median_of_means - 1.0) < 0.10

    sv = pq.simulate(c).seed(0).state_vector()
    f_sv = shadow.estimate_fidelity_statevector(sv, num_batches=11)
    assert abs(f_sv.median_of_means - f_stab.median_of_means) < 1e-10


def test_derandomized_and_robust_shadows():
    c = _ghz(4)
    obs = pq.PauliObservable([(1.0, "ZZII"), (1.0, "IIZZ"), (1.0, "XXXX")])
    d_shadow = (
        pq.simulate(c)
        .seed(55)
        .classical_shadows(pq.ShadowEnsemble.derandomized_pauli(obs), 2000)
    )
    assert d_shadow.ensemble_name == "derandomized_pauli"
    est = d_shadow.estimate_observable(obs, num_batches=9)
    assert abs(est.mean - 3.0) < 0.15

    # Robust calibration under uniform readout error p = 0.08
    ro = [(0.08, 0.08)] * 4
    cal = pq.RobustShadowCalibration.calibrate_with_readout(
        4, pq.ShadowEnsemble.local_pauli(), ro, 16000, max_weight=2, seed=77
    )
    assert abs(cal.factor_for_weight(1) - 0.84) < 0.04

    builder = pq.NoiseBuilder().uniform_readout_error(0.08, 0.08)
    noisy_shadow = (
        pq.simulate(c)
        .shadow_noise(builder)
        .seed(88)
        .classical_shadows(pq.ShadowEnsemble.local_pauli(), 16000)
    )
    mit = noisy_shadow.estimate_pauli_mitigated("ZZII", cal, num_batches=11)
    assert abs(mit.median_of_means - 1.0) < 0.10


def test_plan_classical_shadows():
    c = _ghz(6)
    plan = pq.simulate(c).plan(
        pq.Query.classical_shadows(pq.ShadowEnsemble.local_pauli(), 1000)
    )
    assert plan.backend == "Stabilizer"
    assert plan.would_fail is None
    assert plan.samples == 1000
