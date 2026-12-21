"""Metamorphic and algebraic invariant validation suite (scales past exact dense oracle width)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .executor import import_prism_q
from .metrics import compare_observables, compare_probabilities, compare_statevectors, get_policy
from .schema import CaseResult


def run_metamorphic_suite(*, seed: int = 42, wide_qubits: int = 12) -> list[CaseResult]:
    """Run semantic-preserving circuit transformations and physical invariants."""
    pq = import_prism_q()
    policy = get_policy("exact_dense")
    results: list[CaseResult] = []

    def record(
        cid: str,
        ok: bool,
        err: float | None,
        metrics: dict[str, Any],
        reason: str,
        t0: float,
        *,
        backend: str = "auto",
        terminal: str = "run",
        gates: list[str] | None = None,
    ) -> None:
        results.append(
            CaseResult(
                case_id=cid,
                family="metamorphic",
                backend=backend,
                terminal=terminal,
                reference="metamorphic_invariant",
                status="PASS" if ok else "FAIL",
                exactness_class="exact",
                primary_error=err,
                metrics=metrics,
                gates_used=gates or [],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=reason,
            )
        )

    # 1. U followed by U^dagger restores |0...0> using PRISM-Q's Circuit.inverse() + CircuitBuilder.compose()
    t0 = time.perf_counter()
    c_u = pq.circuits.hardware_efficient_ansatz(wide_qubits, 3, seed)
    c_inv = c_u.inverse()
    b_rt = pq.CircuitBuilder(wide_qubits)
    b_rt.compose(c_u).compose(c_inv)
    c_roundtrip = b_rt.build()
    m_res = pq.simulate(c_roundtrip).seed(seed).marginals()
    m_arr = np.asarray(m_res.marginals, dtype=np.float64)
    expected_m = np.tile(np.array([1.0, 0.0]), (wide_qubits, 1))
    ok, metrics, reason = compare_observables(m_arr.ravel(), expected_m.ravel(), policy)
    record("meta_unitary_inverse_wide", ok, metrics.get("max_abs_error"), metrics, reason, t0, terminal="marginals", gates=["ry", "rz", "cx"])

    # 2. Equivalent gate decompositions: SWAP == 3 CX, CZ == H CX H, X == H Z H, Z == S S
    t0 = time.perf_counter()
    b1 = pq.CircuitBuilder(4)
    b1.ry(0.7, 0).rx(1.1, 1).ry(-0.4, 2).rz(0.9, 3).swap(0, 2).cz(1, 3).x(0).z(1)
    b2 = pq.CircuitBuilder(4)
    b2.ry(0.7, 0).rx(1.1, 1).ry(-0.4, 2).rz(0.9, 3)
    b2.cx(0, 2).cx(2, 0).cx(0, 2)
    b2.h(3).cx(1, 3).h(3)
    b2.h(0).z(0).h(0)
    b2.s(1).s(1)
    sv1 = np.asarray(pq.simulate(b1.build()).seed(seed).state_vector(), dtype=np.complex128)
    sv2 = np.asarray(pq.simulate(b2.build()).seed(seed).state_vector(), dtype=np.complex128)
    ok, metrics, reason = compare_statevectors(sv1, sv2, policy)
    record("meta_equivalent_gate_decompositions", ok, metrics.get("max_amp_error"), metrics, reason, t0, terminal="state_vector", gates=["swap", "cz", "cx", "h", "x", "z", "s"])

    # 3. Global phase invariance of probabilities (U vs e^{i phi} U)
    t0 = time.perf_counter()
    phi = 1.23456
    phase_mat = np.exp(1j * phi) * np.eye(2, dtype=np.complex128)
    c_base = pq.CircuitBuilder(4).h(0).ry(0.8, 1).cx(0, 1).cx(1, 2).rz(0.4, 3).cx(2, 3).build()
    c_ph = pq.CircuitBuilder(4).h(0).ry(0.8, 1).cx(0, 1).cx(1, 2).rz(0.4, 3).cx(2, 3).build()
    c_ph.add_unitary(phase_mat, [0])
    p_base = np.asarray(pq.simulate(c_base).seed(seed).run().probabilities, dtype=np.float64)
    p_ph = np.asarray(pq.simulate(c_ph).seed(seed).run().probabilities, dtype=np.float64)
    ok, metrics, reason = compare_probabilities(p_base, p_ph, policy)
    record("meta_global_phase_invariance", ok, metrics.get("tvd"), metrics, reason, t0, gates=["unitary", "h", "ry", "rz", "cx"])

    # 4. Disjoint operations commute
    t0 = time.perf_counter()
    ca = pq.CircuitBuilder(4).ry(0.6, 0).cx(0, 1).rx(1.2, 2).cz(2, 3).build()
    cb = pq.CircuitBuilder(4).rx(1.2, 2).cz(2, 3).ry(0.6, 0).cx(0, 1).build()
    sva = np.asarray(pq.simulate(ca).seed(seed).state_vector(), dtype=np.complex128)
    svb = np.asarray(pq.simulate(cb).seed(seed).state_vector(), dtype=np.complex128)
    ok, metrics, reason = compare_statevectors(sva, svb, policy)
    record("meta_disjoint_commutation", ok, metrics.get("max_amp_error"), metrics, reason, t0, terminal="state_vector", gates=["ry", "rx", "cx", "cz"])

    # 5. Qubit permutation equivariance
    t0 = time.perf_counter()
    perm = [2, 0, 3, 1]  # old q -> new perm[q]
    c_orig = pq.CircuitBuilder(4).h(0).ry(0.5, 1).cx(0, 2).rzz(0.9, 1, 3).cx(2, 3).build()
    c_perm = (
        pq.CircuitBuilder(4)
        .h(perm[0])
        .ry(0.5, perm[1])
        .cx(perm[0], perm[2])
        .rzz(0.9, perm[1], perm[3])
        .cx(perm[2], perm[3])
        .build()
    )
    p_orig = np.asarray(pq.simulate(c_orig).seed(seed).run().probabilities, dtype=np.float64)
    p_perm = np.asarray(pq.simulate(c_perm).seed(seed).run().probabilities, dtype=np.float64)
    remapped = np.zeros_like(p_orig)
    for idx in range(16):
        new_idx = 0
        for q in range(4):
            if (idx >> q) & 1:
                new_idx |= 1 << perm[q]
        remapped[new_idx] = p_orig[idx]
    ok, metrics, reason = compare_probabilities(p_perm, remapped, policy)
    record("meta_qubit_permutation_equivariance", ok, metrics.get("tvd"), metrics, reason, t0, gates=["h", "ry", "cx", "rzz"])

    # 6. Tensor product of independent components matches Kronecker product of individual runs
    t0 = time.perf_counter()
    c1 = pq.CircuitBuilder(2).h(0).ry(0.7, 1).cx(0, 1).build()
    c2 = pq.CircuitBuilder(2).rx(0.9, 0).rz(-0.4, 1).cz(0, 1).build()
    c12 = pq.CircuitBuilder(4).h(0).ry(0.7, 1).cx(0, 1).rx(0.9, 2).rz(-0.4, 3).cz(2, 3).build()
    p1 = np.asarray(pq.simulate(c1).seed(seed).run().probabilities, dtype=np.float64)
    p2 = np.asarray(pq.simulate(c2).seed(seed).run().probabilities, dtype=np.float64)
    p12 = np.asarray(pq.simulate(c12).seed(seed).run().probabilities, dtype=np.float64)
    # Little-endian tensor product: index = idx1 + (idx2 << 2) => np.kron(p2, p1)
    p_kron = np.kron(p2, p1)
    ok, metrics, reason = compare_probabilities(p12, p_kron, policy)
    record("meta_tensor_product_components", ok, metrics.get("tvd"), metrics, reason, t0, gates=["h", "ry", "rx", "rz", "cx", "cz"])

    # 7. Adding an idle qubit preserves existing marginals
    t0 = time.perf_counter()
    c_small = pq.CircuitBuilder(3).h(0).cx(0, 1).ry(0.8, 2).cx(1, 2).build()
    c_padded = pq.CircuitBuilder(5).h(0).cx(0, 1).ry(0.8, 2).cx(1, 2).build()
    m_small = np.asarray(pq.simulate(c_small).seed(seed).marginals().marginals, dtype=np.float64)
    m_padded = np.asarray(pq.simulate(c_padded).seed(seed).marginals().marginals, dtype=np.float64)
    ok, metrics, reason = compare_observables(m_padded[:3].ravel(), m_small.ravel(), policy)
    if ok and (abs(m_padded[3, 0] - 1.0) > 1e-12 or abs(m_padded[4, 0] - 1.0) > 1e-12):
        ok = False
        reason = "idle qubits did not remain in |0>"
    record("meta_idle_qubit_marginal_preservation", ok, metrics.get("max_abs_error"), metrics, reason, t0, terminal="marginals", gates=["h", "ry", "cx"])

    # 8. Identity noise channel (p=0) preserves pure state
    t0 = time.perf_counter()
    c_n = pq.CircuitBuilder(3).h(0).cx(0, 1).ry(0.6, 2).cx(1, 2).build()
    p_clean = np.asarray(pq.simulate(c_n).seed(seed).run().probabilities, dtype=np.float64)
    zero_noise = pq.NoiseBuilder().after_gates(pq.GateFilter.all().arity(1), pq.NoiseChannel.depolarizing(0.0)).build(c_n)
    p_zero_noise = np.asarray(
        pq.simulate(c_n).backend(pq.BackendKind.density_matrix()).noise(zero_noise).seed(seed).run().probabilities,
        dtype=np.float64,
    )
    ok, metrics, reason = compare_probabilities(p_zero_noise, p_clean, policy)
    record("meta_identity_channel_preservation", ok, metrics.get("tvd"), metrics, reason, t0, backend="density_matrix", gates=["h", "ry", "cx"])

    # 9. Partial trace preserves normalization & Hermiticity; unitary evolution preserves norm
    t0 = time.perf_counter()
    rdm = pq.simulate(c_n).seed(seed).reduced_density_matrix([0, 2])
    mat = np.asarray(rdm.matrix, dtype=np.complex128)
    tr_err = abs(float(np.trace(mat).real) - 1.0)
    herm_err = float(np.max(np.abs(mat - mat.conj().T)))
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))))
    ok = tr_err <= 1e-11 and herm_err <= 1e-11 and min_eig >= -1e-11
    record(
        "meta_partial_trace_physicality",
        ok,
        max(tr_err, herm_err),
        {"trace_error": tr_err, "hermiticity_error": herm_err, "min_eig": min_eig},
        "" if ok else f"RDM physicality failed: tr={tr_err:.3e}, herm={herm_err:.3e}, eig={min_eig:.3e}",
        t0,
        terminal="rdm",
        gates=["h", "ry", "cx"],
    )

    # 10. Clifford conjugation preserves Pauli eigenstates (C P C^dag eigenstate check at 20 qubits!)
    t0 = time.perf_counter()
    # Prepare GHZ_20: stabilizer generators Z_0 Z_1, Z_1 Z_2, ..., X_0 X_1 ... X_19 all have expectation +1
    n_stab = 20
    b_ghz = pq.CircuitBuilder(n_stab)
    b_ghz.h(0)
    for q in range(n_stab - 1):
        b_ghz.cx(q, q + 1)
    c_ghz = b_ghz.build()
    obs_list = [[(0, "Z"), (1, "Z")], [(n_stab - 2, "Z"), (n_stab - 1, "Z")], [(q, "X") for q in range(n_stab)]]
    exp_res = pq.simulate(c_ghz).backend(pq.BackendKind.stabilizer()).seed(seed).expectation(obs_list)
    vals = np.asarray(exp_res.values, dtype=np.float64)
    ok, metrics, reason = compare_observables(vals, np.ones(len(obs_list)), get_policy("exact_stabilizer"))
    record("meta_clifford_pauli_eigenstates_20q", ok, metrics.get("max_abs_error"), metrics, reason, t0, backend="stabilizer", terminal="expectation", gates=["h", "cx"])

    # 11. Equivalent measurement bases: <X> == <H Z H>, <Y> == <Sdg H Z H S>
    t0 = time.perf_counter()
    c_st = pq.CircuitBuilder(2).ry(0.9, 0).rx(0.5, 1).cx(0, 1).build()
    ex_xy = np.asarray(
        pq.simulate(c_st).seed(seed).expectation([[(0, "X")], [(1, "Y")]]).values,
        dtype=np.float64,
    )
    c_rot = pq.CircuitBuilder(2).ry(0.9, 0).rx(0.5, 1).cx(0, 1).h(0).sdg(1).h(1).build()
    ex_zz = np.asarray(
        pq.simulate(c_rot).seed(seed).expectation([[(0, "Z")], [(1, "Z")]]).values,
        dtype=np.float64,
    )
    ok, metrics, reason = compare_observables(ex_xy, ex_zz, policy)
    record("meta_equivalent_measurement_bases", ok, metrics.get("max_abs_error"), metrics, reason, t0, terminal="expectation", gates=["ry", "rx", "cx", "h", "sdg"])

    # 12. Probability and expectation terminals agree where derivable (<Z_q> = P(q=0) - P(q=1))
    t0 = time.perf_counter()
    c_pe = pq.CircuitBuilder(4).h(0).ry(1.1, 1).cx(0, 1).rx(0.7, 2).cx(1, 2).rzz(0.5, 2, 3).build()
    m_pe = np.asarray(pq.simulate(c_pe).seed(seed).marginals().marginals, dtype=np.float64)
    z_from_m = m_pe[:, 0] - m_pe[:, 1]
    z_exp = np.asarray(
        pq.simulate(c_pe).seed(seed).expectation([[(q, "Z")] for q in range(4)]).values,
        dtype=np.float64,
    )
    ok, metrics, reason = compare_observables(z_exp, z_from_m, policy)
    record("meta_probability_expectation_consistency", ok, metrics.get("max_abs_error"), metrics, reason, t0, terminal="expectation", gates=["h", "ry", "rx", "cx", "rzz"])

    # 13. Gradient implementations agree (adjoint == parameter-shift on differentiable circuit)
    t0 = time.perf_counter()
    c_grad = pq.Circuit(4, 0)
    c_grad.add_gate(pq.Gate.ry(0.4), [0])
    c_grad.add_gate(pq.Gate.rx(-0.7), [1])
    c_grad.add_gate(pq.Gate.cx(), [0, 1])
    c_grad.add_gate(pq.Gate.rzz(0.5), [1, 2])
    c_grad.add_gate(pq.Gate.rz(0.4), [3])  # shared param 0
    c_grad.add_gate(pq.Gate.cx(), [2, 3])
    params = pq.Parameters(3)
    params.link(0, 0)
    params.link(1, 1)
    params.link(3, 2)
    params.link(4, 0)
    ham = pq.PauliObservable([(1.0, [(0, "Z"), (3, "Z")]), (-0.6, [(1, "X"), (2, "Y")])])
    g_adj = np.asarray(pq.simulate(c_grad).seed(seed).expectation_gradient(ham, params).gradient, dtype=np.float64)
    g_sh = np.asarray(pq.simulate(c_grad).seed(seed).expectation_gradient_shift(ham, params).gradient, dtype=np.float64)
    ok, metrics, reason = compare_observables(g_adj, g_sh, get_policy("exact_dense"))
    record("meta_gradient_adjoint_vs_shift", ok, metrics.get("max_abs_error"), metrics, reason, t0, terminal="gradient", gates=["ry", "rx", "rz", "rzz", "cx"])

    # 14. Thread count invariance (1 thread vs 4 threads via ThreadPool)
    t0 = time.perf_counter()
    c_wide = pq.circuits.hardware_efficient_ansatz(wide_qubits, 2, seed)
    p_t1 = np.asarray(pq.ThreadPool(1).install(lambda: pq.simulate(c_wide).seed(seed).run().probabilities), dtype=np.float64)
    p_t4 = np.asarray(pq.ThreadPool(4).install(lambda: pq.simulate(c_wide).seed(seed).run().probabilities), dtype=np.float64)
    ok, metrics, reason = compare_probabilities(p_t1, p_t4, policy)
    record("meta_thread_count_invariance", ok, metrics.get("tvd"), metrics, reason, t0, gates=["ry", "rz", "cx"])

    return results
