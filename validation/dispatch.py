"""Automatic backend dispatch and Plan contract verification suite."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .executor import import_prism_q
from .metrics import compare_observables, compare_probabilities, get_policy
from .oracles import textbook_marginals_from_probs, textbook_statevector
from .schema import CaseResult, OpSpec, ValidationCase
from .stats import exact_binomial_pvalue


def run_dispatch_suite(*, seed: int = 42) -> list[CaseResult]:
    """Verify automatic dispatch, Plan metadata consistency, fallback/limit predictions, and require_exact."""
    pq = import_prism_q()
    policy = get_policy("exact_dense")
    results: list[CaseResult] = []

    def add(
        cid: str,
        ok: bool,
        err: float | None,
        plan_info: dict[str, Any],
        meta_info: dict[str, Any],
        reason: str,
        t0: float,
        *,
        backend: str = "auto",
        terminal: str = "run",
        exactness_class: str = "exact",
    ) -> None:
        results.append(
            CaseResult(
                case_id=cid,
                family="automatic_dispatch",
                backend=backend,
                terminal=terminal,
                reference="dispatch_contract",
                status="PASS" if ok else "FAIL",
                exactness_class=exactness_class,
                primary_error=err,
                plan_info=plan_info,
                meta_info=meta_info,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=reason,
            )
        )

    # 1. Structure-specific automatic routing + Plan vs actual RunMetadata + explicit parity + textbook parity
    scenarios: list[tuple[str, int, list[OpSpec], str, str]] = [
        (
            "dispatch_product_boundary",
            4,
            [OpSpec("ry", [0], [0.5]), OpSpec("rx", [1], [0.9]), OpSpec("rz", [2], [-0.4]), OpSpec("h", [3])],
            "product_state",
            "Exact",
        ),
        (
            "dispatch_stabilizer_boundary",
            5,
            [OpSpec("h", [0]), OpSpec("cx", [0, 1]), OpSpec("s", [1]), OpSpec("cz", [1, 2]), OpSpec("cx", [2, 3]), OpSpec("h", [4]), OpSpec("cx", [3, 4])],
            "stabilizer",
            "Exact",
        ),
        (
            "dispatch_factored_components",
            4,
            [OpSpec("ry", [0], [0.6]), OpSpec("cx", [0, 1]), OpSpec("rx", [2], [0.7]), OpSpec("cx", [2, 3])],
            "factored",
            "Exact",
        ),
        (
            "dispatch_dense_universal",
            4,
            [OpSpec("h", [0]), OpSpec("ry", [1], [0.8]), OpSpec("cx", [0, 1]), OpSpec("rzz", [1, 2], [0.5]), OpSpec("cx", [2, 3]), OpSpec("t", [3])],
            "statevector",
            "Exact",
        ),
    ]

    for cid, n, ops, explicit_name, expected_exactness in scenarios:
        t0 = time.perf_counter()
        case = ValidationCase(
            case_id=cid,
            family="automatic_dispatch",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=n,
            num_clbits=0,
            ops=ops,
            backend="auto",
            terminal="run",
        )
        from .executor import build_backend_kind, build_prism_circuit

        circ, _ = build_prism_circuit(case)
        sim_auto = pq.simulate(circ).backend(pq.BackendKind.auto()).seed(seed)
        plan = sim_auto.plan(pq.Query.run())
        out_auto = sim_auto.run()
        meta = out_auto.metadata

        plan_dict = {
            "backend": str(plan.backend),
            "rule": str(plan.rule),
            "exactness": str(plan.exactness),
            "placement": str(plan.placement),
            "would_fail": str(plan.would_fail) if plan.would_fail else None,
            "fallbacks": len(plan.fallbacks),
        }
        meta_dict = {
            "backend": str(meta.backend),
            "reason": str(meta.reason),
            "is_exact": bool(meta.is_exact),
            "placement": str(meta.placement),
        }

        # Verify plan agrees with actual execution (allowing documented fallbacks)
        allowed_backends = {str(plan.backend)} | {str(fb.get("backend")) for fb in plan.fallbacks}
        plan_matches = str(meta.backend) in allowed_backends and str(plan.placement) == str(meta.placement)
        exact_matches = (expected_exactness.lower() in str(plan.exactness).lower()) and bool(meta.is_exact)

        # Compare auto vs explicit backend AND vs independent textbook oracle
        out_explicit = pq.simulate(circ).backend(build_backend_kind(pq, explicit_name, {})).seed(seed).run()
        ref_probs = np.abs(textbook_statevector(case)) ** 2
        p_auto = np.asarray(out_auto.probabilities, dtype=np.float64)
        p_exp = np.asarray(out_explicit.probabilities, dtype=np.float64)
        ok_ref, m_ref, r_ref = compare_probabilities(p_auto, ref_probs, policy)
        ok_exp, m_exp, r_exp = compare_probabilities(p_auto, p_exp, policy)

        ok = plan_matches and exact_matches and ok_ref and ok_exp and plan.would_fail is None
        reason = ""
        if not plan_matches:
            reason = f"plan backend/placement mismatch: plan={plan_dict}, actual={meta_dict}"
        elif not exact_matches:
            reason = f"exactness mismatch: plan={plan.exactness}, meta.is_exact={meta.is_exact}"
        elif not ok_ref:
            reason = f"auto vs textbook failed: {r_ref}"
        elif not ok_exp:
            reason = f"auto vs explicit {explicit_name} failed: {r_exp}"
        add(cid, ok, max(m_ref.get("tvd", 0.0), m_exp.get("tvd", 0.0)), plan_dict, meta_dict, reason, t0)

    # 2. Memory & probability-output width cap prediction (`would_fail` matches execution failure)
    t0 = time.perf_counter()
    c_cap = pq.CircuitBuilder(6).h(0).ry(0.5, 1).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4).cx(4, 5).build()
    tight = pq.Limits(max_probability_qubits=4)
    sim_cap = pq.simulate(c_cap).limits(tight).seed(seed)
    plan_cap = sim_cap.plan(pq.Query.run())
    predicted_fail = plan_cap.would_fail is not None
    actual_failed = False
    try:
        sim_cap.run()
    except pq.PrismError:
        actual_failed = True
    ok = predicted_fail and actual_failed
    add(
        "dispatch_predicted_prob_cap_failure",
        ok,
        None,
        {"would_fail": str(plan_cap.would_fail), "backend": str(plan_cap.backend)},
        {"actual_failed": actual_failed},
        "" if ok else f"predicted_fail={predicted_fail}, actual_failed={actual_failed}",
        t0,
    )

    # 3. Memory budget / statevector width cap forces non-dense fallback (sparse/MPS) cleanly AND matches textbook marginals
    t0 = time.perf_counter()
    fb_ops = [OpSpec("h", [0]), OpSpec("ry", [1], [0.5]), OpSpec("cx", [0, 1]), OpSpec("cx", [1, 2]), OpSpec("cx", [2, 3]), OpSpec("cx", [3, 4]), OpSpec("cx", [4, 5])]
    fb_case = ValidationCase("dispatch_sv_cap_fallback_to_non_dense", "automatic_dispatch", seed, seed, 6, 0, fb_ops)
    c_sv_cap = pq.CircuitBuilder(6).h(0).ry(0.5, 1).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4).cx(4, 5).build()
    sv_tight = pq.Limits(max_statevector_qubits=4, auto_mps_bond_dim=16)
    sim_fb = pq.simulate(c_sv_cap).limits(sv_tight).seed(seed)
    plan_fb = sim_fb.plan(pq.Query.marginals())
    res_fb = sim_fb.marginals()
    ref_fb_m = textbook_marginals_from_probs(np.abs(textbook_statevector(fb_case)) ** 2, 6)
    act_fb_m = np.asarray(res_fb.marginals, dtype=np.float64)
    ok_m, m_m, r_m = compare_observables(act_fb_m.ravel(), ref_fb_m.ravel(), get_policy("exact_mps"))
    ok = (
        str(plan_fb.backend).lower() != "statevector"
        and str(res_fb.metadata.backend).lower() != "statevector"
        and ok_m
    )
    add(
        "dispatch_sv_cap_fallback_to_non_dense",
        ok,
        m_m.get("max_abs_error"),
        {"backend": str(plan_fb.backend), "rule": str(plan_fb.rule)},
        {"backend": str(res_fb.metadata.backend), "reason": str(res_fb.metadata.reason)},
        "" if ok else (r_m or f"expected non-statevector fallback under sv cap 4, got plan={plan_fb.backend}, actual={res_fb.metadata.backend}"),
        t0,
        terminal="marginals",
    )

    # 4. require_exact rejects truncated/approximate plans and allows exact ones
    t0 = time.perf_counter()
    c_ent = pq.CircuitBuilder(5).h(0).h(1).h(2).cx(0, 3).cx(1, 4).ry(0.8, 2).cx(2, 3).cx(0, 4).build()
    sim_approx = pq.simulate(c_ent).backend(pq.BackendKind.mps(1)).require_exact().seed(seed)
    plan_req = sim_approx.plan(pq.Query.run())
    rejected_at_exec = False
    try:
        sim_approx.run()
    except pq.PrismError:
        rejected_at_exec = True
    ok = (plan_req.would_fail is not None) and rejected_at_exec
    add(
        "dispatch_require_exact_enforcement",
        ok,
        None,
        {"would_fail": str(plan_req.would_fail), "exactness": str(plan_req.exactness)},
        {"rejected_at_exec": rejected_at_exec},
        "" if ok else f"require_exact failed: plan.would_fail={plan_req.would_fail}, exec_rejected={rejected_at_exec}",
        t0,
        backend="mps",
    )

    # 5. Terminal-specific route selection (marginals vs counts on wide 24q GHZ stabilizer circuit)
    t0 = time.perf_counter()
    b_wide = pq.CircuitBuilder(24, 24)
    b_wide.h(0)
    for q in range(23):
        b_wide.cx(q, q + 1)
    for q in range(24):
        b_wide.measure(q, q)
    c_wide = b_wide.build()
    plan_counts = pq.simulate(c_wide).seed(seed).plan(pq.Query.counts(2000))
    plan_marg = pq.simulate(c_wide).seed(seed).plan(pq.Query.marginals())
    shots_res = pq.simulate(c_wide).seed(seed).shots(2000)
    shot_rows = np.asarray(shots_res.shots, dtype=np.bool_)
    all_corr = all(bool(np.all(row == row[0])) for row in shot_rows)
    ones_count = int(np.sum(shot_rows[:, 0]))
    bal_pval = exact_binomial_pvalue(ones_count, 2000, 0.5)
    ok = (
        plan_counts.would_fail is None
        and plan_marg.would_fail is None
        and shots_res.num_shots == 2000
        and all_corr
        and bal_pval > 1e-4
    )
    add(
        "dispatch_terminal_specific_wide_stabilizer",
        ok,
        abs(ones_count / 2000.0 - 0.5),
        {"counts_backend": str(plan_counts.backend), "marginals_backend": str(plan_marg.backend)},
        {"shots_backend": str(shots_res.metadata.backend), "ones_count": ones_count, "balance_pvalue": bal_pval},
        "" if ok else f"wide 24q GHZ terminal route check failed (all_corr={all_corr}, ones={ones_count}/2000, p={bal_pval:.3e})",
        t0,
        terminal="shots",
        exactness_class="statistical",
    )

    return results
