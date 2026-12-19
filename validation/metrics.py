"""Explicit numerical comparison metrics and algorithm-specific tolerance policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class TolerancePolicy:
    """Explicit numerical tolerance thresholds for one simulation regime."""

    name: str
    prob_tvd: float
    prob_max: float
    prob_norm: float
    prob_neg: float
    sv_infidelity: float
    sv_amp_max: float
    sv_l2: float
    sv_norm: float
    dm_trace: float
    dm_hermiticity: float
    dm_psd_min_eig: float
    dm_frobenius: float
    dm_trace_distance: float
    obs_abs: float
    obs_rel: float
    grad_abs_shift: float
    grad_abs_fd: float
    bound_slack: float = 1e-10


POLICIES: dict[str, TolerancePolicy] = {
    "exact_dense": TolerancePolicy(
        name="exact_dense",
        prob_tvd=1e-10,
        prob_max=1e-10,
        prob_norm=1e-10,
        prob_neg=1e-12,
        sv_infidelity=1e-12,
        sv_amp_max=1e-10,
        sv_l2=1e-10,
        sv_norm=1e-11,
        dm_trace=1e-11,
        dm_hermiticity=1e-11,
        dm_psd_min_eig=-1e-10,
        dm_frobenius=1e-10,
        dm_trace_distance=1e-10,
        obs_abs=1e-10,
        obs_rel=1e-9,
        grad_abs_shift=1e-8,
        grad_abs_fd=1e-5,
    ),
    "exact_stabilizer": TolerancePolicy(
        name="exact_stabilizer",
        prob_tvd=1e-11,
        prob_max=1e-11,
        prob_norm=1e-11,
        prob_neg=1e-12,
        sv_infidelity=1e-12,
        sv_amp_max=1e-11,
        sv_l2=1e-11,
        sv_norm=1e-11,
        dm_trace=1e-11,
        dm_hermiticity=1e-11,
        dm_psd_min_eig=-1e-10,
        dm_frobenius=1e-10,
        dm_trace_distance=1e-10,
        obs_abs=1e-11,
        obs_rel=1e-10,
        grad_abs_shift=1e-8,
        grad_abs_fd=1e-5,
    ),
    "exact_tensor": TolerancePolicy(
        name="exact_tensor",
        prob_tvd=1e-9,
        prob_max=1e-9,
        prob_norm=1e-9,
        prob_neg=1e-11,
        sv_infidelity=1e-10,
        sv_amp_max=1e-9,
        sv_l2=1e-9,
        sv_norm=1e-10,
        dm_trace=1e-9,
        dm_hermiticity=1e-9,
        dm_psd_min_eig=-1e-9,
        dm_frobenius=1e-9,
        dm_trace_distance=1e-9,
        obs_abs=1e-9,
        obs_rel=1e-8,
        grad_abs_shift=1e-7,
        grad_abs_fd=1e-5,
    ),
    "exact_mps": TolerancePolicy(
        name="exact_mps",
        prob_tvd=1e-8,
        prob_max=1e-8,
        prob_norm=1e-9,
        prob_neg=1e-11,
        sv_infidelity=1e-9,
        sv_amp_max=1e-8,
        sv_l2=1e-8,
        sv_norm=1e-9,
        dm_trace=1e-8,
        dm_hermiticity=1e-8,
        dm_psd_min_eig=-1e-8,
        dm_frobenius=1e-8,
        dm_trace_distance=1e-8,
        obs_abs=1e-8,
        obs_rel=1e-7,
        grad_abs_shift=1e-7,
        grad_abs_fd=1e-5,
    ),
    "certified_approximate": TolerancePolicy(
        name="certified_approximate",
        prob_tvd=1.0,
        prob_max=1.0,
        prob_norm=1e-8,
        prob_neg=1e-10,
        sv_infidelity=1.0,
        sv_amp_max=2.0,
        sv_l2=2.0,
        sv_norm=1e-8,
        dm_trace=1e-8,
        dm_hermiticity=1e-8,
        dm_psd_min_eig=-1e-7,
        dm_frobenius=2.0,
        dm_trace_distance=1.0,
        obs_abs=2.0,
        obs_rel=10.0,
        grad_abs_shift=1e-5,
        grad_abs_fd=1e-4,
        bound_slack=1e-6,
    ),
    "heuristic_approximate": TolerancePolicy(
        name="heuristic_approximate",
        prob_tvd=1.0,
        prob_max=1.0,
        prob_norm=1e-6,
        prob_neg=1e-8,
        sv_infidelity=1.0,
        sv_amp_max=2.0,
        sv_l2=2.0,
        sv_norm=1e-6,
        dm_trace=1e-6,
        dm_hermiticity=1e-6,
        dm_psd_min_eig=-1e-6,
        dm_frobenius=2.0,
        dm_trace_distance=1.0,
        obs_abs=2.0,
        obs_rel=10.0,
        grad_abs_shift=1e-4,
        grad_abs_fd=1e-3,
        bound_slack=1e-6,
    ),
}


def get_policy(name: str) -> TolerancePolicy:
    if name not in POLICIES:
        raise ValueError(f"Unknown tolerance policy: {name!r}; expected one of {sorted(POLICIES)}")
    return POLICIES[name]


def compare_statevectors(
    actual: np.ndarray,
    reference: np.ndarray,
    policy: TolerancePolicy,
) -> tuple[bool, dict[str, float], str]:
    """Compare two statevectors with L2-optimal global phase alignment."""
    a = np.asarray(actual, dtype=np.complex128).ravel()
    r = np.asarray(reference, dtype=np.complex128).ravel()
    if a.shape != r.shape:
        return False, {}, f"shape mismatch: actual={a.shape}, reference={r.shape}"
    if not np.all(np.isfinite(a)):
        return False, {"non_finite": 1.0}, "actual statevector contains non-finite entries"

    norm_a = float(np.vdot(a, a).real)
    norm_r = float(np.vdot(r, r).real)
    norm_err = abs(norm_a - 1.0)
    inner = np.vdot(r, a)
    fidelity = float(abs(inner) ** 2 / max(norm_a * norm_r, 1e-30))
    infidelity = max(0.0, 1.0 - fidelity)

    # Optimal L2 phase alignment minimizes ||a - phase * r||_2 across all 2^n entries.
    if abs(inner) > 1e-15:
        phase = inner / abs(inner)
    else:
        pivot = int(np.argmax(np.abs(r)))
        if abs(r[pivot]) > 1e-12 and abs(a[pivot]) > 1e-12:
            ratio = a[pivot] / r[pivot]
            phase = ratio / abs(ratio)
        else:
            phase = 1.0 + 0.0j

    diff = a - phase * r
    max_amp_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    l2_dist = float(np.linalg.norm(diff))

    metrics = {
        "fidelity": fidelity,
        "infidelity": infidelity,
        "max_amp_error": max_amp_err,
        "l2_distance": l2_dist,
        "norm_error": norm_err,
    }
    ok = (
        infidelity <= policy.sv_infidelity
        and max_amp_err <= policy.sv_amp_max
        and l2_dist <= policy.sv_l2
        and norm_err <= policy.sv_norm
    )
    reason = (
        ""
        if ok
        else (
            f"statevector mismatch (policy={policy.name}): "
            f"1-F={infidelity:.3e}, max_amp={max_amp_err:.3e}, l2={l2_dist:.3e}, norm_err={norm_err:.3e}"
        )
    )
    return ok, metrics, reason


def compare_probabilities(
    actual: np.ndarray,
    reference: np.ndarray,
    policy: TolerancePolicy,
) -> tuple[bool, dict[str, float], str]:
    """Compare discrete probability vectors using TVD, max diff, normalization, and positivity."""
    a = np.asarray(actual, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != r.shape:
        return False, {}, f"probability length mismatch: actual={a.shape}, reference={r.shape}"
    if not np.all(np.isfinite(a)):
        return False, {"non_finite": 1.0}, "actual probabilities contain non-finite entries"

    min_prob = float(np.min(a)) if a.size else 0.0
    norm_err = float(abs(np.sum(a) - 1.0))
    diff = np.abs(a - r)
    tvd = float(0.5 * np.sum(diff))
    max_err = float(np.max(diff)) if diff.size else 0.0
    bhattacharyya = float(np.sum(np.sqrt(np.maximum(a, 0.0) * np.maximum(r, 0.0))))

    metrics = {
        "tvd": tvd,
        "max_prob_error": max_err,
        "norm_error": norm_err,
        "min_prob": min_prob,
        "bhattacharyya": bhattacharyya,
    }
    ok = (
        tvd <= policy.prob_tvd
        and max_err <= policy.prob_max
        and norm_err <= policy.prob_norm
        and min_prob >= -policy.prob_neg
    )
    reason = (
        ""
        if ok
        else (
            f"probability mismatch (policy={policy.name}): "
            f"tvd={tvd:.3e}, max={max_err:.3e}, norm_err={norm_err:.3e}, min_p={min_prob:.3e}"
        )
    )
    return ok, metrics, reason


def compare_density_matrices(
    actual: np.ndarray,
    reference: np.ndarray,
    policy: TolerancePolicy,
) -> tuple[bool, dict[str, float], str]:
    """Verify physicality (trace, Hermiticity, PSD) and distance against reference rho."""
    a = np.asarray(actual, dtype=np.complex128)
    r = np.asarray(reference, dtype=np.complex128)
    if a.shape != r.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        return False, {}, f"density matrix shape mismatch: actual={a.shape}, reference={r.shape}"
    if not np.all(np.isfinite(a)):
        return False, {"non_finite": 1.0}, "density matrix contains non-finite entries"

    trace_err = float(abs(np.trace(a) - 1.0))
    herm_err = float(np.max(np.abs(a - a.conj().T)))
    a_herm = 0.5 * (a + a.conj().T)
    min_eig = float(np.min(np.linalg.eigvalsh(a_herm)))

    diff = a - r
    frob = float(np.linalg.norm(diff, ord="fro"))
    diff_herm = 0.5 * (diff + diff.conj().T)
    trace_dist = float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(diff_herm))))

    metrics = {
        "trace_error": trace_err,
        "hermiticity_error": herm_err,
        "min_eigenvalue": min_eig,
        "frobenius_error": frob,
        "trace_distance": trace_dist,
    }
    ok = (
        trace_err <= policy.dm_trace
        and herm_err <= policy.dm_hermiticity
        and min_eig >= policy.dm_psd_min_eig
        and frob <= policy.dm_frobenius
        and trace_dist <= policy.dm_trace_distance
    )
    reason = (
        ""
        if ok
        else (
            f"density matrix mismatch (policy={policy.name}): "
            f"tr_dist={trace_dist:.3e}, frob={frob:.3e}, tr_err={trace_err:.3e}, "
            f"herm={herm_err:.3e}, min_eig={min_eig:.3e}"
        )
    )
    return ok, metrics, reason


def compare_observables(
    actual: np.ndarray,
    reference: np.ndarray,
    policy: TolerancePolicy,
) -> tuple[bool, dict[str, float], str]:
    """Compare expectation values or variances with combined abs + rel tolerance."""
    a = np.asarray(actual, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != r.shape:
        return False, {}, f"observable length mismatch: actual={a.shape}, reference={r.shape}"
    if not np.all(np.isfinite(a)):
        return False, {"non_finite": 1.0}, "observable output contains non-finite values"

    abs_diff = np.abs(a - r)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    # Meaningful scale where relative tolerance is stricter than obs_abs
    rel_floor = max(1e-6, policy.obs_abs / max(policy.obs_rel, 1e-15))
    meaningful = np.abs(r) >= rel_floor
    max_rel = (
        float(np.max(abs_diff[meaningful] / np.abs(r[meaningful])))
        if np.any(meaningful)
        else 0.0
    )
    metrics = {"max_abs_error": max_abs, "max_rel_error": max_rel}
    ok = bool(np.all(abs_diff <= policy.obs_abs + policy.obs_rel * np.abs(r))) and (
        not np.any(meaningful) or max_rel <= policy.obs_rel
    )
    reason = "" if ok else f"observable mismatch: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
    return ok, metrics, reason


def compare_gradients(
    actual: np.ndarray,
    reference: np.ndarray,
    policy: TolerancePolicy,
    *,
    is_finite_diff: bool = False,
) -> tuple[bool, dict[str, float], str]:
    """Compare gradient vectors and directional derivatives."""
    a = np.asarray(actual, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != r.shape:
        return False, {}, f"gradient length mismatch: actual={a.shape}, reference={r.shape}"
    if not np.all(np.isfinite(a)):
        return False, {"non_finite": 1.0}, "gradient contains non-finite values"

    abs_diff = np.abs(a - r)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    l2_err = float(np.linalg.norm(a - r))
    tol = policy.grad_abs_fd if is_finite_diff else policy.grad_abs_shift
    metrics = {"max_abs_error": max_abs, "l2_error": l2_err, "tolerance": tol}
    ok = max_abs <= tol
    reason = "" if ok else f"gradient mismatch: max_abs={max_abs:.3e} > tol={tol:.3e}"
    return ok, metrics, reason


def evaluate_approximate_probabilities(
    actual: np.ndarray,
    reference: np.ndarray,
    *,
    certified_fidelity_bound: float | None,
    requested_tolerance: float | None,
    bond_info: dict[str, Any] | None,
    is_certified: bool,
    policy: TolerancePolicy,
    reported_exact: bool = False,
) -> tuple[str, dict[str, float], dict[str, Any], str]:
    """Evaluate an approximate backend without misclassifying bounded approximation as wrong.

    - Certified bounds (MPS Fubini-Study fidelity lower bound `F_lb`, where
      `B(p, q) >= sqrt(F_lb)` and `TVD <= sqrt(1 - F_lb)`): FAIL if `F_lb` is non-finite,
      outside `[0, 1]`, violated beyond slack, or omitted when `reported_exact` is False.
    - When `is_certified=True` and `certified_fidelity_bound is None` and `reported_exact=True`,
      enforce exact tensor tolerance instead of passing silently.
    - Heuristic regimes (loopy BP, per-cut heuristic truncation): verify physical validity
      and record actual error transparently.
    """
    a = np.asarray(actual, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if a.shape != r.shape or not np.all(np.isfinite(a)):
        return "FAIL", {"non_finite": 1.0}, {}, "approximate output non-finite or shape mismatch"

    min_prob = float(np.min(a)) if a.size else 0.0
    norm_err = float(abs(np.sum(a) - 1.0))
    tvd = float(0.5 * np.sum(np.abs(a - r)))
    max_err = float(np.max(np.abs(a - r))) if a.size else 0.0
    bhat = float(np.sum(np.sqrt(np.maximum(a, 0.0) * np.maximum(r, 0.0))))

    metrics = {
        "tvd": tvd,
        "max_prob_error": max_err,
        "norm_error": norm_err,
        "min_prob": min_prob,
        "bhattacharyya": bhat,
    }
    bound_respected: bool | None = None
    reason = ""

    if norm_err > policy.prob_norm or min_prob < -policy.prob_neg:
        return (
            "FAIL",
            metrics,
            {"bound_respected": False, "certified": is_certified, "bond": bond_info},
            f"approximate distribution unphysical: norm_err={norm_err:.3e}, min_p={min_prob:.3e}",
        )

    if is_certified:
        if certified_fidelity_bound is not None:
            f_lb = float(certified_fidelity_bound)
            if not np.isfinite(f_lb) or f_lb < 0.0 or f_lb > 1.0 + 1e-12:
                return (
                    "FAIL",
                    metrics,
                    {"bound_respected": False, "certified": True, "reported_fidelity_lower_bound": f_lb},
                    f"invalid certified fidelity lower bound: {f_lb!r}",
                )
            f_clamped = min(1.0, f_lb)
            bhat_floor = float(np.sqrt(f_clamped))
            tvd_ceil = float(np.sqrt(max(0.0, 1.0 - f_clamped)))
            bound_respected = (bhat + policy.bound_slack >= bhat_floor) and (
                tvd <= tvd_ceil + policy.bound_slack
            )
            if not bound_respected:
                reason = (
                    f"certified fidelity bound violated: F_lb={f_lb:.6g}, "
                    f"bhat={bhat:.6g} < sqrt(F_lb)={bhat_floor:.6g}, tvd={tvd:.3e} > {tvd_ceil:.3e}"
                )
        elif reported_exact:
            exact_pol = POLICIES["exact_tensor"]
            bound_respected = tvd <= exact_pol.prob_tvd and max_err <= exact_pol.prob_max
            if not bound_respected:
                reason = f"certified backend reported is_exact=True without bound, but tvd={tvd:.3e}"
        else:
            bound_respected = False
            reason = "certified approximate backend omitted fidelity_lower_bound while is_exact=False"

    approx_info = {
        "certified": is_certified,
        "reported_fidelity_lower_bound": certified_fidelity_bound,
        "requested_tolerance": requested_tolerance,
        "actual_tvd": tvd,
        "actual_bhattacharyya": bhat,
        "bond": bond_info,
        "bound_respected": bound_respected,
    }
    status = "FAIL" if bound_respected is False else "PASS"
    return status, metrics, approx_info, reason
