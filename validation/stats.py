"""Zero-dependency statistical validation engine (Python stdlib + NumPy).

Implements exact binomial tests, Wilson confidence intervals, multinomial G-test with
multi-bin small-count pooling, TVD confidence bounds, two-sample tests, Holm-Bonferroni
FWER control, and statistical power / minimum detectable effect tracking.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


DEFAULT_FAMILY_ALPHA: float = 1e-4
MIN_POWER_SHOTS: int = 500
MAX_MDE_FOR_CONCLUSIVE: float = 0.08


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def exact_binomial_pvalue(k: int, n: int, p: float) -> float:
    """Two-sided exact binomial p-value computed cleanly in log-space without SciPy."""
    if n <= 0:
        return 1.0
    if not math.isfinite(p):
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    if k < 0 or k > n:
        return 0.0

    log_pk = _log_binom_pmf(k, n, p)
    # Scale tie tolerance to float64 ULP of lgamma(n + 1) so symmetric outcomes are never dropped.
    ulp_slack = max(1e-12, 1e-11 * abs(math.lgamma(n + 1)))
    tol = log_pk + ulp_slack

    mode = max(0, min(n, int(math.floor((n + 1) * p))))
    while mode > 0 and _log_binom_pmf(mode - 1, n, p) > _log_binom_pmf(mode, n, p):
        mode -= 1
    while mode < n and _log_binom_pmf(mode + 1, n, p) > _log_binom_pmf(mode, n, p):
        mode += 1

    cutoff = log_pk - 45.0
    total = 0.0

    if n <= 5000:
        for i in range(n + 1):
            lp = _log_binom_pmf(i, n, p)
            if lp <= tol:
                total += math.exp(lp)
        return min(1.0, total)

    # Left tail on unimodal [0, mode]
    if _log_binom_pmf(0, n, p) <= tol:
        lo, hi = 0, mode
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _log_binom_pmf(mid, n, p) <= tol:
                lo = mid
            else:
                hi = mid - 1
        i = lo
        while i >= 0:
            lp = _log_binom_pmf(i, n, p)
            if lp < cutoff and i < k:
                break
            if lp <= tol:
                total += math.exp(lp)
            i -= 1

    # Right tail on unimodal [mode + 1, n]
    if mode < n and _log_binom_pmf(n, n, p) <= tol:
        lo, hi = mode + 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if _log_binom_pmf(mid, n, p) <= tol:
                hi = mid
            else:
                lo = mid + 1
        i = lo
        while i <= n:
            lp = _log_binom_pmf(i, n, p)
            if lp < cutoff and i > k:
                break
            if lp <= tol:
                total += math.exp(lp)
            i += 1

    return min(1.0, total)


def wilson_interval(k: int, n: int, z: float = 3.89059) -> tuple[float, float]:
    """Wilson score confidence interval (default z=3.89059 corresponds to 99.99% CI)."""
    if n <= 0:
        return (0.0, 1.0)
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def chi2_survival(stat: float, df: int) -> float:
    """Upper-tail survival probability P(Chi2_df >= stat) via regularized upper incomplete gamma."""
    if df <= 0:
        return 1.0
    if math.isnan(stat):
        return 0.0
    if math.isinf(stat):
        return 0.0 if stat > 0.0 else 1.0
    if stat <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * stat
    max_iter = max(500, int(10.0 * math.sqrt(a)) + 200)
    if x < a + 1.0:
        term = 1.0 / a
        acc = term
        for k in range(1, max_iter):
            term *= x / (a + k)
            acc += term
            if abs(term) < abs(acc) * 1e-14:
                break
        lower = acc * math.exp(-x + a * math.log(x) - math.lgamma(a))
        if math.isnan(lower):
            return 0.0
        return max(0.0, min(1.0, 1.0 - lower))

    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, max_iter):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    upper = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    if math.isnan(upper):
        return 0.0
    return max(0.0, min(1.0, upper))


def holm_bonferroni(
    pvalues: list[float],
    alpha: float = DEFAULT_FAMILY_ALPHA,
) -> tuple[bool, list[dict[str, Any]]]:
    """Holm-Bonferroni step-down FWER adjustment.

    Non-finite p-values are treated as rejected (never silently passed).
    """
    m = len(pvalues)
    if m == 0:
        return True, []
    # Sort NaN p-values first so they immediately reject instead of slipping past.
    order = sorted(range(m), key=lambda idx: -1.0 if math.isnan(pvalues[idx]) else pvalues[idx])
    records: list[dict[str, Any]] = [{} for _ in range(m)]
    stopped_rejecting = False
    running_adj = 0.0
    for rank, idx in enumerate(order):
        pv = float(pvalues[idx])
        thresh = alpha / (m - rank)
        if math.isnan(pv):
            records[idx] = {
                "pvalue": pv,
                "adjusted_pvalue": 0.0,
                "threshold": thresh,
                "rejected": True,
            }
            continue
        adj = min(1.0, max(running_adj, pv * (m - rank)))
        running_adj = adj
        if not stopped_rejecting and pv <= thresh:
            rejected = True
        else:
            rejected = False
            stopped_rejecting = True
        records[idx] = {
            "pvalue": pv,
            "adjusted_pvalue": adj,
            "threshold": thresh,
            "rejected": rejected,
        }
    all_passed = not any(r["rejected"] for r in records)
    return all_passed, records


def validate_counts_against_distribution(
    counts: np.ndarray,
    expected_probs: np.ndarray,
    *,
    alpha: float = DEFAULT_FAMILY_ALPHA,
    zero_support_tol: float = 1e-12,
    min_expected_pool: float = 5.0,
) -> tuple[str, dict[str, Any], str]:
    """Statistically validate empirical shot counts against an exact probability distribution.

    Splits per-case `alpha` evenly (`alpha / 2` each) between the Holm-Bonferroni exact
    binomial family and the pooled multinomial G-test so combined FWER stays `<= alpha`.
    """
    obs = np.asarray(counts, dtype=np.int64).ravel()
    probs = np.asarray(expected_probs, dtype=np.float64).ravel()
    if obs.shape != probs.shape:
        return "FAIL", {}, f"count vector length {obs.shape} != expected {probs.shape}"
    if not np.all(np.isfinite(probs)) or np.any(probs < -1e-12) or abs(float(np.sum(probs)) - 1.0) > 1e-6:
        return "FAIL", {}, "expected probability distribution is invalid (non-finite, negative, or unnormalized)"

    n = int(np.sum(obs))
    if n <= 0:
        return "FAIL", {}, "zero shots collected"
    if np.any(obs < 0):
        return "FAIL", {}, "negative shot count encountered"

    # 1. Zero-probability support check
    zero_mask = probs <= zero_support_tol
    zero_hits = int(np.sum(obs[zero_mask])) if np.any(zero_mask) else 0
    if zero_hits > 0:
        bad_idx = int(np.flatnonzero(zero_mask & (obs > 0))[0])
        return (
            "FAIL",
            {"shots": n, "zero_support_violations": zero_hits, "first_bad_outcome": bad_idx},
            f"observed {zero_hits} shots on zero-probability outcome(s) (first={bad_idx}, p={probs[bad_idx]:.3e})",
        )

    # 2. Deterministic single-outcome check
    max_p = float(np.max(probs))
    if max_p >= 1.0 - zero_support_tol:
        det_idx = int(np.argmax(probs))
        ok = int(obs[det_idx]) == n
        info = {"shots": n, "deterministic": True, "expected_outcome": det_idx, "observed_hits": int(obs[det_idx])}
        if not ok:
            return "FAIL", info, f"deterministic outcome {det_idx} missed: {obs[det_idx]}/{n}"
        return "PASS", info, ""

    # 3. Empirical TVD and Bretagnolle-Huber-Carol finite-sample bound
    emp = obs.astype(np.float64) / n
    tvd = float(0.5 * np.sum(np.abs(emp - probs)))
    active_indices = [int(i) for i in np.flatnonzero(probs > zero_support_tol)]
    active_k = len(active_indices)
    bhc_bound = (
        math.sqrt((active_k * math.log(2.0) + math.log(1.0 / alpha)) / (2.0 * n))
        if active_k <= 32
        else math.sqrt((0.5 * active_k + math.log(1.0 / alpha)) / n)
    )

    # 4. Exact binomial per-active-outcome tests with Holm-Bonferroni FWER at alpha / 2
    sub_alpha = 0.5 * alpha
    pvalues = [exact_binomial_pvalue(int(obs[i]), n, float(probs[i])) for i in active_indices]
    hb_ok, hb_records = holm_bonferroni(pvalues, alpha=sub_alpha)

    # 5. Multinomial G-test with greedy multi-bin pooling for small expected counts
    # Each pooled bin flushes as soon as its accumulated expected count reaches min_expected_pool,
    # preserving O(n / min_expected_pool) degrees of freedom even on wide uniform distributions.
    pooled_obs: list[float] = []
    pooled_exp: list[float] = []
    acc_o = 0.0
    acc_e = 0.0
    for i in active_indices:
        e_i = n * float(probs[i])
        o_i = float(obs[i])
        if e_i >= min_expected_pool:
            pooled_obs.append(o_i)
            pooled_exp.append(e_i)
        else:
            acc_o += o_i
            acc_e += e_i
            if acc_e >= min_expected_pool:
                pooled_obs.append(acc_o)
                pooled_exp.append(acc_e)
                acc_o = 0.0
                acc_e = 0.0
    if acc_e > 0.0:
        if pooled_exp and acc_e < min_expected_pool:
            pooled_obs[-1] += acc_o
            pooled_exp[-1] += acc_e
        else:
            pooled_obs.append(acc_o)
            pooled_exp.append(acc_e)

    g_stat = 0.0
    for o_i, e_i in zip(pooled_obs, pooled_exp):
        if o_i > 0.0 and e_i > 0.0:
            g_stat += 2.0 * o_i * math.log(o_i / e_i)
    g_df = max(0, len(pooled_obs) - 1)
    g_pvalue = chi2_survival(g_stat, g_df) if g_df > 0 else 1.0

    # 6. Power / minimum detectable effect at 80% power
    m_tests = max(1, len(active_indices))
    z_alpha = math.sqrt(2.0 * math.log(max(2.0, 2.0 * m_tests / sub_alpha)))
    z_beta = 0.84162
    mde = (z_alpha + z_beta) * 0.5 / math.sqrt(n)

    min_pval = min(pvalues) if pvalues else 1.0
    info: dict[str, Any] = {
        "shots": n,
        "deterministic": False,
        "active_outcomes": active_k,
        "alpha": alpha,
        "correction": "holm_bonferroni",
        "tvd": tvd,
        "tvd_bhc_bound": bhc_bound,
        "min_binomial_pvalue": min_pval,
        "holm_bonferroni_passed": hb_ok,
        "g_stat": g_stat,
        "g_df": g_df,
        "g_pvalue": g_pvalue,
        "min_detectable_effect_80pct": mde,
    }

    if not hb_ok:
        worst = min(hb_records, key=lambda r: -1.0 if math.isnan(r["pvalue"]) else r["pvalue"])
        return (
            "FAIL",
            info,
            f"Holm-Bonferroni exact binomial test failed (min_p={worst['pvalue']:.3e}, adj_p={worst['adjusted_pvalue']:.3e}, alpha={sub_alpha:.1e})",
        )
    if g_df > 0 and g_pvalue <= sub_alpha:
        return (
            "FAIL",
            info,
            f"Multinomial G-test failed (G={g_stat:.3f}, df={g_df}, p={g_pvalue:.3e} <= {sub_alpha:.1e})",
        )
    if n < MIN_POWER_SHOTS or mde > MAX_MDE_FOR_CONCLUSIVE:
        return (
            "INCONCLUSIVE",
            info,
            f"underpowered stochastic test (shots={n}, MDE={mde:.3f} > {MAX_MDE_FOR_CONCLUSIVE})",
        )
    return "PASS", info, ""


def two_sample_g_test(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    *,
    alpha: float = DEFAULT_FAMILY_ALPHA,
) -> tuple[str, dict[str, Any], str]:
    """Two-sample G-test of homogeneity with greedy multi-bin pooling."""
    a = np.asarray(counts_a, dtype=np.float64).ravel()
    b = np.asarray(counts_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return "FAIL", {}, "two-sample shape mismatch"
    na = float(np.sum(a))
    nb = float(np.sum(b))
    total = na + nb
    if na <= 0 or nb <= 0:
        return "FAIL", {}, "empty sample in two-sample test"

    pa: list[float] = []
    pb: list[float] = []
    ta = 0.0
    tb = 0.0
    for ca, cb in zip(a, b):
        if ca + cb == 0.0:
            continue
        if ca + cb >= 10.0:
            pa.append(ca)
            pb.append(cb)
        else:
            ta += ca
            tb += cb
            if ta + tb >= 10.0:
                pa.append(ta)
                pb.append(tb)
                ta = 0.0
                tb = 0.0
    if ta + tb > 0.0:
        if pa and (ta + tb) < 10.0:
            pa[-1] += ta
            pb[-1] += tb
        else:
            pa.append(ta)
            pb.append(tb)

    g_stat = 0.0
    for ca, cb in zip(pa, pb):
        row = ca + cb
        ea = row * (na / total)
        eb = row * (nb / total)
        if ca > 0.0 and ea > 0.0:
            g_stat += 2.0 * ca * math.log(ca / ea)
        if cb > 0.0 and eb > 0.0:
            g_stat += 2.0 * cb * math.log(cb / eb)

    df = max(0, len(pa) - 1)
    pval = chi2_survival(g_stat, df) if df > 0 else 1.0
    tvd = float(0.5 * np.sum(np.abs(a / na - b / nb)))
    info = {"n_a": int(na), "n_b": int(nb), "g_stat": g_stat, "df": df, "pvalue": pval, "tvd": tvd}
    if df > 0 and pval <= alpha:
        return "FAIL", info, f"two-sample G-test rejected equality (G={g_stat:.3f}, df={df}, p={pval:.3e})"
    if min(na, nb) < MIN_POWER_SHOTS:
        return "INCONCLUSIVE", info, f"underpowered two-sample test (min_n={int(min(na, nb))})"
    return "PASS", info, ""
