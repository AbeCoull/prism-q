"""Summary statistics for timing samples.

Spread is the interquartile range of the warm samples. The 95% interval on a
median, and on a ratio of medians, is a percentile bootstrap with a fixed seed,
so re-aggregating the same raw file gives the same numbers. With five samples
the bootstrap interval is coarse (it cannot leave the sample range); it is
reported so a reader sees that, not as a precise bound.
"""

from __future__ import annotations

from typing import Any

import numpy as np

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


def _bootstrap_medians(rng: np.random.Generator, arr: np.ndarray) -> np.ndarray:
    return np.median(rng.choice(arr, size=(BOOTSTRAP_RESAMPLES, arr.size), replace=True), axis=1)


def summarize(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0}
    a = np.asarray(samples, dtype=np.float64)
    p25, med, p75 = (float(x) for x in np.percentile(a, [25, 50, 75]))
    out: dict[str, Any] = {
        "n": int(a.size),
        "median_ms": med,
        "p25_ms": p25,
        "p75_ms": p75,
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "iqr_rel": (p75 - p25) / med if med else None,
    }
    if a.size >= 3:
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
        boots = _bootstrap_medians(rng, a)
        out["ci95_low_ms"], out["ci95_high_ms"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    return out


def ratio(numerator: list[float], denominator: list[float]) -> dict[str, Any] | None:
    """Median of `numerator` over median of `denominator`, with a bootstrap 95% interval."""
    if not numerator or not denominator:
        return None
    a = np.asarray(numerator, dtype=np.float64)
    b = np.asarray(denominator, dtype=np.float64)
    med_b = float(np.median(b))
    if med_b == 0.0:
        return None
    out: dict[str, Any] = {"ratio": float(np.median(a)) / med_b}
    if a.size >= 3 and b.size >= 3:
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
        ma = _bootstrap_medians(rng, a)
        mb = _bootstrap_medians(rng, b)
        if np.all(mb != 0.0):
            r = ma / mb
            out["ci95_low"], out["ci95_high"] = (float(x) for x in np.percentile(r, [2.5, 97.5]))
    return out
