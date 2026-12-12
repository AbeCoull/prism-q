"""Correctness checks for every measured output.

Dense outputs are compared by total variation distance against the reference
simulator's vector. Sampled outputs are reduced to a fixed set of statistics,
single-bit marginals P(b = 1) and adjacent-pair parities P(a xor b = 1), and each
is tested against its exact value from `reference.py` with a two-sided exact
binomial test. The threshold is Bonferroni-corrected so the whole set has a 1e-3
chance of a false alarm on a correct simulator. A statistic whose exact value
the cone reference cannot reach falls back to a two-sample z-test against
another simulator's counts. A bit the reference proves deterministic must match
exactly: one stray outcome is a failure. Below 100 shots only the deterministic
bits are checked and the output counts as not validated. A shot total that differs from
the workload's, or an outcome key with bits past the classical register, fails.
Each check records `min_detectable`, the shift in a probability of 0.5 its test would flag;
a passing output above `WEAK_DETECTABLE` gets role `weakly-tested`.

A `stats` output carries those statistics as counts with its shot total and is tested
the same way. An `expval` output is checked value by value: against the exact value
from the cone reference within the precision's tolerance, against a simulator of
another family within the same tolerance where the cone is too wide, and left
untested otherwise.
"""

from __future__ import annotations

import gzip
import math
import struct
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm

from . import reference, workloads

FAMILY_ALPHA = 1e-3
MAX_STATISTICS = 128
MIN_SHOTS = 100
WEAK_DETECTABLE = 0.05
_DETERMINISTIC = 1e-12
COUNTS_METHOD = (
    "exact binomial test per statistic against the cone reference, two-sample z-test against "
    "another simulator where the cone is too wide; Bonferroni family-wise alpha 1e-3"
)
STATS_METHOD = COUNTS_METHOD + ", on the statistics and shot total the simulator returns"
EXPVAL_METHOD = (
    "absolute difference per value against the cone reference (⟨Z⟩ = 1 - 2p, ⟨ZZ⟩ = 1 - 2 P(odd)), "
    "against a simulator of another family where the cone is too wide"
)
QEC_SAMPLE_METHOD = (
    "two-sample z-test per detector and logical observable firing rate against another QEC sampler; "
    "Bonferroni family-wise alpha 1e-3, plus exact shot total check"
)
QEC_DECODE_METHOD = (
    "shot total and logical error rate check on one shared syndrome batch, compared against exact "
    "minimum-weight perfect matching where available"
)
GRAD_METHOD = (
    "elementwise absolute difference on energy and every adjoint partial derivative against the exact "
    "NumPy adjoint reference up to 12 qubits, or against another simulator beyond"
)
SWEEP_METHOD = (
    "elementwise absolute difference across all parameter bindings against the exact NumPy statevector "
    "reference up to 12 qubits, or against another simulator beyond"
)
MAX_EXACT_VAR_QUBITS = 12


def tvd(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape:
        return None
    return float(0.5 * np.abs(left - right).sum())


def classical_fidelity(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape:
        return None
    return float(np.sum(np.sqrt(np.clip(left, 0, None) * np.clip(right, 0, None))) ** 2)


def read_counts(path: str, num_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Distinct outcomes as a (K, num_bits) 0/1 matrix and their counts; `path` may be gzipped.

    Raises `ValueError` on a malformed line or a key with a bit set at or past `num_bits`.
    """
    words_per_key = max(1, (num_bits + 63) // 64)
    keys: list[list[int]] = []
    counts: list[int] = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                key, count = line.split(" ")
                words = [int(w, 16) for w in key.split(",")]
                counts.append(int(count))
            except ValueError:
                raise ValueError(f"line {number} of the counts file is malformed: {line[:80]!r}") from None
            if any(words[words_per_key:]):
                raise ValueError(f"line {number} has an outcome wider than {num_bits} bits")
            words += [0] * (words_per_key - len(words))
            keys.append(words[:words_per_key])
    if not keys:
        return np.zeros((0, num_bits), dtype=np.uint8), np.zeros(0, dtype=np.int64)
    packed = np.asarray(keys, dtype=np.uint64).view(np.uint8)
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    if bits[:, num_bits:].any():
        raise ValueError(f"an outcome has a bit set past the {num_bits}-bit classical register")
    return bits[:, :num_bits], np.asarray(counts, dtype=np.int64)


def select_statistics(
    num_bits: int, seed: int = 42, limit: int = MAX_STATISTICS
) -> tuple[list[int], list[tuple[int, int]]]:
    """Every bit and adjacent pair when there are at most `limit`, otherwise `limit` of each by seed."""
    if num_bits <= limit:
        singles = list(range(num_bits))
        pairs = [(b, b + 1) for b in range(num_bits - 1)]
        return singles, pairs
    rng = np.random.Generator(np.random.PCG64(seed))
    singles = sorted(int(x) for x in rng.choice(num_bits, size=limit, replace=False))
    starts = sorted(int(x) for x in rng.choice(num_bits - 1, size=limit, replace=False))
    return singles, [(b, b + 1) for b in starts]


def keys_for(workload) -> list[str]:
    """The observables or statistics keys a runner reads from `--keys PATH`."""
    if workload.mode == "expval":
        limit = workload.params.get("observables") or MAX_STATISTICS
        singles, pairs = select_statistics(workload.num_qubits, limit=limit)
        return [f"Z{q}" for q in singles] + [f"Z{a}Z{b}" for a, b in pairs]
    if workload.mode == "qec_sample":
        num_dets, num_obs = workloads.qec_counts(workload.text)
        dets, _ = select_statistics(num_dets)
        return [f"obs{o}" for o in range(num_obs)] + [f"d{d}" for d in dets]
    if workload.mode == "grad":
        return ["value"] + [f"g{i}" for i in range(len(workloads.rotation_angles(workload.text)))]
    if workload.mode == "sweep":
        return [f"e{i}" for i in range(int(workload.params.get("points", 20)))]
    singles, pairs = select_statistics(workload.num_clbits)
    return [f"b{b}" for b in singles] + [f"b{a}^b{b}" for a, b in pairs]


variational_keys = keys_for


def generate_syndromes(dem_text: str, shots: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Deterministically sample packed detector syndromes and logical flips from a `.dem` model."""
    num_dets, num_obs, mechs = workloads.parse_dem(dem_text)
    det_bytes = (num_dets + 7) // 8
    obs_bytes = max(1, (num_obs + 7) // 8)
    det_packed = np.zeros((shots, det_bytes), dtype=np.uint8)
    obs_packed = np.zeros((shots, obs_bytes), dtype=np.uint8)
    rng = np.random.Generator(np.random.PCG64(seed))
    for prob, dets, obs in mechs:
        if prob <= 0.0:
            continue
        k = int(rng.binomial(shots, min(prob, 1.0)))
        if k == 0:
            continue
        idx = rng.choice(shots, size=k, replace=False) if k < shots else np.arange(shots)
        for d in dets:
            det_packed[idx, d >> 3] ^= np.uint8(1 << (d & 7))
        for o in obs:
            obs_packed[idx, o >> 3] ^= np.uint8(1 << (o & 7))
    return det_packed, obs_packed, num_dets, num_obs


def write_syndromes(path: str, det_packed: np.ndarray, obs_packed: np.ndarray, num_dets: int, num_obs: int) -> None:
    """Write a packed syndrome batch: `<QQQ` header `(shots, num_dets, num_obs)` then det and obs bytes."""
    shots = int(det_packed.shape[0])
    with open(path, "wb") as handle:
        handle.write(struct.pack("<QQQ", shots, num_dets, num_obs))
        handle.write(np.ascontiguousarray(det_packed, dtype=np.uint8).tobytes())
        handle.write(np.ascontiguousarray(obs_packed, dtype=np.uint8).tobytes())


def read_syndromes(path: str) -> tuple[np.ndarray, np.ndarray, int, int]:
    with open(path, "rb") as handle:
        head = handle.read(24)
        if len(head) < 24:
            raise ValueError(f"syndrome file truncated: header has {len(head)} bytes, need 24")
        shots, num_dets, num_obs = struct.unpack("<QQQ", head)
        det_bytes = (num_dets + 7) // 8
        obs_bytes = max(1, (num_obs + 7) // 8)
        raw_det = handle.read(shots * det_bytes)
        raw_obs = handle.read(shots * obs_bytes)
        if len(raw_det) != shots * det_bytes or len(raw_obs) != shots * obs_bytes:
            raise ValueError("syndrome file payload is truncated")
        det = np.frombuffer(raw_det, dtype=np.uint8).reshape(shots, det_bytes).copy()
        obs = np.frombuffer(raw_obs, dtype=np.uint8).reshape(shots, obs_bytes).copy()
    return det, obs, int(num_dets), int(num_obs)


def check_decode(
    path: str,
    expected_shots: int,
    reference_ler: float | None = None,
    exact_decoder: bool = True,
) -> dict[str, Any]:
    """Validate a decoder output file (`shots`, `logical_errors`, `pred_flips`)."""
    raw = read_values(path)
    shots = int(raw.get("shots", -1))
    errors = int(raw.get("logical_errors", -1))
    failures: list[str] = []
    if shots != expected_shots:
        failures.append(f"decoded {shots} shots, expected {expected_shots}")
    if errors < 0 or errors > max(shots, 0):
        failures.append(f"invalid logical_errors {errors} for {shots} shots")
    ler = errors / shots if shots > 0 and errors >= 0 else None
    if ler is not None and reference_ler is not None and not failures:
        if exact_decoder:
            # Both decoders process the same syndrome batch; only equal-weight tie-breaks may differ.
            tol = 0.02
            if abs(ler - reference_ler) > tol:
                failures.append(
                    f"logical error rate {ler:.5g} differs from reference {reference_ler:.5g} (tol {tol:.3g})"
                )
        else:
            limit = max(reference_ler * 3.0 + 5e-3, 0.05)
            if ler > limit:
                failures.append(
                    f"logical error rate {ler:.5g} exceeds {limit:.5g} against reference {reference_ler:.5g}"
                )
    return {
        "method": QEC_DECODE_METHOD,
        "shots": shots,
        "logical_errors": errors,
        "logical_error_rate": ler,
        "reference_ler": reference_ler,
        "pass": not failures,
        "failures": failures,
    }


def _apply_pauli_term(psi: np.ndarray, factors: list[tuple[int, str]]) -> np.ndarray:
    out = psi
    for q, axis in factors:
        out = reference._apply(out, axis.lower(), [q], None)
    return out


def _apply_hamiltonian(psi: np.ndarray, terms: list[tuple[float, list[tuple[int, str]]]]) -> np.ndarray:
    acc = np.zeros_like(psi)
    for coeff, factors in terms:
        acc += coeff * _apply_pauli_term(psi, factors)
    return acc


def _run_pure(n: int, instructions: list[tuple]) -> np.ndarray:
    psi = np.zeros((2,) * n, dtype=np.complex128)
    psi[(0,) * n] = 1.0
    for inst in instructions:
        if inst[0] != "gate":
            raise ValueError(f"exact variational reference supports unitary gates only, got {inst[0]}")
        psi = reference._apply(psi, inst[1], list(inst[2]), inst[3])
    return psi


_SELF_INVERSE = frozenset({"h", "x", "y", "z", "cx", "cz", "swap"})
_PAIR_INVERSE = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}
_ROT_GATES = frozenset({"rx", "ry", "rz", "rzz", "rxx", "ryy"})


def _rotation_indices(instructions: list[tuple]) -> list[int]:
    return [i for i, inst in enumerate(instructions) if inst[0] == "gate" and inst[1] in _ROT_GATES]


def _inverse_gate(name: str, angle: float | None) -> tuple[str, float | None]:
    if name in _SELF_INVERSE:
        return name, None
    if name in _PAIR_INVERSE:
        return _PAIR_INVERSE[name], None
    if name in _ROT_GATES or name == "cp":
        return name, -float(angle)
    raise ValueError(f"no inverse for {name}")


def exact_adjoint_gradient(
    n: int, instructions: list[tuple], terms: list[tuple[float, list[tuple[int, str]]]]
) -> tuple[float, list[float]]:
    """Independent exact `<H>` and adjoint gradient in NumPy for `rx`/`ry`/`rz`/`rzz` rotations."""
    psi = _run_pure(n, instructions)
    lam = _apply_hamiltonian(psi, terms)
    energy = float(np.vdot(psi, lam).real)
    rot_indices = _rotation_indices(instructions)
    grads = [0.0] * len(rot_indices)
    slot_of = {idx: slot for slot, idx in enumerate(rot_indices)}
    for idx in range(len(instructions) - 1, -1, -1):
        _, name, qubits, angle = instructions[idx]
        if idx in slot_of:
            if name in ("rx", "ry", "rz"):
                gen = reference._apply(psi, name[1], list(qubits), None)
            else:
                gen = reference._apply(reference._apply(psi, "z", [qubits[0]], None), "z", [qubits[1]], None)
            grads[slot_of[idx]] = float(np.vdot(lam, -1j * gen).real)
        inv_name, inv_angle = _inverse_gate(name, angle)
        psi = reference._apply(psi, inv_name, list(qubits), inv_angle)
        lam = reference._apply(lam, inv_name, list(qubits), inv_angle)
    return energy, grads


def exact_variational(wl: workloads.Workload) -> dict[str, dict]:
    """Independent exact reference for `grad` or `sweep` up to `MAX_EXACT_VAR_QUBITS` qubits."""
    if wl.num_qubits > MAX_EXACT_VAR_QUBITS:
        return {}
    n, _, instructions = workloads.parse(wl.text)
    terms = workloads.hamiltonian_terms(wl.params["hamiltonian"], n)
    if wl.mode == "grad":
        energy, grads = exact_adjoint_gradient(n, instructions, terms)
        return {"value": {"value": energy}, **{f"g{i}": {"value": g} for i, g in enumerate(grads)}}
    rot_indices = _rotation_indices(instructions)
    pts = workloads.sweep_points(
        len(rot_indices), int(wl.params.get("points", 20)), int(wl.params.get("seed", 0xDEAD_BEEF))
    )
    out = {}
    for p_idx, row in enumerate(pts):
        bound = list(instructions)
        for slot, inst_idx in enumerate(rot_indices):
            kind, name, qubits, _ = bound[inst_idx]
            bound[inst_idx] = (kind, name, qubits, float(row[slot]))
        psi = _run_pure(n, bound)
        out[f"e{p_idx}"] = {"value": float(np.vdot(psi, _apply_hamiltonian(psi, terms)).real)}
    return out


def check_variational(
    mode: str,
    values: dict[str, float],
    keys: list[str],
    exact: dict[str, dict],
    other: tuple[str, dict[str, float]] | None,
    tolerance: float,
) -> dict[str, Any]:
    return check_expectations(
        values, keys, exact, other, tolerance, method=GRAD_METHOD if mode == "grad" else SWEEP_METHOD
    )


def exact_expectations(instructions: list[tuple], keys: list[str]) -> dict[str, dict]:
    """Exact value of each `Z` key from the cone reference, or None with the reason it is out of reach."""
    terms = {key: [int(x) for x in key.split("Z")[1:]] for key in keys}
    singles = [qs[0] for qs in terms.values() if len(qs) == 1]
    pairs = [(qs[0], qs[1]) for qs in terms.values() if len(qs) == 2]
    qubits = sorted({q for qs in terms.values() for q in qs})
    probs = reference.statistics(instructions + [("measure", q, q) for q in qubits], singles, pairs)
    out: dict[str, dict] = {}
    for key, qs in terms.items():
        entry = probs["^".join(f"b{q}" for q in qs)]
        p = entry["p"]
        out[key] = {"value": None, "reason": entry["reason"]} if p is None else {"value": 1.0 - 2.0 * p}
    return out


def read_values(path: str) -> dict[str, float]:
    """`key value` lines; `path` may be gzipped. Raises `ValueError` on a malformed line."""
    opener = gzip.open if path.endswith(".gz") else open
    out: dict[str, float] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                key, value = line.split()
                out[key] = float(value)
            except ValueError:
                raise ValueError(f"line {number} of the output is malformed: {line.strip()[:80]!r}") from None
    return out


def read_stats(path: str) -> tuple[dict[str, float], int]:
    """A `stats` output as observed frequencies and the shot total it reports."""
    raw = read_values(path)
    if "shots" not in raw:
        raise ValueError("the output carries no `shots` line")
    shots = int(raw.pop("shots"))
    return ({k: v / shots for k, v in raw.items()} if shots else {}), shots


def check_expectations(
    values: dict[str, float],
    keys: list[str],
    exact: dict[str, dict],
    other: tuple[str, dict[str, float]] | None,
    tolerance: float,
    method: str = EXPVAL_METHOD,
) -> dict[str, Any]:
    """Compare each value with its exact value, or with `other`'s where the exact value is out of reach."""
    failures: list[str] = []
    errors: list[float] = []
    differences: list[float] = []
    for key in keys:
        value = values.get(key)
        if value is None or not math.isfinite(value):
            failures.append(f"{key}: missing or not finite")
            continue
        target = exact.get(key, {}).get("value")
        if target is not None:
            errors.append(abs(value - target))
            if errors[-1] > tolerance:
                failures.append(f"{key}: {value:.10g} against exact {target:.10g}")
        elif other is not None and other[1].get(key) is not None:
            differences.append(abs(value - other[1][key]))
            if differences[-1] > tolerance:
                failures.append(f"{key}: {value:.10g} against {other[0]} {other[1][key]:.10g}")
    tested = len(errors) + len(differences)
    result: dict[str, Any] = {
        "method": method,
        "statistics": len(keys),
        "tested": tested,
        "against_exact": len(errors),
        "against_simulator": len(differences),
        "agreement_simulator": other[0] if differences else None,
        "tolerance": tolerance,
        "max_abs_error": max(errors) if errors else None,
        "max_abs_difference": max(differences) if differences else None,
        "pass": bool(tested) and not failures,
        "failures": failures[:10],
    }
    if not tested and not failures:
        result.update(
            {
                "pass": None,
                "role": "untested",
                "reason": "no value had an exact reference or a second simulator's value to compare with",
            }
        )
    return result


def observed(bits: np.ndarray, counts: np.ndarray, singles, pairs) -> tuple[dict[str, float], int]:
    shots = int(counts.sum())
    out: dict[str, float] = {}
    if shots == 0:
        return out, 0
    for b in singles:
        out[f"b{b}"] = float(counts @ bits[:, b]) / shots
    for a, b in pairs:
        out[f"b{a}^b{b}"] = float(counts @ (bits[:, a] ^ bits[:, b])) / shots
    return out, shots


def min_detectable(statistics: int, shots: int, fallback_shots: int | None = None) -> float | None:
    """Smallest shift in a probability of 0.5 that crosses the per-statistic threshold.

    The exact test's shift with `fallback_shots` None, the two-sample z-test's otherwise; None
    below `MIN_SHOTS`, where nothing statistical is tested.
    """
    if statistics <= 0 or shots < MIN_SHOTS:
        return None
    z = float(norm.isf(FAMILY_ALPHA / statistics / 2))
    spread = 1 / shots + (1 / fallback_shots if fallback_shots else 0.0)
    return z * 0.5 * math.sqrt(spread)


def exact_statistics(instructions: list[tuple], singles, pairs) -> dict[str, dict]:
    return reference.statistics(instructions, singles, pairs)


def check_counts(
    obs: dict[str, float],
    shots: int,
    exact: dict[str, dict],
    fallback: tuple[dict[str, float], int] | None,
    expected_shots: int | None = None,
) -> dict[str, Any]:
    m = len(obs)
    p_star = FAMILY_ALPHA / m if m else 0.0
    smallest_p = 1.0
    failures: list[str] = []
    if expected_shots is not None and shots != expected_shots:
        failures.append(f"observed {shots} shots, the workload asks for {expected_shots}")
        smallest_p = 0.0
    exact_used = fallback_used = deterministic = 0
    for key, value in obs.items():
        p = exact.get(key, {}).get("p")
        if p is not None:
            exact_used += 1
            if p < _DETERMINISTIC or p > 1 - _DETERMINISTIC:
                deterministic += 1
                if abs(value - round(p)) > 0:
                    failures.append(f"{key}: deterministic {round(p)} but observed {value:.4f}")
                    smallest_p = 0.0
                continue
            if shots < MIN_SHOTS:
                continue
            p_value = binomtest(round(value * shots), shots, p).pvalue
        elif shots >= MIN_SHOTS and fallback is not None and key in fallback[0]:
            fallback_used += 1
            other, other_shots = fallback
            pooled = (value * shots + other[key] * other_shots) / (shots + other_shots)
            var = pooled * (1 - pooled) * (1 / shots + 1 / other_shots)
            if var <= 0:
                p_value = 1.0 if value == other[key] else 0.0
            else:
                p_value = float(2 * norm.sf(abs(value - other[key]) / math.sqrt(var)))
        else:
            continue
        smallest_p = min(smallest_p, p_value)
        if p_value < p_star:
            failures.append(f"{key}: p {p_value:.2e} below {p_star:.2e}")
    tested = exact_used + fallback_used if shots >= MIN_SHOTS else deterministic
    statistical = exact_used - deterministic + fallback_used
    detectable = None
    if shots >= MIN_SHOTS and statistical:
        detectable = min_detectable(m, shots, fallback[1] if fallback_used else None)
    result = {
        "method": COUNTS_METHOD,
        "statistics": m,
        "tested": tested,
        "against_exact": exact_used,
        "against_simulator": fallback_used,
        "deterministic": deterministic,
        "p_threshold": p_star,
        "min_p_value": smallest_p,
        "min_detectable": detectable,
        "pass": bool(tested) and not failures,
        "failures": failures[:10],
    }
    if result["pass"] and detectable is not None and detectable > WEAK_DETECTABLE:
        result["role"] = "weakly-tested"
        result["reason"] = f"smallest detectable shift in a marginal is {detectable:.2g}, above {WEAK_DETECTABLE:g}"
    if shots < MIN_SHOTS and not failures:
        result.update(
            {
                "pass": None,
                "role": "too-few-shots",
                "reason": f"fewer than {MIN_SHOTS} shots: deterministic bits checked, statistics not tested",
            }
        )
    elif not tested and not failures:
        result.update(
            {
                "pass": None,
                "role": "untested",
                "reason": "no statistic had an exact value or a second simulator's counts to test against",
            }
        )
    return result
