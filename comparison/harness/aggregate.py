"""Reduce `observations.jsonl` to tables. Reads only the raw file; writes CSV and JSON.

Outputs, all in the results directory:

- `samples.csv`: one row per timed sample, in long form.
- `summary.csv`: one row per observation, failures included, with its status and reason.
- `derived.json`: ratios against PRISM-Q, dispatch regret, thread scaling, sampling
  costs and seed spread, each computed only from observations that ran and failed no
  check. Ratios carry `validated`, true when both outputs passed a test or one is the
  row's reference; thread counts below a row's top count share its circuit and are not
  validated separately, except a simulator whose thread counts the row lists itself.

A record's identity is its group, workload, simulator and thread count. When an
appended run leaves two records with one identity, the newest `run_id` wins
everywhere: tables, ratios and the page.

Records written before the current rules are read under them: a dense record that is
its row's reference gets role `reference`, a sampled record under `validate.MIN_SHOTS`
shots that passed gets role `too-few-shots`, a sampled check gains `min_detectable` (and
role `weakly-tested` above `validate.WEAK_DETECTABLE`), and a single-threaded simulator's
record carries 1 thread, the requested count kept as `threads_requested`.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from typing import Any

import numpy as np

from . import runners, stats, validate

COMPARE_GROUPS = (
    "headline",
    "sampling",
    "seeds",
    "tn",
    "mpsdeep",
    "highshot",
    "zoo",
    "midcircuit",
    "pybind",
    "gpu",
    "qec_sample",
    "qec_decode",
    "dm",
    "noisy",
    "mpo",
    "grad",
    "sweep",
    "clifford_t",
    "sparse",
)
# The PRISM-Q configuration a group's ratios divide by, where it is not automatic dispatch.
RATIO_BASE = {
    "mpsdeep": "prismq:mps-256",
    "gpu": "prismq:gpu",
    "qec_decode": "prismq:mwpm",
    "dm": "prismq:density-matrix",
    "mpo": "prismq:mpo-64",
}
# Per-(group, comparator) overrides where a peer should pair with a matching PRISM-Q device path.
RATIO_BASE_OVERRIDE = {
    ("dm", "quest-dm-gpu"): "prismq:dm-gpu",
}
PRISMQ_PY_PEER_GROUPS = frozenset({"pybind", "grad", "sweep"})
FAMILY_ORDER = (
    "rcs",
    "qft",
    "qv",
    "hea",
    "real_hea",
    "qaoa",
    "qaoa_complete",
    "xy_qaoa",
    "tfim",
    "tfim_plus",
    "grid2d",
    "adder",
    "clifford",
    "ghz",
    "bv",
    "lowent",
    "wstate",
    "disjoint",
    "midcircuit",
    "midcircuit_clifford",
    "sampling",
    "qec_surface",
    "qec_rep",
    "decode_surface",
    "decode_rep",
    "noisy_rcs",
    "noisy_hea",
    "noisy_tfim",
    "var_hea",
    "clifford_t",
    "sparse_ghz_t",
    "sparse_walk",
)
_FAMILY_RANK = {fam: i for i, fam in enumerate(FAMILY_ORDER)}


def ratio_base(group: str, comparator: str | None = None) -> str:
    if comparator is not None and (group, comparator) in RATIO_BASE_OVERRIDE:
        return RATIO_BASE_OVERRIDE[(group, comparator)]
    return RATIO_BASE.get(group, "prismq")


def is_external_peer(name: str) -> bool:
    return not name.partition("@")[0].startswith("prismq")


def is_peer(name: str, group: str) -> bool:
    base = name.partition("@")[0]
    if group in PRISMQ_PY_PEER_GROUPS and base == "prismq-py":
        return True
    return not base.startswith("prismq")


SHORT = {
    "prismq": "PRISM-Q",
    "prismq-py": "PRISM-Q Python",
    "aer-statevector": "Aer statevector",
    "aer-statevector-f32": "Aer statevector (fp32)",
    "aer-automatic": "Aer automatic",
    "aer-stabilizer": "Aer stabilizer",
    "aer-extended-stabilizer": "Aer extended stabilizer",
    "aer-mps": "Aer MPS",
    "aer-density-matrix": "Aer density matrix",
    "qsim": "qsim (fp32)",
    "quest": "QuEST",
    "quest-gpu": "QuEST GPU",
    "quest-dm-gpu": "QuEST DM GPU",
    "pennylane-lightning": "PennyLane Lightning",
    "spinoza": "Spinoza",
    "qip": "qip",
    "stim": "Stim",
    "pymatching": "PyMatching",
    "quimb-tn": "quimb TN",
    "quimb-mps": "quimb MPS",
}


def label(name: str) -> str:
    base, _, option = name.partition(":")
    return SHORT.get(base, base) + (f" ({option})" if option else "")


def shots_label(n: int) -> str:
    if n >= 1_000_000:
        return f"{n // 1_000_000}M shots"
    if n >= 1000:
        return f"{n // 1000}k shots"
    return f"{n} shot" + ("s" if n != 1 else "")


def row_label(wl: dict) -> str:
    p = wl["params"]
    fam = wl["family"].replace("_", " ")
    if wl["family"] in ("qec_surface", "qec_rep", "decode_surface", "decode_rep"):
        bits = [fam, f"d={p['d']}", f"r={p['rounds']}", f"p={p['p']:g}", shots_label(wl["shots"])]
        return " ".join(bits)
    bits = [fam, f"{wl['num_qubits']}q"]
    if "depth" in p and wl["family"] in ("rcs", "lowent", "noisy_rcs", "clifford_t"):
        bits.append(f"d{p['depth']}")
    if "t_count" in p:
        bits.append(f"T={p['t_count']}")
    if "branches" in p:
        bits.append(f"{p['branches']} branches")
    if "k" in p and wl["family"] == "sparse_walk":
        bits.append(f"k={p['k']}")
    if "layers" in p and wl["family"] in ("noisy_hea", "var_hea"):
        bits.append(f"L{p['layers']}")
    if "hamiltonian" in p:
        bits.append(str(p["hamiltonian"]))
    if "points" in p and wl["mode"] == "sweep":
        bits.append(f"{p['points']} pts")
    if "steps" in p:
        bits.append(f"{p['steps']} steps")
    if "channel" in p:
        bits.append(str(p["channel"]).replace("_", " "))
    if wl["family"] == "disjoint":
        bits.append(p.get("layout", ""))
    if p.get("measured") == "half":
        bits.append("half measured")
    if wl["mode"] in ("counts", "stats"):
        bits.append(shots_label(wl["shots"]))
    if p.get("observables"):
        bits.append(f"{p['observables']} Z + {p['observables']} ZZ")
    return " ".join(bits)


def family_order(wl: dict) -> tuple:
    p = wl["params"]
    return (
        _FAMILY_RANK.get(wl["family"], 99),
        str(p.get("hamiltonian", "")),
        str(p.get("channel", "")),
        p.get("layers", 0),
        p.get("depth", 0),
        p.get("d", 0),
        wl["num_qubits"],
        p.get("t_count", 0),
        p.get("k", 0),
        p.get("p", 0.0),
        wl["shots"],
        str(p.get("layout")),
    )


def identity(record: dict) -> tuple[str, str, str, int]:
    return (record["group"], record["workload"]["workload_id"], record["simulator"], record["threads"])


def newest(records: list[dict]) -> list[dict]:
    """One record per `identity`, the newest `run_id` winning, in file order."""
    best: dict[tuple, dict] = {}
    for r in records:
        key = identity(r)
        if key not in best or r["run_id"] >= best[key]["run_id"]:
            best[key] = r
    return [r for r in records if best[identity(r)] is r]


def load(results_dir: str) -> tuple[dict, list[dict]]:
    with open(os.path.join(results_dir, "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    records = []
    with open(os.path.join(results_dir, "observations.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(_normalize(json.loads(line)))
    kept = newest(records)
    if len(kept) < len(records):
        print(
            f"warning: {len(records) - len(kept)} records share an identity with a newer record and are ignored; "
            "`run --append --replace` moves them to superseded.jsonl",
            file=sys.stderr,
        )
    return manifest, kept


def _normalize(record: dict) -> dict:
    v = record.get("validation")
    if v and v.get("pass") is True and v.get("reference") == record["simulator"]:
        record["validation"] = {"pass": None, "role": "reference", "reason": "reference vector for this row"}
    elif (
        v
        and v.get("pass") is True
        and record["workload"]["mode"] != "qec_decode"
        and 0 < record["workload"]["shots"] < validate.MIN_SHOTS
    ):
        record["validation"] = {
            **v,
            "pass": None,
            "role": "too-few-shots",
            "reason": f"fewer than {validate.MIN_SHOTS} shots: statistics not tested",
        }
    v = record.get("validation")
    if v and v.get("pass") is None and not v.get("role"):
        v["role"] = "untested"
    if v and ("min_p_value" in v or "z_threshold" in v) and "min_detectable" not in v:
        shots = record["workload"]["shots"]
        statistical = (v.get("against_exact") or 0) - (v.get("deterministic") or 0) + (v.get("against_simulator") or 0)
        detectable = None
        if statistical and shots >= validate.MIN_SHOTS:
            fallback = shots if v.get("against_simulator") else None
            detectable = validate.min_detectable(v.get("statistics") or 0, shots, fallback)
        v["min_detectable"] = detectable
        if v.get("pass") is True and detectable is not None and detectable > validate.WEAK_DETECTABLE:
            v["role"] = "weakly-tested"
            v["reason"] = (
                f"smallest detectable shift in a marginal is {detectable:.2g}, above {validate.WEAK_DETECTABLE:g}"
            )
    sim = runners.REGISTRY.get(record["simulator"].partition(":")[0])
    if sim is not None and sim.single_threaded and record["threads"] != 1:
        record["threads_requested"] = record["threads"]
        record["threads"] = 1
    if isinstance(record.get("internal_ms"), (int, float)):
        record["first_internal_ms"] = record.pop("internal_ms")
        record["internal_ms"] = []
    if (
        record["status"] == "error"
        and record["simulator"] in ("prismq:stabilizer", "prismq:factored-stabilizer")
        and "is incompatible" in (record.get("reason") or "")
    ):
        record.update({"status": "not-applicable", "reason": "not a Clifford circuit"})
    v = record.get("validation")
    if v and "<Z" in (v.get("method") or ""):
        v["method"] = v["method"].replace("<ZZ>", "⟨ZZ⟩").replace("<Z>", "⟨Z⟩")
    return record


def validated(record: dict) -> bool:
    v = record.get("validation") or {}
    return v.get("pass") is True or v.get("role") == "reference"


def valid(record: dict) -> bool:
    """The observation ran and its output failed no check: validated, the reference, or not testable."""
    if record.get("status") != "ok" or not record.get("samples_ms"):
        return False
    v = record.get("validation") or {}
    return validated(record) or v.get("role") in ("too-few-shots", "untested")


def _write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _flat(record: dict) -> dict[str, Any]:
    wl = record["workload"]
    st = record.get("stats") or {}
    v = record.get("validation") or {}
    ph = record.get("phases") or {}
    return {
        "run_id": record["run_id"],
        "group": record["group"],
        "workload_id": wl["workload_id"],
        "family": wl["family"],
        "num_qubits": wl["num_qubits"],
        "mode": wl["mode"],
        "shots": wl["shots"],
        "sha256": wl["sha256"],
        "simulator": record["simulator"],
        "precision": record["precision"],
        "threads": record["threads"],
        "version": record.get("version"),
        "status": record["status"],
        "reason": record.get("reason"),
        "n_samples": st.get("n"),
        "median_ms": st.get("median_ms"),
        "p25_ms": st.get("p25_ms"),
        "p75_ms": st.get("p75_ms"),
        "ci95_low_ms": st.get("ci95_low_ms"),
        "ci95_high_ms": st.get("ci95_high_ms"),
        "first_ms": ph.get("first_ms"),
        "min_ms": st.get("min_ms"),
        "internal_median_ms": float(np.median(record["internal_ms"])) if record.get("internal_ms") else None,
        "build_ms": ph.get("build_ms"),
        "startup_ms": (ph.get("startup_ms") or 0) + (ph.get("import_ms") or 0) if "import_ms" in ph else None,
        "process_wall_ms": ph.get("process_wall_ms"),
        "plan_median_us": ph.get("plan_median_us"),
        "peak_rss_mb": record.get("peak_rss_mb"),
        "resolved_backend": record.get("resolved_backend"),
        "route": record.get("route"),
        "reproducible": record.get("reproducible"),
        "validation_pass": v.get("pass"),
        "tvd": v.get("tvd"),
        "max_abs_z": v.get("max_abs_z"),
        "max_abs_error": v.get("max_abs_error"),
        "min_p_value": v.get("min_p_value"),
        "min_detectable": v.get("min_detectable"),
        "validation_role": v.get("role"),
    }


def ratios(records: list[dict]) -> list[dict]:
    """Comparator median over PRISM-Q median per group, workload and thread count.

    Above 1 means PRISM-Q took less time. Each side is the newest record with its identity. The
    PRISM-Q side is automatic dispatch, or the group's `RATIO_BASE`; other PRISM-Q configurations
    are not comparators.
    """
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in newest(records):
        if r["group"] in COMPARE_GROUPS and valid(r):
            by_key[(r["group"], r["workload"]["workload_id"], r["threads"])][r["simulator"]] = r
    out = []
    for (group, wid, threads), sims in sorted(by_key.items()):
        for name, r in sorted(sims.items()):
            if not is_peer(name, group):
                continue
            base_name = ratio_base(group, name)
            if name == base_name:
                continue
            base = sims.get(base_name)
            if base is None:
                continue
            ratio = stats.ratio(r["samples_ms"], base["samples_ms"])
            out.append(
                {
                    "workload_id": wid,
                    "family": r["workload"]["family"],
                    "num_qubits": r["workload"]["num_qubits"],
                    "group": group,
                    "run_id": r["run_id"],
                    "prismq_run_id": base["run_id"],
                    "prismq_simulator": base_name,
                    "threads": threads,
                    "comparator": name,
                    "validated": validated(r) and validated(base),
                    "precision": r["precision"],
                    "prismq_median_ms": base["stats"]["median_ms"],
                    "comparator_median_ms": r["stats"]["median_ms"],
                    **(ratio or {}),
                }
            )
    return out


def dispatch(records: list[dict]) -> list[dict]:
    rows = defaultdict(list)
    for r in records:
        if r["group"] == "dispatch":
            rows[r["workload"]["workload_id"]].append(r)
    out = []
    for wid, recs in sorted(rows.items()):
        auto = next((r for r in recs if r["simulator"] == "prismq"), None)
        forced = [r for r in recs if r["simulator"].startswith("prismq:")]
        ok = [r for r in forced if valid(r)]
        best = min(ok, key=lambda r: r["stats"]["median_ms"], default=None)
        entry: dict[str, Any] = {
            "workload_id": wid,
            "family": recs[0]["workload"]["family"],
            "num_qubits": recs[0]["workload"]["num_qubits"],
            "auto_backend": auto.get("resolved_backend") if auto else None,
            "auto_route": auto.get("route") if auto else None,
            "auto_median_ms": auto["stats"].get("median_ms") if auto and valid(auto) else None,
            "plan_median_us": (auto.get("phases") or {}).get("plan_median_us") if auto else None,
            "best_forced": best["simulator"] if best else None,
            "best_forced_median_ms": best["stats"]["median_ms"] if best else None,
            "forced": {
                r["simulator"]: (
                    {"median_ms": r["stats"]["median_ms"], "backend": r.get("resolved_backend")}
                    if valid(r)
                    else {"status": r["status"] if r["status"] != "ok" else "invalid", "reason": r.get("reason")}
                )
                for r in forced
            },
        }
        if entry["auto_median_ms"] and entry["best_forced_median_ms"]:
            regret = stats.ratio(auto["samples_ms"], best["samples_ms"])
            entry["auto_over_best"] = regret
        out.append(entry)
    return out


def scaling(records: list[dict]) -> list[dict]:
    rows = defaultdict(dict)
    for r in records:
        if r["group"] == "threads" and valid_or_unvalidated(r):
            rows[(r["workload"]["workload_id"], r["simulator"])][r["threads"]] = r["stats"]["median_ms"]
    headline = {}
    for r in records:
        if r["group"] == "headline" and valid(r):
            headline[(r["workload"]["workload_id"], r["simulator"], r["threads"])] = r["stats"]["median_ms"]
    out = []
    for (wid, sim), by_threads in sorted(rows.items()):
        for (hw, hs, ht), median in headline.items():
            if hw == wid and hs == sim and ht not in by_threads:
                by_threads[ht] = median
        t1 = by_threads.get(1)
        for t, median in sorted(by_threads.items()):
            out.append(
                {
                    "workload_id": wid,
                    "simulator": sim,
                    "threads": t,
                    "median_ms": median,
                    "speedup_vs_1": t1 / median if t1 else None,
                    "efficiency": t1 / median / t if t1 else None,
                }
            )
    return out


def valid_or_unvalidated(r: dict) -> bool:
    if r.get("status") != "ok" or not r.get("samples_ms"):
        return False
    return r.get("validation") is None or valid(r)


def sampling_costs(records: list[dict]) -> list[dict]:
    """Fixed and per-shot cost from the 1-shot and largest-shot rows of each sampling circuit."""
    groups = defaultdict(dict)
    for r in records:
        if r["group"] == "sampling" and valid(r):
            wl = r["workload"]
            key = (wl["num_qubits"], wl["params"].get("measured"), r["simulator"])
            groups[key][wl["shots"]] = r["stats"]["median_ms"]
    out = []
    for (n, measured, sim), by_shots in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2])):
        shots = sorted(by_shots)
        entry = {"num_qubits": n, "measured": measured, "simulator": sim, "by_shots": by_shots}
        if len(shots) >= 2 and shots[0] == 1:
            top = shots[-1]
            entry["one_shot_ms"] = by_shots[1]
            entry["per_million_shots_ms"] = (by_shots[top] - by_shots[1]) / (top - 1) * 1e6
        out.append(entry)
    return out


def seed_spread(records: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        if r["group"] in ("seeds", "headline") and valid(r):
            wl = r["workload"]
            if "seed" not in wl["params"] or wl["num_qubits"] != 20:
                continue
            if wl["family"] == "rcs" and wl["params"].get("depth") != 10:
                continue
            groups[(wl["family"], r["simulator"])].append(r)
    out = []
    for (family, sim), recs in sorted(groups.items()):
        if len(recs) < 2:
            continue
        medians = [x["stats"]["median_ms"] for x in recs]
        within = [x["stats"].get("iqr_rel") for x in recs if x["stats"].get("iqr_rel") is not None]
        out.append(
            {
                "family": family,
                "simulator": sim,
                "seeds": len(recs),
                "medians_ms": medians,
                "across_seed_rel_range": (max(medians) - min(medians)) / float(np.median(medians)),
                "within_seed_rel_iqr_median": float(np.median(within)) if within else None,
            }
        )
    return out


def write(results_dir: str) -> dict[str, Any]:
    manifest, records = load(results_dir)
    samples = []
    for r in records:
        base = _flat(r)
        for i, value in enumerate(r.get("samples_ms") or []):
            samples.append({**base, "phase": "warm", "iteration": i, "value_ms": value})
        first = (r.get("phases") or {}).get("first_ms")
        if first is not None:
            samples.append({**base, "phase": "cold", "iteration": 0, "value_ms": first})
    sample_fields = [
        "run_id",
        "group",
        "workload_id",
        "family",
        "num_qubits",
        "mode",
        "shots",
        "simulator",
        "precision",
        "threads",
        "phase",
        "iteration",
        "value_ms",
    ]
    _write_csv(os.path.join(results_dir, "samples.csv"), samples, sample_fields)
    flat = [_flat(r) for r in records]
    _write_csv(os.path.join(results_dir, "summary.csv"), flat, list(flat[0].keys()) if flat else [])

    status_counts: dict[str, int] = defaultdict(int)
    for r in records:
        status_counts[r["status"]] += 1
    validation_failures = [
        {"workload_id": r["workload"]["workload_id"], "simulator": r["simulator"], "validation": r["validation"]}
        for r in records
        if (r.get("validation") or {}).get("pass") is False and (r.get("validation") or {}).get("pass_required", True)
    ]
    derived = {
        "run_id": manifest["run_id"],
        "profile": manifest["profile"],
        "observations": len(records),
        "status_counts": dict(status_counts),
        "validation_failures": validation_failures,
        "ratios": ratios(records),
        "dispatch": dispatch(records),
        "scaling": scaling(records),
        "sampling": sampling_costs(records),
        "seeds": seed_spread(records),
    }
    with open(os.path.join(results_dir, "derived.json"), "w", encoding="utf-8") as handle:
        json.dump(derived, handle, indent=2)
    print(f"aggregated {len(records)} observations into {results_dir}: {dict(status_counts)}")
    return derived
