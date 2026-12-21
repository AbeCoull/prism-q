"""Machine-readable JSON and human-readable Markdown correctness report generation."""

from __future__ import annotations

import datetime
import json
import pathlib
from collections import defaultdict
from typing import Any

import numpy as np


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _fmt_err(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val == 0.0:
        return "0"
    return f"{val:.3e}"


def summarize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute aggregated statistics, coverage matrices, and error quantiles from real results."""
    results: list[dict[str, Any]] = payload.get("results", [])
    counts: dict[str, int] = defaultdict(int)
    exact_errors: list[float] = []
    certified_approx_errors: list[float] = []
    heuristic_approx_errors: list[float] = []
    stat_errors: list[float] = []

    by_backend_ref_cls: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_terminal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gates_covered: set[str] = set()
    unique_cases: set[str] = set()

    for r in results:
        status = r["status"]
        counts[status] += 1
        unique_cases.add(r["case_id"])
        ec = r.get("exactness_class", "exact")
        by_backend_ref_cls[(r["backend"], r["reference"], ec)].append(r)
        by_terminal[r["terminal"]].append(r)
        by_family[r["family"]].append(r)
        for g in r.get("gates_used", []):
            gates_covered.add(g)

        err = r.get("primary_error")
        if status == "PASS" and err is not None and np.isfinite(err):
            if ec == "exact":
                exact_errors.append(float(err))
            elif ec == "certified_approximate":
                certified_approx_errors.append(float(err))
            elif ec == "heuristic_approximate":
                heuristic_approx_errors.append(float(err))
            elif ec == "statistical":
                stat_errors.append(float(err))

    backend_matrix: list[dict[str, Any]] = []
    for (backend, ref, ec), rows in sorted(by_backend_ref_cls.items()):
        passed = sum(1 for x in rows if x["status"] == "PASS")
        failed = sum(1 for x in rows if x["status"] == "FAIL")
        skipped = sum(1 for x in rows if x["status"] == "SKIPPED")
        unsupported = sum(1 for x in rows if x["status"] == "UNSUPPORTED")
        inconclusive = sum(1 for x in rows if x["status"] == "INCONCLUSIVE")
        errs = [
            float(x["primary_error"])
            for x in rows
            if x["status"] == "PASS" and x.get("primary_error") is not None and np.isfinite(x["primary_error"])
        ]
        if failed > 0:
            row_status = "FAIL"
        elif inconclusive > 0:
            row_status = "INCONCLUSIVE"
        elif passed > 0:
            row_status = "PASS"
        elif skipped > 0:
            row_status = "SKIPPED"
        else:
            row_status = "UNSUPPORTED"
        backend_matrix.append(
            {
                "backend": backend,
                "reference": ref,
                "exactness_class": ec,
                "cases": len(rows),
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
                "unsupported": unsupported,
                "inconclusive": inconclusive,
                "error_quantiles": _quantiles(errs),
                "status": row_status,
            }
        )

    terminal_matrix: list[dict[str, Any]] = []
    for term, rows in sorted(by_terminal.items()):
        terminal_matrix.append(
            {
                "terminal": term,
                "cases": len(rows),
                "passed": sum(1 for x in rows if x["status"] == "PASS"),
                "failed": sum(1 for x in rows if x["status"] == "FAIL"),
                "skipped": sum(1 for x in rows if x["status"] == "SKIPPED"),
                "unsupported": sum(1 for x in rows if x["status"] == "UNSUPPORTED"),
                "inconclusive": sum(1 for x in rows if x["status"] == "INCONCLUSIVE"),
            }
        )

    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": payload.get("profile", "unknown"),
        "seed": payload.get("seed", 42),
        "shard": payload.get("shard", "1/1"),
        "alpha": payload.get("alpha", 1e-4),
        "environment": payload.get("environment", {}),
        "kani_formal_verification": payload.get("kani_formal_verification", {}),
        "totals": {
            "unique_cases": len(unique_cases),
            "comparisons": len(results),
            "passed": counts["PASS"],
            "failed": counts["FAIL"],
            "skipped": counts["SKIPPED"],
            "unsupported": counts["UNSUPPORTED"],
            "inconclusive": counts["INCONCLUSIVE"],
        },
        "error_summary": {
            "exact": _quantiles(exact_errors),
            "certified_approximate": _quantiles(certified_approx_errors),
            "heuristic_approximate": _quantiles(heuristic_approx_errors),
            "statistical": _quantiles(stat_errors),
        },
        "backend_matrix": backend_matrix,
        "terminal_matrix": terminal_matrix,
        "families_covered": sorted(by_family.keys()),
        "gates_covered": sorted(gates_covered),
        "failure_artifacts": payload.get("failure_artifacts", []),
        "failures": [r for r in results if r["status"] == "FAIL"],
        "skipped_cases": [
            {"case_id": r["case_id"], "backend": r["backend"], "reason": r["reason"]}
            for r in results
            if r["status"] == "SKIPPED"
        ],
        "unsupported_cases": [
            {"case_id": r["case_id"], "backend": r["backend"], "reason": r["reason"]}
            for r in results
            if r["status"] == "UNSUPPORTED"
        ],
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean, honest Markdown correctness report populated strictly from real results."""
    env = summary.get("environment", {})
    totals = summary["totals"]
    kani = summary.get("kani_formal_verification", {})
    err_exact = summary["error_summary"]["exact"]
    err_cert = summary["error_summary"]["certified_approximate"]
    err_heur = summary["error_summary"]["heuristic_approximate"]
    err_stat = summary["error_summary"]["statistical"]
    commit_str = str(env.get("git_commit", "unknown"))
    if env.get("git_dirty"):
        commit_str += " (dirty working tree)"

    lines: list[str] = [
        "# Correctness and Verification",
        "",
        "This page publishes project validation evidence generated directly from the PRISM-Q",
        "formal verification inventory and differential validation suite (without external",
        "simulator dependencies). Numbers on this page come strictly from actual validation",
        "artifacts; no third party certification is implied.",
        "",
        "## Run Metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| PRISM-Q wheel version | `{env.get('prism_q_version', 'unknown')}` |",
        f"| Git commit | `{commit_str}` |",
        f"| Validation date (UTC) | `{summary['generated_utc']}` |",
        f"| Profile and shard | `{summary['profile']}` (`{summary['shard']}`, seed `{summary['seed']}`) |",
        f"| Host OS and CPU | `{env.get('os', 'unknown')}` / `{env.get('processor', 'unknown')}` ({env.get('cpu_count', '?')} cores) |",
        f"| Runtime dependencies | Python `{env.get('python_version', '?')}`, NumPy `{env.get('numpy_version', '?')}` |",
        f"| Runtime GPU detected | `{'yes' if env.get('gpu_available') else 'no'}` |",
        "",
        "## Validation Summary",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Unique cases | {totals['unique_cases']} |",
        f"| Total comparisons | {totals['comparisons']} |",
        f"| Passed | {totals['passed']} |",
        f"| Failed | {totals['failed']} |",
        f"| Skipped (unavailable hardware) | {totals['skipped']} |",
        f"| Unsupported (documented backend boundary) | {totals['unsupported']} |",
        f"| Inconclusive (underpowered statistical test) | {totals['inconclusive']} |",
        "",
        "## Numerical Error Distribution",
        "",
        "| Exactness class | Median | P95 | P99 | Maximum |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Exact | `{_fmt_err(err_exact['median'])}` | `{_fmt_err(err_exact['p95'])}` | `{_fmt_err(err_exact['p99'])}` | `{_fmt_err(err_exact['max'])}` |",
        f"| Certified approximate | `{_fmt_err(err_cert['median'])}` | `{_fmt_err(err_cert['p95'])}` | `{_fmt_err(err_cert['p99'])}` | `{_fmt_err(err_cert['max'])}` |",
        f"| Heuristic approximate | `{_fmt_err(err_heur['median'])}` | `{_fmt_err(err_heur['p95'])}` | `{_fmt_err(err_heur['p99'])}` | `{_fmt_err(err_heur['max'])}` |",
        f"| Statistical (empirical TVD or LER diff) | `{_fmt_err(err_stat['median'])}` | `{_fmt_err(err_stat['p95'])}` | `{_fmt_err(err_stat['p99'])}` | `{_fmt_err(err_stat['max'])}` |",
        "",
        "## Pillar 1: Formal Verification (Kani)",
        "",
        f"PRISM-Q maintains {kani.get('total_harnesses', 0)} `#[kani::proof]` harnesses",
        f"across {kani.get('unique_files', 0)} source files, checked by `scripts/kani.sh --check`",
        "and executed on Linux x86_64 and ARM64 CI runners in `.github/workflows/ci.yml`.",
        "",
        "| Module | Harnesses |",
        "| --- | ---: |",
    ]
    for mod, cnt in sorted(kani.get("by_module", {}).items()):
        lines.append(f"| `{mod}` | {cnt} |")

    lines.extend(
        [
            "",
            "## Pillar 2: Backend and Reference Coverage Matrix",
            "",
            "| Backend | Reference | Class | Cases | Passed | Failed | Skipped | Unsupported | Inconclusive | Max error | Status |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in summary["backend_matrix"]:
        lines.append(
            f"| `{row['backend']}` | `{row['reference']}` | `{row['exactness_class']}` | "
            f"{row['cases']} | {row['passed']} | {row['failed']} | {row['skipped']} | "
            f"{row['unsupported']} | {row['inconclusive']} | `{_fmt_err(row['error_quantiles']['max'])}` | "
            f"{row['status']} |"
        )

    lines.extend(
        [
            "",
            "## Terminal Coverage",
            "",
            "| Terminal | Cases | Passed | Failed | Skipped | Unsupported | Inconclusive |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["terminal_matrix"]:
        lines.append(
            f"| `{row['terminal']}` | {row['cases']} | {row['passed']} | {row['failed']} | "
            f"{row['skipped']} | {row['unsupported']} | {row['inconclusive']} |"
        )

    lines.extend(
        [
            "",
            "## Circuit Families and Gate Coverage",
            "",
            f"- Families covered ({len(summary['families_covered'])}): "
            + ", ".join(f"`{f}`" for f in summary["families_covered"]),
            f"- Operations covered ({len(summary['gates_covered'])}): "
            + ", ".join(f"`{g}`" for g in summary["gates_covered"]),
            "",
            "## Statistical Methodology",
            "",
            f"- Stochastic checks enforce Holm-Bonferroni family-wise error control at `alpha = {summary['alpha']:.1e}` (split evenly between per-outcome exact binomial tests and a pooled multinomial G-test).",
            "- Exact binomial tail p-values are computed in log space alongside greedy multi-bin pooling for outcomes with low expected counts (`E < 5`).",
            "- Any shot observed on a zero probability outcome (`p <= 1e-12`) fails deterministically.",
            "- Tests with insufficient shot counts to meet the minimum detectable effect ceiling (`MDE <= 0.08` at 80% power) are reported as `INCONCLUSIVE` rather than passed or silently rerun.",
            "",
            "## Known Limitations and Unverified Hardware",
            "",
        ]
    )

    if summary["skipped_cases"]:
        for sk in summary["skipped_cases"]:
            lines.append(f"- `{sk['case_id']}` (`{sk['backend']}`): {sk['reason']}")
    else:
        lines.append("- No hardware targets were skipped in this run.")

    if summary.get("unsupported_cases"):
        for un in summary["unsupported_cases"]:
            lines.append(f"- Unsupported boundary `{un['case_id']}` (`{un['backend']}`): {un['reason']}")

    lines.extend(
        [
            "- Kani proofs verify bounded discrete invariants and SIMD or index safety on Linux x86_64 and ARM64 CI; continuous floating-point transcendentals and SVD factorizations are validated empirically rather than via CBMC.",
            "- Unbounded mathematical proofs over all qubit counts (`forall n`) remain a follow-up track (for example via Aeneas and Lean 4 on an extracted safe discrete core).",
            "",
            "## Reproduction Commands",
            "",
            "```bash",
            f"python scripts/validate.py --profile {summary['profile']} --seed {summary['seed']}",
            "python scripts/validate.py --profile standard --seed 42 --report",
            "cargo nextest run --features parallel --test integration -E 'test(/^textbook_oracle_validation::/)'",
            "bash scripts/kani.sh --check",
            "```",
            "",
        ]
    )

    if summary["failures"]:
        lines.extend(["## Recorded Failures", ""])
        for f in summary["failures"]:
            lines.append(f"- `{f['case_id']}` (`{f['backend']}` / `{f['terminal']}`): {f['reason']}")
        lines.append("")

    return "\n".join(lines)


def write_reports(
    payload: dict[str, Any],
    *,
    json_path: pathlib.Path,
    markdown_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Write machine-readable summary JSON and optional Markdown report."""
    summary = summarize_payload(payload)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary
