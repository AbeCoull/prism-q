#!/usr/bin/env python3
"""PRISM-Q correctness validation CLI (zero external simulator dependencies).

Examples:
  python scripts/validate.py --profile smoke
  python scripts/validate.py --profile standard --report
  python scripts/validate.py --profile extended --cases 10000 --shard 1/4
  python scripts/validate.py --backend mps --seed 12345
  python scripts/validate.py --replay validation_results/failures/failure_foo.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.minimizer import replay_failure_artifact  # noqa: E402
from validation.profiles import PROFILES, parse_shard, run_validation  # noqa: E402
from validation.report import summarize_payload, write_reports  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PRISM-Q's differential, statistical, metamorphic, and dispatch validation framework."
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="smoke",
        help="Validation execution tier (default: smoke).",
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=None,
        help="Override number of randomized corpus cases (must be > 0).",
    )
    parser.add_argument(
        "--backend",
        action="append",
        default=None,
        help="Filter to one or more backends (repeatable).",
    )
    parser.add_argument(
        "--family",
        action="append",
        default=None,
        help="Filter to one or more circuit families (repeatable).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master deterministic seed (default: 42).",
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        help="Deterministic shard specifier 'i/N' (1-based) for parallel CI execution.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Holm-Bonferroni family-wise significance level in (0, 1) (default: 1e-4).",
    )
    parser.add_argument(
        "--no-minimize",
        action="store_true",
        help="Disable automatic circuit minimization on failures.",
    )
    parser.add_argument(
        "--rust-parity",
        action="store_true",
        help="Also run Rust textbook-oracle integration checks via cargo nextest.",
    )
    parser.add_argument(
        "--replay",
        type=pathlib.Path,
        default=None,
        help="Replay a saved failure artifact JSON file and exit.",
    )
    parser.add_argument(
        "--replay-original",
        action="store_true",
        help="With --replay, run the original unminimized circuit instead of reduced_case.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=REPO_ROOT / "validation_results" / "latest.json",
        help="Path for machine-readable raw validation output JSON.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Write public correctness report to docs/correctness/index.md and docs/correctness/report.json.",
    )
    parser.add_argument(
        "--allow-partial-report",
        action="store_true",
        help="Allow --report even when filtered by --shard, --backend, or --family.",
    )
    parser.add_argument(
        "--report-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "docs" / "correctness",
        help="Destination directory for --report outputs (default: docs/correctness).",
    )
    args = parser.parse_args(argv)

    if args.cases is not None and args.cases <= 0:
        parser.error("--cases must be a positive integer")
    if args.alpha is not None and not (0.0 < args.alpha < 1.0):
        parser.error("--alpha must lie strictly in (0, 1)")
    if args.shard is not None:
        try:
            parse_shard(args.shard)
        except ValueError as exc:
            parser.error(str(exc))
    if args.replay is not None and not args.replay.is_file():
        parser.error(f"--replay file does not exist: {args.replay}")
    if args.report and not args.allow_partial_report and (args.shard or args.backend or args.family):
        parser.error(
            "--report refuses to overwrite published docs from a filtered/sharded run "
            "(pass --allow-partial-report to override)"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.replay is not None:
        try:
            res, digests = replay_failure_artifact(
                args.replay,
                use_reduced=not args.replay_original,
                alpha_override=args.alpha,
            )
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            print(f"error: failed to load replay artifact {args.replay}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"result": res.to_dict(), "digests": digests}, indent=2))
        return 0 if res.status == "PASS" else 1

    alpha = 1e-4 if args.alpha is None else args.alpha
    payload = run_validation(
        profile_name=args.profile,
        seed=args.seed,
        cases_override=args.cases,
        backends=args.backend,
        families=args.family,
        shard=args.shard,
        minimize=not args.no_minimize,
        include_rust_parity=True if args.rust_parity else None,
        alpha=alpha,
        failure_dir=args.output.parent / "failures",
        repo_root=REPO_ROOT,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary = summarize_payload(payload)
    totals = summary["totals"]
    if totals["comparisons"] == 0:
        print(
            "error: validation matched 0 cases (check --backend / --family filters)",
            file=sys.stderr,
        )
        return 2

    if args.report:
        if summary["failures"] and not args.allow_partial_report:
            print(
                "warning: skipping --report overwrite because failures were recorded "
                "(inspect failure artifacts or pass --allow-partial-report)",
                file=sys.stderr,
            )
        else:
            write_reports(
                payload,
                json_path=args.report_dir / "report.json",
                markdown_path=args.report_dir / "index.md",
            )

    kani = summary["kani_formal_verification"]
    print(
        f"PRISM-Q validation [{summary['profile']} shard={summary['shard']} seed={summary['seed']}]: "
        f"PASS={totals['passed']} FAIL={totals['failed']} SKIP={totals['skipped']} "
        f"UNSUP={totals['unsupported']} INCONC={totals['inconclusive']} "
        f"(Kani harnesses: {kani.get('total_harnesses', 0)})"
    )
    if summary["failures"]:
        print("Failures:")
        for fail in summary["failures"][:20]:
            print(f"  - {fail['case_id']} [{fail['backend']}/{fail['terminal']}]: {fail['reason']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
