#!/usr/bin/env python3
"""Architectural guardrails for PRISM-Q.

Checks four zero-runtime-cost invariants:
  1. dag: no upward `crate::` references across the internal `src/` layer DAG.
  2. layout: non-test Rust files in `src/` and `bindings/python/src/` stay within
     1,500 lines (`mod.rs` files within 600 lines) or do not grow past their
     recorded count in `scripts/pre_pr_layout_baseline.txt`.
  3. bench-internal: no new `pub` items gated on `feature = "bench-internal"`
     outside `src/lib.rs` beyond `scripts/pre_pr_bench_internal_baseline.txt`.
  4. backend-hygiene: every `pub mod <name>;` in `src/backend/mod.rs` implements
     the `Backend` trait.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from collections import Counter

FILE_LINE_BUDGET = 1500
MOD_LINE_BUDGET = 600

# Strict internal module layer order (lower layers must never import higher layers).
LAYER_RANK: dict[str, int] = {
    "error": 0,
    "limits": 0,
    "metadata": 0,
    "pauli": 0,
    "observable": 0,
    "parity": 0,
    "hash": 0,
    "linalg": 0,
    "platform": 0,
    "rng": 0,
    "env_knobs": 0,
    "threading": 0,
    "gates": 1,
    "circuit": 2,
    "circuits": 2,
    "gpu": 3,
    "distributed": 3,
    "pulse": 3,
    "backend": 4,
    "engines": 5,
    "sim": 6,
    "qec": 7,
}

# Explicit grandfathered upward edges: (relative path, target top module, line substring).
DAG_ALLOWLIST: set[tuple[str, str, str]] = {
    ("src/circuit/mod.rs", "sim", "pub use crate::sim::prepared::PreparedCircuit;"),
}

CRATE_REF_RE = re.compile(r"\bcrate::([a-z_][a-z0-9_]*)\b")
PUB_MOD_RE = re.compile(r"^\s*pub\s+mod\s+([a-z_][a-z0-9_]*)\s*;")
PUB_ITEM_RE = re.compile(
    r"^\s*pub\s+(?!\()((?:unsafe|async|const|extern)\s+)*"
    r"(fn|struct|enum|trait|type|const|static|mod|use|union)\b"
)


def is_test_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    return (
        name == "tests.rs"
        or name.endswith("_tests.rs")
        or "tests" in parts[:-1]
        or name == "test_support.rs"
    )


def strip_block_comments_and_strings(line: str) -> str:
    # Remove line comments; sufficient for import/module scanning.
    idx = line.find("//")
    if idx != -1:
        line = line[:idx]
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', line)


def check_dag(root: pathlib.Path, files: list[str] | None = None) -> list[str]:
    errors: list[str] = []
    if files is not None:
        candidates = [
            root / f
            for f in files
            if f.startswith("src/") and f.endswith(".rs") and (root / f).is_file()
        ]
    else:
        candidates = sorted((root / "src").rglob("*.rs"))

    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if is_test_path(rel):
            continue
        sub = path.relative_to(root / "src")
        top = sub.parts[0].removesuffix(".rs")
        if top not in LAYER_RANK:
            continue
        src_rank = LAYER_RANK[top]

        in_test_section = False
        for lineno, raw in enumerate(
            path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
        ):
            stripped = raw.strip()
            if stripped.startswith("#[cfg(test)]") or stripped.startswith(
                "#[cfg(any(kani, test))]"
            ):
                in_test_section = True
            if in_test_section:
                continue
            code = strip_block_comments_and_strings(raw)
            if not code.strip():
                continue
            for match in CRATE_REF_RE.finditer(code):
                target = match.group(1)
                if target not in LAYER_RANK:
                    continue
                if LAYER_RANK[target] > src_rank:
                    if any(
                        rel == a_rel and target == a_tgt and a_sub in stripped
                        for a_rel, a_tgt, a_sub in DAG_ALLOWLIST
                    ):
                        continue
                    errors.append(
                        f"{rel}:{lineno}: upward DAG import `{top}` (L{src_rank}) -> "
                        f"`{target}` (L{LAYER_RANK[target]}): {stripped[:90]}"
                    )
    return errors


def load_count_baseline(path: pathlib.Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not path.is_file():
        return counts
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            counts[parts[1].strip()] = int(parts[0])
    return counts


def layout_budget_for(rel: str) -> int:
    return MOD_LINE_BUDGET if rel.endswith("/mod.rs") else FILE_LINE_BUDGET


def scan_layout_over_budget(root: pathlib.Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for base in ("src", "bindings/python/src"):
        base_dir = root / base
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            if is_test_path(rel):
                continue
            lines = len(path.read_text(encoding="utf-8", errors="ignore").splitlines())
            if lines > layout_budget_for(rel):
                result[rel] = lines
    return result


def check_layout(root: pathlib.Path, files: list[str] | None = None) -> list[str]:
    baseline = load_count_baseline(root / "scripts/pre_pr_layout_baseline.txt")
    errors: list[str] = []

    if files is not None:
        candidates = [
            root / f
            for f in files
            if (f.startswith("src/") or f.startswith("bindings/python/src/"))
            and f.endswith(".rs")
            and (root / f).is_file()
        ]
    else:
        candidates = []
        for base in ("src", "bindings/python/src"):
            base_dir = root / base
            if base_dir.is_dir():
                candidates.extend(sorted(base_dir.rglob("*.rs")))

    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if is_test_path(rel):
            continue
        budget = layout_budget_for(rel)
        lines = len(path.read_text(encoding="utf-8", errors="ignore").splitlines())
        if lines <= budget:
            continue
        base = baseline.get(rel)
        kind = "mod.rs" if rel.endswith("/mod.rs") else "source file"
        if base is None:
            errors.append(
                f"{rel}: {lines} lines, over the {budget}-line {kind} budget; "
                "split it along its seams"
            )
        elif lines > base:
            errors.append(
                f"{rel}: grew from {base} to {lines} lines (budget {budget}); "
                "do not grow files over the layout baseline"
            )
    return errors


def count_bench_internal_pub(path: pathlib.Path) -> int:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    count = 0
    for i, line in enumerate(lines):
        if 'feature = "bench-internal"' not in line:
            continue
        # Scan forward through adjacent attributes until the item header.
        for j in range(i + 1, min(i + 8, len(lines))):
            nxt = lines[j].strip()
            if not nxt or nxt.startswith("#[") or nxt.startswith("//"):
                continue
            if PUB_ITEM_RE.match(lines[j]):
                count += 1
            break
    return count


def scan_bench_internal_pub(root: pathlib.Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted((root / "src").rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        if rel == "src/lib.rs" or is_test_path(rel):
            continue
        n = count_bench_internal_pub(path)
        if n > 0:
            counts[rel] = n
    return counts


def check_bench_internal(root: pathlib.Path, files: list[str] | None = None) -> list[str]:
    baseline = load_count_baseline(root / "scripts/pre_pr_bench_internal_baseline.txt")
    errors: list[str] = []

    if files is not None:
        candidates = [
            root / f
            for f in files
            if f.startswith("src/")
            and f.endswith(".rs")
            and f != "src/lib.rs"
            and (root / f).is_file()
        ]
    else:
        candidates = [
            p
            for p in sorted((root / "src").rglob("*.rs"))
            if p.relative_to(root).as_posix() != "src/lib.rs"
        ]

    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if is_test_path(rel):
            continue
        count = count_bench_internal_pub(path)
        allowed = baseline.get(rel, 0)
        if count > allowed:
            errors.append(
                f"{rel}: {count} `bench-internal` pub item(s) outside `crate::__bench` "
                f"(baseline {allowed}); keep benchmark hooks `pub(crate)` and re-export "
                "from `src/lib.rs::__bench`"
            )
    return errors


def check_backend_hygiene(root: pathlib.Path) -> list[str]:
    backend_mod = root / "src/backend/mod.rs"
    if not backend_mod.is_file():
        return []
    errors: list[str] = []
    for lineno, raw in enumerate(
        backend_mod.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
    ):
        match = PUB_MOD_RE.match(raw)
        if not match:
            continue
        name = match.group(1)
        mod_dir = root / "src/backend" / name
        mod_file = root / "src/backend" / f"{name}.rs"
        sources: list[pathlib.Path] = []
        if mod_dir.is_dir():
            sources = [
                p
                for p in mod_dir.rglob("*.rs")
                if not is_test_path(p.relative_to(root).as_posix())
            ]
        elif mod_file.is_file():
            sources = [mod_file]
        has_impl = any(
            re.search(r"\bimpl\b[^{]*\bBackend\s+for\b", p.read_text(encoding="utf-8", errors="ignore"))
            for p in sources
        )
        if not has_impl:
            errors.append(
                f"src/backend/mod.rs:{lineno}: `pub mod {name};` has no `impl Backend for ...`; "
                "implement `Backend` or make the module `pub(crate)`"
            )
    return errors


def write_baselines(root: pathlib.Path) -> None:
    layout = scan_layout_over_budget(root)
    layout_path = root / "scripts/pre_pr_layout_baseline.txt"
    layout_header = [
        "# Non-test source files already over the layout budget (1,500 lines; 600 lines for",
        "# mod.rs) across src/ and bindings/python/src/, with their line counts when recorded.",
        "# scripts/arch_audit.py fails when a listed file grows or an unlisted file crosses",
        "# the budget. Lower a count, or drop a line, when a split shrinks the file.",
    ]
    layout_lines = layout_header + [
        f"{count} {rel}" for rel, count in sorted(layout.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    layout_path.write_text("\n".join(layout_lines) + "\n", encoding="utf-8")

    bi = scan_bench_internal_pub(root)
    bi_path = root / "scripts/pre_pr_bench_internal_baseline.txt"
    bi_header = [
        "# Existing `#[cfg(... feature = \"bench-internal\" ...)] pub` items outside",
        "# `src/lib.rs::__bench`, counted per file. New benchmark hooks must stay",
        "# `pub(crate)` and re-export through `src/lib.rs::__bench`. Lower or remove",
        "# a line as sites are consolidated.",
    ]
    bi_lines = bi_header + [
        f"{count} {rel}" for rel, count in sorted(bi.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    bi_path.write_text("\n".join(bi_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(layout)} layout entries and {len(bi)} bench-internal entries.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PRISM-Q architectural guardrails")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument(
        "--check",
        action="append",
        choices=["dag", "layout", "bench-internal", "backend-hygiene"],
        help="Checks to run (default: all)",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Optional list of repo-relative files to scope dag/layout/bench-internal checks",
    )
    parser.add_argument(
        "--write-baselines",
        action="store_true",
        help="Regenerate layout and bench-internal baseline files from the current tree",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.write_baselines:
        write_baselines(root)
        return 0

    checks = args.check or ["dag", "layout", "bench-internal", "backend-hygiene"]
    all_errors: list[str] = []
    counts: Counter[str] = Counter()

    for chk in checks:
        if chk == "dag":
            errs = check_dag(root, args.files)
        elif chk == "layout":
            errs = check_layout(root, args.files)
        elif chk == "bench-internal":
            errs = check_bench_internal(root, args.files)
        elif chk == "backend-hygiene":
            errs = check_backend_hygiene(root)
        else:
            errs = []
        counts[chk] = len(errs)
        all_errors.extend(errs)

    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
