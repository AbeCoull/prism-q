#!/usr/bin/env python3
"""Architectural guardrails for PRISM-Q.

Enforces six repository-wide structural invariants without checked-in baseline
files (layout ratchets compare against a git base ref such as `origin/main`):
  1. Strict internal module DAG across `src/` layers (no upward imports).
  2. Layout budget: new non-test `.rs` and `.cu` files stay <= 1,500 lines
     (<= 600 for `mod.rs`), and existing files already over budget in the base
     ref must not grow.
  3. Benchmark hook boundary: zero `#[cfg(... feature = "bench-internal" ...)] pub`
     items outside `src/lib.rs`.
  4. Backend hygiene: every `pub mod <name>;` in `src/backend/mod.rs` must
     implement the `Backend` trait.
  5. Engine hygiene: every `pub mod <name>;` in `src/engines/mod.rs` must be
     promoted in `docs/architecture/public-api.txt`; Stage 1 engines stay
     `pub(crate) mod`.
  6. Shift width safety: no `checked_shl(... as u32)` or `<< (... as u32)` shift
     truncation in non-test `src/` code (use `crate::limits::checked_pow2` or
     `u32::try_from`).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
from collections import Counter

FILE_LINE_BUDGET = 1500
MOD_LINE_BUDGET = 600

# Strict internal module layer order (lower layers must never import higher layers).
LAYER_RANK: dict[str, int] = {
    "error": 0,
    "graphs": 0,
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
    "optimization": 7,
}

# Explicit grandfathered upward edges: (relative path, target top module, line substring).
DAG_ALLOWLIST: set[tuple[str, str, str]] = set()

CRATE_REF_RE = re.compile(r"\bcrate::([a-z_][a-z0-9_]*)\b")
PUB_MOD_RE = re.compile(r"^\s*pub\s+mod\s+([a-z_][a-z0-9_]*)\s*;")
PUB_ITEM_RE = re.compile(
    r"^\s*pub\s+(?!\()((?:unsafe|async|const|extern)\s+)*"
    r"(fn|struct|enum|trait|type|const|static|mod|use|union)\b"
)


SHIFT_TRUNCATION_RE = re.compile(
    r"\bchecked_shl\s*\([^)]*\bas\s+u32\b|<<\s*\([^)]*\bas\s+u32\b"
)


def is_test_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    return (
        name == "tests.rs"
        or name == "proofs.rs"
        or name.endswith("_tests.rs")
        or name.endswith("_proofs.rs")
        or name == "test_support.rs"
        or "tests" in parts[:-1]
    )


def strip_cfg_test_tail(lines: list[str]) -> list[tuple[int, str]]:
    """Return `(lineno, line)` pairs for non-test production code only.

    Drops `#[cfg(test)]` items (including `mod tests { ... }` blocks and single
    items) and strips `//` line comments so doc-comment links are not treated as
    code imports.
    """
    out: list[tuple[int, str]] = []
    skip_cfg_test = False
    brace_depth = 0
    in_skipped_block = False

    for lineno, raw in enumerate(lines, start=1):
        code = raw.split("//", 1)[0]
        stripped = code.strip()

        if in_skipped_block:
            brace_depth += code.count("{") - code.count("}")
            if brace_depth <= 0:
                in_skipped_block = False
                brace_depth = 0
            continue

        if skip_cfg_test:
            if not stripped or stripped.startswith("#["):
                continue
            if "{" in code:
                brace_depth = code.count("{") - code.count("}")
                if brace_depth > 0:
                    in_skipped_block = True
                skip_cfg_test = False
                continue
            if ";" in code:
                skip_cfg_test = False
            continue

        if re.match(r"^#\[cfg\([^)]*\btest\b[^)]*\)\]", stripped):
            if "{" in code:
                brace_depth = code.count("{") - code.count("}")
                if brace_depth > 0:
                    in_skipped_block = True
            elif ";" not in code:
                skip_cfg_test = True
            continue

        out.append((lineno, code))
    return out


def top_module_of(rel_posix: str) -> str | None:
    parts = rel_posix.split("/")
    if len(parts) < 2 or parts[0] != "src":
        return None
    if len(parts) == 2:
        name = parts[1]
        if name in ("lib.rs", "main.rs"):
            return None
        return name[:-3] if name.endswith(".rs") else name
    return parts[1]


def check_dag(root: pathlib.Path, files: list[str] | None = None) -> list[str]:
    errors: list[str] = []
    if files is not None:
        candidates = [root / f for f in files if f.startswith("src/") and f.endswith(".rs") and (root / f).is_file()]
    else:
        candidates = sorted((root / "src").rglob("*.rs"))

    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if is_test_path(rel):
            continue
        src_mod = top_module_of(rel)
        if src_mod is None or src_mod not in LAYER_RANK:
            continue
        src_rank = LAYER_RANK[src_mod]
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, code in strip_cfg_test_tail(text.splitlines()):
            for match in CRATE_REF_RE.finditer(code):
                dst_mod = match.group(1)
                if dst_mod not in LAYER_RANK:
                    continue
                dst_rank = LAYER_RANK[dst_mod]
                if dst_rank > src_rank:
                    if any(
                        allow_rel == rel and allow_dst == dst_mod and substr in code
                        for allow_rel, allow_dst, substr in DAG_ALLOWLIST
                    ):
                        continue
                    errors.append(
                        f"{rel}:{lineno}: upward layer import `{src_mod}` (L{src_rank}) -> "
                        f"`{dst_mod}` (L{dst_rank}): `{code.strip()}`"
                    )
    return errors


def _git(root: pathlib.Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=False,
    )


def resolve_base_ref(root: pathlib.Path, base: str | None) -> str | None:
    """Resolve a git commit SHA to compare ratchets against, or None if unavailable."""
    if _git(root, "rev-parse", "--git-dir").returncode != 0:
        return None

    if base:
        mb = _git(root, "merge-base", base, "HEAD")
        if mb.returncode == 0 and mb.stdout.strip():
            return mb.stdout.decode().strip()
        rev = _git(root, "rev-parse", "--verify", f"{base}^{{commit}}")
        if rev.returncode == 0 and rev.stdout.strip():
            return rev.stdout.decode().strip()
        return None

    head = _git(root, "rev-parse", "--verify", "HEAD")
    if head.returncode != 0:
        return None
    head_sha = head.stdout.decode().strip()

    origin_main = _git(root, "rev-parse", "--verify", "origin/main^{commit}")
    if origin_main.returncode == 0:
        om_sha = origin_main.stdout.decode().strip()
        if om_sha != head_sha:
            mb = _git(root, "merge-base", "origin/main", "HEAD")
            if mb.returncode == 0 and mb.stdout.strip():
                return mb.stdout.decode().strip()

    parent = _git(root, "rev-parse", "--verify", "HEAD~1^{commit}")
    if parent.returncode == 0 and parent.stdout.strip():
        return parent.stdout.decode().strip()
    return None


def read_base_files(root: pathlib.Path, base_sha: str, rels: list[str]) -> dict[str, str | None]:
    """Read `rels` from `base_sha` in a single `git cat-file --batch` call."""
    if not rels:
        return {}
    query = "".join(f"{base_sha}:{rel}\n" for rel in rels).encode("utf-8")
    proc = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input=query,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return {rel: None for rel in rels}

    out: dict[str, str | None] = {}
    buf = proc.stdout
    pos = 0
    for rel in rels:
        nl = buf.find(b"\n", pos)
        if nl == -1:
            out[rel] = None
            break
        header = buf[pos:nl].decode("utf-8", errors="replace")
        pos = nl + 1
        if header.endswith(" missing"):
            out[rel] = None
            continue
        parts = header.split()
        size = int(parts[-1])
        content = buf[pos : pos + size].decode("utf-8", errors="ignore")
        pos += size + 1  # trailing newline emitted by cat-file --batch
        out[rel] = content
    return out


def layout_budget_for(rel_posix: str) -> int:
    return MOD_LINE_BUDGET if rel_posix.endswith("/mod.rs") else FILE_LINE_BUDGET


def check_layout(
    root: pathlib.Path,
    files: list[str] | None = None,
    base_sha: str | None = None,
) -> list[str]:
    errors: list[str] = []

    if files is not None:
        candidates = [
            root / f
            for f in files
            if (
                (f.startswith("src/") and (f.endswith(".rs") or f.endswith(".cu")))
                or (f.startswith("bindings/python/src/") and f.endswith(".rs"))
            )
            and (root / f).is_file()
        ]
    else:
        candidates = []
        src_dir = root / "src"
        if src_dir.is_dir():
            candidates.extend(sorted(src_dir.rglob("*.rs")))
            candidates.extend(sorted(src_dir.rglob("*.cu")))
        py_dir = root / "bindings/python/src"
        if py_dir.is_dir():
            candidates.extend(sorted(py_dir.rglob("*.rs")))

    over_budget: list[tuple[str, int, int]] = []
    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if is_test_path(rel):
            continue
        budget = layout_budget_for(rel)
        lines = len(path.read_text(encoding="utf-8", errors="ignore").splitlines())
        if lines > budget:
            over_budget.append((rel, lines, budget))

    if not over_budget:
        return errors

    base_contents = (
        read_base_files(root, base_sha, [rel for rel, _, _ in over_budget])
        if base_sha is not None
        else {}
    )

    for rel, lines, budget in over_budget:
        if rel.endswith("/mod.rs"):
            kind = "mod.rs"
        elif rel.endswith(".cu"):
            kind = "CUDA source file"
        else:
            kind = "source file"
        base_text = base_contents.get(rel)
        if base_sha is None:
            # No git history available (e.g. non-git directory): enforce strict budgets.
            errors.append(
                f"{rel}: {lines} lines, over the {budget}-line {kind} budget; "
                "split it along its seams"
            )
            continue
        if base_text is None:
            errors.append(
                f"{rel}: {lines} lines, over the {budget}-line {kind} budget; "
                "split it along its seams"
            )
            continue
        base_lines = len(base_text.splitlines())
        if base_lines <= budget:
            errors.append(
                f"{rel}: grew from {base_lines} to {lines} lines, crossing the "
                f"{budget}-line {kind} budget; split it along its seams"
            )
        elif lines > base_lines:
            errors.append(
                f"{rel}: grew from {base_lines} to {lines} lines (budget {budget}); "
                "do not grow files already over the layout budget"
            )
    return errors


def count_bench_internal_pub_text(text: str) -> int:
    lines = text.splitlines()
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


def check_bench_internal(
    root: pathlib.Path,
    files: list[str] | None = None,
) -> list[str]:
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
        count = count_bench_internal_pub_text(path.read_text(encoding="utf-8", errors="ignore"))
        if count > 0:
            errors.append(
                f"{rel}: {count} `bench-internal` pub item(s) outside `crate::__bench`; "
                "keep benchmark hooks `pub(crate)` and expose them from `src/lib.rs::__bench`"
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


ENGINE_API_MOD_RE = re.compile(r"^pub mod prism_q::engines::([a-z_][a-z0-9_]*)$")


def check_engine_hygiene(root: pathlib.Path) -> list[str]:
    engines_mod = root / "src/engines/mod.rs"
    api_snapshot = root / "docs/architecture/public-api.txt"
    if not engines_mod.is_file() or not api_snapshot.is_file():
        return []
    promoted: set[str] = set()
    for line in api_snapshot.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = ENGINE_API_MOD_RE.match(line.strip())
        if m:
            promoted.add(m.group(1))
    errors: list[str] = []
    for lineno, raw in enumerate(
        engines_mod.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
    ):
        match = PUB_MOD_RE.match(raw)
        if not match:
            continue
        name = match.group(1)
        if name not in promoted:
            errors.append(
                f"src/engines/mod.rs:{lineno}: `pub mod {name};` is not promoted in "
                "`docs/architecture/public-api.txt`; keep Stage 1 engines `pub(crate) mod`"
            )
    return errors


def check_shift_truncation(root: pathlib.Path, files: list[str] | None = None) -> list[str]:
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
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, code in strip_cfg_test_tail(text.splitlines()):
            if SHIFT_TRUNCATION_RE.search(code):
                errors.append(
                    f"{rel}:{lineno}: shift truncates count with `as u32` "
                    f"(`{code.strip()}`); use `crate::limits::checked_pow2` or `u32::try_from`"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PRISM-Q architectural guardrails")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument(
        "--base",
        help="Git base ref for layout and bench-internal ratchets (default: origin/main or HEAD~1)",
    )
    parser.add_argument(
        "--check",
        action="append",
        choices=[
            "dag",
            "layout",
            "bench-internal",
            "backend-hygiene",
            "engine-hygiene",
            "shift-truncation",
        ],
        help="Checks to run (default: all)",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Optional list of repo-relative files to scope dag/layout/bench-internal checks",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    base_sha = resolve_base_ref(root, args.base)

    checks = args.check or [
        "dag",
        "layout",
        "bench-internal",
        "backend-hygiene",
        "engine-hygiene",
        "shift-truncation",
    ]
    all_errors: list[str] = []
    counts: Counter[str] = Counter()

    for chk in checks:
        if chk == "dag":
            errs = check_dag(root, args.files)
        elif chk == "layout":
            errs = check_layout(root, args.files, base_sha=base_sha)
        elif chk == "bench-internal":
            errs = check_bench_internal(root, args.files)
        elif chk == "backend-hygiene":
            errs = check_backend_hygiene(root)
        elif chk == "engine-hygiene":
            errs = check_engine_hygiene(root)
        elif chk == "shift-truncation":
            errs = check_shift_truncation(root, args.files)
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
