"""Validation execution tiers (smoke/standard/extended/release), sharding, and Kani inventory."""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass
from typing import Any

from .corpus import generate_corpus
from .dispatch import run_dispatch_suite
from .executor import execute_validation_case
from .metamorphic import run_metamorphic_suite
from .minimizer import build_failure_artifact
from .parity import collect_environment, run_parity_suite
from .schema import CaseResult, ValidationCase
from .stats import DEFAULT_FAMILY_ALPHA


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    name: str
    default_random_cases: int
    shots: int
    wide_qubits: int
    include_metamorphic: bool
    include_dispatch: bool
    include_parity: bool
    include_rust_parity: bool
    description: str


PROFILES: dict[str, ProfileConfig] = {
    "smoke": ProfileConfig(
        name="smoke",
        default_random_cases=24,
        shots=4000,
        wide_qubits=10,
        include_metamorphic=True,
        include_dispatch=True,
        include_parity=True,
        include_rust_parity=False,
        description="Fast deterministic corpus, core operations, metamorphic, dispatch, and parity checks for PRs.",
    ),
    "standard": ProfileConfig(
        name="standard",
        default_random_cases=250,
        shots=8000,
        wide_qubits=12,
        include_metamorphic=True,
        include_dispatch=True,
        include_parity=True,
        include_rust_parity=False,
        description="Broader multi-seed randomized corpus with higher statistical power for scheduled CI.",
    ),
    "extended": ProfileConfig(
        name="extended",
        default_random_cases=5000,
        shots=12000,
        wide_qubits=14,
        include_metamorphic=True,
        include_dispatch=True,
        include_parity=True,
        include_rust_parity=False,
        description="Large sharded randomized corpus scaling toward 100k to 1M cases across scheduled runs.",
    ),
    "release": ProfileConfig(
        name="release",
        default_random_cases=2000,
        shots=16000,
        wide_qubits=14,
        include_metamorphic=True,
        include_dispatch=True,
        include_parity=True,
        include_rust_parity=True,
        description="Full validation matrix with Rust parity and published report artifacts.",
    ),
}


def scan_kani_inventory(repo_root: pathlib.Path) -> dict[str, Any]:
    """Scan actual `#[kani::proof]` harnesses in `src/` and CI legs in `.github/workflows/ci.yml`."""
    src_dir = repo_root / "src"
    harnesses: list[dict[str, str]] = []
    if src_dir.exists():
        fn_re = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([A-Za-z0-9_]+)")
        macro_re = re.compile(r"^\s*(rowmul_words_(?:avx2|neon)_[A-Za-z0-9_]*)\s*:\s*\d+\s*,")
        for path in sorted(src_dir.rglob("*.rs")):
            rel = path.relative_to(repo_root).as_posix()
            want = False
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if stripped.startswith("//"):
                    continue
                if "#[kani::proof]" in stripped:
                    want = True
                    continue
                if want:
                    if re.match(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+\$", line):
                        want = False
                        continue
                    m = fn_re.match(line)
                    if m:
                        harnesses.append({"file": rel, "harness": m.group(1)})
                        want = False
                    continue
                mm = macro_re.match(line)
                if mm:
                    harnesses.append({"file": rel, "harness": mm.group(1)})

    by_domain: dict[str, int] = {}
    for h in harnesses:
        parts = h["file"].split("/")
        domain = "/".join(parts[1:3]) if len(parts) >= 3 else parts[-1]
        by_domain[domain] = by_domain.get(domain, 0) + 1

    ci_legs: list[str] = []
    ci_path = repo_root / ".github" / "workflows" / "ci.yml"
    if ci_path.exists():
        leg_re = re.compile(r"-\s*\{\s*name:\s*([^,]+),\s*harness(?:es)?:\s*'([^']*)'")
        for line in ci_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = leg_re.search(line)
            if m:
                ci_legs.append(m.group(1).strip())

    return {
        "total_harnesses": len(harnesses),
        "unique_files": len({h["file"] for h in harnesses}),
        "ci_matrix_legs": ci_legs,
        "by_module": dict(sorted(by_domain.items())),
        "harnesses": harnesses,
    }


def parse_shard(spec: str | None) -> tuple[int, int]:
    """Parse `--shard i/N` (1-based index `i` of `N` deterministic shards)."""
    if not spec:
        return (1, 1)
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard spec {spec!r}; expected 'i/N' (e.g. '1/4')")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"Shard index {idx}/{total} out of range")
    return (idx, total)


def apply_shard(cases: list[ValidationCase], shard_idx: int, shard_total: int) -> list[ValidationCase]:
    if shard_total <= 1:
        return cases
    return [c for i, c in enumerate(cases) if (i % shard_total) == (shard_idx - 1)]


def run_validation(
    *,
    profile_name: str = "smoke",
    seed: int = 42,
    cases_override: int | None = None,
    backends: list[str] | None = None,
    families: list[str] | None = None,
    shard: str | None = None,
    minimize: bool = True,
    include_rust_parity: bool | None = None,
    alpha: float = DEFAULT_FAMILY_ALPHA,
    failure_dir: pathlib.Path | None = None,
    repo_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Execute the configured validation tier and return the complete machine-readable payload."""
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {sorted(PROFILES)}")
    cfg = PROFILES[profile_name]
    shard_idx, shard_total = parse_shard(shard)
    n_random = cases_override if cases_override is not None else cfg.default_random_cases
    root = repo_root or pathlib.Path.cwd()
    fail_out = failure_dir or (root / "validation_results" / "failures")

    # Always generate the identical full corpus across all shards before partitioning so shards
    # form a lossless, disjoint cover of every special, invalid, baseline, and random case.
    corpus = generate_corpus(
        seed=seed,
        num_random_cases=n_random,
        backends=backends,
        families=families,
        include_special=True,
        include_invalid=True,
        shots=cfg.shots,
    )
    sharded_corpus = apply_shard(corpus, shard_idx, shard_total)

    results: list[CaseResult] = []
    failure_artifacts: list[str] = []

    for case in sharded_corpus:
        res, digests = execute_validation_case(case, alpha=alpha)
        if res.status == "FAIL":
            art_path = fail_out / f"failure_{case.case_id}.json"
            build_failure_artifact(
                case,
                res,
                digests,
                artifact_path=art_path,
                minimize=minimize,
                alpha=alpha,
                profile_name=cfg.name,
            )
            res.failure_artifact_path = art_path.as_posix()
            failure_artifacts.append(res.failure_artifact_path)
        results.append(res)

    if shard_idx == 1 and not backends and not families:
        if cfg.include_metamorphic:
            results.extend(run_metamorphic_suite(seed=seed, wide_qubits=cfg.wide_qubits))
        if cfg.include_dispatch:
            results.extend(run_dispatch_suite(seed=seed))
        if cfg.include_parity:
            rust_flag = cfg.include_rust_parity if include_rust_parity is None else include_rust_parity
            results.extend(run_parity_suite(seed=seed, include_rust_parity=rust_flag))

    env = collect_environment()
    kani_inv = scan_kani_inventory(root)

    return {
        "schema_version": "prismq-validation-report/1",
        "profile": cfg.name,
        "seed": seed,
        "shard": f"{shard_idx}/{shard_total}",
        "alpha": alpha,
        "environment": env,
        "kani_formal_verification": kani_inv,
        "failure_artifacts": failure_artifacts,
        "results": [r.to_dict() for r in results],
    }
