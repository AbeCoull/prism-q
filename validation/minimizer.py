"""Deterministic circuit minimization, failure artifact generation, and replay."""

from __future__ import annotations

import copy
import json
import math
import pathlib
from collections.abc import Callable
from typing import Any

from .executor import build_prism_circuit, execute_validation_case
from .parity import collect_environment
from .schema import CaseResult, FailureArtifact, NoiseSpec, OpSpec, ValidationCase
from .stats import DEFAULT_FAMILY_ALPHA


def _try_export_qasm(case: ValidationCase) -> str | None:
    try:
        circ, _ = build_prism_circuit(case)
        return str(circ.to_qasm())
    except Exception:
        return None


def _prune_unused_params(case: ValidationCase) -> ValidationCase:
    """Keep only param_bindings referenced by at least one op."""
    if not case.param_bindings:
        return case
    used_names = {name for op in case.ops for name in op.param_names}
    if len(used_names) == len(case.param_bindings):
        return case
    out = copy.deepcopy(case)
    out.param_bindings = {k: v for k, v in out.param_bindings.items() if k in used_names}
    return out


def _prune_unused_qubits(case: ValidationCase) -> ValidationCase:
    """Drop qubits unused by any op, observable, or subsystem and remap indices compactly."""
    if case.initial_state is not None or case.initial_density_matrix is not None:
        return case
    used_q: set[int] = set(case.subsystem)
    for op in case.ops:
        used_q.update(op.targets)
        used_q.update(op.controls)
    for obs in case.observables:
        for q, _ in obs.get("paulis", []):
            used_q.add(int(q))

    if not used_q or len(used_q) == case.num_qubits:
        return case

    ordered = sorted(used_q)
    remap = {old: new for new, old in enumerate(ordered)}
    out = copy.deepcopy(case)
    out.num_qubits = len(ordered)
    out.subsystem = [remap[q] for q in out.subsystem]
    for op in out.ops:
        # Materialize implicit classical bit before remapping qubit targets so conditions stay valid.
        if op.kind == "measure" and op.clbit is None and op.targets:
            op.clbit = op.targets[0]
            out.num_clbits = max(out.num_clbits, op.clbit + 1)
        op.targets = [remap[q] for q in op.targets]
        op.controls = [remap[q] for q in op.controls]
    for obs in out.observables:
        if "paulis" in obs:
            obs["paulis"] = [(remap[int(q)], ax) for q, ax in obs["paulis"]]
    return out


def _simplify_angle(val: float) -> list[float]:
    candidates = [0.0, math.pi / 4.0, math.pi / 2.0, math.pi, 0.5, 1.0]
    return [c for c in candidates if abs(c - val) > 1e-9]


def _failure_class(reason: str) -> str:
    low = reason.lower()
    if "construction failed" in low:
        return "construction"
    if "execution error" in low or "unexpected execution exception" in low:
        return "execution_error"
    if "mismatch" in low or "violated" in low or "unphysical" in low:
        return "numerical_mismatch"
    if "binomial" in low or "g-test" in low or "zero-probability" in low or "deterministic outcome" in low:
        return "statistical"
    return "other"


def minimize_failing_case(
    case: ValidationCase,
    predicate: Callable[[ValidationCase], bool] | None = None,
    *,
    preserve_backend_route: str | None = None,
    preserve_failure_class: str | None = None,
    alpha: float = DEFAULT_FAMILY_ALPHA,
    max_evaluations: int = 120,
) -> tuple[ValidationCase, int]:
    """Deterministically shrink a failing ValidationCase while preserving the failure predicate.

    Clears stale fixed `analytical_expected` vectors before shrinking so removing gates does
    not trivially diverge from a fixed analytical distribution. Preserves `alpha`, shot count,
    execution seed, backend route, and failure class.
    """
    evals = 0

    best = copy.deepcopy(case)
    if not best.ops:
        return best, evals

    # Clear fixed analytical vector so minimization compares against dynamic textbook oracle.
    if best.analytical_expected is not None:
        best.analytical_expected = None
        if best.reference == "analytical":
            best.reference = "textbook_numpy"

    def still_fails(candidate: ValidationCase) -> bool:
        nonlocal evals
        if evals >= max_evaluations:
            return False
        cand = _prune_unused_params(candidate)
        if cand.terminal in ("gradient", "gradient_shift") and not cand.param_bindings:
            return False
        evals += 1
        if predicate is not None:
            return predicate(cand)
        res, _ = execute_validation_case(cand, alpha=alpha)
        if res.status != "FAIL":
            return False
        if preserve_failure_class and _failure_class(res.reason) != preserve_failure_class:
            return False
        if preserve_backend_route:
            if str(res.meta_info.get("backend", "")) != preserve_backend_route:
                return False
        return True

    # Confirm the baseline (with analytical_expected cleared) still reproduces the failure.
    if predicate is None and case.analytical_expected is not None:
        if not still_fails(best):
            return copy.deepcopy(case), evals

    # Pass 1: ddmin chunk removal on instructions (preserves relative order, deterministic)
    n_chunks = 2
    while len(best.ops) >= 2 and evals < max_evaluations:
        chunk_size = max(1, len(best.ops) // n_chunks)
        reduced = False
        start = 0
        while start < len(best.ops) and evals < max_evaluations:
            end = min(len(best.ops), start + chunk_size)
            cand = copy.deepcopy(best)
            cand.ops = best.ops[:start] + best.ops[end:]
            cand = _prune_unused_params(cand)
            if cand.ops and still_fails(cand):
                best = cand
                reduced = True
                n_chunks = max(2, n_chunks - 1)
                break
            start = end
        if not reduced:
            if n_chunks >= len(best.ops):
                break
            n_chunks = min(len(best.ops), n_chunks * 2)

    # Pass 2: Simplify noise configuration if failure reproduces without noise
    if best.noise is not None and best.noise.kind != "none" and evals < max_evaluations:
        cand = copy.deepcopy(best)
        cand.noise = NoiseSpec("none", {})
        if still_fails(cand):
            best = cand

    # Pass 3: Drop irrelevant measurements when terminal is not shots/counts
    if best.terminal not in ("shots", "counts") and evals < max_evaluations:
        non_meas = [op for op in best.ops if op.kind != "measure"]
        if len(non_meas) < len(best.ops) and non_meas:
            cand = copy.deepcopy(best)
            cand.ops = non_meas
            if still_fails(cand):
                best = cand

    # Pass 4: Reduce gate widths (ccx -> cx, controlled_unitary with >1 controls -> drop one control)
    for idx in range(len(best.ops)):
        if evals >= max_evaluations:
            break
        op = best.ops[idx]
        if op.kind == "ccx" and len(op.targets) == 3:
            cand = copy.deepcopy(best)
            cand.ops[idx] = OpSpec("cx", [op.targets[0], op.targets[2]])
            if still_fails(cand):
                best = cand
        elif op.kind == "controlled_unitary" and len(op.controls) > 1:
            cand = copy.deepcopy(best)
            cand.ops[idx].controls = op.controls[1:]
            if cand.ops[idx].control_values:
                cand.ops[idx].control_values = op.control_values[1:]
            if still_fails(cand):
                best = cand

    # Pass 5: Simplify continuous rotation angles
    for idx in range(len(best.ops)):
        if evals >= max_evaluations:
            break
        op = best.ops[idx]
        if op.params and not op.param_names:
            for p_i, val in enumerate(op.params):
                for simp in _simplify_angle(val):
                    if evals >= max_evaluations:
                        break
                    cand = copy.deepcopy(best)
                    cand.ops[idx].params[p_i] = simp
                    if still_fails(cand):
                        best = cand
                        break

    # Pass 6: Prune unused qubits and remap indices compactly
    if evals < max_evaluations:
        pruned = _prune_unused_qubits(best)
        if pruned.num_qubits < best.num_qubits and still_fails(pruned):
            best = pruned

    return best, evals


def build_failure_artifact(
    case: ValidationCase,
    result: CaseResult,
    digests: dict[str, Any],
    *,
    artifact_path: pathlib.Path,
    minimize: bool = True,
    alpha: float = DEFAULT_FAMILY_ALPHA,
    profile_name: str = "unknown",
    max_minimize_evals: int = 80,
) -> FailureArtifact:
    """Create and persist a reproducible failure artifact JSON file."""
    env = collect_environment()
    reduced: ValidationCase | None = None
    min_steps = 0
    if minimize and case.ops and case.expect_error is None:
        route_backend = result.meta_info.get("backend")
        reduced_case, min_steps = minimize_failing_case(
            case,
            preserve_backend_route=str(route_backend) if route_backend else None,
            preserve_failure_class=_failure_class(result.reason),
            alpha=alpha,
            max_evaluations=max_minimize_evals,
        )
        if reduced_case.to_dict() != case.to_dict():
            reduced = reduced_case

    expected_digest = digests.get("expected", {}) if isinstance(digests, dict) else {}
    actual_digest = digests.get("actual", {}) if isinstance(digests, dict) else {}

    artifact = FailureArtifact(
        schema_version="prismq-validation-failure/1",
        case_id=case.case_id,
        original_case=case.to_dict(),
        reduced_case=reduced.to_dict() if reduced is not None else None,
        original_qasm=_try_export_qasm(case),
        reduced_qasm=_try_export_qasm(reduced) if reduced is not None else None,
        gen_seed=case.gen_seed,
        exec_seed=case.exec_seed,
        backend_config={
            "backend": case.backend,
            "backend_params": case.backend_params,
            "terminal": case.terminal,
            "limits": case.limits,
            "require_exact": case.require_exact,
            "resolved_meta": result.meta_info,
            "plan": result.plan_info,
        },
        reference_config={
            "reference": case.reference,
            "tolerance_policy": case.tolerance_policy,
            "expected_semantics": case.expected_semantics,
            "alpha": alpha,
            "profile": profile_name,
        },
        expected_digest=expected_digest,
        actual_digest=actual_digest,
        numerical_differences=result.metrics or result.statistical_info,
        failure_reason=result.reason,
        prism_commit=str(env.get("git_commit", "unknown")),
        dependency_versions={
            "python": str(env.get("python_version", "unknown")),
            "numpy": str(env.get("numpy_version", "unknown")),
            "prism_q": str(env.get("prism_q_version", "unknown")),
        },
        hardware_environment=env,
        replay_command=f"python scripts/validate.py --replay {artifact_path.as_posix()}",
        minimization_steps=min_steps,
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
    return artifact


def replay_failure_artifact(
    path: pathlib.Path,
    *,
    use_reduced: bool = True,
    alpha_override: float | None = None,
) -> tuple[CaseResult, dict[str, Any]]:
    """Load a failure artifact JSON and replay its exact case and statistical alpha."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_case = data["reduced_case"] if (use_reduced and data.get("reduced_case")) else data["original_case"]
    case = ValidationCase.from_dict(raw_case)
    ref_cfg = data.get("reference_config", {})
    alpha = (
        alpha_override
        if alpha_override is not None
        else float(ref_cfg.get("alpha", DEFAULT_FAMILY_ALPHA))
    )
    return execute_validation_case(case, alpha=alpha)
