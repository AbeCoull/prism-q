"""In-process PRISM-Q execution adapter for canonical ValidationCase objects."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .metrics import (
    compare_density_matrices,
    compare_gradients,
    compare_observables,
    compare_probabilities,
    compare_statevectors,
    evaluate_approximate_probabilities,
    get_policy,
)
from .oracles import (
    decode_complex_matrix,
    textbook_density_matrix,
    textbook_dynamic_branches,
    textbook_gradients_multi_step,
    textbook_marginals_from_probs,
    textbook_observable_expectation_and_variance,
    textbook_observable_expectation_and_variance_dm,
    textbook_pauli_expectation_dm,
    textbook_pauli_expectation_sv,
    textbook_reduced_density_matrix,
    textbook_repetition_code_exact_ler,
    textbook_statevector,
    textbook_statevector_with_saves,
)
from .schema import CaseResult, NoiseSpec, OpSpec, ValidationCase
from .stats import DEFAULT_FAMILY_ALPHA, validate_counts_against_distribution

UNSUPPORTED_ERROR_KINDS = frozenset(
    {"backend_unsupported", "incompatible_backend", "unsupported_construct"}
)


class _UnsupportedFeatureError(RuntimeError):
    """Raised when the installed prism_q wheel does not support a requested feature."""


def import_prism_q() -> Any:
    import prism_q

    return prism_q


def _resolve_params(op: OpSpec, bindings: dict[str, float]) -> list[float]:
    if not op.param_names:
        return list(op.params)
    out: list[float] = []
    for i, name in enumerate(op.param_names):
        if name in bindings:
            out.append(float(bindings[name]))
        elif i < len(op.params):
            out.append(float(op.params[i]))
        else:
            raise ValueError(f"Unbound parameter {name!r}")
    return out


def _build_gate(pq: Any, kind: str, params: list[float]) -> Any:
    k = kind.lower()
    if k == "id":
        return pq.Gate.id()
    if k == "x":
        return pq.Gate.x()
    if k == "y":
        return pq.Gate.y()
    if k == "z":
        return pq.Gate.z()
    if k == "h":
        return pq.Gate.h()
    if k == "s":
        return pq.Gate.s()
    if k == "sdg":
        return pq.Gate.sdg()
    if k == "t":
        return pq.Gate.t()
    if k == "tdg":
        return pq.Gate.tdg()
    if k == "sx":
        return pq.Gate.sx()
    if k == "sxdg":
        return pq.Gate.sxdg()
    if k == "rx":
        return pq.Gate.rx(params[0])
    if k == "ry":
        return pq.Gate.ry(params[0])
    if k == "rz":
        return pq.Gate.rz(params[0])
    if k == "p":
        return pq.Gate.p(params[0])
    if k == "cx":
        return pq.Gate.cx()
    if k == "cz":
        return pq.Gate.cz()
    if k == "swap":
        return pq.Gate.swap()
    if k == "rzz":
        return pq.Gate.rzz(params[0])
    if k == "cp":
        return pq.Gate.cphase(params[0])
    raise ValueError(f"No direct Gate constructor for {kind!r}")


def _build_condition(pq: Any, cond: dict[str, Any]) -> Any:
    k = cond["kind"]
    if k == "bit":
        return pq.ClassicalCondition.bit(int(cond["bit"]), bool(cond.get("value", True)))
    if k == "parity":
        return pq.ClassicalCondition.parity(
            [int(b) for b in cond["bits"]],
            bool(cond.get("expected", True)),
        )
    if k == "register_equals":
        return pq.ClassicalCondition.register_equals(
            int(cond["offset"]), int(cond["size"]), int(cond["value"])
        )
    if k == "register_not_equals":
        return pq.ClassicalCondition.register_not_equals(
            int(cond["offset"]), int(cond["size"]), int(cond["value"])
        )
    raise ValueError(f"Unsupported classical condition: {cond}")


def build_prism_circuit(
    case: ValidationCase,
    *,
    bindings: dict[str, float] | None = None,
) -> tuple[Any, Any | None]:
    """Compile a ValidationCase natively through `prism_q.CircuitBuilder` without oracle shortcuts."""
    pq = import_prism_q()
    b_map = case.param_bindings if bindings is None else bindings
    param_names = list(case.param_bindings.keys())
    param_index = {name: i for i, name in enumerate(param_names)}
    linked_any = False

    b = pq.CircuitBuilder(case.num_qubits, case.num_clbits)

    for idx, op in enumerate(case.ops):
        k = op.kind.lower()
        params = _resolve_params(op, b_map)

        if k == "id":
            b.id(op.targets[0])
        elif k == "x":
            b.x(op.targets[0])
        elif k == "y":
            b.y(op.targets[0])
        elif k == "z":
            b.z(op.targets[0])
        elif k == "h":
            b.h(op.targets[0])
        elif k == "s":
            b.s(op.targets[0])
        elif k == "sdg":
            b.sdg(op.targets[0])
        elif k == "t":
            b.t(op.targets[0])
        elif k == "tdg":
            b.tdg(op.targets[0])
        elif k == "sx":
            b.sx(op.targets[0])
        elif k == "sxdg":
            b.sxdg(op.targets[0])
        elif k == "rx":
            b.rx(params[0], op.targets[0])
        elif k == "ry":
            b.ry(params[0], op.targets[0])
        elif k == "rz":
            b.rz(params[0], op.targets[0])
        elif k == "p":
            b.p(params[0], op.targets[0])
        elif k == "u":
            b.u(params[0], params[1], params[2], op.targets[0])
        elif k == "cx":
            b.cx(op.targets[0], op.targets[1])
        elif k == "cy":
            b.cy(op.targets[0], op.targets[1])
        elif k == "cz":
            b.cz(op.targets[0], op.targets[1])
        elif k == "swap":
            b.swap(op.targets[0], op.targets[1])
        elif k == "rzz":
            b.rzz(params[0], op.targets[0], op.targets[1])
        elif k == "rxx":
            b.rxx(params[0], op.targets[0], op.targets[1])
        elif k == "ryy":
            b.ryy(params[0], op.targets[0], op.targets[1])
        elif k == "cp":
            b.cphase(params[0], op.targets[0], op.targets[1])
        elif k == "crx":
            b.crx(params[0], op.targets[0], op.targets[1])
        elif k == "cry":
            b.cry(params[0], op.targets[0], op.targets[1])
        elif k == "crz":
            b.crz(params[0], op.targets[0], op.targets[1])
        elif k == "ccx":
            b.ccx(op.targets[0], op.targets[1], op.targets[2])
        elif k == "cswap":
            b.cswap(op.targets[0], op.targets[1], op.targets[2])
        elif k == "unitary":
            assert op.matrix is not None
            b.unitary(decode_complex_matrix(op.matrix), list(op.targets))
        elif k == "controlled_unitary":
            assert op.matrix is not None
            if not hasattr(b, "controlled_unitary"):
                raise _UnsupportedFeatureError(
                    "installed prism_q wheel lacks CircuitBuilder.controlled_unitary (requires >= 0.40.0)"
                )
            mat = decode_complex_matrix(op.matrix)
            cvals = list(op.control_values) if op.control_values else None
            b.controlled_unitary(mat, list(op.controls), list(op.targets), cvals)
        elif k == "pauli_rot":
            factors = [(int(q), ax.upper()) for q, ax in zip(op.targets, op.pauli_axes)]
            b.pauli_rotation(params[0], factors)
        elif k == "measure":
            cbit = op.clbit if op.clbit is not None else op.targets[0]
            b.measure(op.targets[0], cbit)
        elif k == "reset":
            b.reset(op.targets[0])
        elif k == "barrier":
            b.barrier(list(op.targets))
        elif k == "save":
            spec_map = {
                "statevector": pq.SaveSpec.StateVector,
                "probabilities": pq.SaveSpec.Probabilities,
                "density_matrix": pq.SaveSpec.DensityMatrix,
            }
            spec = spec_map[(op.save_spec or "probabilities").lower()]
            save_circ = pq.Circuit(case.num_qubits, case.num_clbits)
            save_circ.add_save(spec, op.save_label or f"save_{idx}")
            b.compose(save_circ)
        elif k == "conditional":
            assert op.condition is not None
            cond = _build_condition(pq, op.condition)
            gate = _build_gate(pq, op.condition["gate"], params)
            b.conditional(cond, gate, list(op.targets))
        else:
            raise ValueError(f"Unsupported op kind in PRISM-Q executor: {k!r}")

        if op.param_names and op.param_names[0] in param_index:
            b.param(param_index[op.param_names[0]])
            linked_any = True

    if linked_any:
        circuit, parameters = b.build_parametric()
        return circuit, parameters
    return b.build(), None


def _make_channel(pq: Any, noise: NoiseSpec) -> Any:
    k = noise.kind
    p = noise.params
    if k == "depolarizing_1q":
        return pq.NoiseChannel.depolarizing(float(p["p"]))
    if k == "depolarizing_2q":
        return pq.NoiseChannel.two_qubit_depolarizing(float(p["p"]))
    if k == "amplitude_damping":
        return pq.NoiseChannel.amplitude_damping(float(p["gamma"]))
    if k == "phase_damping":
        return pq.NoiseChannel.phase_damping(float(p["gamma"]))
    if k == "pauli_1q":
        return pq.NoiseChannel.pauli(float(p["px"]), float(p["py"]), float(p["pz"]))
    if k == "custom_1q":
        mats = [decode_complex_matrix(m) for m in p["kraus"]]
        return pq.NoiseChannel.custom(mats)
    raise ValueError(f"Unsupported NoiseSpec kind: {k!r}")


def build_noise_model(pq: Any, noise: NoiseSpec | None, circuit: Any) -> Any | None:
    if noise is None or noise.kind == "none":
        return None
    nb = pq.NoiseBuilder()
    if noise.kind == "mixed":
        if "1q" in noise.params:
            sub1 = NoiseSpec.from_dict(noise.params["1q"])
            assert sub1 is not None
            nb.after_gates(pq.GateFilter.all().arity(1), _make_channel(pq, sub1))
        if "2q" in noise.params:
            sub2 = NoiseSpec.from_dict(noise.params["2q"])
            assert sub2 is not None
            nb.after_gates_joint(pq.GateFilter.all().arity(2), _make_channel(pq, sub2))
        return nb.build(circuit)
    if noise.kind == "depolarizing_2q":
        nb.after_gates_joint(pq.GateFilter.all().arity(2), _make_channel(pq, noise))
    else:
        nb.after_gates(pq.GateFilter.all().arity(1), _make_channel(pq, noise))
    return nb.build(circuit)


def build_backend_kind(pq: Any, name: str, params: dict[str, Any]) -> Any:
    n = name.lower()
    if n == "auto":
        return pq.BackendKind.auto()
    if n == "statevector":
        return pq.BackendKind.statevector()
    if n == "stabilizer":
        return pq.BackendKind.stabilizer()
    if n == "sparse":
        return pq.BackendKind.sparse()
    if n == "product_state":
        return pq.BackendKind.product_state()
    if n == "factored":
        return pq.BackendKind.factored()
    if n == "factored_stabilizer":
        return pq.BackendKind.factored_stabilizer()
    if n == "stabilizer_rank":
        return pq.BackendKind.stabilizer_rank()
    if n == "density_matrix":
        return pq.BackendKind.density_matrix()
    if n == "tensor_network":
        return pq.BackendKind.tensor_network()
    if n == "tensor_network_bounded":
        return pq.BackendKind.tensor_network_bounded(float(params.get("tolerance", 1e-4)))
    if n == "tensor_network_bp":
        return pq.BackendKind.tensor_network_bp(int(params.get("max_bond_dim", 16)))
    if n == "mps":
        return pq.BackendKind.mps(int(params.get("max_bond_dim", 64)))
    if n == "mpo":
        return pq.BackendKind.mpo(int(params.get("max_bond_dim", 64)))
    if n == "camps":
        return pq.BackendKind.camps(int(params.get("max_bond_dim", 64)))
    if n == "stochastic_pauli":
        return pq.BackendKind.stochastic_pauli(int(params.get("num_samples", 4000)))
    if n == "deterministic_pauli":
        return pq.BackendKind.deterministic_pauli(
            float(params.get("epsilon", 0.0)), int(params.get("max_terms", 65536))
        )
    if n == "pauli_path":
        return pq.BackendKind.pauli_path(
            float(params.get("epsilon", 1e-6)), int(params.get("max_terms", 65536))
        )
    if n in ("auto_gpu", "statevector_gpu", "stabilizer_gpu", "density_matrix_gpu"):
        ctx = pq.GpuContext(0)
        if n == "auto_gpu":
            return pq.BackendKind.auto_gpu(ctx)
        if n == "statevector_gpu":
            return pq.BackendKind.statevector_gpu(ctx)
        if n == "stabilizer_gpu":
            return pq.BackendKind.stabilizer_gpu(ctx)
        return pq.BackendKind.density_matrix_gpu(ctx)
    raise ValueError(f"Unknown backend kind: {name!r}")


def _extract_meta(meta: Any) -> dict[str, Any]:
    if meta is None:
        return {}
    bond = None
    if meta.bond is not None:
        bond = {
            "peak": int(meta.bond.peak),
            "cap": int(meta.bond.cap),
            "saturated": bool(meta.bond.saturated),
        }
    return {
        "backend": str(meta.backend),
        "engine": str(meta.engine) if meta.engine is not None else None,
        "reason": str(meta.reason),
        "is_exact": bool(meta.is_exact),
        "fidelity_lower_bound": (
            float(meta.fidelity_lower_bound) if meta.fidelity_lower_bound is not None else None
        ),
        "placement": str(meta.placement),
        "shots": int(meta.shots) if meta.shots is not None else None,
        "bond": bond,
        "blocks": list(meta.blocks),
    }


def _extract_plan(plan: Any) -> dict[str, Any]:
    if plan is None:
        return {}
    return {
        "backend": str(plan.backend),
        "engine": str(plan.engine) if plan.engine is not None else None,
        "rule": str(plan.rule),
        "placement": str(plan.placement),
        "exactness": str(plan.exactness),
        "bound_reported": bool(plan.bound_reported),
        "samples": int(plan.samples) if plan.samples is not None else None,
        "would_fail": str(plan.would_fail) if plan.would_fail is not None else None,
        "num_fallbacks": len(plan.fallbacks),
    }


def _counts_dict_to_vector(counts: dict[str, int], num_clbits: int) -> np.ndarray:
    """Convert PRISM-Q LSB-first bitstrings (char i == c[i]) to little-endian index vector."""
    vec = np.zeros(1 << num_clbits, dtype=np.int64)
    for bitstr, cnt in counts.items():
        idx = int(bitstr[::-1], 2) if bitstr else 0
        vec[idx] += int(cnt)
    return vec


def _counts_from_shots(shots_arr: np.ndarray, num_clbits: int) -> np.ndarray:
    """Convert bool array (num_shots, num_clbits) to little-endian count vector."""
    vec = np.zeros(1 << num_clbits, dtype=np.int64)
    if num_clbits == 0:
        vec[0] = shots_arr.shape[0]
        return vec
    weights = 1 << np.arange(num_clbits, dtype=np.int64)
    indices = shots_arr.astype(np.int64) @ weights
    bc = np.bincount(indices, minlength=1 << num_clbits)
    return bc.astype(np.int64)


def _counts_from_packed(counts_res: Any, num_clbits: int) -> np.ndarray:
    """Decode `CountsResult.packed_counts()` into a little-endian histogram vector."""
    if num_clbits > 64:
        raise ValueError(f"Dense count histogram requires num_clbits <= 64, got {num_clbits}")
    keys, vals = counts_res.packed_counts()
    vec = np.zeros(1 << num_clbits, dtype=np.int64)
    if num_clbits == 0 or (keys.ndim == 2 and keys.shape[1] == 0):
        vec[0] = int(np.sum(vals))
        return vec
    for row_idx in range(len(vals)):
        key_word = int(keys[row_idx, 0]) if keys.ndim == 2 else int(keys[row_idx])
        vec[key_word] += int(vals[row_idx])
    return vec


def build_hamiltonian(pq: Any, obs_specs: list[dict[str, Any]]) -> Any:
    terms = [
        (float(t["coeff"]), [(int(q), str(ax).upper()) for q, ax in t["paulis"]])
        for t in obs_specs
    ]
    return pq.PauliObservable(terms)


def execute_validation_case(
    case: ValidationCase,
    *,
    alpha: float = DEFAULT_FAMILY_ALPHA,
) -> tuple[CaseResult, dict[str, Any]]:
    """Run one ValidationCase through PRISM-Q and its independent reference oracle."""
    t0 = time.perf_counter()
    pq = import_prism_q()
    gates_used = sorted({op.kind for op in case.ops})
    policy = get_policy(case.tolerance_policy)

    if case.expect_error is not None:
        return _execute_invalid_case(pq, case, gates_used, t0)

    if case.terminal == "qec":
        return _execute_qec_case(pq, case, gates_used, alpha, t0)

    if case.hardware_target == "gpu" or case.backend.endswith("_gpu"):
        info = pq.gpu_info()
        if not getattr(info, "available", False):
            reason = getattr(info, "reason", None) or "GPU hardware unavailable on host"
            return (
                CaseResult(
                    case_id=case.case_id,
                    family=case.family,
                    backend=case.backend,
                    terminal=case.terminal,
                    reference=case.reference,
                    status="SKIPPED",
                    exactness_class=case.expected_semantics,
                    gates_used=gates_used,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    reason=str(reason),
                ),
                {},
            )

    try:
        circuit, parameters = build_prism_circuit(case)
        noise_model = build_noise_model(pq, case.noise, circuit)
        backend_kind = build_backend_kind(pq, case.backend, case.backend_params)
    except _UnsupportedFeatureError as exc:
        return (
            CaseResult(
                case_id=case.case_id,
                family=case.family,
                backend=case.backend,
                terminal=case.terminal,
                reference=case.reference,
                status="UNSUPPORTED",
                exactness_class=case.expected_semantics,
                gates_used=gates_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=str(exc),
            ),
            {"expected": {}, "actual": {"unsupported": str(exc)}},
        )
    except Exception as exc:
        return (
            CaseResult(
                case_id=case.case_id,
                family=case.family,
                backend=case.backend,
                terminal=case.terminal,
                reference=case.reference,
                status="FAIL",
                exactness_class=case.expected_semantics,
                gates_used=gates_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"circuit/config construction failed: {exc}",
            ),
            {"expected": {}, "actual": {"error": repr(exc)}},
        )

    sim = pq.simulate(circuit).backend(backend_kind).seed(case.exec_seed)
    if case.require_exact:
        sim = sim.require_exact()
    if noise_model is not None:
        sim = sim.noise(noise_model)
    if case.limits:
        sim = sim.limits(pq.Limits(**case.limits))
    if case.initial_state is not None:
        arr = np.asarray(case.initial_state, dtype=np.float64)
        sim = sim.initial_state(arr[:, 0] + 1j * arr[:, 1])
    if case.initial_density_matrix is not None:
        sim = sim.initial_density_matrix(decode_complex_matrix(case.initial_density_matrix))

    plan_info: dict[str, Any] = {}
    try:
        query = _build_query(pq, case, parameters)
        if query is not None:
            plan_info = _extract_plan(sim.plan(query))
    except Exception:
        plan_info = {}

    try:
        actual_obj, meta_info = _run_terminal(pq, sim, case, parameters)
    except pq.PrismError as exc:
        msg = str(exc)
        err_kind = getattr(exc, "kind", None)
        low = msg.lower()
        is_unsupported = (err_kind in UNSUPPORTED_ERROR_KINDS) or (
            err_kind is None
            and ("unsupported" in low or "not supported" in low or "does not support" in low or "decline" in low)
        )
        if is_unsupported:
            return (
                CaseResult(
                    case_id=case.case_id,
                    family=case.family,
                    backend=case.backend,
                    terminal=case.terminal,
                    reference=case.reference,
                    status="UNSUPPORTED",
                    exactness_class=case.expected_semantics,
                    plan_info=plan_info,
                    gates_used=gates_used,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    reason=msg,
                ),
                {"expected": {}, "actual": {"error": msg, "kind": err_kind}},
            )
        return (
            CaseResult(
                case_id=case.case_id,
                family=case.family,
                backend=case.backend,
                terminal=case.terminal,
                reference=case.reference,
                status="FAIL",
                exactness_class=case.expected_semantics,
                plan_info=plan_info,
                gates_used=gates_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"PRISM-Q execution error: {msg}",
            ),
            {"expected": {}, "actual": {"error": msg, "kind": err_kind}},
        )
    except Exception as exc:
        return (
            CaseResult(
                case_id=case.case_id,
                family=case.family,
                backend=case.backend,
                terminal=case.terminal,
                reference=case.reference,
                status="FAIL",
                exactness_class=case.expected_semantics,
                plan_info=plan_info,
                gates_used=gates_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"unexpected execution exception: {exc}",
            ),
            {"expected": {}, "actual": {"error": repr(exc)}},
        )

    status, primary_err, metrics, approx_info, stat_info, reason, digests = _compare_against_oracle(
        case, actual_obj, meta_info, policy, alpha
    )

    return (
        CaseResult(
            case_id=case.case_id,
            family=case.family,
            backend=case.backend,
            terminal=case.terminal,
            reference=case.reference,
            status=status,
            exactness_class=case.expected_semantics,
            primary_error=primary_err,
            metrics=metrics,
            approx_info=approx_info,
            plan_info=plan_info,
            meta_info=meta_info,
            statistical_info=stat_info,
            gates_used=gates_used,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            reason=reason,
        ),
        digests,
    )


def _build_query(pq: Any, case: ValidationCase, parameters: Any | None) -> Any | None:
    t = case.terminal
    if t == "run":
        return pq.Query.run()
    if t == "state_vector":
        return pq.Query.state_vector()
    if t == "marginals":
        return pq.Query.marginals()
    if t == "counts":
        return pq.Query.counts(case.shots)
    if t == "shots":
        return pq.Query.shots(case.shots)
    if t == "expectation":
        obs = [[(int(q), str(ax).upper()) for q, ax in o["paulis"]] for o in case.observables]
        return pq.Query.expectation(obs)
    if t == "observable":
        return pq.Query.observable(build_hamiltonian(pq, case.observables))
    if t == "rdm":
        return pq.Query.reduced_density_matrix(list(case.subsystem))
    if t == "entropy":
        return pq.Query.entropy(list(case.subsystem))
    if t == "gradient" and parameters is not None:
        return pq.Query.gradient(build_hamiltonian(pq, case.observables), parameters)
    if t == "gradient_shift" and parameters is not None:
        return pq.Query.gradient_shift(build_hamiltonian(pq, case.observables), parameters)
    return None


def _run_terminal(pq: Any, sim: Any, case: ValidationCase, parameters: Any | None) -> tuple[Any, dict[str, Any]]:
    t = case.terminal
    if t == "run":
        out = sim.run()
        return out, _extract_meta(out.metadata)
    if t == "state_vector":
        sv = sim.state_vector()
        return np.asarray(sv, dtype=np.complex128), {}
    if t == "marginals":
        res = sim.marginals()
        return np.asarray(res.marginals, dtype=np.float64), _extract_meta(res.metadata)
    if t == "counts":
        res = sim.sample_counts(case.shots)
        return res, _extract_meta(res.metadata)
    if t == "shots":
        res = sim.shots(case.shots)
        return res, _extract_meta(res.metadata)
    if t == "expectation":
        obs = [[(int(q), str(ax).upper()) for q, ax in o["paulis"]] for o in case.observables]
        res = sim.expectation(obs)
        return np.asarray(res.values, dtype=np.float64), _extract_meta(res.metadata)
    if t == "observable":
        ham = build_hamiltonian(pq, case.observables)
        res = sim.expectation(ham)
        return float(res.mean), _extract_meta(res.metadata)
    if t == "variance":
        ham = build_hamiltonian(pq, case.observables)
        res = sim.observable_variance(ham)
        return (float(res.mean), float(res.variance)), _extract_meta(res.metadata)
    if t == "rdm":
        res = sim.reduced_density_matrix(list(case.subsystem))
        return (np.asarray(res.matrix, dtype=np.complex128), float(res.purity)), _extract_meta(res.metadata)
    if t == "entropy":
        res = sim.entanglement_entropy(list(case.subsystem))
        return float(res.entropy), _extract_meta(res.metadata)
    if t == "gradient":
        if parameters is None:
            raise ValueError("gradient terminal requires at least one linked parameter")
        ham = build_hamiltonian(pq, case.observables)
        res = sim.expectation_gradient(ham, parameters)
        return (float(res.value), np.asarray(res.gradient, dtype=np.float64)), _extract_meta(getattr(res, "metadata", None))
    if t == "gradient_shift":
        if parameters is None:
            raise ValueError("gradient_shift terminal requires at least one linked parameter")
        ham = build_hamiltonian(pq, case.observables)
        res = sim.expectation_gradient_shift(ham, parameters)
        return (float(res.value), np.asarray(res.gradient, dtype=np.float64)), _extract_meta(getattr(res, "metadata", None))
    raise ValueError(f"Unsupported terminal: {t!r}")


def _validate_saves(
    actual_saves: list[dict[str, Any]],
    expected_saves: list[dict[str, Any]],
    policy: Any,
) -> tuple[bool, float, str]:
    if len(actual_saves) != len(expected_saves):
        return False, 1.0, f"save count mismatch: actual={len(actual_saves)}, expected={len(expected_saves)}"
    max_err = 0.0
    for idx, (act, exp) in enumerate(zip(actual_saves, expected_saves)):
        if act.get("label") != exp["label"]:
            return False, 1.0, f"save[{idx}] label mismatch: actual={act.get('label')!r}, expected={exp['label']!r}"
        kind = exp["kind"]
        val = act.get("value")
        if val is None:
            return False, 1.0, f"save[{idx}] missing value payload"
        if kind == "probabilities":
            ok, m, r = compare_probabilities(np.asarray(val, dtype=np.float64), exp["value"], policy)
            max_err = max(max_err, m.get("tvd", 0.0))
        elif kind == "statevector":
            ok, m, r = compare_statevectors(np.asarray(val, dtype=np.complex128), exp["value"], policy)
            max_err = max(max_err, m.get("max_amp_error", 0.0))
        else:
            ok, m, r = compare_density_matrices(np.asarray(val, dtype=np.complex128), exp["value"], policy)
            max_err = max(max_err, m.get("trace_distance", 0.0))
        if not ok:
            return False, max_err, f"save[{idx}] ({exp['label']}) mismatch: {r}"
    return True, max_err, ""


def _compare_against_oracle(
    case: ValidationCase,
    actual: Any,
    meta_info: dict[str, Any],
    policy: Any,
    alpha: float,
) -> tuple[str, float | None, dict[str, Any], dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    t = case.terminal
    has_noise = case.noise is not None and case.noise.kind != "none"
    has_dynamic = any(op.kind in ("measure", "reset", "conditional") for op in case.ops)
    has_saves = any(op.kind == "save" for op in case.ops)

    if t == "run":
        probs = np.asarray(actual.probabilities, dtype=np.float64)
        expected_saves: list[dict[str, Any]] = []
        if case.analytical_expected and "probabilities" in case.analytical_expected:
            ref_probs = np.asarray(case.analytical_expected["probabilities"], dtype=np.float64)
        elif has_noise or case.initial_density_matrix is not None:
            rho = textbook_density_matrix(case)
            ref_probs = np.real(np.diag(rho))
        elif has_dynamic:
            ref_probs = textbook_dynamic_branches(case)["quantum_probs"]
        else:
            ref_sv, expected_saves = textbook_statevector_with_saves(case)
            ref_probs = np.abs(ref_sv) ** 2

        if case.expected_semantics in ("certified_approximate", "heuristic_approximate"):
            status, metrics, approx_info, reason = evaluate_approximate_probabilities(
                probs,
                ref_probs,
                certified_fidelity_bound=meta_info.get("fidelity_lower_bound"),
                requested_tolerance=case.backend_params.get("tolerance"),
                bond_info=meta_info.get("bond"),
                is_certified=(case.expected_semantics == "certified_approximate"),
                policy=policy,
                reported_exact=bool(meta_info.get("is_exact", False)),
            )
            return (
                status,
                metrics.get("tvd"),
                metrics,
                approx_info,
                {},
                reason,
                {"expected": {"probs_head": ref_probs[:16].tolist()}, "actual": {"probs_head": probs[:16].tolist()}},
            )

        ok, metrics, reason = compare_probabilities(probs, ref_probs, policy)
        if ok and has_saves:
            actual_saves = list(getattr(actual, "saves", []) or [])
            ok_s, save_err, r_s = _validate_saves(actual_saves, expected_saves, policy)
            metrics["save_count"] = float(len(actual_saves))
            metrics["save_max_error"] = save_err
            if not ok_s:
                ok = False
                reason = r_s
        return (
            "PASS" if ok else "FAIL",
            metrics.get("tvd"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"probs_head": ref_probs[:16].tolist()}, "actual": {"probs_head": probs[:16].tolist()}},
        )

    if t == "state_vector":
        ref_sv = textbook_statevector(case)
        ok, metrics, reason = compare_statevectors(actual, ref_sv, policy)
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_amp_error"),
            metrics,
            {},
            {},
            reason,
            {
                "expected": {"sv_norm": float(np.linalg.norm(ref_sv))},
                "actual": {"sv_norm": float(np.linalg.norm(actual))},
            },
        )

    if t == "marginals":
        if has_noise or case.initial_density_matrix is not None:
            ref_probs = np.real(np.diag(textbook_density_matrix(case)))
        elif has_dynamic:
            ref_probs = textbook_dynamic_branches(case)["quantum_probs"]
        else:
            ref_probs = np.abs(textbook_statevector(case)) ** 2
        ref_m = textbook_marginals_from_probs(ref_probs, case.num_qubits)
        ok, metrics, reason = compare_observables(actual.ravel(), ref_m.ravel(), policy)
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_abs_error"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"marginals": ref_m.tolist()}, "actual": {"marginals": actual.tolist()}},
        )

    if t in ("counts", "shots"):
        if has_noise:
            # Verify all measurements are terminal (no non-measure ops after first measure)
            seen_meas = False
            for op in case.ops:
                if op.kind == "measure":
                    seen_meas = True
                elif seen_meas and op.kind not in ("barrier", "save"):
                    raise ValueError("Noisy counts/shots oracle requires terminal measurements")
            ref_rho = textbook_density_matrix(case)
            ref_qprobs = np.real(np.diag(ref_rho))
            meas_map = [
                (op.targets[0], op.clbit if op.clbit is not None else op.targets[0])
                for op in case.ops
                if op.kind == "measure"
            ]
            ref_probs = np.zeros(1 << case.num_clbits, dtype=np.float64)
            for qidx, p in enumerate(ref_qprobs):
                cidx = 0
                for q, c in meas_map:
                    bit_val = (qidx >> q) & 1
                    cidx = (cidx & ~(1 << c)) | (bit_val << c)
                ref_probs[cidx] += p
        else:
            ref_probs = textbook_dynamic_branches(case)["clbit_probs"]

        if t == "shots":
            obs_counts = _counts_from_shots(np.asarray(actual.shots, dtype=np.bool_), case.num_clbits)
        else:
            obs_counts = _counts_from_packed(actual, case.num_clbits)

        status, stat_info, reason = validate_counts_against_distribution(obs_counts, ref_probs, alpha=alpha)
        return (
            status,
            stat_info.get("tvd"),
            {"tvd": stat_info.get("tvd", 0.0)},
            {},
            stat_info,
            reason,
            {"expected": {"probs": ref_probs[:16].tolist()}, "actual": {"counts": obs_counts[:16].tolist()}},
        )

    if t == "expectation":
        if has_noise or case.initial_density_matrix is not None:
            rho = textbook_density_matrix(case)
            ref_vals = np.array(
                [
                    textbook_pauli_expectation_dm(rho, case.num_qubits, [(int(q), ax) for q, ax in o["paulis"]])
                    for o in case.observables
                ],
                dtype=np.float64,
            )
        else:
            sv = textbook_statevector(case)
            ref_vals = np.array(
                [
                    textbook_pauli_expectation_sv(sv, case.num_qubits, [(int(q), ax) for q, ax in o["paulis"]])
                    for o in case.observables
                ],
                dtype=np.float64,
            )
        if case.expected_semantics == "heuristic_approximate":
            abs_diff = float(np.max(np.abs(actual - ref_vals)))
            ok = bool(np.all(np.isfinite(actual)) and np.all(np.abs(actual) <= 1.0 + 1e-6))
            return (
                "PASS" if ok else "FAIL",
                abs_diff,
                {"max_abs_error": abs_diff},
                {"certified": False, "actual_max_abs_error": abs_diff},
                {},
                "" if ok else f"out-of-range heuristic expectation: {actual.tolist()}",
                {"expected": {"values": ref_vals.tolist()}, "actual": {"values": actual.tolist()}},
            )
        ok, metrics, reason = compare_observables(actual, ref_vals, policy)
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_abs_error"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"values": ref_vals.tolist()}, "actual": {"values": actual.tolist()}},
        )

    if t == "observable":
        if has_noise or case.initial_density_matrix is not None:
            rho = textbook_density_matrix(case)
            ref_mean, _ = textbook_observable_expectation_and_variance_dm(rho, case.num_qubits, case.observables)
        else:
            sv = textbook_statevector(case)
            ref_mean, _ = textbook_observable_expectation_and_variance(sv, case.num_qubits, case.observables)
        ok, metrics, reason = compare_observables(np.array([actual]), np.array([ref_mean]), policy)
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_abs_error"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"mean": ref_mean}, "actual": {"mean": actual}},
        )

    if t == "variance":
        act_mean, act_var = actual
        if has_noise or case.initial_density_matrix is not None:
            rho = textbook_density_matrix(case)
            ref_mean, ref_var = textbook_observable_expectation_and_variance_dm(rho, case.num_qubits, case.observables)
        else:
            sv = textbook_statevector(case)
            ref_mean, ref_var = textbook_observable_expectation_and_variance(sv, case.num_qubits, case.observables)
        ok, metrics, reason = compare_observables(
            np.array([act_mean, act_var]), np.array([ref_mean, ref_var]), policy
        )
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_abs_error"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"mean": ref_mean, "variance": ref_var}, "actual": {"mean": act_mean, "variance": act_var}},
        )

    if t == "rdm":
        act_rho, act_purity = actual
        full_rho = textbook_density_matrix(case)
        ref_rdm, _ = textbook_reduced_density_matrix(full_rho, case.num_qubits, case.subsystem)
        ref_purity = float(np.real(np.trace(ref_rdm @ ref_rdm)))
        ok, metrics, reason = compare_density_matrices(act_rho, ref_rdm, policy)
        purity_err = abs(act_purity - ref_purity)
        metrics["purity_error"] = purity_err
        if ok and purity_err > policy.dm_trace:
            ok = False
            reason = f"RDM purity mismatch: actual={act_purity:.6g}, ref={ref_purity:.6g}"
        return (
            "PASS" if ok else "FAIL",
            metrics.get("trace_distance"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"purity": ref_purity}, "actual": {"purity": act_purity}},
        )

    if t == "entropy":
        full_rho = textbook_density_matrix(case)
        _, ref_ent = textbook_reduced_density_matrix(full_rho, case.num_qubits, case.subsystem)
        ok, metrics, reason = compare_observables(np.array([actual]), np.array([ref_ent]), policy)
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_abs_error"),
            metrics,
            {},
            {},
            reason,
            {"expected": {"entropy": ref_ent}, "actual": {"entropy": actual}},
        )

    if t in ("gradient", "gradient_shift"):
        act_val, act_grad = actual
        ref = textbook_gradients_multi_step(case)
        # Validate forward expectation value `res.value` first
        val_ok, val_m, val_r = compare_observables(np.array([act_val]), np.array([ref["value"]]), policy)
        if not val_ok:
            return (
                "FAIL",
                val_m.get("max_abs_error"),
                val_m,
                {},
                {},
                f"gradient forward value mismatch: {val_r}",
                {"expected": {"value": ref["value"]}, "actual": {"value": act_val}},
            )

        # Enforce exact parameter-shift tolerance (1e-8) when applicable, plus multi-step FD check
        if ref["shift_grad"] is not None:
            ok, metrics, reason = compare_gradients(act_grad, ref["shift_grad"], policy, is_finite_diff=False)
            fd_ok, fd_m, fd_r = compare_gradients(act_grad, ref["fd_primary"], policy, is_finite_diff=True)
            metrics["fd_max_abs_error"] = fd_m.get("max_abs_error", 0.0)
            if ok and not fd_ok:
                ok = False
                reason = f"finite-difference cross-check failed: {fd_r}"
        else:
            ok, metrics, reason = compare_gradients(act_grad, ref["fd_primary"], policy, is_finite_diff=True)

        metrics["value_error"] = val_m.get("max_abs_error", 0.0)
        dir_actual = float(np.dot(act_grad, ref["direction"])) if act_grad.size else 0.0
        dir_err = abs(dir_actual - float(ref["directional_derivative"]))
        metrics["directional_error"] = dir_err
        if "1e-05" in ref["fd_by_step"] and "1e-07" in ref["fd_by_step"]:
            metrics["fd_step_spread"] = float(
                np.max(np.abs(np.asarray(ref["fd_by_step"]["1e-05"]) - np.asarray(ref["fd_by_step"]["1e-07"])))
            )
        if ok and dir_err > policy.grad_abs_fd:
            ok = False
            reason = f"directional derivative mismatch: err={dir_err:.3e}"
        return (
            "PASS" if ok else "FAIL",
            metrics.get("max_abs_error"),
            metrics,
            {},
            {},
            reason,
            {
                "expected": {"value": ref["value"], "grad": (ref["shift_grad"] if ref["shift_grad"] is not None else ref["fd_primary"]).tolist()},
                "actual": {"value": act_val, "grad": act_grad.tolist()},
            },
        )

    raise ValueError(f"Unhandled comparison terminal: {t!r}")


def _execute_qec_case(
    pq: Any,
    case: ValidationCase,
    gates_used: list[str],
    alpha: float,
    t0: float,
) -> tuple[CaseResult, dict[str, Any]]:
    """Validate QEC repetition-code detector/observable sampling against exact enumeration."""
    distance = int(case.backend_params.get("distance", 3))
    p_flip = float(case.backend_params.get("p_flip", 0.08))
    shots = max(case.shots, 4000)

    prog = pq.QecProgram(distance)
    prog.set_options(shots=shots, seed=case.exec_seed, keep_measurements=False)
    prog.noise(pq.QecNoise.x_error(p_flip), list(range(distance)))
    for a in range(distance - 1):
        rr = prog.measure_pauli_product([(pq.QecBasis.Z, a), (pq.QecBasis.Z, a + 1)])
        prog.detector([pq.QecRecordRef.absolute(rr)])
    m0 = prog.measure_z(0)
    prog.observable_include(0, [pq.QecRecordRef.absolute(m0)])

    dem = prog.detector_error_model()
    res = prog.run()
    decoder = pq.MatchingDecoder(dem)
    preds = decoder.decode(res.detectors)
    logical_errors = int(np.sum(preds[:, 0] != res.observables[:, 0]))

    exact_ler = textbook_repetition_code_exact_ler(distance, p_flip)
    obs_counts = np.array([shots - logical_errors, logical_errors], dtype=np.int64)
    exp_probs = np.array([1.0 - exact_ler, exact_ler], dtype=np.float64)
    status, stat_info, reason = validate_counts_against_distribution(obs_counts, exp_probs, alpha=alpha)

    return (
        CaseResult(
            case_id=case.case_id,
            family=case.family,
            backend=case.backend,
            terminal="qec",
            reference="exact_qec_enumeration",
            status=status,
            exactness_class="statistical",
            primary_error=abs(logical_errors / shots - exact_ler),
            metrics={"empirical_ler": logical_errors / shots, "exact_ler": exact_ler},
            statistical_info=stat_info,
            gates_used=["cx", "x_error", "measure_z", "detector", "observable"],
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            reason=reason,
        ),
        {"expected": {"exact_ler": exact_ler, "shots": shots}, "actual": {"empirical_ler": logical_errors / shots}},
    )


_VALID_INVALID_KINDS = frozenset(
    {
        "bad_qasm",
        "out_of_range_qubit",
        "duplicate_2q_target",
        "non_unitary_matrix",
        "unnormalized_initial_state",
        "non_clifford_on_stabilizer",
        "entangling_on_product_state",
        "invalid_noise_prob",
        "zero_bond_dim",
        "require_exact_rejects_approx",
    }
)


def _execute_invalid_case(
    pq: Any,
    case: ValidationCase,
    gates_used: list[str],
    t0: float,
) -> tuple[CaseResult, dict[str, Any]]:
    """Verify invalid inputs fail gracefully with `PrismError` rather than panicking."""
    kind = case.expect_error
    if kind not in _VALID_INVALID_KINDS:
        return (
            CaseResult(
                case_id=case.case_id,
                family=case.family,
                backend=case.backend,
                terminal=case.terminal,
                reference="graceful_rejection",
                status="FAIL",
                exactness_class="exact",
                gates_used=gates_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"unknown invalid case kind: {kind!r}",
            ),
            {"expected": {"expect_error": kind}, "actual": {"error": "unknown kind"}},
        )

    try:
        if kind == "bad_qasm":
            pq.parse_qasm("OPENQASM 3.0; qubit[2] q; nonexistent_gate q[0];")
        elif kind == "out_of_range_qubit":
            c = pq.Circuit(2, 0)
            c.add_gate(pq.Gate.h(), [5])
        elif kind == "duplicate_2q_target":
            c = pq.Circuit(2, 0)
            c.add_gate(pq.Gate.cx(), [0, 0])
        elif kind == "non_unitary_matrix":
            c = pq.Circuit(1, 0)
            c.add_unitary(np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.complex128), [0])
        elif kind == "unnormalized_initial_state":
            c = pq.Circuit(1, 0)
            pq.simulate(c).initial_state([2.0, 0.0]).run()
        elif kind == "non_clifford_on_stabilizer":
            c = pq.Circuit(2, 0)
            c.add_gate(pq.Gate.t(), [0])
            pq.simulate(c).backend(pq.BackendKind.stabilizer()).run()
        elif kind == "entangling_on_product_state":
            c = pq.Circuit(2, 0)
            c.add_gate(pq.Gate.h(), [0])
            c.add_gate(pq.Gate.cx(), [0, 1])
            pq.simulate(c).backend(pq.BackendKind.product_state()).run()
        elif kind == "invalid_noise_prob":
            c = pq.CircuitBuilder(1).h(0).build()
            pq.NoiseBuilder().after_gates(pq.GateFilter.all().arity(1), pq.NoiseChannel.depolarizing(1.5)).build(c)
        elif kind == "zero_bond_dim":
            c = pq.Circuit(2, 0)
            pq.simulate(c).backend(pq.BackendKind.mps(0)).run()
        elif kind == "require_exact_rejects_approx":
            c = pq.Circuit(4, 0)
            for q in range(4):
                c.add_gate(pq.Gate.h(), [q])
            for q in range(3):
                c.add_gate(pq.Gate.cx(), [q, q + 1])
            c.add_gate(pq.Gate.t(), [0])
            c.add_gate(pq.Gate.cx(), [3, 0])
            pq.simulate(c).backend(pq.BackendKind.mps(1)).require_exact().run()
    except pq.PrismError as exc:
        return (
            CaseResult(
                case_id=case.case_id,
                family=case.family,
                backend=case.backend,
                terminal=case.terminal,
                reference="graceful_rejection",
                status="PASS",
                exactness_class="exact",
                primary_error=None,
                metrics={"rejected_cleanly": 1.0},
                gates_used=gates_used,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"gracefully rejected: {getattr(exc, 'kind', type(exc).__name__)}",
            ),
            {},
        )

    return (
        CaseResult(
            case_id=case.case_id,
            family=case.family,
            backend=case.backend,
            terminal=case.terminal,
            reference="graceful_rejection",
            status="FAIL",
            exactness_class="exact",
            gates_used=gates_used,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            reason=f"invalid input {kind!r} was accepted instead of rejected",
        ),
        {"expected": {"expect_error": kind}, "actual": {"accepted": True}},
    )
