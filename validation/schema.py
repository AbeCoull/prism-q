"""Canonical structured JSON schema for validation cases, results, and failure artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class OpSpec:
    """Single quantum or classical instruction in the canonical validation IR."""

    kind: str
    targets: list[int] = field(default_factory=list)
    params: list[float] = field(default_factory=list)
    param_names: list[str] = field(default_factory=list)
    controls: list[int] = field(default_factory=list)
    control_values: list[bool] = field(default_factory=list)
    clbit: int | None = None
    condition: dict[str, Any] | None = None
    matrix: list[list[list[float]]] | None = None  # [[ [re, im], ... ], ...]
    pauli_axes: list[str] = field(default_factory=list)
    save_spec: str | None = None
    save_label: str | None = None
    kraus: list[list[list[list[float]]]] | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        return {k: v for k, v in raw.items() if v is not None and v != [] and v != {}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpSpec:
        return cls(
            kind=data["kind"],
            targets=list(data.get("targets", [])),
            params=list(data.get("params", [])),
            param_names=list(data.get("param_names", [])),
            controls=list(data.get("controls", [])),
            control_values=list(data.get("control_values", [])),
            clbit=data.get("clbit"),
            condition=data.get("condition"),
            matrix=data.get("matrix"),
            pauli_axes=list(data.get("pauli_axes", [])),
            save_spec=data.get("save_spec"),
            save_label=data.get("save_label"),
            kraus=data.get("kraus"),
        )


@dataclass(slots=True)
class NoiseSpec:
    """Structured noise model specification."""

    kind: str  # "none", "depolarizing_1q", "depolarizing_2q", "amplitude_damping", "phase_damping", "pauli_1q", "custom_1q", "mixed"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": self.params}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> NoiseSpec | None:
        if data is None:
            return None
        return cls(kind=data["kind"], params=dict(data.get("params", {})))


@dataclass(slots=True)
class ValidationCase:
    """Self-contained, reproducible specification of one correctness validation case."""

    case_id: str
    family: str
    gen_seed: int
    exec_seed: int
    num_qubits: int
    num_clbits: int
    ops: list[OpSpec]
    backend: str = "auto"
    backend_params: dict[str, Any] = field(default_factory=dict)
    terminal: str = "run"  # run, state_vector, marginals, counts, shots, expectation, observable, variance, rdm, entropy, gradient, gradient_shift, qec
    optimization: dict[str, Any] = field(default_factory=dict)
    hardware_target: str = "cpu"
    noise: NoiseSpec | None = None
    reference: str = "textbook_numpy"
    comparison_method: str = "probabilities"
    tolerance_policy: str = "exact_dense"
    expected_semantics: str = "exact"
    param_bindings: dict[str, float] = field(default_factory=dict)
    observables: list[dict[str, Any]] = field(default_factory=list)
    subsystem: list[int] = field(default_factory=list)
    initial_state: list[list[float]] | None = None
    initial_density_matrix: list[list[list[float]]] | None = None
    limits: dict[str, Any] = field(default_factory=dict)
    require_exact: bool = False
    shots: int = 0
    tags: list[str] = field(default_factory=list)
    analytical_expected: dict[str, Any] | None = None
    expect_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "family": self.family,
            "gen_seed": self.gen_seed,
            "exec_seed": self.exec_seed,
            "num_qubits": self.num_qubits,
            "num_clbits": self.num_clbits,
            "ops": [op.to_dict() for op in self.ops],
            "backend": self.backend,
            "backend_params": self.backend_params,
            "terminal": self.terminal,
            "optimization": self.optimization,
            "hardware_target": self.hardware_target,
            "noise": self.noise.to_dict() if self.noise else None,
            "reference": self.reference,
            "comparison_method": self.comparison_method,
            "tolerance_policy": self.tolerance_policy,
            "expected_semantics": self.expected_semantics,
            "param_bindings": self.param_bindings,
            "observables": self.observables,
            "subsystem": self.subsystem,
            "initial_state": self.initial_state,
            "initial_density_matrix": self.initial_density_matrix,
            "limits": self.limits,
            "require_exact": self.require_exact,
            "shots": self.shots,
            "tags": self.tags,
            "analytical_expected": self.analytical_expected,
            "expect_error": self.expect_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ValidationCase:
        return cls(
            case_id=data["case_id"],
            family=data["family"],
            gen_seed=int(data["gen_seed"]),
            exec_seed=int(data["exec_seed"]),
            num_qubits=int(data["num_qubits"]),
            num_clbits=int(data["num_clbits"]),
            ops=[OpSpec.from_dict(op) for op in data["ops"]],
            backend=data.get("backend", "auto"),
            backend_params=dict(data.get("backend_params", {})),
            terminal=data.get("terminal", "run"),
            optimization=dict(data.get("optimization", {})),
            hardware_target=data.get("hardware_target", "cpu"),
            noise=NoiseSpec.from_dict(data.get("noise")),
            reference=data.get("reference", "textbook_numpy"),
            comparison_method=data.get("comparison_method", "probabilities"),
            tolerance_policy=data.get("tolerance_policy", "exact_dense"),
            expected_semantics=data.get("expected_semantics", "exact"),
            param_bindings=dict(data.get("param_bindings", {})),
            observables=list(data.get("observables", [])),
            subsystem=list(data.get("subsystem", [])),
            initial_state=data.get("initial_state"),
            initial_density_matrix=data.get("initial_density_matrix"),
            limits=dict(data.get("limits", {})),
            require_exact=bool(data.get("require_exact", False)),
            shots=int(data.get("shots", 0)),
            tags=list(data.get("tags", [])),
            analytical_expected=data.get("analytical_expected"),
            expect_error=data.get("expect_error"),
        )


@dataclass(slots=True)
class CaseResult:
    """Structured result for one validation case."""

    case_id: str
    family: str
    backend: str
    terminal: str
    reference: str
    status: str  # PASS, FAIL, SKIPPED, UNSUPPORTED, INCONCLUSIVE
    exactness_class: str  # exact, certified_approximate, heuristic_approximate, statistical
    primary_error: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    approx_info: dict[str, Any] = field(default_factory=dict)
    plan_info: dict[str, Any] = field(default_factory=dict)
    meta_info: dict[str, Any] = field(default_factory=dict)
    statistical_info: dict[str, Any] = field(default_factory=dict)
    gates_used: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    reason: str = ""
    failure_artifact_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FailureArtifact:
    """Self-contained failure reproducer emitted on every failed validation case."""

    schema_version: str
    case_id: str
    original_case: dict[str, Any]
    reduced_case: dict[str, Any] | None
    original_qasm: str | None
    reduced_qasm: str | None
    gen_seed: int
    exec_seed: int
    backend_config: dict[str, Any]
    reference_config: dict[str, Any]
    expected_digest: dict[str, Any]
    actual_digest: dict[str, Any]
    numerical_differences: dict[str, Any]
    failure_reason: str
    prism_commit: str
    dependency_versions: dict[str, str]
    hardware_environment: dict[str, Any]
    replay_command: str
    minimization_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
