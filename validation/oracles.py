"""Deliberately simple, independent textbook reference oracles in pure NumPy.

Implements dense statevector, dense density matrix + Kraus channels, exact dynamic-circuit
branch enumeration, analytical closed forms, finite-difference + parameter-shift gradients,
and small-code QEC Pauli enumeration with zero shared code with PRISM-Q.
"""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np

from .schema import NoiseSpec, OpSpec, ValidationCase


SQRT1_2 = 1.0 / math.sqrt(2.0)

PAULI_MATS: dict[str, np.ndarray] = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def decode_complex_matrix(raw: list[list[list[float]]]) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    return arr[..., 0] + 1j * arr[..., 1]


def encode_complex_matrix(mat: np.ndarray) -> list[list[list[float]]]:
    c = np.asarray(mat, dtype=np.complex128)
    return [[[float(v.real), float(v.imag)] for v in row] for row in c]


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
            raise ValueError(f"Unbound parameter {name!r} in op {op.kind}")
    return out


def textbook_gate_matrix(op: OpSpec, bindings: dict[str, float] | None = None) -> np.ndarray:
    """Return textbook unitary matrix for `op` with targets[0] as MSB of the local index."""
    params = _resolve_params(op, bindings or {})
    k = op.kind

    if k == "id":
        return np.eye(2, dtype=np.complex128)
    if k == "x":
        return PAULI_MATS["X"].copy()
    if k == "y":
        return PAULI_MATS["Y"].copy()
    if k == "z":
        return PAULI_MATS["Z"].copy()
    if k == "h":
        return SQRT1_2 * np.array([[1, 1], [1, -1]], dtype=np.complex128)
    if k == "s":
        return np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    if k == "sdg":
        return np.array([[1, 0], [0, -1j]], dtype=np.complex128)
    if k == "t":
        return np.array([[1, 0], [0, cmath.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
    if k == "tdg":
        return np.array([[1, 0], [0, cmath.exp(-1j * math.pi / 4.0)]], dtype=np.complex128)
    if k == "sx":
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
    if k == "sxdg":
        return 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=np.complex128)
    if k == "rx":
        th = params[0]
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if k == "ry":
        th = params[0]
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if k == "rz":
        th = params[0]
        return np.array(
            [[cmath.exp(-0.5j * th), 0], [0, cmath.exp(0.5j * th)]],
            dtype=np.complex128,
        )
    if k == "p":
        th = params[0]
        return np.array([[1, 0], [0, cmath.exp(1j * th)]], dtype=np.complex128)
    if k == "u":
        th, phi, lam = params[0], params[1], params[2]
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array(
            [
                [c, -cmath.exp(1j * lam) * s],
                [cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c],
            ],
            dtype=np.complex128,
        )
    if k == "cx":
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=np.complex128,
        )
    if k == "cy":
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]],
            dtype=np.complex128,
        )
    if k == "cz":
        return np.diag([1, 1, 1, -1]).astype(np.complex128)
    if k == "swap":
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=np.complex128,
        )
    if k == "rzz":
        th = params[0]
        em, ep = cmath.exp(-0.5j * th), cmath.exp(0.5j * th)
        return np.diag([em, ep, ep, em]).astype(np.complex128)
    if k == "rxx":
        th = params[0]
        c, s = math.cos(th / 2.0), -1j * math.sin(th / 2.0)
        return np.array(
            [[c, 0, 0, s], [0, c, s, 0], [0, s, c, 0], [s, 0, 0, c]],
            dtype=np.complex128,
        )
    if k == "ryy":
        th = params[0]
        c, s = math.cos(th / 2.0), -1j * math.sin(th / 2.0)
        return np.array(
            [[c, 0, 0, -s], [0, c, s, 0], [0, s, c, 0], [-s, 0, 0, c]],
            dtype=np.complex128,
        )
    if k == "cp":
        th = params[0]
        return np.diag([1, 1, 1, cmath.exp(1j * th)]).astype(np.complex128)
    if k == "crx":
        th = params[0]
        c, s = math.cos(th / 2.0), -1j * math.sin(th / 2.0)
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, s], [0, 0, s, c]],
            dtype=np.complex128,
        )
    if k == "cry":
        th = params[0]
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]],
            dtype=np.complex128,
        )
    if k == "crz":
        th = params[0]
        return np.diag([1, 1, cmath.exp(-0.5j * th), cmath.exp(0.5j * th)]).astype(np.complex128)
    if k == "ccx":
        m = np.eye(8, dtype=np.complex128)
        m[6, 6] = m[7, 7] = 0.0
        m[6, 7] = m[7, 6] = 1.0
        return m
    if k == "cswap":
        m = np.eye(8, dtype=np.complex128)
        m[5, 5] = m[6, 6] = 0.0
        m[5, 6] = m[6, 5] = 1.0
        return m
    if k == "unitary":
        assert op.matrix is not None
        return decode_complex_matrix(op.matrix)
    if k == "controlled_unitary":
        assert op.matrix is not None
        sub = decode_complex_matrix(op.matrix)
        n_ctrl = len(op.controls)
        n_tgt = len(op.targets)
        vals = op.control_values if op.control_values else [True] * n_ctrl
        total = n_ctrl + n_tgt
        dim = 1 << total
        m = np.eye(dim, dtype=np.complex128)
        ctrl_pattern = 0
        for idx, v in enumerate(vals):
            if v:
                ctrl_pattern |= 1 << (n_ctrl - 1 - idx)
        sub_dim = 1 << n_tgt
        offset = ctrl_pattern * sub_dim
        m[offset : offset + sub_dim, offset : offset + sub_dim] = sub
        return m
    if k == "pauli_rot":
        th = params[0]
        p_mat = np.array([[1.0 + 0j]], dtype=np.complex128)
        for ax in op.pauli_axes:
            p_mat = np.kron(p_mat, PAULI_MATS[ax.upper()])
        dim = p_mat.shape[0]
        return math.cos(th / 2.0) * np.eye(dim, dtype=np.complex128) - 1j * math.sin(th / 2.0) * p_mat
    raise ValueError(f"Unsupported textbook gate kind: {k!r}")


def _op_qubits(op: OpSpec) -> list[int]:
    if op.kind == "controlled_unitary":
        return list(op.controls) + list(op.targets)
    return list(op.targets)


def apply_matrix_to_statevector(
    state: np.ndarray,
    num_qubits: int,
    qubits: list[int],
    mat: np.ndarray,
) -> np.ndarray:
    """Apply `mat` (MSB = qubits[0]) to little-endian statevector `state` (bit q is qubit q)."""
    k = len(qubits)
    if k == 0:
        return state
    # Reshape little-endian vector [0..2^n-1] so axis `num_qubits - 1 - q` is qubit q.
    tensor = state.reshape((2,) * num_qubits)
    axes = [num_qubits - 1 - q for q in qubits]
    other = [ax for ax in range(num_qubits) if ax not in axes]
    perm = axes + other
    inv_perm = np.argsort(perm)
    transposed = np.transpose(tensor, perm).reshape((1 << k, -1))
    updated = mat @ transposed
    restored = np.transpose(updated.reshape((2,) * num_qubits), inv_perm)
    return restored.reshape(-1)


def apply_kraus_to_density_matrix(
    rho: np.ndarray,
    num_qubits: int,
    qubits: list[int],
    kraus: list[np.ndarray],
) -> np.ndarray:
    """Apply rho -> sum_j K_j rho K_j^dag directly on the full 2^n x 2^n matrix."""
    dim = 1 << num_qubits
    out = np.zeros((dim, dim), dtype=np.complex128)
    for k_op in kraus:
        # Left apply K to each column of rho
        left = np.zeros_like(rho)
        for col in range(dim):
            left[:, col] = apply_matrix_to_statevector(rho[:, col], num_qubits, qubits, k_op)
        # Right apply K^dag: row r of (L K^dag) is conj(K conj(row r of L))
        for row in range(dim):
            out[row, :] += apply_matrix_to_statevector(
                left[row, :].conj(), num_qubits, qubits, k_op
            ).conj()
    return out


def kraus_from_noise_spec(noise: NoiseSpec | None, arity: int) -> list[np.ndarray]:
    """Build exact Kraus operators for a NoiseSpec on a 1q or 2q gate."""
    if noise is None or noise.kind == "none":
        return []
    k = noise.kind
    p = noise.params
    if k == "depolarizing_1q" and arity == 1:
        prob = float(p["p"])
        return [
            math.sqrt(1.0 - prob) * PAULI_MATS["I"],
            math.sqrt(prob / 3.0) * PAULI_MATS["X"],
            math.sqrt(prob / 3.0) * PAULI_MATS["Y"],
            math.sqrt(prob / 3.0) * PAULI_MATS["Z"],
        ]
    if k == "depolarizing_2q" and arity == 2:
        prob = float(p["p"])
        ops: list[np.ndarray] = []
        for a in ("I", "X", "Y", "Z"):
            for b in ("I", "X", "Y", "Z"):
                w = math.sqrt(1.0 - prob) if (a == "I" and b == "I") else math.sqrt(prob / 15.0)
                ops.append(w * np.kron(PAULI_MATS[a], PAULI_MATS[b]))
        return ops
    if k == "amplitude_damping" and arity == 1:
        g = float(p["gamma"])
        return [
            np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]], dtype=np.complex128),
            np.array([[0.0, math.sqrt(g)], [0.0, 0.0]], dtype=np.complex128),
        ]
    if k == "phase_damping" and arity == 1:
        g = float(p["gamma"])
        return [
            np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]], dtype=np.complex128),
            np.array([[0.0, 0.0], [0.0, math.sqrt(g)]], dtype=np.complex128),
        ]
    if k == "pauli_1q" and arity == 1:
        px, py, pz = float(p["px"]), float(p["py"]), float(p["pz"])
        pi = max(0.0, 1.0 - px - py - pz)
        return [
            math.sqrt(pi) * PAULI_MATS["I"],
            math.sqrt(px) * PAULI_MATS["X"],
            math.sqrt(py) * PAULI_MATS["Y"],
            math.sqrt(pz) * PAULI_MATS["Z"],
        ]
    if k == "custom_1q" and arity == 1:
        return [decode_complex_matrix(m) for m in p["kraus"]]
    if k == "mixed":
        if arity == 1 and "1q" in p:
            return kraus_from_noise_spec(NoiseSpec.from_dict(p["1q"]), 1)
        if arity == 2 and "2q" in p:
            return kraus_from_noise_spec(NoiseSpec.from_dict(p["2q"]), 2)
    return []


def eval_condition(cond: dict[str, Any], cbits: tuple[bool, ...]) -> bool:
    kind = cond["kind"]
    if kind == "bit":
        return cbits[int(cond["bit"])] == bool(cond.get("value", True))
    if kind == "parity":
        parity = sum(1 for b in cond["bits"] if cbits[int(b)]) % 2 == 1
        return parity == bool(cond.get("expected", True))
    if kind == "register_equals":
        off = int(cond["offset"])
        size = int(cond["size"])
        val = sum((1 << i) for i in range(size) if cbits[off + i])
        return val == int(cond["value"])
    if kind == "register_not_equals":
        off = int(cond["offset"])
        size = int(cond["size"])
        val = sum((1 << i) for i in range(size) if cbits[off + i])
        return val != int(cond["value"])
    raise ValueError(f"Unknown classical condition kind: {kind!r}")


def _initial_sv(case: ValidationCase) -> np.ndarray:
    dim = 1 << case.num_qubits
    if case.initial_state is not None:
        arr = np.asarray(case.initial_state, dtype=np.float64)
        sv = arr[:, 0] + 1j * arr[:, 1]
        return sv.astype(np.complex128)
    sv = np.zeros(dim, dtype=np.complex128)
    sv[0] = 1.0
    return sv


def textbook_statevector_with_saves(
    case: ValidationCase,
    bindings: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Exact textbook pure-state evolution, recording intermediate save snapshots."""
    b = case.param_bindings if bindings is None else bindings
    state = _initial_sv(case)
    saves: list[dict[str, Any]] = []
    for idx, op in enumerate(case.ops):
        if op.kind == "barrier":
            continue
        if op.kind == "save":
            spec = (op.save_spec or "probabilities").lower()
            label = op.save_label or f"save_{idx}"
            if spec == "statevector":
                saves.append({"label": label, "kind": "statevector", "value": state.copy()})
            elif spec == "density_matrix":
                saves.append({"label": label, "kind": "density_matrix", "value": np.outer(state, state.conj())})
            else:
                saves.append({"label": label, "kind": "probabilities", "value": np.abs(state) ** 2})
            continue
        if op.kind in ("measure", "reset", "conditional"):
            raise ValueError(f"Non-unitary op {op.kind!r} requires branch or density-matrix oracle")
        mat = textbook_gate_matrix(op, b)
        state = apply_matrix_to_statevector(state, case.num_qubits, _op_qubits(op), mat)
    return state, saves


def textbook_statevector(case: ValidationCase, bindings: dict[str, float] | None = None) -> np.ndarray:
    """Exact textbook pure-state evolution for unitary circuits."""
    sv, _ = textbook_statevector_with_saves(case, bindings)
    return sv


def textbook_density_matrix(case: ValidationCase, bindings: dict[str, float] | None = None) -> np.ndarray:
    """Exact textbook density-matrix evolution with Kraus noise and projective reset."""
    b = case.param_bindings if bindings is None else bindings
    if case.initial_density_matrix is not None:
        rho = decode_complex_matrix(case.initial_density_matrix)
    else:
        sv = _initial_sv(case)
        rho = np.outer(sv, sv.conj())

    for op in case.ops:
        if op.kind in ("barrier", "save"):
            continue
        if op.kind == "reset":
            q = op.targets[0]
            k0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
            k1 = np.array([[0, 1], [0, 0]], dtype=np.complex128)
            rho = apply_kraus_to_density_matrix(rho, case.num_qubits, [q], [k0, k1])
            continue
        if op.kind == "measure":
            # Non-selective projective measurement (dephasing in Z basis)
            q = op.targets[0]
            p0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
            p1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
            rho = apply_kraus_to_density_matrix(rho, case.num_qubits, [q], [p0, p1])
            continue
        if op.kind == "conditional":
            raise ValueError("Classically conditioned ops require textbook_dynamic_branches")
        qubits = _op_qubits(op)
        mat = textbook_gate_matrix(op, b)
        rho = apply_kraus_to_density_matrix(rho, case.num_qubits, qubits, [mat])
        if case.noise is not None and case.noise.kind != "none":
            kraus = kraus_from_noise_spec(case.noise, len(qubits))
            if kraus:
                rho = apply_kraus_to_density_matrix(rho, case.num_qubits, qubits, kraus)
    return rho


def textbook_dynamic_branches(
    case: ValidationCase,
    bindings: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Exact branch enumeration for mid-circuit measurements, resets, and classical conditions.

    Returns exact classical-bit outcome probabilities (`clbit_probs`, length 2^num_clbits,
    indexed little-endian where bit c is classical bit c) and average quantum state
    probabilities (`quantum_probs`, length 2^num_qubits).
    """
    b = case.param_bindings if bindings is None else bindings
    n = case.num_qubits
    nc = case.num_clbits
    init_cbits = (False,) * nc
    branches: list[tuple[float, np.ndarray, tuple[bool, ...]]] = [(1.0, _initial_sv(case), init_cbits)]

    for op in case.ops:
        if op.kind in ("barrier", "save"):
            continue
        if op.kind == "measure":
            q = op.targets[0]
            c = op.clbit if op.clbit is not None else q
            bit_mask = 1 << q
            indices = np.arange(1 << n)
            mask1 = (indices & bit_mask) != 0
            mask0 = ~mask1
            next_branches: list[tuple[float, np.ndarray, tuple[bool, ...]]] = []
            for weight, sv, cbits in branches:
                p0 = float(np.sum(np.abs(sv[mask0]) ** 2))
                p1 = float(np.sum(np.abs(sv[mask1]) ** 2))
                if p0 > 1e-15:
                    sv0 = sv.copy()
                    sv0[mask1] = 0.0
                    sv0 /= math.sqrt(p0)
                    cb0 = list(cbits)
                    cb0[c] = False
                    next_branches.append((weight * p0, sv0, tuple(cb0)))
                if p1 > 1e-15:
                    sv1 = sv.copy()
                    sv1[mask0] = 0.0
                    sv1 /= math.sqrt(p1)
                    cb1 = list(cbits)
                    cb1[c] = True
                    next_branches.append((weight * p1, sv1, tuple(cb1)))
            branches = next_branches
            continue
        if op.kind == "reset":
            q = op.targets[0]
            bit_mask = 1 << q
            indices = np.arange(1 << n)
            mask1 = (indices & bit_mask) != 0
            mask0 = ~mask1
            next_branches = []
            for weight, sv, cbits in branches:
                p0 = float(np.sum(np.abs(sv[mask0]) ** 2))
                p1 = float(np.sum(np.abs(sv[mask1]) ** 2))
                if p0 > 1e-15:
                    sv0 = sv.copy()
                    sv0[mask1] = 0.0
                    sv0 /= math.sqrt(p0)
                    next_branches.append((weight * p0, sv0, cbits))
                if p1 > 1e-15:
                    sv1 = sv.copy()
                    sv1[mask0] = 0.0
                    sv1 /= math.sqrt(p1)
                    sv1 = apply_matrix_to_statevector(sv1, n, [q], PAULI_MATS["X"])
                    next_branches.append((weight * p1, sv1, cbits))
            branches = next_branches
            continue
        if op.kind == "conditional":
            assert op.condition is not None
            inner = OpSpec(
                kind=op.condition["gate"],
                targets=list(op.targets),
                params=list(op.params),
                param_names=list(op.param_names),
                controls=list(op.controls),
                control_values=list(op.control_values),
                matrix=op.matrix,
                pauli_axes=list(op.pauli_axes),
            )
            mat = textbook_gate_matrix(inner, b)
            updated_branches: list[tuple[float, np.ndarray, tuple[bool, ...]]] = []
            for weight, sv, cbits in branches:
                if eval_condition(op.condition, cbits):
                    sv = apply_matrix_to_statevector(sv, n, _op_qubits(inner), mat)
                updated_branches.append((weight, sv, cbits))
            branches = updated_branches
            continue

        qubits = _op_qubits(op)
        mat = textbook_gate_matrix(op, b)
        branches = [
            (w, apply_matrix_to_statevector(sv, n, qubits, mat), cbits)
            for (w, sv, cbits) in branches
        ]

    clbit_probs = np.zeros(1 << nc, dtype=np.float64) if nc > 0 else np.array([1.0], dtype=np.float64)
    quantum_probs = np.zeros(1 << n, dtype=np.float64)
    for weight, sv, cbits in branches:
        quantum_probs += weight * (np.abs(sv) ** 2)
        if nc > 0:
            cidx = sum((1 << i) for i, bit in enumerate(cbits) if bit)
            clbit_probs[cidx] += weight

    return {
        "clbit_probs": clbit_probs,
        "quantum_probs": quantum_probs,
        "num_branches": len(branches),
    }


def textbook_pauli_expectation_sv(sv: np.ndarray, num_qubits: int, terms: list[tuple[int, str]]) -> float:
    """Exact <psi|P|psi> computed directly from statevector `sv`."""
    cur = sv.copy()
    for q, ax in terms:
        cur = apply_matrix_to_statevector(cur, num_qubits, [q], PAULI_MATS[ax.upper()])
    return float(np.vdot(sv, cur).real)


def textbook_pauli_expectation_dm(rho: np.ndarray, num_qubits: int, terms: list[tuple[int, str]]) -> float:
    """Exact Tr(rho P) computed directly from density matrix `rho`."""
    dim = 1 << num_qubits
    # Compute P * rho column by column and take trace
    trace = 0.0j
    for col in range(dim):
        vec = rho[:, col]
        for q, ax in terms:
            vec = apply_matrix_to_statevector(vec, num_qubits, [q], PAULI_MATS[ax.upper()])
        trace += vec[col]
    return float(trace.real)


def textbook_observable_expectation_and_variance(
    sv: np.ndarray,
    num_qubits: int,
    hamiltonian: list[dict[str, Any]],
) -> tuple[float, float]:
    """Exact <H> and Var(H) = <H^2> - <H>^2 directly from statevector."""
    h_psi = np.zeros_like(sv)
    for term in hamiltonian:
        coeff = float(term["coeff"])
        cur = sv.copy()
        for q, ax in term["paulis"]:
            cur = apply_matrix_to_statevector(cur, num_qubits, [int(q)], PAULI_MATS[ax.upper()])
        h_psi += coeff * cur
    mean = float(np.vdot(sv, h_psi).real)
    second = float(np.vdot(h_psi, h_psi).real)
    return mean, max(0.0, second - mean * mean)


def textbook_reduced_density_matrix(
    rho: np.ndarray,
    num_qubits: int,
    keep_qubits: list[int],
) -> tuple[np.ndarray, float]:
    """Partial trace of `rho` keeping `keep_qubits` (LSB = keep_qubits[0]) and von Neumann entropy (nats)."""
    keep_axes = [num_qubits - 1 - q for q in reversed(keep_qubits)]
    trace_axes = [ax for ax in range(num_qubits) if ax not in keep_axes]
    k = len(keep_qubits)
    t = len(trace_axes)

    tensor = rho.reshape((2,) * (2 * num_qubits))
    row_perm = keep_axes + trace_axes
    col_perm = [num_qubits + ax for ax in keep_axes] + [num_qubits + ax for ax in trace_axes]
    perm = row_perm + col_perm
    reordered = np.transpose(tensor, perm).reshape((1 << k, 1 << t, 1 << k, 1 << t))
    rdm = np.einsum("aibi->ab", reordered)
    rdm_herm = 0.5 * (rdm + rdm.conj().T)
    eigs = np.linalg.eigvalsh(rdm_herm)
    eigs = eigs[eigs > 1e-15]
    entropy = float(-np.sum(eigs * np.log(eigs))) if eigs.size else 0.0
    return rdm, entropy


def textbook_observable_expectation_and_variance_dm(
    rho: np.ndarray,
    num_qubits: int,
    hamiltonian: list[dict[str, Any]],
) -> tuple[float, float]:
    """Exact Tr(rho H) and Var(H) = Tr(rho H^2) - Tr(rho H)^2 directly from density matrix."""
    dim = 1 << num_qubits
    h_mat = np.zeros((dim, dim), dtype=np.complex128)
    for term in hamiltonian:
        coeff = float(term["coeff"])
        # Build P acting on each basis state
        p_mat = np.zeros((dim, dim), dtype=np.complex128)
        for col in range(dim):
            vec = np.zeros(dim, dtype=np.complex128)
            vec[col] = 1.0
            for q, ax in term["paulis"]:
                vec = apply_matrix_to_statevector(vec, num_qubits, [int(q)], PAULI_MATS[ax.upper()])
            p_mat[:, col] = vec
        h_mat += coeff * p_mat
    mean = float(np.real(np.trace(rho @ h_mat)))
    second = float(np.real(np.trace(rho @ (h_mat @ h_mat))))
    return mean, max(0.0, second - mean * mean)


def textbook_gradients_multi_step(
    case: ValidationCase,
    steps: tuple[float, ...] = (1e-5, 1e-6, 1e-7),
) -> dict[str, Any]:
    """Independent finite-difference (multi-step), directional derivative, and parameter-shift oracle."""
    names = list(case.param_bindings.keys())
    if not names:
        return {
            "names": [],
            "value": 0.0,
            "fd_primary": np.zeros(0, dtype=np.float64),
            "shift_grad": np.zeros(0, dtype=np.float64),
            "fd_by_step": {},
            "direction": np.zeros(0, dtype=np.float64),
            "directional_derivative": 0.0,
        }

    def eval_exp(bindings: dict[str, float]) -> float:
        if case.noise is not None and case.noise.kind != "none":
            rho = textbook_density_matrix(case, bindings)
            return sum(
                float(t["coeff"])
                * textbook_pauli_expectation_dm(rho, case.num_qubits, [(int(q), ax) for q, ax in t["paulis"]])
                for t in case.observables
            )
        sv = textbook_statevector(case, bindings)
        mean, _ = textbook_observable_expectation_and_variance(sv, case.num_qubits, case.observables)
        return mean

    base_value = eval_exp(case.param_bindings)
    fd_by_step: dict[str, list[float]] = {}
    for h in steps:
        grad: list[float] = []
        for name in names:
            p_plus = dict(case.param_bindings)
            p_minus = dict(case.param_bindings)
            p_plus[name] += h
            p_minus[name] -= h
            grad.append((eval_exp(p_plus) - eval_exp(p_minus)) / (2.0 * h))
        fd_by_step[f"{h:.0e}"] = grad

    primary_key = f"{steps[len(steps) // 2]:.0e}"

    # Independent parameter-shift oracle (sums individual shifts for shared parameters)
    shift_grad = np.zeros(len(names), dtype=np.float64)
    shift_applicable = True
    for i, name in enumerate(names):
        matching_ops = [op_idx for op_idx, op in enumerate(case.ops) if op.param_names and op.param_names[0] == name]
        if not matching_ops:
            continue
        total_d = 0.0
        for op_idx in matching_ops:
            kind = case.ops[op_idx].kind.lower()
            if kind not in ("rx", "ry", "rz", "p", "rzz", "rxx", "ryy", "pauli_rot"):
                shift_applicable = False
                break
            # Shift only this occurrence via a temporary unique name
            tmp_case = ValidationCase.from_dict(case.to_dict())
            tmp_case.ops[op_idx].param_names = ["__shift_tmp__"]
            p_plus = dict(case.param_bindings)
            p_minus = dict(case.param_bindings)
            p_plus["__shift_tmp__"] = case.param_bindings[name] + math.pi / 2.0
            p_minus["__shift_tmp__"] = case.param_bindings[name] - math.pi / 2.0
            if tmp_case.noise is not None and tmp_case.noise.kind != "none":
                vp = sum(
                    float(t["coeff"])
                    * textbook_pauli_expectation_dm(
                        textbook_density_matrix(tmp_case, p_plus),
                        tmp_case.num_qubits,
                        [(int(q), ax) for q, ax in t["paulis"]],
                    )
                    for t in tmp_case.observables
                )
                vm = sum(
                    float(t["coeff"])
                    * textbook_pauli_expectation_dm(
                        textbook_density_matrix(tmp_case, p_minus),
                        tmp_case.num_qubits,
                        [(int(q), ax) for q, ax in t["paulis"]],
                    )
                    for t in tmp_case.observables
                )
            else:
                vp, _ = textbook_observable_expectation_and_variance(
                    textbook_statevector(tmp_case, p_plus), tmp_case.num_qubits, tmp_case.observables
                )
                vm, _ = textbook_observable_expectation_and_variance(
                    textbook_statevector(tmp_case, p_minus), tmp_case.num_qubits, tmp_case.observables
                )
            total_d += 0.5 * (vp - vm)
        shift_grad[i] = total_d

    v = np.array([math.cos(i + 0.5) for i in range(len(names))], dtype=np.float64)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    h_dir = steps[len(steps) // 2]
    p_plus = {k: case.param_bindings[k] + h_dir * float(v[i]) for i, k in enumerate(names)}
    p_minus = {k: case.param_bindings[k] - h_dir * float(v[i]) for i, k in enumerate(names)}
    directional = (eval_exp(p_plus) - eval_exp(p_minus)) / (2.0 * h_dir)

    return {
        "names": names,
        "value": base_value,
        "fd_primary": np.asarray(fd_by_step[primary_key], dtype=np.float64),
        "shift_grad": shift_grad if shift_applicable else None,
        "fd_by_step": fd_by_step,
        "direction": v,
        "directional_derivative": directional,
    }


def textbook_repetition_code_exact_ler(distance: int, p_flip: float) -> float:
    """Exact independent enumeration of logical error rate for a distance-d repetition code under bit flips."""
    ler = 0.0
    threshold = distance // 2
    for weight in range(threshold + 1, distance + 1):
        ways = math.comb(distance, weight)
        ler += ways * (p_flip**weight) * ((1.0 - p_flip) ** (distance - weight))
    return ler


def textbook_marginals_from_probs(probs: np.ndarray, num_qubits: int) -> np.ndarray:
    """Return array of shape (num_qubits, 2) holding (P(q=0), P(q=1))."""
    indices = np.arange(1 << num_qubits)
    out = np.zeros((num_qubits, 2), dtype=np.float64)
    for q in range(num_qubits):
        p1 = float(np.sum(probs[(indices & (1 << q)) != 0]))
        out[q, 0] = 1.0 - p1
        out[q, 1] = p1
    return out
