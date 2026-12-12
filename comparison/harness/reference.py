"""Independent exact reference for measurement statistics.

Shares no code with any simulator under test. The distribution of a few
classical bits depends only on the instructions in their causal past: gates
that touch a qubit already in the cone, measurements and resets of such qubits,
and the measurements whose bits feed a conditional inside the cone. That past
cone is extracted by a backward pass and evaluated exactly with a small NumPy
statevector that branches on every measurement in it. On local circuits the
cone stays narrow at any register width, which gives exact marginals for
circuits far beyond a dense statevector (10,000-qubit Clifford brickwork, a
200-qubit shallow circuit, disconnected components).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np

MAX_CONE_QUBITS = 20
MAX_CONE_MEASUREMENTS = 14
_PRUNE = 1e-14

_S2 = 1.0 / math.sqrt(2.0)
_FIXED: dict[str, np.ndarray] = {
    "h": np.array([[_S2, _S2], [_S2, -_S2]], dtype=np.complex128),
    "x": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "s": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "sdg": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
    "t": np.array([[1, 0], [0, np.exp(0.25j * math.pi)]], dtype=np.complex128),
    "tdg": np.array([[1, 0], [0, np.exp(-0.25j * math.pi)]], dtype=np.complex128),
    # Basis |a b> with a the first listed qubit (the control).
    "cx": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128).reshape(2, 2, 2, 2),
    "cz": np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128).reshape(2, 2, 2, 2),
    "swap": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128).reshape(2, 2, 2, 2),
}


class ConeTooWide(Exception):
    pass


def _matrix(name: str, angle: float | None) -> np.ndarray:
    if name in _FIXED:
        return _FIXED[name]
    if name == "ry":
        c, s = math.cos(angle / 2), math.sin(angle / 2)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rx":
        c, s = math.cos(angle / 2), math.sin(angle / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if name == "rz":
        return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    if name == "cp":
        u = np.diag([1.0, 1.0, 1.0, np.exp(1j * angle)]).astype(np.complex128)
    elif name == "rzz":
        u = np.diag(np.exp(0.5j * angle * np.array([-1, 1, 1, -1]))).astype(np.complex128)
    elif name == "rxx":
        c, s = math.cos(angle / 2), -1j * math.sin(angle / 2)
        u = np.array([[c, 0, 0, s], [0, c, s, 0], [0, s, c, 0], [s, 0, 0, c]], dtype=np.complex128)
    elif name == "ryy":
        c, s = math.cos(angle / 2), 1j * math.sin(angle / 2)
        u = np.array([[c, 0, 0, s], [0, c, -s, 0], [0, -s, c, 0], [s, 0, 0, c]], dtype=np.complex128)
    else:
        raise ValueError(f"no matrix for {name}")
    return u.reshape(2, 2, 2, 2)


def _apply_inplace(psi: np.ndarray, name: str, axes: list[int], angle: float | None) -> np.ndarray:
    if len(axes) == 1:
        ax = axes[0]
        if name == "x":
            return np.flip(psi, axis=ax).copy()
        idx0 = [slice(None)] * psi.ndim
        idx1 = [slice(None)] * psi.ndim
        idx0[ax] = 0
        idx1[ax] = 1
        t0, t1 = tuple(idx0), tuple(idx1)
        if name == "z":
            psi[t1] = -psi[t1]
            return psi
        if name == "s":
            psi[t1] *= 1j
            return psi
        if name == "sdg":
            psi[t1] *= -1j
            return psi
        if name == "t":
            psi[t1] *= np.exp(0.25j * math.pi)
            return psi
        if name == "tdg":
            psi[t1] *= np.exp(-0.25j * math.pi)
            return psi
        if name == "rz":
            psi[t0] *= np.exp(-0.5j * angle)
            psi[t1] *= np.exp(0.5j * angle)
            return psi
        u = _matrix(name, angle)
        p0 = psi[t0]
        p1 = psi[t1]
        out0 = u[0, 0] * p0 + u[0, 1] * p1
        out1 = u[1, 0] * p0 + u[1, 1] * p1
        psi[t0] = out0
        psi[t1] = out1
        return psi
    a, b = axes
    if name == "swap":
        return np.swapaxes(psi, a, b).copy()
    if name == "cx":
        idx = [slice(None)] * psi.ndim
        idx[a] = 1
        t = tuple(idx)
        sub_b = b - 1 if b > a else b
        psi[t] = np.flip(psi[t], axis=sub_b)
        return psi
    if name == "cz":
        idx = [slice(None)] * psi.ndim
        idx[a] = 1
        idx[b] = 1
        psi[tuple(idx)] *= -1.0
        return psi
    if name == "cp":
        idx = [slice(None)] * psi.ndim
        idx[a] = 1
        idx[b] = 1
        psi[tuple(idx)] *= np.exp(1j * angle)
        return psi
    if name == "rzz":
        p_same = np.exp(-0.5j * angle)
        p_diff = np.exp(0.5j * angle)
        for va in (0, 1):
            for vb in (0, 1):
                idx = [slice(None)] * psi.ndim
                idx[a] = va
                idx[b] = vb
                psi[tuple(idx)] *= p_same if va == vb else p_diff
        return psi
    u = _matrix(name, angle)
    out = np.tensordot(u, psi, axes=([2, 3], axes))
    return np.moveaxis(out, [0, 1], axes)


def _apply(psi: np.ndarray, name: str, axes: list[int], angle: float | None) -> np.ndarray:
    return _apply_inplace(psi.copy(), name, axes, angle)


def cone(instructions: list[tuple], bits: Iterable[int], max_qubits: int | None = None) -> list[tuple]:
    """Instructions in the causal past of `bits`, in forward order."""
    want_bits = set(bits)
    live_qubits: set[int] = set()
    kept: list[tuple] = []
    for inst in reversed(instructions):
        kind = inst[0]
        if kind == "measure":
            _, q, c = inst
            if c in want_bits:
                want_bits.discard(c)
                live_qubits.add(q)
                kept.append(inst)
            elif q in live_qubits:
                kept.append(inst)
        elif kind == "reset":
            if inst[1] in live_qubits:
                kept.append(inst)
        elif kind == "gate":
            if live_qubits.intersection(inst[2]):
                live_qubits.update(inst[2])
                kept.append(inst)
        elif kind == "if":
            if live_qubits.intersection(inst[4]):
                live_qubits.update(inst[4])
                want_bits.add(inst[1])
                kept.append(inst)
        if max_qubits is not None and len(live_qubits) > max_qubits:
            raise ConeTooWide(f"cone exceeds {max_qubits} qubits")
    kept.reverse()
    return kept


def _terminal_start(sub: list[tuple]) -> int:
    """First index from which every remaining instruction is a terminal measurement."""
    idx = len(sub)
    while idx > 0 and sub[idx - 1][0] == "measure":
        idx -= 1
    return idx


def _split_components(sub: list[tuple], bits: list[int]) -> list[tuple[list[tuple], list[int]]]:
    """Partition `sub` and `bits` into causally independent components (union-find over qubits and classical bits)."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x: tuple[str, int]) -> tuple[str, int]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: tuple[str, int], b: tuple[str, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for inst in sub:
        kind = inst[0]
        nodes: list[tuple[str, int]] = [("q", q) for q in _qubits(inst)]
        if kind == "measure":
            nodes.append(("c", inst[2]))
        elif kind == "if":
            nodes.append(("c", inst[1]))
        for node in nodes[1:]:
            union(nodes[0], node)
    by_root_inst: dict[tuple[str, int], list[tuple]] = {}
    for inst in sub:
        root = find(("q", _qubits(inst)[0]))
        by_root_inst.setdefault(root, []).append(inst)
    by_root_bits: dict[tuple[str, int], list[int]] = {}
    for b in bits:
        root = find(("c", b))
        by_root_bits.setdefault(root, []).append(b)
    return [(by_root_inst.get(root, []), bs) for root, bs in by_root_bits.items()]


def _component_distribution(sub: list[tuple], bits: list[int]) -> dict[tuple[int, ...], float]:
    qubits = sorted({q for inst in sub for q in _qubits(inst)})
    term = _terminal_start(sub)
    measurements = sum(1 for inst in sub[:term] if inst[0] in ("measure", "reset"))
    if len(qubits) > MAX_CONE_QUBITS or measurements > MAX_CONE_MEASUREMENTS:
        raise ConeTooWide(f"cone holds {len(qubits)} qubits and {measurements} mid-circuit measurements")
    axis = {q: i for i, q in enumerate(qubits)}
    psi = np.zeros((2,) * max(1, len(qubits)), dtype=np.complex128)
    psi[(0,) * psi.ndim] = 1.0
    result: dict[tuple[int, ...], float] = {}
    _branch(sub, 0, term, psi, {}, 1.0, axis, bits, result)
    return result


def bit_distribution(instructions: list[tuple], bits: list[int]) -> dict[tuple[int, ...], float]:
    """Exact joint distribution of `bits`, keyed by their values in order."""
    sub = cone(instructions, bits, max_qubits=MAX_CONE_QUBITS * max(1, len(bits)))
    parts = _split_components(sub, bits)
    if len(parts) == 1:
        return _component_distribution(parts[0][0], bits)
    joint: dict[tuple[int, ...], float] = {(): 1.0}
    order: list[int] = []
    for comp_sub, comp_bits in parts:
        dist = _component_distribution(comp_sub, comp_bits)
        order.extend(comp_bits)
        merged: dict[tuple[int, ...], float] = {}
        for k1, p1 in joint.items():
            for k2, p2 in dist.items():
                p = p1 * p2
                if p > _PRUNE:
                    merged[k1 + k2] = p
        joint = merged
    if order == bits:
        return joint
    remap = [order.index(b) for b in bits]
    return {tuple(k[i] for i in remap): p for k, p in joint.items()}


def _qubits(inst: tuple) -> list[int]:
    kind = inst[0]
    if kind == "measure" or kind == "reset":
        return [inst[1]]
    if kind == "gate":
        return list(inst[2])
    return list(inst[4])


def _read_terminal(
    tail: list[tuple],
    psi: np.ndarray,
    clbits: dict[int, int],
    weight: float,
    axis: dict[int, int],
    bits: list[int],
    result: dict[tuple[int, ...], float],
) -> None:
    """Read exact probabilities of terminal measurements without recursive branching."""
    last_meas: dict[int, int] = {}
    for _, q, c in tail:
        last_meas[c] = q
    needed_axes = sorted({axis[last_meas[b]] for b in bits if b in last_meas})
    if not needed_axes:
        key = tuple(clbits.get(b, 0) for b in bits)
        result[key] = result.get(key, 0.0) + weight
        return
    probs = psi.real * psi.real + psi.imag * psi.imag
    drop_axes = tuple(i for i in range(psi.ndim) if i not in needed_axes)
    marginal = probs.sum(axis=drop_axes) if drop_axes else probs
    pos = {ax: i for i, ax in enumerate(needed_axes)}
    for idx in np.ndindex(marginal.shape):
        p = float(marginal[idx])
        if p * weight <= _PRUNE:
            continue
        key = tuple(idx[pos[axis[last_meas[b]]]] if b in last_meas else clbits.get(b, 0) for b in bits)
        result[key] = result.get(key, 0.0) + weight * p


def _branch(sub, start, term, psi, clbits, weight, axis, bits, result) -> None:
    for index in range(start, term):
        inst = sub[index]
        kind = inst[0]
        if kind == "gate":
            psi = _apply_inplace(psi, inst[1], [axis[q] for q in inst[2]], inst[3])
        elif kind == "if":
            if clbits.get(inst[1], 0) == inst[2]:
                psi = _apply_inplace(psi, inst[3], [axis[q] for q in inst[4]], inst[5])
        else:
            # Both reset and measure project onto |0> and |1> with weight p; reset maps both onto |0>.
            a = axis[inst[1]]
            c = None if kind == "reset" else inst[2]
            for outcome in (0, 1):
                part = np.take(psi, outcome, axis=a)
                p = float(np.vdot(part, part).real)
                if p * weight <= _PRUNE:
                    continue
                fresh = np.zeros_like(psi)
                index_tuple = [slice(None)] * psi.ndim
                index_tuple[a] = 0 if c is None else outcome
                fresh[tuple(index_tuple)] = part / math.sqrt(p)
                next_clbits = clbits if c is None else {**clbits, c: outcome}
                _branch(sub, index + 1, term, fresh, next_clbits, weight * p, axis, bits, result)
            return
    _read_terminal(sub[term:], psi, clbits, weight, axis, bits, result)


def statistics(instructions: list[tuple], singles: list[int], pairs: list[tuple[int, int]]) -> dict[str, dict]:
    """Exact P(bit = 1) for each single and P(a xor b = 1) for each pair."""
    out: dict[str, dict] = {}
    want_singles = set(singles)

    def eval_pair(pair: tuple[int, int]) -> tuple[tuple[int, int], dict[tuple[int, ...], float] | None, str | None]:
        a, b = pair
        try:
            return pair, bit_distribution(instructions, [a, b]), None
        except ConeTooWide as exc:
            return pair, None, str(exc)

    def eval_single(bit: int) -> tuple[int, float | None, str | None]:
        try:
            dist = bit_distribution(instructions, [bit])
            return bit, sum(p for k, p in dist.items() if k[0] == 1), None
        except ConeTooWide as exc:
            return bit, None, str(exc)

    workers = min(8, os.cpu_count() or 1)
    if len(pairs) >= 4 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pair_results = list(pool.map(eval_pair, pairs))
    else:
        pair_results = [eval_pair(p) for p in pairs]
    for (a, b), dist, reason in pair_results:
        label = f"b{a}^b{b}"
        if dist is None:
            out[label] = {"p": None, "reason": reason}
            continue
        out[label] = {"p": sum(p for k, p in dist.items() if (k[0] ^ k[1]) == 1)}
        if a in want_singles and f"b{a}" not in out:
            out[f"b{a}"] = {"p": sum(p for k, p in dist.items() if k[0] == 1)}
        if b in want_singles and f"b{b}" not in out:
            out[f"b{b}"] = {"p": sum(p for k, p in dist.items() if k[1] == 1)}
    remaining = [b for b in singles if f"b{b}" not in out]
    if len(remaining) >= 4 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            single_results = list(pool.map(eval_single, remaining))
    else:
        single_results = [eval_single(b) for b in remaining]
    for b, prob, reason in single_results:
        out[f"b{b}"] = {"p": prob} if reason is None else {"p": None, "reason": reason}
    return out
