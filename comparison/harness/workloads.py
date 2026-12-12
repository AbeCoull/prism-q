"""Canonical workload definitions for the benchmark matrix.

A workload is a gate list (the shared text format read by every runner), an
output mode, and the parameters that produced it. The modes are `probs` (the full
probability vector), `counts` (a shot histogram), `expval` (Z and adjacent ZZ
expectation values on an unmeasured circuit) and `stats` (only the shot statistics
the validator checks, for shot counts whose histogram would not fit in memory). The list is generated once,
hashed, and handed unchanged to every simulator, so no simulator gets a
private transpilation pass. Random families draw from NumPy's PCG64 seeded per
workload; the structured families (QFT, QV, HEA) come from the `prism_q::circuits`
generators through `compare_runner export`, the same circuits as the published
benchmark suite.

Gate list format (see `tools/compare_runner.rs`): `qubits N`, an optional
`clbits M`, then one instruction per line. `h x z s sdg rx ry rz` act on one qubit,
`cx cz swap cp rzz` on two, `measure q c` writes classical bit `c`, `reset q`
returns a qubit to |0>, and `if c v <gate>` applies a gate when bit `c` reads `v`.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import math
import subprocess
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

CIRCUIT_SEED = 0xDEAD_BEEF
GATE_SET = (
    "h",
    "x",
    "z",
    "s",
    "sdg",
    "t",
    "tdg",
    "rx",
    "ry",
    "rz",
    "cx",
    "cz",
    "swap",
    "cp",
    "rzz",
    "rxx",
    "ryy",
    "measure",
    "reset",
    "if",
)
CLIFFORD_1Q = ("h", "s", "sdg", "x", "z", "hs")
HEADER_KEYS = frozenset({"clbits", "noise_1q", "noise_2q"})


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


@dataclass(frozen=True)
class Workload:
    family: str
    num_qubits: int
    mode: str
    text: str
    params: dict[str, Any] = field(default_factory=dict)
    shots: int = 0
    recipe: dict[str, Any] | None = field(default=None, compare=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def num_operations(self) -> int:
        if self.mode in ("qec_sample", "qec_decode"):
            return sum(1 for line in self.text.split("\n") if line.strip() and not line.lstrip().startswith("#"))
        header = HEADER_KEYS | {"qubits"}
        return sum(1 for line in self.text.split("\n") if line.strip() and line.split()[0] not in header)

    @property
    def num_clbits(self) -> int:
        for line in self.text.split("\n")[:2]:
            if line.startswith("clbits "):
                return int(line.split()[1])
        return 0

    @property
    def workload_id(self) -> str:
        parts = [self.family, f"n{self.num_qubits}"]
        for key in sorted(self.params):
            value = self.params[key]
            if key == "seed":
                value = f"{value:x}"
            parts.append(f"{key}={value}")
        parts.append(self.mode if self.mode in ("probs", "expval") else f"{self.mode}{self.shots}")
        return "/".join(parts)

    def summary(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "family": self.family,
            "num_qubits": self.num_qubits,
            "mode": self.mode,
            "shots": self.shots,
            "params": dict(self.params),
            "num_operations": self.num_operations,
            "num_clbits": self.num_clbits,
            "sha256": self.sha256,
        }


RECIPES: dict[str, Callable[..., Workload]] = {}


def _recipe(fn: Callable[..., Workload]) -> Callable[..., Workload]:
    """Register a generator that needs no runner, so a stored workload can be rebuilt from its arguments."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def build(*args, **kwargs) -> Workload:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return replace(fn(*args, **kwargs), recipe={"fn": fn.__name__, "kwargs": dict(bound.arguments)})

    RECIPES[fn.__name__] = build
    return build


def from_recipe(recipe: dict[str, Any]) -> Workload:
    return RECIPES[recipe["fn"]](**recipe["kwargs"])


def _angle(rng: np.random.Generator) -> str:
    return repr(float(rng.uniform(0.0, 2.0 * math.pi)))


def _brickwork(lines: list[str], qubits: list[int], depth: int, rng: np.random.Generator) -> None:
    for layer in range(depth):
        for q in qubits:
            lines.append(f"rz {q} {_angle(rng)}")
            lines.append(f"ry {q} {_angle(rng)}")
            lines.append(f"rz {q} {_angle(rng)}")
        for i in range(layer % 2, len(qubits) - 1, 2):
            lines.append(f"cx {qubits[i]} {qubits[i + 1]}")


def _measure(lines: list[str], qubits: list[int]) -> None:
    for bit, q in enumerate(qubits):
        lines.append(f"measure {q} {bit}")


def _text(num_qubits: int, body: list[str], clbits: int = 0, noise: list[str] | None = None) -> str:
    head = [f"qubits {num_qubits}"]
    if clbits:
        head.append(f"clbits {clbits}")
    if noise:
        head.extend(noise)
    return "\n".join(head + body) + "\n"


@_recipe
def rcs(n: int, depth: int, seed: int = CIRCUIT_SEED) -> Workload:
    rng = np.random.Generator(np.random.PCG64(seed))
    body: list[str] = []
    _brickwork(body, list(range(n)), depth, rng)
    return Workload("rcs", n, "probs", _text(n, body), {"depth": depth, "seed": seed})


@_recipe
def expval(n: int, depth: int, observables: int | None = None, seed: int = CIRCUIT_SEED) -> Workload:
    """The rcs circuit read out as expectation values.

    `observables` Z terms and as many adjacent ZZ terms, drawn as `validate.select_statistics`
    draws bits; None takes every qubit and every adjacent pair up to its cap.
    """
    base = rcs(n, depth, seed)
    params = dict(base.params)
    if observables is not None:
        params["observables"] = observables
    return Workload("rcs", n, "expval", base.text, params)


@_recipe
def sampling(n: int, shots: int, measured: str = "all", depth: int = 10, seed: int = CIRCUIT_SEED) -> Workload:
    rng = np.random.Generator(np.random.PCG64(seed))
    body: list[str] = []
    _brickwork(body, list(range(n)), depth, rng)
    targets = list(range(n)) if measured == "all" else list(range(n // 2))
    _measure(body, targets)
    return Workload(
        "sampling",
        n,
        "counts",
        _text(n, body, len(targets)),
        {"depth": depth, "measured": measured, "seed": seed},
        shots,
    )


@_recipe
def clifford(n: int, shots: int, depth: int = 8, seed: int = CIRCUIT_SEED, mode: str = "counts") -> Workload:
    rng = np.random.Generator(np.random.PCG64(seed))
    body: list[str] = []
    for layer in range(depth):
        choices = rng.integers(0, len(CLIFFORD_1Q), size=n)
        for q, c in enumerate(choices):
            name = CLIFFORD_1Q[int(c)]
            if name == "hs":
                body.append(f"h {q}")
                body.append(f"s {q}")
            else:
                body.append(f"{name} {q}")
        for i in range(layer % 2, n - 1, 2):
            body.append(f"cx {i} {i + 1}")
    _measure(body, list(range(n)))
    return Workload("clifford", n, mode, _text(n, body, n), {"depth": depth, "seed": seed}, shots)


@_recipe
def lowent(n: int, depth: int, shots: int, seed: int = CIRCUIT_SEED) -> Workload:
    rng = np.random.Generator(np.random.PCG64(seed))
    body: list[str] = []
    _brickwork(body, list(range(n)), depth, rng)
    _measure(body, list(range(n)))
    return Workload("lowent", n, "counts", _text(n, body, n), {"depth": depth, "seed": seed}, shots)


@_recipe
def disjoint(
    n: int, shots: int, layout: str = "contiguous", block: int = 10, depth: int = 10, seed: int = CIRCUIT_SEED
) -> Workload:
    if n % block:
        raise ValueError(f"{n} qubits do not split into {block}-qubit components")
    rng = np.random.Generator(np.random.PCG64(seed))
    count = n // block
    body: list[str] = []
    for k in range(count):
        if layout == "contiguous":
            members = list(range(k * block, (k + 1) * block))
        else:
            members = [k + count * j for j in range(block)]
        _brickwork(body, members, depth, rng)
    _measure(body, list(range(n)))
    return Workload(
        "disjoint",
        n,
        "counts",
        _text(n, body, n),
        {"block": block, "depth": depth, "layout": layout, "seed": seed},
        shots,
    )


def _midcircuit_workload(family: str, n: int, shots: int, rounds: int, seed: int, clifford: bool) -> Workload:
    if n % 3:
        raise ValueError(f"{family} needs n = 3k: 2k data qubits and k ancillas")
    anc = n // 3
    data = 2 * anc
    rng = _rng(seed)
    body: list[str] = []
    for r in range(rounds):
        if clifford:
            for q, c in enumerate(rng.integers(0, len(CLIFFORD_1Q), size=data)):
                name = CLIFFORD_1Q[int(c)]
                body.extend((f"h {q}", f"s {q}") if name == "hs" else (f"{name} {q}",))
        else:
            for q in range(data):
                body.extend((f"ry {q} {_angle(rng)}", f"rz {q} {_angle(rng)}"))
        for i in range(r % 2, data - 1, 2):
            body.append(f"cx {i} {i + 1}")
        for j in range(anc):
            a = data + j
            bit = r * anc + j
            body.extend(
                (f"cx {2 * j} {a}", f"cx {2 * j + 1} {a}", f"measure {a} {bit}", f"if {bit} 1 x {2 * j}", f"reset {a}")
            )
    for i in range(data):
        body.append(f"measure {i} {rounds * anc + i}")
    return Workload(family, n, "counts", _text(n, body, rounds * anc + data), {"rounds": rounds, "seed": seed}, shots)


@_recipe
def midcircuit(n: int, shots: int, rounds: int = 3, seed: int = CIRCUIT_SEED) -> Workload:
    return _midcircuit_workload("midcircuit", n, shots, rounds, seed, clifford=False)


@_recipe
def midcircuit_clifford(n: int, shots: int, rounds: int = 3, seed: int = CIRCUIT_SEED) -> Workload:
    return _midcircuit_workload("midcircuit_clifford", n, shots, rounds, seed, clifford=True)


def exported(runner: str, family: str, n: int, seed: int = CIRCUIT_SEED) -> Workload:
    proc = subprocess.run([runner, "export", family, str(n), f"{seed:x}"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:200] or f"export exited {proc.returncode}")
    params: dict[str, Any] = {"seed": seed} if family in ("qv", "hea") else {}
    return Workload(family, n, "probs", proc.stdout.replace("\r\n", "\n"), params)


def qft(runner: str, n: int, seed: int = CIRCUIT_SEED) -> Workload:
    rng = np.random.Generator(np.random.PCG64(seed))
    layer: list[str] = []
    for q in range(n):
        layer.append(f"ry {q} {_angle(rng)}")
        layer.append(f"rz {q} {_angle(rng)}")
    head, _, body = exported(runner, "qft", n).text.partition("\n")
    return Workload("qft", n, "probs", "\n".join([head, *layer, body]), {"input": "product", "seed": seed})


@_recipe
def ghz(n: int, shots: int, mode: str = "counts") -> Workload:
    body = ["h 0"] + [f"cx {q} {q + 1}" for q in range(n - 1)]
    _measure(body, list(range(n)))
    return Workload("ghz", n, mode, _text(n, body, n), {}, shots)


@_recipe
def bv(n: int, shots: int, seed: int = CIRCUIT_SEED) -> Workload:
    data = anc = n - 1
    rng = np.random.Generator(np.random.PCG64(seed))
    secret = rng.integers(0, 2, size=data)
    body = [f"x {anc}", f"h {anc}"] + [f"h {q}" for q in range(data)]
    body += [f"cx {q} {anc}" for q in range(data) if secret[q]]
    body += [f"h {q}" for q in range(data)]
    _measure(body, list(range(data)))
    return Workload("bv", n, "counts", _text(n, body, data), {"seed": seed}, shots)


def _regular_graph(n: int, degree: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """A random simple `degree`-regular graph: configuration model pairings, rejected until simple."""
    if n * degree % 2 or degree >= n:
        raise ValueError(f"no simple {degree}-regular graph on {n} vertices")
    stubs = np.repeat(np.arange(n), degree)
    for _ in range(10_000):
        rng.shuffle(stubs)
        pairs = stubs.reshape(-1, 2)
        edges = {(int(min(a, b)), int(max(a, b))) for a, b in pairs}
        if len(edges) == len(pairs) and all(a != b for a, b in edges):
            return sorted(edges)
    raise RuntimeError("the configuration model found no simple graph")


@_recipe
def qaoa(n: int, layers: int = 1, seed: int = CIRCUIT_SEED, degree: int = 3) -> Workload:
    rng = np.random.Generator(np.random.PCG64(seed))
    edges = _regular_graph(n, degree, rng)
    body = [f"h {q}" for q in range(n)]
    for _ in range(layers):
        gamma, beta = _angle(rng), _angle(rng)
        body += [f"rzz {a} {b} {gamma}" for a, b in edges]
        body += [f"rx {q} {beta}" for q in range(n)]
    return Workload("qaoa", n, "probs", _text(n, body), {"degree": degree, "layers": layers, "seed": seed})


def hea(runner: str, n: int, seed: int = CIRCUIT_SEED) -> Workload:
    return exported(runner, "hea", n, seed)


@_recipe
def tfim(n: int, steps: int, mode: str = "probs", dt: float = 0.1, observables: int | None = None) -> Workload:
    angle = repr(2.0 * dt)
    body: list[str] = []
    for _ in range(steps):
        for parity in (0, 1):
            body += [f"rzz {i} {i + 1} {angle}" for i in range(parity, n - 1, 2)]
        body += [f"rx {q} {angle}" for q in range(n)]
    params: dict[str, Any] = {"dt": dt, "steps": steps}
    if observables is not None:
        params["observables"] = observables
    return Workload("tfim", n, mode, _text(n, body), params)


@_recipe
def wstate(n: int, shots: int, mode: str = "counts") -> Workload:
    body = ["x 0"]
    for i in range(n - 1):
        half = math.acos(math.sqrt(1.0 / (n - i)))
        body += [f"ry {i + 1} {half!r}", f"cx {i} {i + 1}", f"ry {i + 1} {-half!r}", f"cx {i} {i + 1}"]
        body.append(f"cx {i + 1} {i}")
    if mode == "probs":
        return Workload("wstate", n, mode, _text(n, body), {})
    _measure(body, list(range(n)))
    return Workload("wstate", n, mode, _text(n, body, n), {}, shots)


def _toffoli(body: list[str], c1: int, c2: int, t: int) -> None:
    """CCX as H, CX and Rz(+-pi/4); each Rz differs from T or its inverse by a global phase only."""
    tp, tm = repr(math.pi / 4), repr(-math.pi / 4)
    body += [f"h {t}", f"cx {c2} {t}", f"rz {t} {tm}", f"cx {c1} {t}", f"rz {t} {tp}", f"cx {c2} {t}"]
    body += [f"rz {t} {tm}", f"cx {c1} {t}", f"rz {c2} {tp}", f"rz {t} {tp}", f"h {t}", f"cx {c1} {c2}"]
    body += [f"rz {c1} {tp}", f"rz {c2} {tm}", f"cx {c1} {c2}"]


@_recipe
def adder(bits: int, shots: int = 0, seed: int = CIRCUIT_SEED) -> Workload:
    """Cuccaro adder: qubit 0 the carry in, b_i on 2i + 1, a_i on 2i + 2, the carry out last; b becomes a + b."""
    n = 2 * bits + 2
    rng = np.random.Generator(np.random.PCG64(seed))
    b_value = int(rng.integers(0, 2**bits))
    a_q = [2 * i + 2 for i in range(bits)]
    b_q = [2 * i + 1 for i in range(bits)]
    body = [f"h {q}" for q in a_q] + [f"ry {b_q[i]} {math.pi!r}" for i in range(bits) if b_value >> i & 1]

    def maj(c: int, b: int, a: int) -> None:
        body.extend([f"cx {a} {b}", f"cx {a} {c}"])
        _toffoli(body, c, b, a)

    def uma(c: int, b: int, a: int) -> None:
        _toffoli(body, c, b, a)
        body.extend([f"cx {a} {c}", f"cx {c} {b}"])

    carries = [0] + a_q[:-1]
    for i in range(bits):
        maj(carries[i], b_q[i], a_q[i])
    body.append(f"cx {a_q[-1]} {n - 1}")
    for i in reversed(range(bits)):
        uma(carries[i], b_q[i], a_q[i])
    params = {"b": b_value, "bits": bits, "seed": seed}
    if not shots:
        return Workload("adder", n, "probs", _text(n, body), params)
    _measure(body, list(range(n)))
    return Workload("adder", n, "counts", _text(n, body, n), params, shots)


def _noise_lines(channel: str, p1: float, p2: float) -> list[str]:
    lines: list[str] = []
    if channel == "depol":
        if p1 > 0:
            lines.append(f"noise_1q depol {p1!r}")
        if p2 > 0:
            lines.append(f"noise_2q depol {p2!r}")
    elif channel == "amp_damp":
        if p1 > 0:
            lines.append(f"noise_1q amp_damp {p1!r}")
    else:
        raise ValueError(f"unknown noise channel `{channel}`")
    return lines


def _hea_body(n: int, layers: int, rng: np.random.Generator) -> list[str]:
    body: list[str] = []
    for _ in range(layers):
        for q in range(n):
            body.extend((f"ry {q} {_angle(rng)}", f"rz {q} {_angle(rng)}"))
        body.extend(f"cx {q} {q + 1}" for q in range(n - 1))
    return body


def _tfim_body(n: int, steps: int, dt: float) -> list[str]:
    angle = repr(2.0 * dt)
    body: list[str] = []
    for _ in range(steps):
        for parity in (0, 1):
            body.extend(f"rzz {i} {i + 1} {angle}" for i in range(parity, n - 1, 2))
        body.extend(f"rx {q} {angle}" for q in range(n))
    return body


def _noisy_workload(
    family: str,
    n: int,
    body: list[str],
    channel: str,
    p1: float,
    p2: float,
    mode: str,
    shots: int,
    params: dict[str, Any],
) -> Workload:
    noise = _noise_lines(channel, p1, p2)
    full_params = {"channel": channel, "p1": p1, **params}
    if channel == "depol":
        full_params["p2"] = p2
    if mode == "counts":
        _measure(body, list(range(n)))
        return Workload(family, n, "counts", _text(n, body, n, noise), full_params, shots)
    return Workload(family, n, mode, _text(n, body, 0, noise), full_params)


@_recipe
def noisy_rcs(
    n: int,
    depth: int,
    p1: float = 0.001,
    p2: float = 0.01,
    channel: str = "depol",
    mode: str = "probs",
    shots: int = 0,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    body: list[str] = []
    _brickwork(body, list(range(n)), depth, _rng(seed))
    return _noisy_workload("noisy_rcs", n, body, channel, p1, p2, mode, shots, {"depth": depth, "seed": seed})


@_recipe
def noisy_hea(
    n: int,
    layers: int = 5,
    p1: float = 0.001,
    p2: float = 0.01,
    channel: str = "depol",
    mode: str = "probs",
    shots: int = 0,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    body = _hea_body(n, layers, _rng(seed))
    return _noisy_workload("noisy_hea", n, body, channel, p1, p2, mode, shots, {"layers": layers, "seed": seed})


@_recipe
def noisy_tfim(
    n: int,
    steps: int = 4,
    p1: float = 0.001,
    p2: float = 0.005,
    channel: str = "depol",
    mode: str = "expval",
    observables: int | None = 4,
    dt: float = 0.1,
) -> Workload:
    params: dict[str, Any] = {"dt": dt, "steps": steps}
    if observables is not None:
        params["observables"] = observables
    return _noisy_workload("noisy_tfim", n, _tfim_body(n, steps, dt), channel, p1, p2, mode, 0, params)


def _rotated_surface_stabilizers(distance: int) -> tuple[list[list[int]], list[list[int]]]:
    """Z and X plaquettes of a distance-d rotated surface code on a d x d data grid."""
    z_stabs: list[list[int]] = []
    x_stabs: list[list[int]] = []
    for i in range(distance + 1):
        for j in range(distance + 1):
            cells = [
                r * distance + c
                for r, c in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j))
                if 0 <= r < distance and 0 <= c < distance
            ]
            if len(cells) < 2:
                continue
            z_type = (i + j) % 2 == 1
            if len(cells) == 2 and not ((i in (0, distance)) if z_type else (j in (0, distance))):
                continue
            (z_stabs if z_type else x_stabs).append(cells)
    return z_stabs, x_stabs


def _qec_memory(
    family: str,
    n: int,
    z_stabs: list[list[int]],
    x_stabs: list[list[int]],
    logical_qubits: list[int],
    distance: int,
    rounds: int,
    p: float,
    shots: int,
) -> Workload:
    data = " ".join(str(q) for q in range(n))
    lines: list[str] = [f"R {data}"]
    rec_count = 0
    prev: list[int] | None = None
    mpp = f"MPP({p!r})" if p > 0 else "MPP"
    for _ in range(rounds):
        if p > 0:
            lines.append(f"DEPOLARIZE1({p!r}) {data}")
        records: list[int] = []
        for basis, stabs in (("Z", z_stabs), ("X", x_stabs)):
            for stab in stabs:
                lines.append(f"{mpp} " + "*".join(f"{basis}{q}" for q in stab))
                records.append(rec_count)
                rec_count += 1
        if prev is None:
            lines.extend(f"DETECTOR rec[-{rec_count - r}]" for r in records[: len(z_stabs)])
        else:
            lines.extend(f"DETECTOR rec[-{rec_count - r}] rec[-{rec_count - prior}]" for r, prior in zip(records, prev))
        prev = records
    assert prev is not None
    lines.append(f"M {data}")
    readout = list(range(rec_count, rec_count + n))
    rec_count += n
    for stab, prior in zip(z_stabs, prev[: len(z_stabs)]):
        refs = [f"rec[-{rec_count - readout[q]}]" for q in stab] + [f"rec[-{rec_count - prior}]"]
        lines.append("DETECTOR " + " ".join(refs))
    logical = " ".join(f"rec[-{rec_count - readout[q]}]" for q in logical_qubits)
    lines.append(f"OBSERVABLE_INCLUDE(0) {logical}")
    return Workload(family, n, "qec_sample", "\n".join(lines) + "\n", {"d": distance, "p": p, "rounds": rounds}, shots)


@_recipe
def qec_surface(distance: int, rounds: int, p: float = 0.001, shots: int = 100_000) -> Workload:
    """Rotated surface-code Z memory in standard Stim circuit text."""
    z_stabs, x_stabs = _rotated_surface_stabilizers(distance)
    logical = [row * distance for row in range(distance)]
    return _qec_memory("qec_surface", distance * distance, z_stabs, x_stabs, logical, distance, rounds, p, shots)


@_recipe
def qec_rep(distance: int, rounds: int, p: float = 0.001, shots: int = 100_000) -> Workload:
    """Distance-d repetition-code Z memory in standard Stim circuit text."""
    z_stabs = [[c, c + 1] for c in range(distance - 1)]
    return _qec_memory("qec_rep", distance, z_stabs, [], [0], distance, rounds, p, shots)


def _qec_dem(
    family: str,
    n: int,
    z_stabs: list[list[int]],
    logical_qubits: set[int],
    distance: int,
    rounds: int,
    p: float,
    shots: int,
) -> Workload:
    num_z = len(z_stabs)
    qubit_stabs: list[list[int]] = [[] for _ in range(n)]
    for s_idx, stab in enumerate(z_stabs):
        for q in stab:
            qubit_stabs[q].append(s_idx)
    p_x = 2.0 * p / 3.0
    lines: list[str] = []
    for r in range(rounds):
        base = r * num_z
        for q in range(n):
            dets = [f"D{base + s}" for s in qubit_stabs[q]]
            if not dets:
                continue
            obs = ["L0"] if q in logical_qubits else []
            lines.append(f"error({p_x!r}) " + " ".join(dets + obs))
    for r in range(rounds):
        for s_idx in range(num_z):
            lines.append(f"error({p!r}) D{r * num_z + s_idx} D{(r + 1) * num_z + s_idx}")
    return Workload(family, n, "qec_decode", "\n".join(lines) + "\n", {"d": distance, "p": p, "rounds": rounds}, shots)


@_recipe
def decode_surface(distance: int, rounds: int, p: float = 0.001, shots: int = 10_000) -> Workload:
    """Graphlike 3D Z-syndrome detector error model for a distance-d rotated surface code."""
    z_stabs, _ = _rotated_surface_stabilizers(distance)
    logical = {q for q in range(distance * distance) if q % distance == 0}
    return _qec_dem("decode_surface", distance * distance, z_stabs, logical, distance, rounds, p, shots)


@_recipe
def decode_rep(distance: int, rounds: int, p: float = 0.001, shots: int = 10_000) -> Workload:
    """Graphlike 2D detector error model for a distance-d repetition code."""
    z_stabs = [[c, c + 1] for c in range(distance - 1)]
    return _qec_dem("decode_rep", distance, z_stabs, {0}, distance, rounds, p, shots)


def parse_noise(text: str) -> list[tuple[str, str, float]]:
    """Optional `noise_1q <kind> <p>` / `noise_2q <kind> <p>` header directives on a gate list."""
    out: list[tuple[str, str, float]] = []
    for line in text.split("\n")[1:]:
        parts = line.split()
        if not parts or parts[0] == "clbits":
            continue
        if parts[0] in ("noise_1q", "noise_2q"):
            out.append((parts[0], parts[1], float(parts[2])))
        else:
            break
    return out


def has_noise(text: str) -> bool:
    return bool(parse_noise(text))


def qec_counts(text: str) -> tuple[int, int]:
    """Count detectors and logical observables declared in flat Stim circuit text."""
    detectors = 0
    max_obs = -1
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("DETECTOR"):
            detectors += 1
        elif stripped.startswith("OBSERVABLE_INCLUDE("):
            idx = int(stripped.split("(", 1)[1].split(")", 1)[0])
            max_obs = max(max_obs, idx)
    return detectors, max_obs + 1


def parse_dem(text: str) -> tuple[int, int, list[tuple[float, list[int], list[int]]]]:
    """Parse flat Stim `.dem` error lines into `(num_detectors, num_observables, mechanisms)`."""
    mechs: list[tuple[float, list[int], list[int]]] = []
    max_d = -1
    max_l = -1
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("error("):
            head, _, rest = stripped.partition(")")
            prob = float(head[len("error(") :])
            dets: list[int] = []
            obs: list[int] = []
            for tok in rest.split():
                if tok == "^":
                    continue
                if tok.startswith("D"):
                    d = int(tok[1:])
                    dets.append(d)
                    max_d = max(max_d, d)
                elif tok.startswith("L"):
                    o = int(tok[1:])
                    obs.append(o)
                    max_l = max(max_l, o)
            mechs.append((prob, dets, obs))
    return max_d + 1, max_l + 1, mechs


def parse(text: str) -> tuple[int, int, list[tuple]]:
    """Parse a gate list into (qubits, clbits, instructions).

    Instructions are `("gate", name, qubits, angle)`, `("measure", q, c)`,
    `("reset", q)` and `("if", c, v, name, qubits, angle)`.
    Optional `noise_1q` / `noise_2q` header lines are skipped here; read them via `parse_noise`.
    """
    lines = [line.split() for line in text.split("\n") if line.strip()]
    num_qubits = int(lines[0][1])
    clbits = 0
    start = 1
    while start < len(lines) and lines[start][0] in ("clbits", "noise_1q", "noise_2q"):
        if lines[start][0] == "clbits":
            clbits = int(lines[start][1])
        start += 1
    out: list[tuple] = []
    for parts in lines[start:]:
        head = parts[0]
        if head == "measure":
            out.append(("measure", int(parts[1]), int(parts[2])))
        elif head == "reset":
            out.append(("reset", int(parts[1])))
        elif head == "if":
            name, qubits, angle = _gate(parts[3:])
            out.append(("if", int(parts[1]), int(parts[2]), name, qubits, angle))
        else:
            name, qubits, angle = _gate(parts)
            out.append(("gate", name, qubits, angle))
    return num_qubits, clbits, out


def _gate(parts: list[str]) -> tuple[str, list[int], float | None]:
    name = parts[0]
    if name in ("h", "x", "z", "s", "sdg", "t", "tdg"):
        return name, [int(parts[1])], None
    if name in ("rx", "ry", "rz"):
        return name, [int(parts[1])], float(parts[2])
    if name in ("cx", "cz", "swap"):
        return name, [int(parts[1]), int(parts[2])], None
    if name in ("cp", "rzz", "rxx", "ryy"):
        return name, [int(parts[1]), int(parts[2])], float(parts[3])
    raise ValueError(f"unsupported gate `{' '.join(parts)}`")


def hamiltonian_terms(name: str, n: int) -> list[tuple[float, list[tuple[int, str]]]]:
    """Standard TFIM (2n - 1 terms) or next-nearest-neighbor Heisenberg (9n - 9 terms) Hamiltonian."""
    if name == "tfim":
        terms: list[tuple[float, list[tuple[int, str]]]] = [(1.0, [(q, "Z"), (q + 1, "Z")]) for q in range(n - 1)]
        terms += [(0.5, [(q, "X")]) for q in range(n)]
        return terms
    if name == "heisenberg":
        terms = []
        for dist in (1, 2):
            for q in range(n - dist):
                terms.append((1.0, [(q, "X"), (q + dist, "X")]))
                terms.append((0.9, [(q, "Y"), (q + dist, "Y")]))
                terms.append((0.8, [(q, "Z"), (q + dist, "Z")]))
        for q in range(n):
            terms.append((0.3, [(q, "X")]))
            terms.append((0.2, [(q, "Y")]))
            terms.append((0.1, [(q, "Z")]))
        return terms
    raise ValueError(f"unknown Hamiltonian `{name}`")


def sweep_points(num_params: int, points: int, seed: int = CIRCUIT_SEED) -> np.ndarray:
    """Deterministic `(points, num_params)` binding matrix in `[0, 2*pi)`."""
    rng = np.random.Generator(np.random.PCG64(seed ^ 0x51EE_0001))
    return rng.uniform(0.0, 2.0 * math.pi, size=(points, num_params))


def rotation_angles(text: str) -> list[float]:
    """Angles of every parameterized rotation gate in circuit order, matching `Parameters::all_rotations`."""
    _, _, inst = parse(text)
    return [
        float(angle)
        for kind, name, _, angle in inst
        if kind == "gate" and name in ("rx", "ry", "rz", "rzz", "rxx", "ryy")
    ]


def variational_sidecar(wl: Workload) -> str:
    """Format Hamiltonian `term` lines (and `point` rows for `sweep`) for `--keys PATH`."""
    terms = hamiltonian_terms(wl.params["hamiltonian"], wl.num_qubits)
    lines = [
        "term " + repr(float(coeff)) + (" " + " ".join(f"{axis}{q}" for q, axis in factors) if factors else "")
        for coeff, factors in terms
    ]
    if wl.mode == "sweep":
        num_params = len(rotation_angles(wl.text))
        pts = sweep_points(num_params, int(wl.params.get("points", 20)), int(wl.params.get("seed", CIRCUIT_SEED)))
        for row in pts:
            lines.append("point " + " ".join(repr(float(v)) for v in row))
    return "\n".join(lines) + "\n"


def parse_variational_sidecar(
    text: str,
) -> tuple[list[tuple[float, list[tuple[int, str]]]], list[list[float]]]:
    """Parse `term` and `point` lines from a variational sidecar file."""
    terms: list[tuple[float, list[tuple[int, str]]]] = []
    points: list[list[float]] = []
    for raw in text.splitlines():
        parts = raw.split()
        if not parts:
            continue
        if parts[0] == "term":
            coeff = float(parts[1])
            factors = [(int(tok[1:]), tok[0].upper()) for tok in parts[2:]]
            terms.append((coeff, factors))
        elif parts[0] == "point":
            points.append([float(v) for v in parts[1:]])
        else:
            raise ValueError(f"unknown variational sidecar line `{raw}`")
    return terms, points


@_recipe
def var_hea(
    n: int,
    layers: int = 2,
    hamiltonian: str = "tfim",
    mode: str = "grad",
    points: int = 20,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Parameterized hardware-efficient ansatz for adjoint gradients (`grad`) or energy sweeps (`sweep`)."""
    if hamiltonian not in ("tfim", "heisenberg"):
        raise ValueError(f"unknown Hamiltonian `{hamiltonian}`")
    if mode not in ("grad", "sweep"):
        raise ValueError(f"var_hea mode must be `grad` or `sweep`, got `{mode}`")
    body = _hea_body(n, layers, _rng(seed))
    params: dict[str, Any] = {"hamiltonian": hamiltonian, "layers": layers, "seed": seed}
    if mode == "sweep":
        params["points"] = points
    return Workload("var_hea", n, mode, _text(n, body), params)


@_recipe
def clifford_t(
    n: int,
    t_count: int,
    depth: int = 4,
    mode: str = "counts",
    shots: int = 10_000,
    observables: int | None = 4,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Near-Clifford brickwork with `t_count` interleaved T/Tdg gates."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cliff_1q = ("h", "s", "sdg", "z")
    t_schedule: list[list[tuple[int, str]]] = [[] for _ in range(depth)]
    for i in range(t_count):
        layer = i % depth
        qubit = int(rng.integers(0, n))
        t_schedule[layer].append((qubit, "t" if i % 2 == 0 else "tdg"))
    body: list[str] = []
    for layer in range(depth):
        for q in range(n):
            body.append(f"{cliff_1q[int(rng.integers(0, len(cliff_1q)))]} {q}")
        for q, gate in t_schedule[layer]:
            body.append(f"{gate} {q}")
        for q in range(layer % 2, n - 1, 2):
            body.append(f"cx {q} {q + 1}")
    params: dict[str, Any] = {"depth": depth, "seed": seed, "t_count": t_count}
    if mode == "expval":
        if observables is not None:
            params["observables"] = observables
        return Workload("clifford_t", n, "expval", _text(n, body), params)
    if mode == "probs":
        return Workload("clifford_t", n, "probs", _text(n, body), params)
    _measure(body, list(range(n)))
    return Workload("clifford_t", n, "counts", _text(n, body, n), params, shots)


@_recipe
def sparse_ghz_t(
    n: int,
    branches: int = 4,
    shots: int = 10_000,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Multi-branch long-range GHZ with T/CZ phases: 2^branches nonzero amplitudes across non-local cuts."""
    if branches < 1 or branches > n:
        raise ValueError(f"branches ({branches}) must be in [1, {n}]")
    rng = np.random.Generator(np.random.PCG64(seed))
    body: list[str] = []
    # Place branch roots evenly across the register so every 1D bipartition cuts all branches.
    roots = [int(i * n // branches) for i in range(branches)]
    for i, r in enumerate(roots):
        body.append(f"h {r}")
        body.append(f"{'t' if i % 2 == 0 else 'tdg'} {r}")
    for i in range(branches - 1):
        body.append(f"cz {roots[i]} {roots[i + 1]}")
    # Fan each root out across strided non-adjacent qubits; CX preserves amplitude count (2^branches).
    for q in range(n):
        if q in roots:
            continue
        owner = roots[q % branches]
        body.append(f"cx {owner} {q}")
        if rng.random() < 0.25:
            body.append(f"{'t' if q % 2 == 0 else 's'} {q}")
    _measure(body, list(range(n)))
    return Workload("sparse_ghz_t", n, "counts", _text(n, body, n), {"branches": branches, "seed": seed}, shots)


@_recipe
def sparse_walk(
    n: int,
    k: int = 10,
    shots: int = 10_000,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Long-range CX/CZ/T circuit on `n` qubits seeded from `k` superposed qubits (at most 2^k amplitudes)."""
    if k < 1 or k > n:
        raise ValueError(f"k ({k}) must be in [1, {n}]")
    rng = np.random.Generator(np.random.PCG64(seed))
    body: list[str] = []
    seeds = [int(i * n // k) for i in range(k)]
    for s in seeds:
        body.append(f"ry {s} {_angle(rng)}")
        body.append(f"rz {s} {_angle(rng)}")
    # Basis-preserving long-range CX fan-out + diagonal CZ/T phases: support stays <= 2^k, 1D MPS saturates.
    stride = max(2, n // 3)
    for step in range(2):
        for i, s in enumerate(seeds):
            target = (s + (step + 1) * stride + i) % n
            if target != s:
                body.append(f"cx {s} {target}")
        for q in range(n):
            if q not in seeds:
                src = seeds[(q * 7 + step) % k]
                body.append(f"cx {src} {q}")
        for i in range(k):
            a = seeds[i]
            b = seeds[(i + k // 2) % k]
            if a != b:
                body.append(f"cz {a} {b}")
            body.append(f"t {a}")
    _measure(body, list(range(n)))
    return Workload("sparse_walk", n, "counts", _text(n, body, n), {"k": k, "seed": seed}, shots)


@_recipe
def real_hea(
    n: int,
    layers: int = 5,
    mode: str = "probs",
    hamiltonian: str = "tfim",
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Hardware efficient ansatz using only `ry` and `cx` for real statevector and adjoint paths."""
    rng = _rng(seed)
    body: list[str] = []
    for _ in range(layers):
        for q in range(n):
            body.append(f"ry {q} {_angle(rng)}")
        for q in range(n - 1):
            body.append(f"cx {q} {q + 1}")
    params: dict[str, Any] = {"layers": layers, "seed": seed}
    if mode == "grad":
        params["hamiltonian"] = hamiltonian
    return Workload("real_hea", n, mode, _text(n, body), params)


@_recipe
def qaoa_complete(
    n: int,
    layers: int = 2,
    mode: str = "probs",
    shots: int = 10_000,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Uniform complete graph QAOA (full permutation symmetry for Dicke orbit quotienting)."""
    rng = _rng(seed)
    body = [f"h {q}" for q in range(n)]
    for _ in range(layers):
        gamma, beta = _angle(rng), _angle(rng)
        for a in range(n):
            for b in range(a + 1, n):
                body.append(f"rzz {a} {b} {gamma}")
        for q in range(n):
            body.append(f"rx {q} {beta}")
    params: dict[str, Any] = {"layers": layers, "seed": seed}
    if mode == "counts":
        _measure(body, list(range(n)))
        return Workload("qaoa_complete", n, "counts", _text(n, body, n), params, shots)
    return Workload("qaoa_complete", n, mode, _text(n, body), params)


@_recipe
def xy_qaoa(
    n: int,
    layers: int = 2,
    mode: str = "probs",
    shots: int = 10_000,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """XY mixer QAOA at half filling conserving Hamming weight for the U(1) subspace."""
    rng = _rng(seed)
    body = [f"x {q}" for q in range(0, n, 2)]
    for _ in range(layers):
        gamma = _angle(rng)
        beta = _angle(rng)
        for q in range(n - 1):
            body.append(f"rzz {q} {q + 1} {gamma}")
        for parity in (0, 1):
            for q in range(parity, n - 1, 2):
                body.append(f"rxx {q} {q + 1} {beta}")
                body.append(f"ryy {q} {q + 1} {beta}")
    params: dict[str, Any] = {"layers": layers, "seed": seed}
    if mode == "counts":
        _measure(body, list(range(n)))
        return Workload("xy_qaoa", n, "counts", _text(n, body, n), params, shots)
    return Workload("xy_qaoa", n, mode, _text(n, body), params)


@_recipe
def tfim_plus(
    n: int,
    steps: int = 4,
    mode: str = "expval",
    dt: float = 0.1,
    observables: int | None = 4,
) -> Workload:
    """Trotterized Ising chain from |+>^n (global X-parity Z2 symmetry)."""
    angle = repr(2.0 * dt)
    body = [f"h {q}" for q in range(n)]
    for _ in range(steps):
        for parity in (0, 1):
            body += [f"rzz {i} {i + 1} {angle}" for i in range(parity, n - 1, 2)]
        body += [f"rx {q} {angle}" for q in range(n)]
    params: dict[str, Any] = {"dt": dt, "steps": steps}
    if observables is not None:
        params["observables"] = observables
    return Workload("tfim_plus", n, mode, _text(n, body), params)


@_recipe
def grid2d(
    rows: int,
    cols: int,
    depth: int = 4,
    observables: int = 4,
    seed: int = CIRCUIT_SEED,
) -> Workload:
    """Shallow 2D grid brickwork (`rows x cols`) for tensor network contraction."""
    n = rows * cols
    rng = _rng(seed)
    body: list[str] = []
    for layer in range(depth):
        for q in range(n):
            body.append(f"rz {q} {_angle(rng)}")
            body.append(f"ry {q} {_angle(rng)}")
            body.append(f"rz {q} {_angle(rng)}")
        if layer % 2 == 0:
            for r in range(rows):
                for c in range((layer // 2) % 2, cols - 1, 2):
                    body.append(f"cz {r * cols + c} {r * cols + c + 1}")
        else:
            for r in range((layer // 2) % 2, rows - 1, 2):
                for c in range(cols):
                    body.append(f"cz {r * cols + c} {(r + 1) * cols + c}")
    params: dict[str, Any] = {"cols": cols, "depth": depth, "observables": observables, "rows": rows, "seed": seed}
    return Workload("grid2d", n, "expval", _text(n, body), params)


def gate_names(text: str) -> set[str]:
    names: set[str] = set()
    for line in text.split("\n")[1:]:
        parts = line.split()
        if not parts or parts[0] in ("clbits", "noise_1q", "noise_2q"):
            continue
        names.add(parts[0])
        if parts[0] == "if":
            names.add(parts[3])
    return names
