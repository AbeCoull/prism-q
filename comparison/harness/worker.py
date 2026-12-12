"""Python-driven simulators behind the same process protocol as the native runners.

    python worker.py <simulator> exec --mode probs|counts|expval|stats|qec_sample|qec_decode|grad|sweep
                     --shots S --iterations K --threads T [--out PATH] [--budget-ms B]
                     [--min-iterations M] [--keys PATH] < gate_list.txt
    python worker.py <simulator> version

Stim and PyMatching run single-threaded; `--threads` is recorded but has no effect on them.
One process per measurement, so peak memory and import cost belong to the workload that
caused them. Prints one JSON line. The timed region ends at the simulator's own result
object; converting that to the harness's file format happens after the timer. In `stats`
and `qec_sample` modes Stim samples bit-packed buffers of at most 64 MiB and only sampling
is timed; reducing each buffer to `--keys` counts is not.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import time
from importlib import metadata

_T0 = time.perf_counter()

if os.environ.get("PRISMQ_CMP_AFFINITY"):
    try:
        import psutil

        _cpus = [int(c) for c in os.environ["PRISMQ_CMP_AFFINITY"].split(",") if c.strip()]
        if _cpus and hasattr(psutil.Process(), "cpu_affinity"):
            psutil.Process().cpu_affinity(_cpus)
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from workloads import parse, parse_noise, parse_variational_sidecar  # noqa: E402

SIM_SEED = 42
STATS_CHUNK_BYTES = 1 << 26
SINGLE_FIXED = frozenset({"h", "x", "z", "s", "sdg", "t", "tdg"})
TWO_FIXED = frozenset({"cx", "cz", "swap"})
ROTATION_GATES = frozenset({"rx", "ry", "rz", "rzz", "rxx", "ryy"})
VALID_FLAGS = frozenset(
    {
        "--mode",
        "--shots",
        "--iterations",
        "--threads",
        "--out",
        "--budget-ms",
        "--min-iterations",
        "--min-window-ms",
        "--max-iterations",
        "--keys",
    }
)


def counts_text_from_ints(pairs: list[tuple[int, int]], num_bits: int) -> str:
    words = max(1, (num_bits + 63) // 64)
    mask = (1 << 64) - 1
    lines = []
    for value, count in sorted(pairs, key=lambda kv: [(kv[0] >> (64 * w)) & mask for w in range(words)]):
        key = ",".join(f"{(value >> (64 * w)) & mask:x}" for w in range(words))
        lines.append(f"{key} {count}")
    return "\n".join(lines) + "\n"


def counts_from_bits(bits: np.ndarray, num_bits: int) -> bytes:
    packed = np.packbits(bits.astype(np.uint8, copy=False), axis=1, bitorder="little")
    rows, counts = np.unique(packed, axis=0, return_counts=True)
    pairs = [(int.from_bytes(row.tobytes(), "little"), int(c)) for row, c in zip(rows, counts)]
    return counts_text_from_ints(pairs, num_bits).encode()


def probs_view(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype="<f8")


def probs_bytes(values) -> bytes:
    return probs_view(values).tobytes()


def _digest(data) -> str:
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def values_text(keys: list[str], values) -> bytes:
    return "".join(f"{k} {float(v)!r}\n" for k, v in zip(keys, values)).encode()


def grad_text(value: float, gradient) -> bytes:
    return values_text(["value"] + [f"g{i}" for i in range(len(gradient))], [value, *gradient])


def sweep_text(values) -> bytes:
    return values_text([f"e{i}" for i in range(len(values))], values)


def z_terms(key: str) -> list[int]:
    return [int(x) for x in key.split("Z")[1:]]


def z_parity_expectation(probs) -> float:
    """Expectation of a Z product from the marginal distribution over its qubits: even parity minus odd."""
    p = np.asarray(probs, dtype=np.float64)
    odd = np.array([bin(i).count("1") & 1 for i in range(len(p))], dtype=bool)
    return float(p[~odd].sum() - p[odd].sum())


def _pkg_version(primary: str, extra: tuple[str, str] | None = None) -> str:
    ver = metadata.version(primary)
    if extra is None:
        return ver
    label, pkg = extra
    try:
        return f"{ver}+{label}-{metadata.version(pkg)}"
    except metadata.PackageNotFoundError:
        return ver


def _reject_noise(text: str, adapter: str) -> None:
    if parse_noise(text):
        raise RuntimeError(f"{adapter} adapter does not support noise directives")


def _apply_noise_specs(text: str, adapter: str, handlers: dict[tuple[str, str], object]) -> bool:
    specs = parse_noise(text)
    for scope, kind, rate in specs:
        fn = handlers.get((scope, kind))
        if fn is None:
            raise RuntimeError(f"{adapter} adapter carries no noise directive `{scope} {kind}`")
        fn(rate)
    return bool(specs)


def stat_totals(packed: np.ndarray, keys: list[str], record_of_bit: dict[int, int], totals: np.ndarray) -> None:
    """Add each key's count of ones (`bA`) or odd parities (`bA^bB`) over a bit-packed shot block.

    `packed` is (shots, bytes) with measurement record `r` at bit `r % 8` of byte `r // 8`.
    """
    columns = [[record_of_bit[int(part[1:])] for part in key.split("^")] for key in keys]
    records = sorted({r for cols in columns for r in cols})
    where = {r: i for i, r in enumerate(records)}
    first = np.asarray([where[c[0]] for c in columns])
    second = np.asarray([where[c[-1]] for c in columns])
    single = np.asarray([len(c) == 1 for c in columns])
    byte = np.asarray([r // 8 for r in records])
    shift = np.asarray([r % 8 for r in records], dtype=np.uint8)
    for start in range(0, packed.shape[0], 1 << 14):
        bits = (packed[start : start + (1 << 14)][:, byte] >> shift) & 1
        ones = bits[:, first].sum(axis=0, dtype=np.int64)
        odd = (bits[:, first] ^ bits[:, second]).sum(axis=0, dtype=np.int64)
        totals += np.where(single, ones, odd)


class _Adapter:
    precision = "double"

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.keys_path: str | None = None

    def _probs_array(self, result):
        return None

    def output_hash(self, result, mode: str) -> str:
        if mode == "probs":
            arr = self._probs_array(result)
            if arr is not None:
                return _digest(memoryview(probs_view(arr)).cast("B"))
        return _digest(self.output(result, mode))

    def write_output(self, result, mode: str, path: str) -> str:
        if mode == "probs":
            arr = self._probs_array(result)
            if arr is not None:
                view = probs_view(arr)
                view.tofile(path)
                return _digest(memoryview(view).cast("B"))
        data = self.output(result, mode)
        with open(path, "wb") as handle:
            handle.write(data)
        return _digest(data)


class Aer(_Adapter):
    _METHODS = {
        "mps": "matrix_product_state",
        "density-matrix": "density_matrix",
        "extended-stabilizer": "extended_stabilizer",
    }

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        from qiskit_aer import AerSimulator

        base, _, option = name.partition(":")
        method = base.removeprefix("aer-")
        options: dict = {"max_parallel_threads": threads}
        if method == "statevector-f32":
            method = "statevector"
            options["precision"] = "single"
            self.precision = "single"
        if method == "mps" and option:
            options["matrix_product_state_max_bond_dimension"] = int(option)
        if method in ("mps", "automatic"):
            options["mps_lapack"] = True
            options["mps_omp_threads"] = threads
        self.method = self._METHODS.get(method, method)
        self.noise_model = None
        self.sweep_points: list[list[float]] = []
        self.backend = AerSimulator(method=self.method, **options)

    @staticmethod
    def version() -> str:
        return _pkg_version("qiskit-aer")

    @staticmethod
    def _emit_gate(qc, name: str, qubits: list[int], angle) -> None:
        if name in SINGLE_FIXED:
            getattr(qc, name)(qubits[0])
        elif name in ("rx", "ry", "rz"):
            getattr(qc, name)(angle, qubits[0])
        elif name in TWO_FIXED:
            getattr(qc, name)(qubits[0], qubits[1])
        elif name in ("cp", "rzz", "rxx", "ryy"):
            getattr(qc, name)(angle, qubits[0], qubits[1])
        else:
            raise RuntimeError(f"Aer adapter carries no `{name}` gate")

    def build(self, text: str, mode: str):
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

        n, clbits, instructions = parse(text)
        self.noise_model = None
        if mode == "sweep":
            _reject_noise(text, "Aer sweep")
            from qiskit.circuit import ParameterVector
            from qiskit.quantum_info import SparsePauliOp

            terms, points = parse_variational_sidecar("\n".join(self.keys))
            rot_count = sum(1 for inst in instructions if inst[0] == "gate" and inst[1] in ROTATION_GATES)
            pvec = ParameterVector("p", rot_count)
            qc = QuantumCircuit(n)
            slot = 0
            for inst in instructions:
                if inst[0] != "gate":
                    raise RuntimeError("Aer sweep mode supports unitary gates only")
                name, qubits, angle = inst[1:]
                if name in ROTATION_GATES:
                    angle = pvec[slot]
                    slot += 1
                self._emit_gate(qc, name, qubits, angle)
            pauli_list = []
            for coeff, factors in terms:
                chars = ["I"] * n
                for q, axis in factors:
                    chars[n - 1 - q] = axis
                pauli_list.append(("".join(chars), float(coeff)))
            qc.save_expectation_value(SparsePauliOp.from_list(pauli_list), list(range(n)), label="energy")
            self.sweep_binds = [{pvec[j]: [row[j] for row in points] for j in range(rot_count)}]
            self.sweep_points = points
            return qc

        qreg = QuantumRegister(n, "q")
        creg = ClassicalRegister(max(clbits, 1), "c")
        qc = QuantumCircuit(qreg, creg)
        for inst in instructions:
            kind = inst[0]
            if kind == "gate":
                self._emit_gate(qc, *inst[1:])
            elif kind == "measure":
                qc.measure(inst[1], inst[2])
            elif kind == "reset":
                qc.reset(inst[1])
            elif kind == "if":
                with qc.if_test((creg[inst[1]], inst[2])):
                    self._emit_gate(qc, *inst[3:])
        if mode == "probs":
            qc.save_probabilities()
        elif mode == "expval":
            # Marginal probabilities rather than save_expectation_value: on the MPS method
            # the latter returned one shared value for every observable past 65 qubits.
            for key in self.keys:
                qc.save_probabilities(z_terms(key), label=key)
        self.num_bits = clbits
        has_dynamic = any(inst[0] in ("reset", "if") for inst in instructions)
        self.shot_branching = has_dynamic and self.method == "statevector"
        if self.shot_branching:
            self.backend.set_options(shot_branching_enable=True, shot_branching_sampling_enable=True)
        if parse_noise(text):
            from qiskit_aer.noise import NoiseModel, amplitude_damping_error, depolarizing_error

            nm = NoiseModel()
            gates_1q = ["h", "x", "z", "s", "sdg", "t", "tdg", "rx", "ry", "rz"]
            gates_2q = ["cx", "cz", "swap", "cp", "rzz"]
            _apply_noise_specs(
                text,
                "Aer",
                {
                    ("noise_1q", "depol"): lambda r: nm.add_all_qubit_quantum_error(
                        depolarizing_error(4.0 * r / 3.0, 1), gates_1q
                    ),
                    ("noise_1q", "amp_damp"): lambda r: nm.add_all_qubit_quantum_error(
                        amplitude_damping_error(r), gates_1q
                    ),
                    ("noise_2q", "depol"): lambda r: nm.add_all_qubit_quantum_error(
                        depolarizing_error(16.0 * r / 15.0, 2), gates_2q
                    ),
                },
            )
            self.noise_model = nm
        return qc

    def execute(self, circuit, mode: str, shots: int):
        run_kwargs: dict = {"noise_model": self.noise_model} if self.noise_model is not None else {}
        if mode == "sweep":
            result = self.backend.run(circuit, parameter_binds=self.sweep_binds, shots=1).result()
        elif mode in ("probs", "expval"):
            result = self.backend.run(circuit, shots=1, **run_kwargs).result()
        else:
            result = self.backend.run(circuit, shots=shots, seed_simulator=SIM_SEED, **run_kwargs).result()
        if not result.success:
            raise RuntimeError(str(result.status))
        return result

    def _probs_array(self, result):
        return result.data()["probabilities"]

    def output(self, result, mode: str) -> bytes:
        if mode == "probs":
            return probs_bytes(result.data()["probabilities"])
        if mode == "expval":
            data = result.data()
            return values_text(self.keys, [z_parity_expectation(data[k]) for k in self.keys])
        if mode == "sweep":
            return sweep_text([float(np.real(result.data(i)["energy"])) for i in range(len(self.sweep_points))])
        pairs = [(int(k, 16), int(v)) for k, v in result.data()["counts"].items()]
        return counts_text_from_ints(pairs, self.num_bits).encode()

    def details(self, result) -> dict:
        entry = result.results[0]
        meta = getattr(entry, "metadata", {}) or {}
        total_s = sum(float(getattr(r, "time_taken", 0.0) or 0.0) for r in result.results)
        out: dict = {
            "resolved_backend": meta.get("method"),
            "internal_ms": total_s * 1000.0,
            "fusion_applied": (meta.get("fusion") or {}).get("applied"),
        }
        opts = self.backend.options
        if getattr(self, "shot_branching", False):
            out.setdefault("details", {})["shot_branching"] = True
        if self.method in ("matrix_product_state", "automatic"):
            out["details"] = {"mps_lapack": opts.mps_lapack, "mps_omp_threads": opts.mps_omp_threads}
        if self.method == "matrix_product_state":
            out["details"]["truncation_threshold"] = opts.matrix_product_state_truncation_threshold
        return out


class Qsim(_Adapter):
    precision = "single"

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        import qsimcirq

        self.qsimcirq, self.threads = qsimcirq, threads

    @staticmethod
    def fused_gate_size(num_qubits: int) -> int:
        """qsimcirq's documented `max_fused_gate_size` guidance: 3 below 22 qubits, 4 from 22."""
        return 3 if num_qubits < 22 else 4

    @staticmethod
    def version() -> str:
        return _pkg_version("qsimcirq")

    def build(self, text: str, mode: str):
        import cirq

        _reject_noise(text, "qsim")
        n, clbits, instructions = parse(text)
        self.fused = self.fused_gate_size(n)
        options = self.qsimcirq.QSimOptions(max_fused_gate_size=self.fused, cpu_threads=self.threads)
        self.simulator = self.qsimcirq.QSimSimulator(options, seed=SIM_SEED)
        qubits = cirq.LineQubit.range(n)
        builders = {
            "h": lambda q, _: cirq.H(q[0]),
            "x": lambda q, _: cirq.X(q[0]),
            "z": lambda q, _: cirq.Z(q[0]),
            "s": lambda q, _: cirq.S(q[0]),
            "sdg": lambda q, _: cirq.S(q[0]) ** -1,
            "t": lambda q, _: cirq.T(q[0]),
            "tdg": lambda q, _: cirq.T(q[0]) ** -1,
            "rx": lambda q, a: cirq.rx(a)(q[0]),
            "ry": lambda q, a: cirq.ry(a)(q[0]),
            "rz": lambda q, a: cirq.rz(a)(q[0]),
            "cx": lambda q, _: cirq.CNOT(q[0], q[1]),
            "cz": lambda q, _: cirq.CZ(q[0], q[1]),
            "swap": lambda q, _: cirq.SWAP(q[0], q[1]),
            "cp": lambda q, a: cirq.CZPowGate(exponent=a / np.pi)(q[0], q[1]),
            "rzz": lambda q, a: cirq.ZZPowGate(exponent=a / np.pi, global_shift=-0.5)(q[0], q[1]),
            "rxx": lambda q, a: cirq.XXPowGate(exponent=a / np.pi, global_shift=-0.5)(q[0], q[1]),
            "ryy": lambda q, a: cirq.YYPowGate(exponent=a / np.pi, global_shift=-0.5)(q[0], q[1]),
        }
        ops = []
        measured: dict[int, int] = {}
        for inst in instructions:
            kind = inst[0]
            if kind == "measure":
                if inst[2] in measured:
                    raise RuntimeError(f"qsim adapter measures each classical bit once; bit {inst[2]} repeats")
                measured[inst[2]] = inst[1]
                continue
            if kind != "gate":
                raise RuntimeError("qsim adapter carries no reset or classically controlled gate")
            if measured:
                raise RuntimeError("qsim adapter samples terminal measurements only")
            name, targets, angle = inst[1:]
            fn = builders.get(name)
            if fn is None:
                raise RuntimeError(f"qsim adapter carries no `{name}` gate")
            ops.append(fn([qubits[i] for i in targets], angle))
        self.num_bits = clbits
        if mode == "counts":
            if sorted(measured) != list(range(clbits)):
                raise RuntimeError("qsim adapter needs every classical bit measured exactly once")
            ops.append(cirq.measure(*(qubits[measured[b]] for b in range(clbits)), key="m"))
        # Cirq orders the state index with the first qubit most significant;
        # reversing puts qubit 0 in the least significant bit like every adapter.
        return cirq.Circuit(ops), list(reversed(qubits))

    def execute(self, prepared, mode: str, shots: int):
        circuit, order = prepared
        if mode == "probs":
            _, state, _ = self.simulator.simulate_into_1d_array(circuit, qubit_order=order)
            parts = state.view(np.float32)
            np.square(parts, out=parts)
            probs = parts[0::2]
            return np.add(probs, parts[1::2], out=probs)
        return self.simulator.run(circuit, repetitions=shots).measurements["m"]

    def _probs_array(self, result):
        return result

    def output(self, result, mode: str) -> bytes:
        return probs_bytes(result) if mode == "probs" else counts_from_bits(result, self.num_bits)

    def details(self, result) -> dict:
        # The simulator is seeded once, so successive calls draw fresh samples.
        return {
            "resolved_backend": "statevector",
            "details": {"max_fused_gate_size": self.fused, "cpu_threads": self.threads},
            "reseeds_per_call": False,
        }


class Stim(_Adapter):
    """Stim's compiled sampler; the timed call compiles the circuit and samples it."""

    precision = "exact (tableau)"
    _NAMES = {"h": "H", "x": "X", "z": "Z", "s": "S", "sdg": "S_DAG", "cx": "CX", "cz": "CZ", "swap": "SWAP"}

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        import stim

        self.stim = stim

    @staticmethod
    def version() -> str:
        import stim

        return stim.__version__

    def build(self, text: str, mode: str):
        if mode == "qec_sample":
            return self.stim.Circuit(text)
        if mode not in ("counts", "stats"):
            raise RuntimeError("stim samples measurements or QEC detectors only")
        _, clbits, instructions = parse(text)
        lines: list[str] = []
        record: list[int] = []
        for inst in instructions:
            kind = inst[0]
            if kind == "gate":
                name, qubits, _ = inst[1:]
                if name not in self._NAMES:
                    raise RuntimeError(f"stim runs Clifford circuits only; got {name}")
                lines.append(f"{self._NAMES[name]} {' '.join(map(str, qubits))}")
            elif kind == "measure":
                lines.append(f"M {inst[1]}")
                record.append(inst[2])
            elif kind == "reset":
                lines.append(f"R {inst[1]}")
            else:
                _, bit, value, name, qubits, _ = inst
                if value != 1 or name not in ("x", "z"):
                    raise RuntimeError("stim feed-forward carries classically controlled X and Z only")
                back = len(record) - max(i for i, b in enumerate(record) if b == bit)
                lines.append(f"C{name.upper()} rec[-{back}] {qubits[0]}")
        if sorted(record) != list(range(clbits)):
            raise RuntimeError("stim adapter needs every classical bit measured exactly once")
        self.num_bits = clbits
        # Column j of a sample is the j-th measurement; reorder to classical bit order.
        self.order = np.argsort(np.asarray(record))
        self.record_of_bit = {bit: j for j, bit in enumerate(record)}
        return self.stim.Circuit("\n".join(lines))

    def execute(self, circuit, mode: str, shots: int):
        return circuit.compile_sampler(seed=SIM_SEED).sample(shots, bit_packed=True)

    @staticmethod
    def _chunked_sample(row_bytes: int, shots: int, compile_fn, sample_fn, reduce_fn) -> float:
        chunk = max(1, STATS_CHUNK_BYTES // max(1, row_bytes))
        start = time.perf_counter()
        sampler = compile_fn()
        elapsed = time.perf_counter() - start
        left = shots
        while left > 0:
            take = min(left, chunk)
            start = time.perf_counter()
            batch = sample_fn(sampler, take)
            elapsed += time.perf_counter() - start
            reduce_fn(batch)
            del batch
            left -= take
        return elapsed * 1000.0

    def timed_execute(self, circuit, mode: str, shots: int):
        """Run and time one call; `stats` and `qec_sample` reduce each packed block outside the timer."""
        if mode == "qec_sample":
            row_bytes = (circuit.num_detectors + circuit.num_observables + 7) // 8
            totals = np.zeros(len(self.keys), dtype=np.int64)
            obs_idx = [(i, int(k[3:])) for i, k in enumerate(self.keys) if k.startswith("obs")]
            det_idx = [(i, int(k[1:])) for i, k in enumerate(self.keys) if k.startswith("d")]

            def reduce_qec(batch):
                dets, obs = batch
                for pos, idx in obs_idx:
                    totals[pos] += int(((obs[:, idx >> 3] >> (idx & 7)) & 1).sum())
                for pos, idx in det_idx:
                    totals[pos] += int(((dets[:, idx >> 3] >> (idx & 7)) & 1).sum())

            ms = self._chunked_sample(
                row_bytes,
                shots,
                lambda: circuit.compile_detector_sampler(seed=SIM_SEED),
                lambda s, n: s.sample(n, separate_observables=True, bit_packed=True),
                reduce_qec,
            )
            return (shots, totals), ms
        if mode != "stats":
            start = time.perf_counter()
            result = self.execute(circuit, mode, shots)
            return result, (time.perf_counter() - start) * 1000.0
        totals = np.zeros(len(self.keys), dtype=np.int64)
        ms = self._chunked_sample(
            (circuit.num_measurements + 7) // 8,
            shots,
            lambda: circuit.compile_sampler(seed=SIM_SEED),
            lambda s, n: s.sample(n, bit_packed=True),
            lambda packed: stat_totals(packed, self.keys, self.record_of_bit, totals),
        )
        return (shots, totals), ms

    def output(self, result, mode: str) -> bytes:
        if mode in ("stats", "qec_sample"):
            shots, totals = result
            return (f"shots {shots}\n" + "".join(f"{k} {int(t)}\n" for k, t in zip(self.keys, totals))).encode()
        bits = np.unpackbits(result, axis=1, count=self.num_bits, bitorder="little")[:, self.order]
        return counts_from_bits(bits, self.num_bits)

    def details(self, result) -> dict:
        return {"resolved_backend": "compiled sampler"}


class Quimb(_Adapter):
    """quimb's exact tensor network (`quimb-tn`) or its CircuitMPS under a bond cap (`quimb-mps:<cap>`)."""

    MPS_CUTOFF = 1e-12

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        import cotengra
        import quimb
        import quimb.tensor as qtn

        self.cotengra, self.qtn = cotengra, qtn
        self.z = quimb.pauli("Z")
        self.zz = np.kron(self.z, self.z)
        base, _, option = name.partition(":")
        self.mps = base == "quimb-mps"
        self.max_bond = int(option) if option else None

    @staticmethod
    def version() -> str:
        return _pkg_version("quimb")

    def build(self, text: str, mode: str):
        if mode not in ("expval", "counts") or (not self.mps and mode != "expval"):
            raise RuntimeError(f"quimb adapter does not support mode `{mode}`")
        _reject_noise(text, "quimb")
        n, clbits, instructions = parse(text)
        gates, measured = [], {}
        for inst in instructions:
            if inst[0] == "measure":
                measured[inst[2]] = inst[1]
                continue
            if inst[0] != "gate":
                raise RuntimeError("quimb adapter carries no reset or classically controlled gate")
            if measured:
                raise RuntimeError("quimb adapter samples terminal measurements only")
            name, qubits, angle = inst[1:]
            gates.append((name.upper(), (angle,) if angle is not None else (), tuple(qubits)))
        self.n, self.num_bits, self.measured = n, clbits, measured
        if self.mps:
            return gates
        circuit = self.qtn.Circuit(n)
        for name, params, qubits in gates:
            circuit.apply_gate(name, *params, *qubits)
        return circuit

    def _optimizer(self):
        return self.cotengra.AutoOptimizer(cache=False)

    def execute(self, prepared, mode: str, shots: int):
        if not self.mps:
            prepared.clear_storage()
            # A hyper optimizer keeps the trees it found, so each light cone gets its own.
            return [
                prepared.local_expectation(self.z if len(qs) == 1 else self.zz, tuple(qs), optimize=self._optimizer())
                for qs in map(z_terms, self.keys)
            ]
        circuit = self.qtn.CircuitMPS(self.n, max_bond=self.max_bond, cutoff=self.MPS_CUTOFF)
        for name, params, qubits in prepared:
            circuit.apply_gate(name, *params, *qubits)
        if mode == "counts":
            return list(circuit.sample(shots, seed=SIM_SEED))
        return [
            circuit.local_expectation(self.z if len(qs) == 1 else self.zz, tuple(qs), normalized=True)
            for qs in map(z_terms, self.keys)
        ]

    def output(self, result, mode: str) -> bytes:
        if mode == "expval":
            return values_text(self.keys, [np.real(v) for v in result])
        tally: dict[int, int] = {}
        for config in result:
            value = sum(1 << bit for bit, q in self.measured.items() if config[q] == "1")
            tally[value] = tally.get(value, 0) + 1
        return counts_text_from_ints(list(tally.items()), self.num_bits).encode()

    def details(self, result) -> dict:
        if self.mps:
            return {
                "resolved_backend": f"CircuitMPS, max_bond {self.max_bond}",
                "details": {"cutoff": self.MPS_CUTOFF, "normalized_expectations": True},
                "reseeds_per_call": True,
            }
        from cotengra.hyperoptimizers.hyper import get_default_hq_methods, get_default_optlib

        return {
            "resolved_backend": "tensor network, reverse light cone per observable",
            "details": {"optimizer": optimizer_details(get_default_hq_methods(), get_default_optlib())},
            "reseeds_per_call": False,
        }


def optimizer_details(methods, optlib) -> dict:
    return {
        "preset": "auto",
        "cache": False,
        "hyper_methods": list(methods),
        "optlib": optlib,
        "kahypar_available": importlib.util.find_spec("kahypar") is not None,
        "cotengrust_available": importlib.util.find_spec("cotengrust") is not None,
        "exact_below_hardness": 650,
        "storage_cleared_per_call": True,
    }


class PrismQPy(_Adapter):
    """PRISM-Q through its installed Python bindings (`pip install prism-q`)."""

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        import prism_q

        self.pq = prism_q
        _, _, option = name.partition(":")
        self.backend_name = option or "auto"
        self.backend = self._resolve_backend(self.backend_name)

    def _resolve_backend(self, option: str):
        bk = self.pq.BackendKind
        if option.startswith("mps-"):
            return bk.mps(int(option.split("-", 1)[1]))
        if option.startswith("mpo-"):
            return bk.mpo(int(option.split("-", 1)[1]))
        if option == "gpu":
            return bk.statevector_gpu(self.pq.GpuContext(0))
        if option == "dm-gpu":
            return bk.density_matrix_gpu(self.pq.GpuContext(0))
        table = {
            "auto": bk.auto,
            "statevector": bk.statevector,
            "density-matrix": bk.density_matrix,
            "stabilizer": bk.stabilizer,
            "factored-stabilizer": bk.factored_stabilizer,
            "stabilizer-rank": bk.stabilizer_rank,
            "sparse": bk.sparse,
            "product": bk.product_state,
            "factored": bk.factored,
            "tensor-network": bk.tensor_network,
        }
        if option not in table:
            raise RuntimeError(f"unknown prismq-py backend `{option}`")
        return table[option]()

    @staticmethod
    def version() -> str:
        import prism_q

        return getattr(prism_q, "__version__", None) or _pkg_version("prism-q")

    def _gate_obj(self, name: str, angle: float | None):
        g = self.pq.Gate
        if name in SINGLE_FIXED or name in TWO_FIXED:
            return getattr(g, name)()
        if name in ROTATION_GATES:
            return getattr(g, name)(angle)
        if name == "cp":
            return g.cphase(angle)
        raise RuntimeError(f"prismq-py adapter carries no `{name}` gate")

    def build(self, text: str, mode: str):
        n, clbits, instructions = parse(text)
        b = self.pq.CircuitBuilder(n, clbits)
        for inst in instructions:
            kind = inst[0]
            if kind == "gate":
                name, qubits, angle = inst[1:]
                if name in SINGLE_FIXED:
                    getattr(b, name)(qubits[0])
                elif name in ("rx", "ry", "rz"):
                    getattr(b, name)(angle, qubits[0])
                elif name in TWO_FIXED:
                    getattr(b, name)(qubits[0], qubits[1])
                elif name == "cp":
                    b.cphase(angle, qubits[0], qubits[1])
                elif name == "rzz":
                    b.rzz(angle, qubits[0], qubits[1])
                elif name == "rxx":
                    b.rxx(angle, qubits[0], qubits[1])
                elif name == "ryy":
                    b.ryy(angle, qubits[0], qubits[1])
                else:
                    raise RuntimeError(f"prismq-py adapter carries no `{name}` gate")
            elif kind == "measure":
                b.measure(inst[1], inst[2])
            elif kind == "reset":
                b.reset(inst[1])
            elif kind == "if":
                _, bit, value, gname, targets, angle = inst
                cond = self.pq.ClassicalCondition.bit(bit, value == 1)
                b.conditional(cond, self._gate_obj(gname, angle), list(targets))
        self.num_bits = clbits
        self.observables = [[(q, "Z") for q in z_terms(k)] for k in self.keys] if mode == "expval" else []
        circuit = b.build()
        self.noise_model = None
        if mode in ("grad", "sweep"):
            _reject_noise(text, f"prismq-py {mode}")
            terms, points = parse_variational_sidecar("\n".join(self.keys))
            params = self.pq.Parameters.all_rotations(circuit)
            self.initial_angles = [
                float(inst[3]) for inst in instructions if inst[0] == "gate" and inst[1] in ROTATION_GATES
            ]
            self.sweep_points = points
            self.hamiltonian = self.pq.PauliObservable(terms)
            return self.pq.PreparedCircuit(circuit, params)
        if parse_noise(text):
            nb = [self.pq.NoiseBuilder()]
            gf, nc = self.pq.GateFilter, self.pq.NoiseChannel
            _apply_noise_specs(
                text,
                "prismq-py",
                {
                    ("noise_1q", "depol"): lambda r: nb.__setitem__(
                        0, nb[0].after_gates(gf.all().arity(1), nc.depolarizing(r))
                    ),
                    ("noise_1q", "amp_damp"): lambda r: nb.__setitem__(
                        0, nb[0].after_gates(gf.all().arity(1), nc.amplitude_damping(r))
                    ),
                    ("noise_2q", "depol"): lambda r: nb.__setitem__(
                        0, nb[0].after_gates_joint(gf.all().arity(2), nc.two_qubit_depolarizing(r))
                    ),
                },
            )
            self.noise_model = nb[0].build(circuit)
        return circuit

    def execute(self, circuit, mode: str, shots: int):
        if mode == "grad":
            res = circuit.expectation_gradient(self.initial_angles, self.hamiltonian, SIM_SEED)
            return res, (float(res.value), res.gradient)
        if mode == "sweep":
            res = circuit.expectation_many(self.sweep_points, self.hamiltonian, SIM_SEED)
            return res, [r.mean for r in res]
        sim = self.pq.simulate(circuit).backend(self.backend).seed(SIM_SEED)
        if self.noise_model is not None:
            sim = sim.noise(self.noise_model)
        if mode == "probs":
            res = sim.run()
            probs = res.probabilities
            if probs is None:
                raise RuntimeError("prismq-py backend exposed no probability distribution")
            return res, probs
        if mode == "expval":
            res = sim.expectation(self.observables)
            return res, list(res.values)
        res = sim.sample_counts(shots)
        return res, res.counts()

    def _probs_array(self, result):
        return result[1]

    def output(self, result, mode: str) -> bytes:
        _, payload = result
        if mode == "grad":
            return grad_text(payload[0], payload[1])
        if mode == "sweep":
            return sweep_text(payload)
        if mode == "probs":
            return probs_bytes(payload)
        if mode == "expval":
            return values_text(self.keys, payload)
        pairs = [(int(k[::-1], 2), int(c)) for k, c in payload.items()]
        return counts_text_from_ints(pairs, self.num_bits).encode()

    def details(self, result) -> dict:
        raw = result[0]
        if not hasattr(raw, "metadata"):
            return {"resolved_backend": "PreparedCircuit", "exactness": "Exact", "placement": "Host"}
        meta = raw.metadata
        out: dict = {
            "resolved_backend": meta.backend,
            "route": meta.reason,
            "exactness": "Exact" if meta.is_exact else "Approximate",
            "placement": meta.placement,
        }
        if meta.engine is not None:
            out["engine"] = meta.engine
        if meta.bond is not None:
            out["bond"] = f"BondReport {{ peak: {meta.bond.peak}, cap: {meta.bond.cap} }}"
        return out


class PyMatching(_Adapter):
    """PyMatching v2 exact minimum-weight perfect matching decoder over a shared bit-packed syndrome batch."""

    precision = "exact (mwpm)"

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        import pymatching

        self.pymatching = pymatching

    @staticmethod
    def version() -> str:
        return _pkg_version("pymatching")

    def build(self, text: str, mode: str):
        if mode != "qec_decode":
            raise RuntimeError("pymatching runs qec_decode mode only")
        with tempfile.NamedTemporaryFile("w", suffix=".dem", delete=False, encoding="utf-8") as handle:
            handle.write(text)
            dem_path = handle.name
        try:
            matching = self.pymatching.Matching.from_detector_error_model_file(dem_path)
        finally:
            if os.path.exists(dem_path):
                os.unlink(dem_path)
        with open(self.keys_path, "rb") as handle:
            head = handle.read(24)
            if len(head) != 24:
                raise RuntimeError("truncated syndrome file header")
            shots, num_dets, num_obs = struct.unpack("<QQQ", head)
            det_bytes = (num_dets + 7) // 8
            obs_bytes = max(1, (num_obs + 7) // 8)
            det_raw = handle.read(shots * det_bytes)
            obs_raw = handle.read(shots * obs_bytes)
            if len(det_raw) != shots * det_bytes or len(obs_raw) != shots * obs_bytes:
                raise RuntimeError("truncated syndrome file payload")
            det = np.frombuffer(det_raw, dtype=np.uint8).reshape(shots, det_bytes).copy()
            obs = np.frombuffer(obs_raw, dtype=np.uint8).reshape(shots, obs_bytes).copy()
        self.shots, self.num_obs, self.obs_packed = int(shots), int(num_obs), obs
        return matching, det

    def execute(self, prepared, mode: str, shots: int):
        matching, det = prepared
        return matching.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)

    def output(self, result, mode: str) -> bytes:
        pred = np.asarray(result, dtype=np.uint8).reshape(self.shots, -1)
        obs = self.obs_packed
        if self.num_obs % 8:
            mask = np.uint8((1 << (self.num_obs % 8)) - 1)
            pred, obs = pred.copy(), obs.copy()
            pred[:, -1] &= mask
            obs[:, -1] &= mask
        logical_errors = int((pred != obs).any(axis=1).sum())
        pred_flips = int(np.unpackbits(pred, axis=1, bitorder="little")[:, : self.num_obs].sum())
        return f"shots {self.shots}\nlogical_errors {logical_errors}\npred_flips {pred_flips}\n".encode()

    def details(self, result) -> dict:
        return {"resolved_backend": "PyMatching (MWPM)", "reseeds_per_call": False}


class PennyLaneLightning(_Adapter):
    """PennyLane `lightning.qubit` C++ AVX2/OpenMP statevector with adjoint differentiation."""

    def __init__(self, name: str, threads: int) -> None:
        super().__init__()
        import pennylane as qml

        self.qml = qml

    @staticmethod
    def version() -> str:
        return _pkg_version("pennylane", ("lightning", "pennylane-lightning"))

    def _hamiltonian(self, terms: list[tuple[float, list[tuple[int, str]]]]):
        qml = self.qml
        axis_map = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
        coeffs, ops = [], []
        for coeff, factors in terms:
            coeffs.append(float(coeff))
            if not factors:
                ops.append(qml.Identity(0))
            else:
                prod = axis_map[factors[0][1]](factors[0][0])
                for q, ax in factors[1:]:
                    prod = prod @ axis_map[ax](q)
                ops.append(prod)
        return qml.dot(coeffs, ops)

    def _emit_ops(self, instructions: list[tuple], params=None):
        qml = self.qml
        builders = {
            "rx": lambda q, v: qml.RX(v, wires=q[0]),
            "ry": lambda q, v: qml.RY(v, wires=q[0]),
            "rz": lambda q, v: qml.RZ(v, wires=q[0]),
            "rzz": lambda q, v: qml.IsingZZ(v, wires=q),
            "rxx": lambda q, v: qml.IsingXX(v, wires=q),
            "ryy": lambda q, v: qml.IsingYY(v, wires=q),
            "h": lambda q, _: qml.Hadamard(wires=q[0]),
            "x": lambda q, _: qml.PauliX(wires=q[0]),
            "z": lambda q, _: qml.PauliZ(wires=q[0]),
            "s": lambda q, _: qml.S(wires=q[0]),
            "sdg": lambda q, _: qml.adjoint(qml.S(wires=q[0])),
            "t": lambda q, _: qml.T(wires=q[0]),
            "tdg": lambda q, _: qml.adjoint(qml.T(wires=q[0])),
            "cx": lambda q, _: qml.CNOT(wires=q),
            "cz": lambda q, _: qml.CZ(wires=q),
            "swap": lambda q, _: qml.SWAP(wires=q),
            "cp": lambda q, v: qml.ControlledPhaseShift(v, wires=q),
        }
        ops, slot = [], 0
        for inst in instructions:
            if inst[0] != "gate":
                raise RuntimeError("pennylane-lightning adapter runs unitary circuits only")
            name, qubits, angle = inst[1:]
            fn = builders.get(name)
            if fn is None:
                raise RuntimeError(f"pennylane-lightning adapter carries no `{name}` gate")
            if name in ROTATION_GATES:
                angle = params[slot] if params is not None else angle
                slot += 1
            ops.append(fn(qubits, angle))
        return ops

    def build(self, text: str, mode: str):
        if mode not in ("grad", "sweep"):
            raise RuntimeError("pennylane-lightning adapter serves grad and sweep modes only")
        _reject_noise(text, "pennylane-lightning")
        qml = self.qml
        n, _, instructions = parse(text)
        terms, points = parse_variational_sidecar("\n".join(self.keys))
        ham = self._hamiltonian(terms)
        dev = qml.device("lightning.qubit", wires=n)
        angles = [float(inst[3]) for inst in instructions if inst[0] == "gate" and inst[1] in ROTATION_GATES]

        @qml.qnode(dev, diff_method="adjoint")
        def circuit(weights):
            self._emit_ops(instructions, weights)
            return qml.expval(ham)

        if mode == "grad":
            tape = qml.tape.QuantumScript(
                self._emit_ops(instructions, angles),
                [qml.expval(ham)],
                trainable_params=list(range(len(angles))),
            )
            return {"dev": dev, "tape": tape, "qnode": circuit, "angles": angles}
        tapes = tuple(qml.tape.QuantumScript(self._emit_ops(instructions, row), [qml.expval(ham)]) for row in points)
        return {"dev": dev, "tapes": tapes}

    def execute(self, prepared, mode: str, shots: int):
        dev = prepared["dev"]
        if mode == "grad":
            if hasattr(dev, "execute_and_compute_derivatives"):
                vals, jacs = dev.execute_and_compute_derivatives((prepared["tape"],))
                return float(np.asarray(vals[0]).reshape(-1)[0]), np.asarray(jacs[0], dtype=np.float64).reshape(-1)
            from pennylane import numpy as pnp

            w = pnp.array(prepared["angles"], requires_grad=True)
            return float(prepared["qnode"](w)), np.asarray(
                self.qml.grad(prepared["qnode"])(w), dtype=np.float64
            ).reshape(-1)
        return [float(np.asarray(v).reshape(-1)[0]) for v in dev.execute(prepared["tapes"])]

    def output(self, result, mode: str) -> bytes:
        return grad_text(*result) if mode == "grad" else sweep_text(result)

    def details(self, result) -> dict:
        return {"resolved_backend": "lightning.qubit (adjoint)", "reseeds_per_call": False}


_EXACT_ADAPTERS = {
    "qsim": Qsim,
    "stim": Stim,
    "pymatching": PyMatching,
    "pennylane-lightning": PennyLaneLightning,
}
_PREFIX_ADAPTERS = (("prismq-py", PrismQPy), ("aer-", Aer), ("quimb-", Quimb))


def _resolve_class(name: str):
    if name in _EXACT_ADAPTERS:
        return _EXACT_ADAPTERS[name]
    for prefix, cls in _PREFIX_ADAPTERS:
        if name.startswith(prefix):
            return cls
    raise SystemExit(f"unknown simulator {name}")


def make(name: str, threads: int):
    return _resolve_class(name)(name, threads)


def _timed(sim, prepared, mode: str, shots: int):
    if hasattr(sim, "timed_execute"):
        return sim.timed_execute(prepared, mode, shots)
    start = time.perf_counter()
    result = sim.execute(prepared, mode, shots)
    return result, (time.perf_counter() - start) * 1000.0


def _parse_flags(argv: list[str]) -> dict[str, str]:
    if len(argv) % 2 != 0:
        raise SystemExit(f"unpaired flag in {argv}")
    args: dict[str, str] = {}
    for flag, value in zip(argv[0::2], argv[1::2]):
        if flag not in VALID_FLAGS:
            raise SystemExit(f"unknown flag `{flag}`")
        args[flag] = value
    return args


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("usage: worker.py <simulator> <version|exec> [flags]")
    name, command = sys.argv[1], sys.argv[2]
    if command == "version":
        print(json.dumps({"simulator": name, "version": _resolve_class(name).version()}))
        return 0
    if command != "exec":
        raise SystemExit(f"unknown command `{command}`")
    args = _parse_flags(sys.argv[3:])
    mode = args.get("--mode", "probs")
    shots = int(args.get("--shots", "0"))
    iterations = int(args.get("--iterations", "5"))
    threads = int(args.get("--threads", "1"))
    out_path = args.get("--out")
    budget_ms = float(args.get("--budget-ms", "inf"))
    min_iterations = int(args.get("--min-iterations", "1"))
    min_window_ms = float(args.get("--min-window-ms", "0.0"))
    max_iterations = max(iterations, int(args.get("--max-iterations", str(iterations))))

    import_start = time.perf_counter()
    sim = make(name, threads)
    import_ms = (time.perf_counter() - import_start) * 1000.0
    text = sys.stdin.read()
    sim.keys_path = args.get("--keys")
    if sim.keys_path and mode != "qec_decode":
        with open(sim.keys_path, encoding="utf-8") as handle:
            sim.keys = [line.strip() for line in handle if line.strip()]

    start = time.perf_counter()
    prepared = sim.build(text, mode)
    build_ms = (time.perf_counter() - start) * 1000.0

    result, first_ms = _timed(sim, prepared, mode, shots)
    details = sim.details(result)
    first_internal = details.pop("internal_ms", None)
    hashes = [sim.write_output(result, mode, out_path) if out_path else sim.output_hash(result, mode)]
    del result

    effective_min = min(min_iterations, 1) if first_ms >= budget_ms else min_iterations
    times_ms: list[float] = []
    internal_ms: list[float] = []
    elapsed_ms = 0.0
    for i in range(max_iterations):
        if i >= effective_min and elapsed_ms >= budget_ms:
            break
        if i >= iterations and elapsed_ms >= min_window_ms:
            break
        result, ms = _timed(sim, prepared, mode, shots)
        elapsed_ms += ms
        times_ms.append(ms)
        info = sim.details(result)
        if "internal_ms" in info:
            internal_ms.append(info["internal_ms"])
        hashes.append(sim.output_hash(result, mode))
        del result

    print(
        json.dumps(
            {
                "schema": "prismq-compare-worker/1",
                "simulator": name,
                "version": sim.version(),
                "precision": sim.precision,
                "threads": threads,
                "startup_ms": (import_start - _T0) * 1000.0,
                "import_ms": import_ms,
                "build_ms": build_ms,
                "first_ms": first_ms,
                "times_ms": times_ms,
                "internal_ms": internal_ms,
                "first_internal_ms": first_internal,
                "output_hashes": hashes,
                **details,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
