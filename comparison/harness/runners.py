"""Simulator registry and process execution for the benchmark matrix.

Every measurement is one child process speaking the `exec` protocol (see
`tools/compare_runner.rs` and `worker.py`), so each observation carries its
own peak memory, startup cost and failure mode. The three native peers that
predate `exec` (QuEST, Spinoza, qip) are driven through their `probabilities`
and `time` commands, which gives the same timed region without the phase split.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from typing import Any

import psutil

from .workloads import Workload, gate_names, has_noise

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = ".exe" if sys.platform == "win32" else ""
RUNNER = os.environ.get("PRISMQ_CMP_RUNNER", os.path.join(REPO_ROOT, "target", "release", "compare_runner" + EXE))
PEERS = os.environ.get(
    "PRISMQ_CMP_PEERS", os.path.join(REPO_ROOT, "comparison", "peers", "target", "release", "peers" + EXE)
)


def _quest_bin(build_dir: str) -> str:
    parts = [REPO_ROOT, "comparison", "quest", build_dir]
    if sys.platform == "win32":
        parts.append("Release")
    return os.path.join(*parts, "quest_runner" + EXE)


QUEST = os.environ.get("PRISMQ_CMP_QUEST", _quest_bin("build"))
QUEST_GPU = os.environ.get("PRISMQ_CMP_QUEST_GPU", _quest_bin("build-gpu"))
PYTHON_ENVS: dict[str, tuple[str, str | None]] = {
    "default": ("PRISMQ_CMP_PYTHON", None),
    "py312": (
        "PRISMQ_CMP_PYTHON_PY312",
        os.path.join(
            REPO_ROOT,
            "comparison",
            ".venv-py312",
            "Scripts" if sys.platform == "win32" else "bin",
            "python" + EXE,
        ),
    ),
}
# The `gpu` feature builds into its own target directory, so the CPU runner every other row uses
# stays the `parallel` build.
RUNNER_GPU = os.environ.get(
    "PRISMQ_CMP_RUNNER_GPU",
    os.path.join(REPO_ROOT, "target", "gpu", "release", "compare_runner" + EXE),
)
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

UNITARY = {"h", "x", "z", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "cx", "cz", "swap", "cp", "rzz", "rxx", "ryy"}
CLIFFORD = {"h", "x", "z", "s", "sdg", "cx", "cz", "swap", "measure", "reset", "if"}
CLIFFORD_T = CLIFFORD | {"t", "tdg"}
LEGACY_GATES = {"h", "cx", "swap", "rx", "ry", "rz", "cp", "rzz"}
NON_T_UNITARY = UNITARY - {"t", "tdg"}
PROBS_BYTES_PER_AMP = 8
THREAD_ENV_KEYS = ("RAYON_NUM_THREADS", "OMP_NUM_THREADS")
DENSE_MEMORY_FRACTION = 0.8
MEMORY_REFUSAL = "dense state of"
# Warm calls of these OpenMP peers ran faster with idle worker threads sleeping than spinning
# between calls, on both a 20- and a 24-qubit row; PRISM-Q's environment is left unchanged.
OMP_PASSIVE = (("OMP_WAIT_POLICY", "PASSIVE"),)
# OpenBLAS and MKL default to all logical cores, which oversubscribes OpenMP threads in
# Aer MPS and slows down small SVD and tensor contraction calls in quimb.
SINGLE_THREAD_BLAS = (
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("BLIS_NUM_THREADS", "1"),
)
SPINOZA_H_FAULT = (
    "Spinoza's multithreaded H (2 or more threads, 15 or more qubits) returns a state 0.05 to 0.3 "
    "from the reference in total variation distance at git f900971"
)


@dataclass(frozen=True)
class Simulator:
    name: str
    label: str
    kind: str = "python"
    precision: str = "double"
    representation: str = "dense statevector"
    modes: frozenset[str] = frozenset({"probs"})
    gates: frozenset[str] = frozenset(UNITARY | {"measure", "reset", "if"})
    dense: bool = False
    state_bytes_per_amp: int = 16
    backend: str | None = None
    single_threaded: bool = False
    env: tuple[tuple[str, str], ...] = ()
    gate_faults: tuple[tuple[str, str], ...] = ()
    python_env: str = "default"
    noise: bool = False
    density_matrix: bool = False
    gpu: bool = False


def _sim(
    name: str,
    label: str,
    modes: set[str],
    *,
    gates=None,
    omp: bool = False,
    blas_single: bool = False,
    **kw: Any,
) -> Simulator:
    if gates is not None:
        kw["gates"] = frozenset(gates)
    env = list(kw.get("env", ()))
    if omp:
        env.extend(OMP_PASSIVE)
    if blas_single:
        env.extend(SINGLE_THREAD_BLAS)
    if env:
        kw["env"] = tuple(env)
    return Simulator(name, label, modes=frozenset(modes), **kw)


def _registry() -> dict[str, Simulator]:
    dm = {"probs", "counts", "expval"}
    all_q = {"probs", "counts", "expval", "grad", "sweep"}
    sims = [
        _sim(
            "prismq",
            "PRISM-Q (auto dispatch)",
            all_q | {"stats", "qec_sample", "qec_decode"},
            kind="exec",
            representation="dispatcher picks per circuit",
            backend="auto",
            noise=True,
        ),
        _sim(
            "prismq-py",
            "PRISM-Q (Python bindings)",
            all_q,
            representation="dispatcher picks per circuit (via Python wheel)",
            backend="auto",
            noise=True,
        ),
        _sim("aer-statevector", "Qiskit Aer (statevector)", dm | {"sweep"}, dense=True, omp=True, noise=True),
        _sim(
            "aer-density-matrix",
            "Qiskit Aer (density_matrix)",
            dm,
            representation="exact density matrix",
            omp=True,
            noise=True,
            density_matrix=True,
        ),
        _sim(
            "aer-statevector-f32",
            "Qiskit Aer (statevector, single)",
            dm,
            precision="single",
            dense=True,
            state_bytes_per_amp=8,
            omp=True,
        ),
        _sim(
            "aer-automatic",
            "Qiskit Aer (automatic)",
            {"probs", "counts"},
            representation="Aer picks the method per circuit",
            omp=True,
            blas_single=True,
            noise=True,
        ),
        _sim(
            "aer-stabilizer",
            "Qiskit Aer (stabilizer)",
            {"counts"},
            precision="exact (tableau)",
            representation="stabilizer tableau",
            gates=CLIFFORD,
            omp=True,
        ),
        _sim(
            "aer-extended-stabilizer",
            "Qiskit Aer (extended_stabilizer)",
            {"counts"},
            representation="stabilizer rank decomposition",
            gates=CLIFFORD_T,
            omp=True,
        ),
        _sim(
            "aer-mps",
            "Qiskit Aer (matrix_product_state)",
            dm,
            representation="matrix product state",
            omp=True,
            blas_single=True,
            noise=True,
        ),
        _sim(
            "stim",
            "Stim",
            {"counts", "stats", "qec_sample"},
            precision="exact (tableau)",
            representation="stabilizer tableau, compiled sampler",
            gates=CLIFFORD,
            single_threaded=True,
        ),
        _sim(
            "pymatching",
            "PyMatching (MWPM)",
            {"qec_decode"},
            precision="exact (mwpm)",
            representation="minimum-weight perfect matching decoder",
            single_threaded=True,
            python_env="py312",
        ),
        _sim(
            "quimb-tn",
            "quimb (tensor network, cotengra paths)",
            {"expval"},
            representation="tensor network contracted per observable over its reverse light cone",
            gates=NON_T_UNITARY,
            omp=True,
            blas_single=True,
        ),
        _sim(
            "quimb-mps",
            "quimb (CircuitMPS)",
            {"counts", "expval"},
            representation="matrix product state",
            gates=NON_T_UNITARY | {"measure"},
            omp=True,
            blas_single=True,
        ),
        _sim(
            "qsim",
            "qsim (qsimcirq)",
            {"probs", "counts"},
            precision="single",
            gates=NON_T_UNITARY | {"measure"},
            dense=True,
            state_bytes_per_amp=8,
            omp=True,
        ),
        _sim(
            "pennylane-lightning",
            "PennyLane Lightning (lightning.qubit)",
            {"grad", "sweep"},
            representation="C++ AVX2/OpenMP statevector with adjoint differentiation",
            gates=UNITARY,
            dense=True,
            omp=True,
            python_env="py312",
        ),
        _sim("quest", "QuEST (OpenMP)", {"probs"}, kind="native", gates=LEGACY_GATES, dense=True, omp=True),
        _sim(
            "quest-gpu",
            "QuEST (CUDA)",
            {"probs"},
            kind="native",
            representation="dense statevector on a CUDA device",
            gates=LEGACY_GATES,
            gpu=True,
        ),
        _sim(
            "quest-dm-gpu",
            "QuEST (density matrix, CUDA)",
            {"probs"},
            kind="native",
            representation="exact density matrix on a CUDA device",
            gates=LEGACY_GATES,
            noise=True,
            density_matrix=True,
            gpu=True,
        ),
        _sim(
            "spinoza",
            "Spinoza",
            {"probs"},
            kind="native",
            gates=LEGACY_GATES,
            dense=True,
            gate_faults=(("h", SPINOZA_H_FAULT),),
        ),
        _sim("qip", "RustQIP (qip)", {"probs"}, kind="native", gates=LEGACY_GATES, dense=True),
    ]
    return {s.name: s for s in sims}


REGISTRY = _registry()

PRISMQ_BACKENDS = {
    "statevector": ("dense statevector", True),
    "density-matrix": ("exact density matrix", False),
    "stabilizer": ("stabilizer tableau", False),
    "factored-stabilizer": ("independent tableaux", False),
    "sparse": ("sparse statevector", False),
    "product": ("product state", False),
    "factored": ("split dense sub-states", False),
    "tensor-network": ("tensor network", False),
    "stabilizer-rank": ("stabilizer rank", False),
    "gpu": ("dense statevector on a CUDA device", False),
    "auto-gpu": ("auto dispatch with CUDA device", False),
    "dm-gpu": ("exact density matrix on a CUDA device", False),
    "mwpm": ("minimum-weight perfect matching decoder", False),
    "uf": ("union-find decoder", False),
}


def dense_qubit_limit(bytes_per_amp: int = 16) -> int:
    """The widest register whose state fits the share of RAM the harness allows every dense simulator.

    PRISM-Q's own statevector cap defaults to half of physical memory; forcing its statevector with
    this cap puts it under the same limit `applicable` holds the dense peers to.
    """
    have = psutil.virtual_memory().total * DENSE_MEMORY_FRACTION
    return int(math.log2(have / bytes_per_amp))


def resolve(name: str) -> Simulator:
    """Registry entry for a configured name: `prismq:<backend>` and `aer-mps:<bond>` included."""
    base, _, option = name.partition(":")
    sim = REGISTRY.get(base)
    if sim is None:
        raise KeyError(f"unknown simulator `{name}`; known: {', '.join(REGISTRY)}")
    if not option:
        return sim
    if name == "prismq:no-qft-block":
        return replace(
            sim, name=name, label="PRISM-Q (auto dispatch, QFT recognition off)", env=(("PRISM_NO_QFT_BLOCK", "1"),)
        )
    if base in ("prismq", "prismq-py"):
        prefix, sep, cap = option.partition("-")
        if sep and prefix in ("mps", "mpo") and cap:
            kind_name = "matrix product state" if prefix == "mps" else "matrix product operator"
            representation, dense, backend = f"{kind_name}, bond cap {cap}", False, f"{prefix}:{cap}"
        else:
            representation, dense = PRISMQ_BACKENDS[option]
            backend = option
        gates = frozenset(CLIFFORD) if backend in ("stabilizer", "factored-stabilizer") else sim.gates
        if backend == "statevector":
            env = (("PRISM_MAX_SV_QUBITS", str(dense_qubit_limit())),)
        elif backend == "density-matrix":
            sv_cap = dense_qubit_limit()
            env = (
                ("PRISM_MAX_SV_QUBITS", str(sv_cap)),
                ("PRISM_MAX_DM_QUBITS", str(sv_cap // 2)),
            )
        else:
            env = ()
        label_prefix = "PRISM-Q Python" if base == "prismq-py" else "PRISM-Q"
        if backend in ("mwpm", "uf"):
            modes = frozenset({"qec_decode"})
            precision = "exact (mwpm)" if backend == "mwpm" else "approximate (uf)"
        else:
            modes = sim.modes - {"stats", "qec_sample", "qec_decode"}
            precision = "double"
        return replace(
            sim,
            name=name,
            label=f"{label_prefix} ({backend})",
            precision=precision,
            representation=representation,
            modes=modes,
            gates=gates,
            dense=dense,
            backend=backend,
            env=env,
            density_matrix=backend in ("density-matrix", "dm-gpu"),
            gpu=backend in ("gpu", "dm-gpu", "auto-gpu"),
        )
    if base in ("aer-mps", "quimb-mps"):
        return replace(
            sim,
            name=name,
            label=sim.label.partition(" (")[0] + f" (MPS, bond cap {option})",
            representation=f"matrix product state, bond cap {option}",
        )
    raise KeyError(f"`{base}` takes no option")


PRISMQ_MPS_SVD_EPSILON = 1e-12
FAST_WINDOW_MS = 200.0
FAST_MAX_ITERATIONS = 25
_PROB_VECTOR = "a probability vector"
TIMED_OUTPUT = {
    "probs": {
        **dict.fromkeys(("prismq", "qsim", "quest", "spinoza", "qip"), _PROB_VECTOR),
        "aer": "a Result holding the probability vector",
    },
    "counts": {
        "prismq": "a histogram",
        "aer": "a Result holding a histogram",
        "qsim": "a per-shot measurement array, which qsimcirq's `run` builds by expanding each shot into Python bools",
        "stim": "a bit-packed per-shot array",
        "quimb": "a per-shot sample list",
    },
    "expval": {
        "prismq": "expectation values",
        "aer": "a Result holding the marginal probabilities of each observable's qubits",
        "quimb": "expectation values",
    },
    "stats": dict.fromkeys(("prismq", "stim"), "bit-packed shot buffers"),
    "qec_sample": dict.fromkeys(("prismq", "stim"), "bit-packed detector and observable buffers"),
    "qec_decode": dict.fromkeys(("prismq", "pymatching"), "bit-packed logical predictions"),
    "grad": dict.fromkeys(("prismq", "pennylane"), "energy and adjoint gradient vector"),
    "sweep": {
        **dict.fromkeys(("prismq", "pennylane"), "energy vector across all parameter bindings"),
        "aer": "a Result holding all binding energies",
    },
}


def family(name: str) -> str:
    return name.partition(":")[0].partition("-")[0]


def timed_output(name: str, mode: str) -> str | None:
    """What a simulator's timed call returns in `mode`, by base family (`aer`, `quimb`, `prismq`, ...)."""
    return TIMED_OUTPUT.get(mode, {}).get(family(name))


MODE_WORDS = {
    "probs": "dense probability output",
    "counts": "shot sampling",
    "expval": "expectation values",
    "stats": "statistics-only sampling",
    "qec_sample": "QEC detector sampling",
    "qec_decode": "QEC syndrome decoding",
    "grad": "adjoint gradient evaluation",
    "sweep": "parameterized energy sweep",
}


def applicable(sim: Simulator, workload: Workload) -> str | None:
    """None when the simulator can run the workload, otherwise the reason it cannot."""
    if workload.mode not in sim.modes:
        source = "adapter" if sim.kind in ("legacy", "native") else "simulator configuration"
        return f"{source} offers no {MODE_WORDS[workload.mode]}"
    if workload.mode not in ("qec_sample", "qec_decode"):
        if has_noise(workload.text) and not sim.noise:
            return "adapter carries no noise model"
        used = gate_names(workload.text)
        faults = [f"{gate}: {why}" for gate, why in sim.gate_faults if gate in used]
        if faults:
            return "; ".join(faults)
        missing = used - sim.gates
        if missing:
            return (
                "not a Clifford circuit"
                if sim.gates == CLIFFORD
                else f"adapter carries no {', '.join(sorted(missing))}"
            )
    if (sim.density_matrix and not sim.gpu) or sim.dense:
        have = psutil.virtual_memory().total * DENSE_MEMORY_FRACTION
        if sim.density_matrix and not sim.gpu:
            need = 16 * (4**workload.num_qubits)
            if need > have:
                return f"{MEMORY_REFUSAL} 4^{workload.num_qubits} density entries needs {need / 1024**3:.3g} GiB"
        if sim.dense:
            per_amp = sim.state_bytes_per_amp + (PROBS_BYTES_PER_AMP if workload.mode == "probs" else 0)
            need = per_amp * 2**workload.num_qubits
            if need > have:
                return f"{MEMORY_REFUSAL} 2^{workload.num_qubits} amplitudes needs {need / 1024**3:.3g} GiB"
    executable = _executable(sim)
    if executable is not None and not os.path.exists(executable):
        return f"executable not built: {executable}"
    return None


def _executable(sim: Simulator) -> str | None:
    if sim.kind == "exec":
        return RUNNER_GPU if sim.gpu else RUNNER
    if sim.kind in ("legacy", "native"):
        if sim.name.startswith("quest"):
            return QUEST_GPU if sim.gpu else QUEST
        return PEERS
    return None


def _base_argv(sim: Simulator) -> list[str]:
    if sim.kind == "exec":
        return [_executable(sim)]
    if sim.kind == "python":
        return [python_executable(sim.python_env), WORKER, sim.name]
    exe = _executable(sim)
    return [exe] if sim.name.startswith("quest") else [exe, sim.name]


@dataclass
class ProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    wall_ms: float
    peak_rss_mb: float | None
    timed_out: bool


def _peak_bytes(proc: psutil.Process) -> float | None:
    try:
        info = proc.memory_info()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    peak = getattr(info, "peak_wset", None)
    return float(peak if peak is not None else info.rss)


MEMORY_METHOD = (
    "largest PeakWorkingSetSize over the child and its descendants, sampled every 20 ms and once "
    "more after exit; the counter only rises, so the last sample bounds the peak from below"
    if sys.platform == "win32"
    else "largest resident set size over the child and its descendants, sampled every 20 ms (a lower bound on the peak)"
)


def _apply_affinity(proc: psutil.Process, affinity: list[int] | None) -> None:
    if not affinity or not hasattr(proc, "cpu_affinity"):
        return
    try:
        proc.cpu_affinity(affinity)
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError, ValueError):
        pass


def run_process(
    argv: list[str],
    stdin_text: str,
    env: dict[str, str],
    timeout_s: float,
    affinity: list[int] | None = None,
) -> ProcessResult:
    """Run one child to completion, tracking the peak memory of its whole process tree.

    The tree matters on Windows, where a virtual environment's `python.exe` is a
    launcher that runs the interpreter as its own child.
    """
    start = time.perf_counter()
    child = subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    tree: dict[int, psutil.Process] = {}
    pinned: set[int] = set()
    try:
        root = psutil.Process(child.pid)
        tree[child.pid] = root
        if affinity:
            _apply_affinity(root, affinity)
            pinned.add(child.pid)
    except psutil.NoSuchProcess:
        pass
    peaks: dict[int, float] = {}
    done = threading.Event()

    def sample() -> None:
        for proc in list(tree.values()):
            value = _peak_bytes(proc)
            if value:
                peaks[proc.pid] = max(peaks.get(proc.pid, 0.0), value)
            try:
                for grandchild in proc.children(recursive=True):
                    if grandchild.pid not in tree:
                        tree[grandchild.pid] = grandchild
                    if affinity and grandchild.pid not in pinned:
                        _apply_affinity(grandchild, affinity)
                        pinned.add(grandchild.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def poll() -> None:
        while not done.is_set():
            sample()
            done.wait(0.02)

    def kill_tree() -> None:
        for proc in list(tree.values()):
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        child.kill()

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    timed_out = finished = False
    try:
        try:
            stdout, stderr = child.communicate(stdin_text, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree()
            stdout, stderr = child.communicate()
        wall_ms = (time.perf_counter() - start) * 1000.0
        finished = True
    finally:
        if not finished:
            kill_tree()
        done.set()
        poller.join()
    sample()
    peak = max(peaks.values(), default=0.0)
    return ProcessResult(child.returncode, stdout, stderr, wall_ms, peak / 1024**2 if peak else None, timed_out)


_OOM_MARKERS = (
    "out of memory",
    "bad_alloc",
    "memory allocation",
    "MemoryError",
    "insufficient memory",
    "too large",
)
_CRASH_CODES = {-11, -6, 3221225477, 3221226505, 3221225725, 3221226356}


def classify(proc: ProcessResult) -> tuple[str, str | None]:
    if proc.timed_out:
        return "timeout", None
    if proc.returncode == 0:
        return "ok", None
    lines = proc.stderr.strip().splitlines() or proc.stdout.strip().splitlines()
    tail = (lines or [""])[-1][:300]
    low = f"{proc.stderr}\n{proc.stdout}".lower()
    if proc.returncode in (3221225495,) or any(m.lower() in low for m in _OOM_MARKERS):
        return "oom", tail or f"exit {proc.returncode}"
    if proc.returncode in _CRASH_CODES or (proc.returncode or 0) < 0:
        return "crash", tail or f"exit {proc.returncode}"
    return "error", tail or f"exit {proc.returncode}"


def child_env(threads: int) -> dict[str, str]:
    env = dict(os.environ)
    for key in THREAD_ENV_KEYS:
        env[key] = str(threads)
    env["PYTHONHASHSEED"] = "0"
    return env


def _last_json(stdout: str) -> dict[str, Any]:
    lines = stdout.strip().splitlines()
    if not lines:
        raise ValueError("no output")
    return json.loads(lines[-1])


def python_executable(env_name: str = "default") -> str:
    var, default_path = PYTHON_ENVS.get(env_name, PYTHON_ENVS["default"])
    if os.environ.get(var):
        return os.environ[var]
    if default_path is not None and os.path.exists(default_path):
        return default_path
    if env_name != "default":
        return python_executable("default")
    return sys.executable


def _probe_json(argv: list[str], field: str) -> str | None:
    try:
        out = subprocess.run(argv, input="", capture_output=True, text=True, timeout=120, check=False)
        return _last_json(out.stdout).get(field)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def version(sim: Simulator) -> str | None:
    argv = (
        [python_executable(sim.python_env), WORKER, sim.name.partition(":")[0], "version"]
        if sim.kind == "python"
        else [*_base_argv(sim), "version"]
    )
    return _probe_json(argv, "version")


def native_builds() -> dict[str, str | None]:
    """Compiler and flags each native peer binary reports it was built with."""
    targets = [("quest_runner", [QUEST, "version"]), ("peers", [PEERS, "qip", "version"])]
    if os.path.exists(QUEST_GPU):
        targets.append(("quest_gpu_runner", [QUEST_GPU, "version"]))
    return {key: _probe_json(argv, "build") for key, argv in targets}


RUN_FIELDS = (
    "resolved_backend",
    "route",
    "engine",
    "exactness",
    "placement",
    "bond",
    "plan",
    "fusion_applied",
    "details",
)


def _init_obs(proc: ProcessResult, affinity: list[int] | None) -> dict[str, Any]:
    status, reason = classify(proc)
    obs: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "peak_rss_mb": proc.peak_rss_mb,
        "phases": {"process_wall_ms": proc.wall_ms},
    }
    if affinity:
        obs["affinity"] = list(affinity)
    return obs


def execute(
    sim: Simulator,
    workload: Workload,
    threads: int,
    iterations: int,
    min_iterations: int,
    budget_s: float,
    timeout_s: float,
    out_path: str | None,
    keys_path: str | None = None,
    affinity: list[int] | None = None,
) -> dict[str, Any]:
    """Run one measurement and return the observation fields it determines."""
    env = {**child_env(threads), **dict(sim.env)}
    if affinity:
        env["PRISMQ_CMP_AFFINITY"] = ",".join(str(c) for c in affinity)
    extra_kw = {"affinity": affinity} if affinity else {}
    base = _base_argv(sim)
    if sim.kind in ("exec", "native", "python"):
        cmd = "dm-exec" if sim.kind == "native" and sim.density_matrix else "exec"
        common = [
            cmd,
            "--mode",
            workload.mode,
            "--shots",
            str(workload.shots),
            "--iterations",
            str(iterations),
            "--budget-ms",
            str(budget_s * 1000.0),
            "--min-iterations",
            str(min_iterations),
        ]
        if budget_s > 0.0 and iterations >= 2:
            common += [
                "--min-window-ms",
                str(FAST_WINDOW_MS),
                "--max-iterations",
                str(max(iterations, FAST_MAX_ITERATIONS)),
            ]
        if out_path:
            common += ["--out", out_path]
        if keys_path:
            common += ["--keys", keys_path]
        if sim.kind == "exec":
            tail = ["--backend", sim.backend or "auto"]
        elif sim.kind == "python":
            tail = ["--threads", str(threads)]
        else:
            tail = []
        proc = run_process([*base, *common, *tail], workload.text, env, timeout_s, **extra_kw)
        obs = _init_obs(proc, affinity)
        if obs["status"] != "ok":
            return obs
        try:
            data = _last_json(proc.stdout)
        except ValueError as exc:
            return {**obs, "status": "error", "reason": f"unparseable runner output: {exc}"}
        for key in ("startup_ms", "import_ms", "build_ms", "first_ms", "plan_median_us"):
            if key in data:
                obs["phases"][key] = data[key]
        obs["samples_ms"] = data["times_ms"]
        obs["internal_ms"] = data.get("internal_ms") or []
        if data.get("first_internal_ms") is not None:
            obs["first_internal_ms"] = data["first_internal_ms"]
        obs["version"] = data.get("version")
        for key in RUN_FIELDS:
            if data.get(key) is not None:
                obs[key] = data[key]
        hashes = data.get("output_hashes") or []
        reseeds = data.get("reseeds_per_call", True)
        obs["reproducible"] = len(set(hashes)) == 1 if len(hashes) > 1 and reseeds else None
        return obs

    prob_cmd = "dm-probabilities" if sim.density_matrix else "probabilities"
    time_cmd = "dm-time" if sim.density_matrix else "time"
    if out_path is None:
        timed = run_process([*base, time_cmd, str(iterations)], workload.text, env, timeout_s, **extra_kw)
        obs = _init_obs(timed, affinity)
        if obs["status"] != "ok":
            return obs
        try:
            data = _last_json(timed.stdout)
        except ValueError as exc:
            return {**obs, "status": "error", "reason": f"unparseable runner output: {exc}"}
        obs["samples_ms"] = data["times_ms"]
        obs["phases"]["timed_process_wall_ms"] = timed.wall_ms
        return obs
    first = run_process([*base, prob_cmd, out_path], workload.text, env, timeout_s, **extra_kw)
    obs = _init_obs(first, affinity)
    if obs["status"] != "ok":
        return obs
    try:
        cold = _last_json(first.stdout).get("first_ms")
    except ValueError:
        cold = None
    if cold is not None:
        obs["phases"]["first_ms"] = cold
    # Use the timed cold call when reported so writing a large probability file does not starve warm samples.
    call_ms = cold if cold is not None else first.wall_ms
    affordable = int(budget_s * 1000.0 // max(call_ms, 1e-3))
    target = iterations
    if budget_s > 0.0 and iterations >= 2 and call_ms < FAST_WINDOW_MS / iterations:
        needed = int(math.ceil(FAST_WINDOW_MS / max(call_ms, 1e-3)))
        target = min(max(iterations, FAST_MAX_ITERATIONS), max(iterations, needed))
    count = max(min_iterations, min(target, affordable))
    timed = run_process([*base, time_cmd, str(count)], workload.text, env, timeout_s, **extra_kw)
    status, reason = classify(timed)
    if status != "ok":
        return {**obs, "status": status, "reason": reason}
    try:
        data = _last_json(timed.stdout)
    except ValueError as exc:
        return {**obs, "status": "error", "reason": f"unparseable runner output: {exc}"}
    obs["samples_ms"] = data["times_ms"]
    obs["phases"]["timed_process_wall_ms"] = timed.wall_ms
    obs["peak_rss_mb"] = max(filter(None, [first.peak_rss_mb, timed.peak_rss_mb]), default=None)
    return obs


def temp_output(suffix: str) -> str:
    handle, path = tempfile.mkstemp(suffix=suffix, prefix="prismq-cmp-")
    os.close(handle)
    return path
