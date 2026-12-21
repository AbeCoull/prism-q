"""Benchmark profiles: which workloads run on which simulators, at which thread counts.

Each profile is declared before it runs, repetition policy included, so a
reader can see what was asked for as well as what came back. A simulator that
cannot run a workload is still listed against it; the run records why.

`smoke` finishes in a few minutes. `reference` is the published run, sized for a
24-thread host with 32 GB of RAM. `full` adds every peer at every dense size.

A scaling ladder is a run of cells sharing one `ladder` key, ordered by register
width. Each simulator climbs it until a rung times out, is refused for memory, or
takes longer than `ceiling_s` for one call; the run records that rung as the
simulator's ceiling and skips the wider rungs for it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import runners
from . import workloads as w

FP32_DENSE = ["qsim"]
SEED_VARIANTS = (w.CIRCUIT_SEED, w.CIRCUIT_SEED + 1, w.CIRCUIT_SEED + 2)
PRISMQ_ALTERNATIVES = [
    "prismq:statevector",
    "prismq:mps-64",
    "prismq:factored",
    "prismq:sparse",
    "prismq:stabilizer",
    "prismq:factored-stabilizer",
    "prismq:tensor-network",
]
MPS_AUTO = ["prismq", "aer-mps", "aer-automatic"]
SCALING_SIMS = ["prismq", "aer-statevector", "qsim", "quest"]
PYBIND_DENSE = ["prismq", "prismq-py", "aer-statevector", "qsim"]
PYBIND_STAB = ["prismq", "prismq-py", "stim"]


@dataclass
class Cell:
    group: str
    workload: w.Workload
    simulators: list[str]
    threads: list[int] = field(default_factory=lambda: [8])
    iterations: int = 3
    min_iterations: int = 2
    budget_s: float = 10.0
    timeout_s: float = 600.0
    sim_threads: dict[str, list[int]] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)
    ladder: str | None = None
    ceiling_s: float | None = None
    profile_simulators: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.simulators = list(self.simulators)
        self.profile_simulators = list(self.simulators)

    def threads_for(self, name: str) -> list[int]:
        """Thread counts `name` runs at: 1 for a single-threaded simulator, its `sim_threads` entry, else the cell's."""
        if runners.resolve(name).single_threaded:
            return [1]
        return self.sim_threads.get(name, self.threads)


@dataclass
class Profile:
    name: str
    description: str
    cells: list[Cell]


def _dispatch_sims(wl: w.Workload) -> list[str]:
    """Every PRISM-Q backend, plus the fp64 reference a dense row validates against."""
    sims = ["prismq", *PRISMQ_ALTERNATIVES]
    return sims + ["aer-statevector"] if wl.mode == "probs" else sims


def _dense_sims(n: int, slow_limit: int, quest_limit: int) -> list[str]:
    sims = ["prismq", "aer-statevector"]
    if n <= quest_limit:
        sims.append("quest")
    if n <= slow_limit:
        sims += ["spinoza", "qip"]
    return sims + FP32_DENSE


def _thread_counts(candidates: tuple[int, ...], threads: int) -> list[int]:
    """The candidates the host has logical cores for, plus the headline count."""
    cores = os.cpu_count() or 1
    return sorted({t for t in candidates if t <= cores} | {threads})


QFT_CONTROL = "prismq:no-qft-block"


def _sim_threads(threads: int, *names: str) -> dict[str, list[int]]:
    """Pair each named simulator at 1 thread beside the headline count for single-threaded peers."""
    pair = sorted({1, threads})
    return {name: list(pair) for name in names}


def _with_one_thread(threads: int) -> dict[str, list[int]]:
    """PRISM-Q at 1 thread beside the headline count, so a single-threaded peer has a partner."""
    return _sim_threads(threads, "prismq")


def _cells(group: str, workloads: list[w.Workload], sims: list[str], threads: list[int], **policy) -> list[Cell]:
    return [Cell(group, wl, sims, threads, **policy) for wl in workloads]


TN_PEERS = ["prismq", "prismq:tensor-network", "prismq:mps-256", "quimb-tn", "aer-mps"]
DEEP_MPS_PEERS = ["prismq:mps-256", "aer-mps:256", "quimb-mps:256"]
DEEP_MPS_SHOTS = 100
# Depth 12 rows also run PRISM-Q and Aer at this many shots, which shrinks the smallest shift
# their check detects from about 0.23 to 0.07; depth 16 rows cost too much per call to repeat.
DEEP_MPS_POWER_SHOTS = 1000
SWEEP_CAPS = (2, 4, 8, 16, 32)


def _sweep_sims() -> list[str]:
    return [f"{sim}{c}" for sim in ("prismq:mps-", "aer-mps:", "quimb-mps:") for c in SWEEP_CAPS]


def _wide_cells(threads: int) -> list[Cell]:
    """Tensor network expectation values, deep MPS, the wide bond-cap sweep and high-shot stabilizer rows."""
    t = [threads]
    cells = [Cell("tn", w.expval(n, 8, 4), list(TN_PEERS), t) for n in (32, 64, 128, 256)]
    cells += [
        Cell("tn", w.tfim_plus(64, 4, "expval", observables=4), list(TN_PEERS), t),
        Cell("tn", w.grid2d(6, 6, depth=4, observables=4), list(TN_PEERS), t),
    ]
    for depth in (12, 16):
        for n in (50, 100, 200, 500, 1000):
            heavy = depth == 16 and n >= 500
            policy = {"iterations": 2 if heavy else 3, "min_iterations": 1 if heavy else 2, "timeout_s": 1800.0}
            cells.append(
                Cell(
                    "mpsdeep",
                    w.lowent(n, depth, DEEP_MPS_SHOTS),
                    list(DEEP_MPS_PEERS),
                    t,
                    **policy,
                )
            )
            if depth == 12:
                sims = [s for s in DEEP_MPS_PEERS if not s.startswith("quimb")]
                cells.append(Cell("mpsdeep", w.lowent(n, depth, DEEP_MPS_POWER_SHOTS), sims, t, **policy))
    for n in (32, 48):
        cells.append(Cell("bondsweep", w.expval(n, 8), _sweep_sims(), t, 3, 2, 10.0, 300.0))
    for n, shots in ((100, 10**6), (1000, 10**6), (10000, 10**6), (100, 10**7), (1000, 10**7)):
        cells.append(
            Cell(
                "highshot",
                w.clifford(n, shots, mode="stats"),
                ["prismq", "stim"],
                t,
                timeout_s=900.0,
                sim_threads=_with_one_thread(threads),
            )
        )
    return cells


SAMPLED_SHOTS = 10_000
ZOO_DENSE = ("hea", "qaoa", "tfim", "adder")
AER_STABILIZER_SLOW = (
    "one Aer stabilizer call on a 1,000-qubit GHZ circuit took about 14 s on the 24-thread host; the "
    "stabilizer ladder times its wider rows instead"
)
LADDER_POLICY = {"iterations": 3, "min_iterations": 1, "budget_s": 10.0, "timeout_s": 120.0, "ceiling_s": 60.0}
# Dense and MPS ladders let a rung over the 60 s budget finish up to 3x ceiling.
LONG_LADDER = {"timeout_s": 180.0}
GPU_PEERS = ["prismq:gpu", "quest-gpu", "prismq:statevector", "aer-statevector"]
DENSE_LADDER_SIMS = ["prismq:statevector", "prismq:gpu", "quest-gpu", "aer-statevector", "qsim", "quest"]
STABILIZER_LADDER_SIMS = ["prismq", "stim", "aer-stabilizer"]
MPS_LADDER_SIMS = ["prismq", "prismq:mps-64", "aer-mps", "quimb-mps:64"]
TN_LADDER_SIMS = ["prismq", "prismq:tensor-network", "quimb-tn", "aer-mps"]
FACTORED_LADDER_SIMS = ["prismq", "prismq:factored", "aer-mps"]


def _zoo_dense(runner: str, family: str, n: int) -> w.Workload:
    """One dense zoo circuit on `n` qubits; the adder takes the even width at or below `n`."""
    if family == "hea":
        return w.hea(runner, n)
    if family == "qaoa":
        return w.qaoa(n)
    if family == "tfim":
        return w.tfim(n, 10)
    return w.adder((n - 2) // 2)


def _dense_ladder(runner: str, family: str, n: int) -> w.Workload:
    if family == "rcs":
        return w.rcs(n, 10)
    if family == "qft":
        return w.qft(runner, n)
    return _zoo_dense(runner, family, n)


def ladder(key: str, workloads: list[w.Workload], sims: list[str], threads: list[int], **policy) -> list[Cell]:
    """Cells for one scaling ladder, narrowest rung first; `policy` overrides `LADDER_POLICY`."""
    merged = {**LADDER_POLICY, **policy}
    rungs = sorted(workloads, key=lambda wl: wl.num_qubits)
    return [Cell("scaling", wl, list(sims), threads, ladder=key, **merged) for wl in rungs]


def _dense_ladders(runner: str, threads: int) -> list[Cell]:
    cells: list[Cell] = []
    for family in ("rcs", "qft", "hea", "qaoa"):
        rungs = [_dense_ladder(runner, family, n) for n in (20, 22, 24, 26, 28)]
        cells += ladder(f"dense/{family}", rungs, DENSE_LADDER_SIMS, [threads], **LONG_LADDER)
    return cells


def _scaling_cells(runner: str, threads: int) -> list[Cell]:
    """Every family climbed to its ceiling on the host, the dense ladders no further than 28 qubits."""
    t = [threads]
    stab = {"sim_threads": _with_one_thread(threads)}
    wide = (100, 1000, 10_000)
    long = (100, 300, 1000, 3000)
    expval = (64, 256, 1024)
    return (
        _dense_ladders(runner, threads)
        + ladder("stabilizer/ghz", [w.ghz(n, SAMPLED_SHOTS) for n in wide], STABILIZER_LADDER_SIMS, t, **stab)
        + ladder("stabilizer/bv", [w.bv(n, SAMPLED_SHOTS) for n in wide], STABILIZER_LADDER_SIMS, t, **stab)
        + ladder(
            "stabilizer/clifford",
            [w.clifford(n, SAMPLED_SHOTS) for n in (1000, 3000, 10_000)],
            STABILIZER_LADDER_SIMS,
            t,
            **stab,
        )
        + ladder("mps/lowent", [w.lowent(n, 4, SAMPLED_SHOTS) for n in long], MPS_LADDER_SIMS, t, **LONG_LADDER)
        + ladder("mps/wstate", [w.wstate(n, SAMPLED_SHOTS) for n in long], MPS_LADDER_SIMS, t, **LONG_LADDER)
        + ladder("tn/rcs", [w.expval(n, 8, 4) for n in expval], TN_LADDER_SIMS, t)
        + ladder("tn/tfim", [w.tfim(n, 4, "expval", observables=4) for n in expval], TN_LADDER_SIMS, t)
        + ladder(
            "factored/disjoint",
            [w.disjoint(n, SAMPLED_SHOTS) for n in (100, 1000, 3000, 10_000)],
            FACTORED_LADDER_SIMS,
            t,
        )
    )


def _zoo_cells(
    runner: str, threads: int, sizes: tuple[int, ...], slow_limit: int, quest_limit: int, smoke_mode: bool = False
) -> list[Cell]:
    """The wider circuit zoo against every peer that can run it."""
    t = [threads]
    cells = [
        Cell("zoo", _zoo_dense(runner, family, n), _dense_sims(n, slow_limit, quest_limit), t)
        for family in ZOO_DENSE
        for n in sizes
    ]
    stab_sizes = (100,) if smoke_mode else (100, 1000, 10_000)
    shots = 200 if smoke_mode else SAMPLED_SHOTS
    for n in stab_sizes:
        slow = {"aer-stabilizer": AER_STABILIZER_SLOW} if n > 1000 else {}
        cells += _cells(
            "zoo",
            [w.ghz(n, shots), w.bv(n, shots)],
            STABILIZER_LADDER_SIMS,
            t,
            timeout_s=120.0,
            sim_threads=_with_one_thread(threads),
            excluded=slow,
        )
    w_sizes = (50,) if smoke_mode else (50, 100, 200)
    cells += _cells("zoo", [w.wstate(n, shots) for n in w_sizes], MPS_AUTO, t, timeout_s=300.0)
    if smoke_mode:
        cells += _cells("zoo", [w.qaoa_complete(12), w.xy_qaoa(10)], ["prismq", "aer-statevector", "qsim"], t)
    else:
        cells += _cells(
            "zoo",
            [w.qaoa_complete(20), w.xy_qaoa(16), w.xy_qaoa(20)],
            ["prismq", "aer-statevector", "qsim"],
            t,
        )
        cells.append(Cell("zoo", w.qaoa_complete(40, mode="counts", shots=shots), MPS_AUTO, t, timeout_s=300.0))
    return cells


def _gpu_cells(runner: str, threads: int, sizes: tuple[int, ...], qv_sizes: tuple[int, ...]) -> list[Cell]:
    """Same-GPU fp64 statevector comparisons beside the CPU statevector and fp64 reference."""
    wls = [
        wl
        for n in sizes
        for wl in (
            w.rcs(n, 10),
            w.rcs(n, 20),
            w.qft(runner, n),
            *(_zoo_dense(runner, f, n) for f in ("hea", "qaoa", "tfim")),
        )
    ] + [w.exported(runner, "qv", n) for n in qv_sizes]
    real_wls = [w.real_hea(n) for n in sizes]
    return _cells("gpu", wls, GPU_PEERS, [threads]) + _cells(
        "gpu", real_wls, ["prismq:auto-gpu", *GPU_PEERS], [threads]
    )


def _midcircuit_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """Dynamic circuits with mid-circuit measurement, classical feed-forward and reset."""
    t = [threads]
    mid = ["prismq", "aer-statevector"]
    if smoke_mode:
        non_cliff = [w.midcircuit(12, 500)]
        cliff = [w.midcircuit_clifford(18, 500)]
    else:
        non_cliff = [w.midcircuit(12, SAMPLED_SHOTS), w.midcircuit(12, 100_000), w.midcircuit(18, SAMPLED_SHOTS)]
        cliff = [w.midcircuit_clifford(n, SAMPLED_SHOTS) for n in (18, 60, 150)]
    return _cells("midcircuit", non_cliff, mid, t, timeout_s=300.0) + _cells(
        "midcircuit", cliff, STABILIZER_LADDER_SIMS, t, timeout_s=300.0, sim_threads=_with_one_thread(threads)
    )


def _pybind_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """PRISM-Q Python wheel beside native PRISM-Q and Python-hosted peers."""
    t = [threads]
    py_stab = _sim_threads(threads, "prismq", "prismq-py")
    if smoke_mode:
        return [
            Cell("pybind", w.rcs(12, 10), PYBIND_DENSE, t),
            Cell("pybind", w.sampling(12, 1000), PYBIND_DENSE, t),
            Cell("pybind", w.clifford(100, 200), PYBIND_STAB, t, sim_threads=py_stab),
            Cell("pybind", w.expval(32, 4, 4), ["prismq", "prismq-py", "aer-mps"], t),
        ]
    dense_wls = [w.rcs(n, 10) for n in (16, 20, 24)] + [w.sampling(20, s) for s in (1000, 100_000, 1_000_000)]
    stab_wls = [w.clifford(n, SAMPLED_SHOTS) for n in (100, 1000)]
    return (
        _cells("pybind", dense_wls, PYBIND_DENSE, t)
        + _cells("pybind", stab_wls, PYBIND_STAB, t, sim_threads=py_stab)
        + [
            Cell("pybind", w.lowent(100, 4, SAMPLED_SHOTS), ["prismq", "prismq-py", "aer-mps"], t, timeout_s=300.0),
            Cell("pybind", w.expval(64, 8, 4), ["prismq", "prismq-py", "quimb-tn", "aer-mps"], t),
        ]
    )


DM_CPU_PEERS = ["prismq:density-matrix", "aer-density-matrix"]
DM_GPU_PEERS = ["prismq:density-matrix", "prismq:dm-gpu", "aer-density-matrix", "quest-dm-gpu"]
NOISY_TRAJ_PEERS = ["prismq", "aer-statevector", "aer-mps"]
QEC_DECODE_PEERS = ["prismq:mwpm", "prismq:uf", "pymatching"]
GRAD_PEERS = ["prismq", "prismq-py"]
SWEEP_PEERS = ["prismq", "prismq-py", "aer-statevector"]


def _qec_sample_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """QEC circuit-level detector and observable sampling against Stim."""
    if smoke_mode:
        wls = [w.qec_surface(3, 3, 0.005, shots=2_000), w.qec_rep(5, 5, 0.005, shots=2_000)]
    else:
        wls = (
            [w.qec_surface(d, d, p, shots=100_000) for d in (5, 9, 13) for p in (0.001, 0.005)]
            + [w.qec_surface(9, 9, 0.005, shots=1_000_000), w.qec_surface(25, 25, 0.005, shots=100_000)]
            + [w.qec_rep(d, 25, 0.005, shots=s) for d, s in ((15, 100_000), (25, 100_000), (15, 1_000_000))]
        )
    return _cells("qec_sample", wls, ["prismq", "stim"], [threads], sim_threads=_with_one_thread(threads))


def _qec_decode_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """QEC syndrome decoding (PRISM-Q MWPM and Union-Find against PyMatching)."""
    if smoke_mode:
        wls = [w.decode_surface(3, 3, 0.005, shots=500), w.decode_rep(5, 5, 0.005, shots=500)]
    else:
        wls = (
            [w.decode_surface(d, d, p, shots=10_000) for d in (5, 9, 13) for p in (0.001, 0.005)]
            + [w.decode_surface(9, 9, 0.005, shots=100_000)]
            + [w.decode_rep(d, 25, 0.005, shots=10_000) for d in (15, 25)]
        )
    return _cells(
        "qec_decode", wls, QEC_DECODE_PEERS, [threads], sim_threads=_sim_threads(threads, "prismq:mwpm", "prismq:uf")
    )


def _dm_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """Exact density-matrix simulation across CPU and GPU peers."""
    t = [threads]
    if smoke_mode:
        return _cells(
            "dm", [w.noisy_rcs(6, 3, channel="depol"), w.noisy_hea(6, 2, channel="amp_damp")], DM_CPU_PEERS, t
        )
    cells: list[Cell] = []
    for channel in ("depol", "amp_damp"):
        for n in (8, 10, 12):
            sims = DM_GPU_PEERS if n >= 10 else DM_CPU_PEERS
            cells += _cells("dm", [w.noisy_rcs(n, 4, channel=channel), w.noisy_hea(n, 3, channel=channel)], sims, t)
    return cells + _cells("dm", [w.noisy_rcs(n, 4, channel="depol") for n in (13, 14, 15)], DM_GPU_PEERS, t)


def _noisy_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """Noisy trajectories and wide noisy 1D expectation values (MPO vs exact DM)."""
    t = [threads]
    mpo_ref = ["prismq:mpo-64", "prismq:density-matrix", "aer-density-matrix"]
    if smoke_mode:
        return _cells(
            "noisy",
            [w.noisy_hea(10, 2, channel=c, mode="counts", shots=500) for c in ("depol", "amp_damp")],
            NOISY_TRAJ_PEERS,
            t,
        ) + [
            Cell("mpo", w.noisy_tfim(8, 3, channel="depol", mode="expval", observables=4), mpo_ref, t),
            Cell("mpo", w.noisy_tfim(16, 3, channel="depol", mode="expval", observables=4), ["prismq:mpo-64"], t),
        ]
    traj = [
        w.noisy_hea(n, 3, channel=c, mode="counts", shots=SAMPLED_SHOTS)
        for c in ("depol", "amp_damp")
        for n in (12, 16, 20)
    ]
    mpo_small = [
        w.noisy_tfim(n, 4, channel=c, mode="expval", observables=4) for c in ("depol", "amp_damp") for n in (10, 12)
    ]
    mpo_wide = [w.noisy_tfim(n, 4, channel="depol", mode="expval", observables=4) for n in (20, 40)]
    return (
        _cells("noisy", traj, NOISY_TRAJ_PEERS, t, timeout_s=300.0)
        + _cells("mpo", mpo_small, mpo_ref, t)
        + _cells("mpo", mpo_wide, ["prismq:mpo-64"], t)
    )


def _grad_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """Exact adjoint gradients of parameterized HEA against PennyLane Lightning."""
    t = [threads]
    real_grad_peers = ["prismq:auto-gpu", *GRAD_PEERS]
    if smoke_mode:
        return _cells("grad", [w.var_hea(8, 2, h, mode="grad") for h in ("tfim", "heisenberg")], GRAD_PEERS, t) + [
            Cell("grad", w.real_hea(8, 2, mode="grad", hamiltonian="tfim"), real_grad_peers, t)
        ]
    small = [
        w.var_hea(n, layers, h, mode="grad") for h in ("tfim", "heisenberg") for n in (12, 16, 20) for layers in (2, 5)
    ]
    large = [w.var_hea(24, 2, h, mode="grad") for h in ("tfim", "heisenberg")]
    real_grad = [w.real_hea(n, 2, mode="grad", hamiltonian="tfim") for n in (20, 22)]
    return (
        _cells("grad", small, GRAD_PEERS, t)
        + _cells("grad", large, GRAD_PEERS, t, timeout_s=900.0)
        + _cells("grad", real_grad, real_grad_peers, t)
    )


def _sweep_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """20-point variational parameter sweeps using PreparedCircuit against PennyLane and Aer."""
    t = [threads]
    if smoke_mode:
        return [Cell("sweep", w.var_hea(8, 2, "tfim", mode="sweep", points=10), SWEEP_PEERS, t)]
    wls = [w.var_hea(n, 2, h, mode="sweep", points=20) for h in ("tfim", "heisenberg") for n in (12, 16, 20)]
    return _cells("sweep", wls, SWEEP_PEERS, t)


CLIFFORD_T_SHOTS = 1_000


def _clifford_t_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """Near-Clifford circuits with interleaved T/Tdg gates against Aer extended_stabilizer."""
    t = [threads]
    if smoke_mode:
        return [
            Cell(
                "clifford_t",
                w.clifford_t(12, 4, mode="counts", shots=500),
                ["prismq", "aer-extended-stabilizer", "aer-statevector"],
                t,
            ),
            Cell("clifford_t", w.clifford_t(16, 4, mode="expval", observables=4), ["prismq", "aer-statevector"], t),
        ]
    counts: list[Cell] = []
    for tc, widths in ((4, (20, 24, 32, 48)), (8, (20, 24, 32, 48)), (12, (20, 24, 32, 48)), (16, (32, 48))):
        for n in widths:
            sims = (
                ["prismq", "aer-extended-stabilizer", "aer-statevector"]
                if n <= 24
                else ["prismq", "aer-extended-stabilizer"]
            )
            counts.append(
                Cell(
                    "clifford_t",
                    w.clifford_t(n, tc, mode="counts", shots=CLIFFORD_T_SHOTS),
                    sims,
                    t,
                    ladder=f"clifford_t/t{tc}",
                    **LADDER_POLICY,
                )
            )
    return (
        counts
        + _cells(
            "clifford_t",
            [w.clifford_t(n, 8, mode="expval", observables=4) for n in (20, 24)],
            ["prismq", "aer-statevector"],
            t,
        )
        + _cells(
            "clifford_t",
            [w.clifford_t(n, tc, mode="expval", observables=4) for n in (32, 48) for tc in (8, 16)],
            ["prismq", "aer-mps"],
            t,
        )
    )


def _sparse_cells(threads: int, smoke_mode: bool = False) -> list[Cell]:
    """Non-local sparse circuits where support stays small while 1D MPS and dense statevector saturate."""
    t = [threads]
    if smoke_mode:
        wls = [w.sparse_ghz_t(20, branches=4, shots=500), w.sparse_walk(20, k=8, shots=500)]
        return _cells("sparse", wls, ["prismq", "prismq:sparse", "aer-statevector", "aer-mps"], t)
    dense_sims = ["prismq", "prismq:sparse", "aer-statevector", "aer-mps"]
    wide_sims = ["prismq", "prismq:sparse", "aer-mps", "aer-automatic"]
    ghz_t = [
        Cell("sparse", w.sparse_ghz_t(20, branches=4, shots=SAMPLED_SHOTS), dense_sims, t, timeout_s=300.0)
    ] + _cells(
        "sparse",
        [w.sparse_ghz_t(n, branches=4, shots=SAMPLED_SHOTS) for n in (30, 50, 100)],
        wide_sims,
        t,
        timeout_s=300.0,
    )
    walk_k10 = [
        Cell(
            "sparse",
            w.sparse_walk(n, k=10, shots=SAMPLED_SHOTS),
            dense_sims if n == 20 else wide_sims,
            t,
            ladder="sparse/walk-k10",
            **LADDER_POLICY,
        )
        for n in (20, 30, 50, 80)
    ]
    walk_k12 = [Cell("sparse", w.sparse_walk(50, k=12, shots=SAMPLED_SHOTS), wide_sims, t, timeout_s=120.0)]
    return ghz_t + walk_k10 + walk_k12


_FEATURE_BUILDERS = (
    _midcircuit_cells,
    _pybind_cells,
    _qec_sample_cells,
    _qec_decode_cells,
    _dm_cells,
    _noisy_cells,
    _grad_cells,
    _sweep_cells,
    _clifford_t_cells,
    _sparse_cells,
)


def _dense_headline(
    runner: str, threads: int, slow_limit: int, quest_limit: int, qv_sizes: tuple[int, ...], timeout_s: float
) -> list[Cell]:
    t = [threads]
    cells: list[Cell] = []
    for n in (20, 24, 26, 28):
        sims = _dense_sims(n, slow_limit, quest_limit)
        cells += _cells("headline", [w.rcs(n, 10), w.rcs(n, 20)], sims, t, timeout_s=timeout_s)
        cells.append(Cell("headline", w.qft(runner, n), sims + [QFT_CONTROL], t, timeout_s=timeout_s))
    qv_limit = max(qv_sizes)
    for n in qv_sizes:
        cells.append(
            Cell(
                "headline",
                w.exported(runner, "qv", n),
                _dense_sims(n, qv_limit, qv_limit),
                t,
                timeout_s=timeout_s if timeout_s > 600.0 else 600.0,
            )
        )
    return cells


def smoke(runner: str, threads: int) -> Profile:
    t = [threads]
    cells = [
        Cell("headline", w.rcs(12, 10), _dense_sims(12, 12, 12), t),
        Cell("headline", w.qft(runner, 12), _dense_sims(12, 12, 12) + [QFT_CONTROL], t),
        Cell("headline", w.exported(runner, "qv", 12), _dense_sims(12, 12, 12), t),
        Cell("headline", w.clifford(100, 200), ["prismq", "stim"], t, sim_threads=_with_one_thread(threads)),
        Cell("headline", w.lowent(50, 4, 200), MPS_AUTO, t),
        Cell("headline", w.disjoint(40, 200), [*MPS_AUTO, "aer-statevector"], t),
        Cell("headline", w.sampling(12, 1000), ["prismq", "aer-statevector", "qsim"], t),
        Cell("threads", w.rcs(16, 10), SCALING_SIMS, [1, threads]),
        Cell("dispatch", w.rcs(12, 10), _dispatch_sims(w.rcs(12, 10)), t),
        Cell(
            "accuracy",
            w.rcs(12, 10),
            ["aer-statevector", "prismq:mps-4", "prismq:mps-64", "aer-mps:4", "aer-mps:64"],
            t,
        ),
        Cell("tn", w.expval(32, 4, 4), TN_PEERS, t),
        Cell("mpsdeep", w.lowent(16, 12, 100), DEEP_MPS_PEERS, t),
        Cell("bondsweep", w.expval(16, 6), ["prismq:mps-4", "aer-mps:4", "quimb-mps:4"], t),
        Cell(
            "highshot",
            w.clifford(100, 10_000, mode="stats"),
            ["prismq", "stim"],
            t,
            sim_threads=_with_one_thread(threads),
        ),
        Cell("tn", w.tfim(32, 4, "expval", observables=4), TN_PEERS, t),
        Cell("tn", w.tfim_plus(16, 4, "expval", observables=4), TN_PEERS, t),
        Cell("tn", w.grid2d(4, 4, depth=4, observables=4), TN_PEERS, t),
    ]
    for builder in _FEATURE_BUILDERS:
        cells += builder(threads, smoke_mode=True)
    cells += _gpu_cells(runner, threads, (14,), (14,))
    cells += _zoo_cells(runner, threads, (12,), 12, 12, smoke_mode=True)
    cells += ladder("dense/rcs", [w.rcs(n, 10) for n in (14, 16, 18)], DENSE_LADDER_SIMS, t)
    cells += ladder(
        "stabilizer/ghz",
        [w.ghz(n, 200) for n in (100, 1000)],
        STABILIZER_LADDER_SIMS,
        t,
        sim_threads=_with_one_thread(threads),
    )
    cells += ladder("mps/wstate", [w.wstate(n, 200) for n in (50, 200)], MPS_LADDER_SIMS, t)
    cells += ladder("tn/tfim", [w.tfim(n, 4, "expval", observables=4) for n in (32, 64)], TN_LADDER_SIMS, t)
    for cell in cells:
        cell.iterations, cell.min_iterations, cell.budget_s, cell.timeout_s = 3, 2, 5.0, 120.0
        if cell.ladder:
            cell.ceiling_s = 10.0
    return Profile("smoke", "every family at a small size, every adapter, a few seconds per row", cells)


def reference(runner: str, threads: int) -> Profile:
    t = [threads]
    cells = _dense_headline(runner, threads, 24, 28, (16, 20, 24), 1200.0)
    for n in (100, 1000, 10000):
        cells.append(
            Cell(
                "headline",
                w.clifford(n, SAMPLED_SHOTS),
                ["prismq", "stim"],
                t,
                timeout_s=120.0 if n > 1000 else 300.0,
                sim_threads=_with_one_thread(threads),
            )
        )
    mps_wls = (
        [w.lowent(n, d, SAMPLED_SHOTS) for n in (50, 100, 200) for d in (4, 8)]
        + [w.disjoint(n, SAMPLED_SHOTS) for n in (40, 100, 200)]
        + [w.disjoint(40, SAMPLED_SHOTS, layout="strided")]
    )
    cells += _cells("headline", mps_wls, MPS_AUTO, t, timeout_s=300.0)

    shot_sims = ["prismq", "aer-statevector", "qsim"]
    shot_wls = (
        [w.sampling(20, s) for s in (1, 1000, 100_000, 1_000_000)]
        + [w.sampling(n, s) for n in (16, 24) for s in (1, 1_000_000)]
        + [w.sampling(20, 1_000_000, measured="half")]
    )
    cells += _cells("sampling", shot_wls, shot_sims, t)
    for builder in _FEATURE_BUILDERS:
        cells += builder(threads)
    cells += _gpu_cells(runner, threads, (20, 24, 26, 28), (20, 24))
    cells += _cells(
        "threads",
        [w.rcs(24, 10), w.qft(runner, 24), w.exported(runner, "qv", 22), w.qaoa(24)],
        SCALING_SIMS,
        _thread_counts((1, 4, 12), threads),
    )
    cells += _zoo_cells(runner, threads, (20, 24, 26), 24, 28)
    for wl in (
        w.rcs(20, 10),
        w.qft(runner, 20),
        w.clifford(1000, 1000),
        w.lowent(100, 4, 1000),
        w.disjoint(100, 1000),
        w.sampling(20, 100_000),
        w.midcircuit(12, 1000),
        w.qaoa(20),
        w.ghz(1000, 1000),
    ):
        cells.append(Cell("dispatch", wl, _dispatch_sims(wl), t, budget_s=10.0, timeout_s=180.0))
    bonds = (2, 4, 8, 16, 32)
    acc = (
        ["aer-statevector", "prismq:statevector"] + [f"prismq:mps-{b}" for b in bonds] + [f"aer-mps:{b}" for b in bonds]
    )
    cells.append(Cell("accuracy", w.rcs(20, 10), acc, t))
    seed_wls = [wl for seed in SEED_VARIANTS[1:] for wl in (w.rcs(20, 10, seed), w.exported(runner, "qv", 20, seed))]
    cells += _cells("seeds", seed_wls, ["prismq", "aer-statevector", "qsim"], t)
    cells += _wide_cells(threads)
    cells += _cells("tn", [w.tfim(n, 4, "expval", observables=4) for n in (32, 64, 128, 256)], TN_PEERS, t)
    cells += _scaling_cells(runner, threads)
    return Profile(
        "reference",
        "the published run: every family against every peer that can run it, then each family scaled to its ceiling",
        cells,
    )


def full(runner: str, threads: int) -> Profile:
    """The reference profile with its dense headline rows widened to every simulator and size."""
    dense = _dense_headline(runner, threads, 28, 28, (16, 20, 24, 26), 3600.0)
    widened = {c.workload.workload_id for c in dense}
    base = reference(runner, threads)
    cells = dense + [
        c
        for c in base.cells
        if c.group != "threads" and not (c.group == "headline" and c.workload.workload_id in widened)
    ]
    cells += _cells(
        "threads",
        [w.rcs(26, 10), w.rcs(28, 10), w.qft(runner, 28), w.exported(runner, "qv", 24)],
        SCALING_SIMS,
        _thread_counts((1, 2, 4, 6, 8, 12, 16, 20), threads),
    )
    return Profile("full", "the reference run with every peer at every dense size and more thread counts", cells)


def gpu(runner: str, threads: int) -> Profile:
    """Same-GPU fp64 comparisons and dense scaling ladders."""
    cells = _gpu_cells(runner, threads, (20, 24, 26, 28), (20, 24)) + _dense_ladders(runner, threads)
    return Profile("gpu", "GPU statevector peers on CUDA beside CPU references and dense ladders", cells)


def qec(_runner: str, threads: int) -> Profile:
    """QEC circuit-level detector sampling against Stim and syndrome decoding against PyMatching."""
    cells = _qec_sample_cells(threads) + _qec_decode_cells(threads)
    return Profile("qec", "QEC detector sampling against Stim and syndrome decoding against PyMatching", cells)


def noisy(_runner: str, threads: int) -> Profile:
    """Exact density-matrix simulation, noisy trajectories, and wide noisy MPO expectation values."""
    cells = _dm_cells(threads) + _noisy_cells(threads)
    return Profile("noisy", "density matrix, noisy trajectories, and wide noisy MPO expectation values", cells)


def variational(_runner: str, threads: int) -> Profile:
    """Adjoint gradients and 20-point variational parameter sweeps against PennyLane Lightning and Aer."""
    cells = _grad_cells(threads) + _sweep_cells(threads)
    return Profile("variational", "adjoint gradients and 20-point variational energy sweeps", cells)


def clifford_t(_runner: str, threads: int) -> Profile:
    """Near-Clifford circuits with interleaved T/Tdg gates against Aer extended_stabilizer."""
    return Profile("clifford_t", "near-Clifford circuits with T/Tdg gates", _clifford_t_cells(threads))


def sparse(_runner: str, threads: int) -> Profile:
    """Non-local sparse circuits where support stays bounded while dense and 1D MPS saturate."""
    return Profile("sparse", "non-local sparse statevector circuits", _sparse_cells(threads))


PROFILES = {
    "smoke": smoke,
    "reference": reference,
    "full": full,
    "gpu": gpu,
    "qec": qec,
    "noisy": noisy,
    "variational": variational,
    "clifford_t": clifford_t,
    "sparse": sparse,
}
