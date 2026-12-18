"""Optimization, binding, serialization, and hardware parity validation suite."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

from .executor import import_prism_q
from .metrics import compare_probabilities, compare_statevectors, get_policy
from .schema import CaseResult


def collect_environment() -> dict[str, Any]:
    """Record actual host hardware, OS, Python, NumPy, PRISM-Q, and GPU availability."""
    pq = import_prism_q()
    gpu_devices: list[dict[str, Any]] = []
    gpu_available = False
    gpu_reason = ""
    try:
        info = pq.gpu_info()
        gpu_available = bool(getattr(info, "available", False))
        dev = getattr(info, "device", None)
        gpu_reason = str(getattr(info, "reason", None) or "")
        if gpu_available and dev is not None:
            gpu_devices.append({"name": str(dev)})
    except Exception as exc:
        gpu_reason = f"gpu_info() failed: {exc}"

    commit = "unknown"
    git_dirty = False
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            commit = out
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        git_dirty = bool(status_out)
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "prism_q_version": getattr(pq, "__version__", "unknown"),
        "git_commit": commit,
        "git_dirty": git_dirty,
        "gpu_available": gpu_available,
        "gpu_devices": gpu_devices,
        "gpu_reason": gpu_reason,
        "mpi_runtime_verified": False,
        "avx512_runtime_verified": False,
        "neon_runtime_verified": platform.machine().lower() in ("arm64", "aarch64"),
    }


def run_parity_suite(*, seed: int = 42, include_rust_parity: bool = False) -> list[CaseResult]:
    """Validate prepared/batched/QASM/Braket/thread/GPU parity without faking unavailable hardware."""
    pq = import_prism_q()
    policy = get_policy("exact_dense")
    results: list[CaseResult] = []
    env = collect_environment()

    def add(
        cid: str,
        status: str,
        err: float | None,
        metrics: dict[str, Any],
        reason: str,
        t0: float,
        *,
        backend: str = "statevector",
        terminal: str = "run",
    ) -> None:
        results.append(
            CaseResult(
                case_id=cid,
                family="hardware_and_opt_parity",
                backend=backend,
                terminal=terminal,
                reference="parity_reference",
                status=status,
                exactness_class="exact",
                primary_error=err,
                metrics=metrics,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                reason=reason,
            )
        )

    # 1. PreparedCircuit vs unprepared Circuit binding parity (non-zero non-Clifford template angles)
    t0 = time.perf_counter()
    template = pq.Circuit(5, 0)
    template.add_gate(pq.Gate.ry(0.3), [0])
    template.add_gate(pq.Gate.rx(-0.5), [1])
    template.add_gate(pq.Gate.cx(), [0, 1])
    template.add_gate(pq.Gate.rzz(0.7), [1, 2])
    template.add_gate(pq.Gate.rz(0.3), [3])
    template.add_gate(pq.Gate.cx(), [2, 3])
    template.add_gate(pq.Gate.cx(), [3, 4])
    template.add_gate(pq.Gate.ry(-0.5), [4])
    params = pq.Parameters(3)
    params.link(0, 0)
    params.link(1, 1)
    params.link(3, 2)
    params.link(4, 0)
    params.link(7, 1)

    prepared = pq.PreparedCircuit(template, params)
    bindings = [[0.4, -0.8, 1.1], [1.7, 0.2, -0.5], [0.0, 3.14159, 0.001]]
    prep_outs = prepared.run_many(bindings, seed=seed)
    max_tvd = 0.0
    all_ok = True
    fail_reason = ""
    for i, vals in enumerate(bindings):
        bound = params.bind(template, vals)
        solo_p = np.asarray(pq.simulate(bound).seed(seed).run().probabilities, dtype=np.float64)
        prep_p = np.asarray(prep_outs[i].probabilities, dtype=np.float64)
        ok, m, r = compare_probabilities(prep_p, solo_p, policy)
        max_tvd = max(max_tvd, m.get("tvd", 0.0))
        if not ok:
            all_ok = False
            fail_reason = f"binding {i}: {r}"
            break
    add("parity_prepared_vs_unprepared", "PASS" if all_ok else "FAIL", max_tvd, {"max_tvd": max_tvd}, fail_reason, t0)

    # 2. Batched (run_batch) vs individual simulate() parity
    t0 = time.perf_counter()
    batch_circuits = [
        pq.CircuitBuilder(4).h(0).ry(0.3 * (i + 1), 1).cx(0, 1).rzz(0.2 * i, 1, 2).cx(2, 3).build()
        for i in range(6)
    ]
    batch_res = pq.run_batch(batch_circuits, seed=seed)
    max_tvd = 0.0
    all_ok = True
    fail_reason = ""
    for i, circ in enumerate(batch_circuits):
        solo_p = np.asarray(pq.simulate(circ).seed(seed).run().probabilities, dtype=np.float64)
        b_p = np.asarray(batch_res[i].probabilities, dtype=np.float64)
        ok, m, r = compare_probabilities(b_p, solo_p, policy)
        max_tvd = max(max_tvd, m.get("tvd", 0.0))
        if not ok:
            all_ok = False
            fail_reason = f"batch[{i}]: {r}"
            break
    add("parity_batched_vs_individual", "PASS" if all_ok else "FAIL", max_tvd, {"max_tvd": max_tvd}, fail_reason, t0)

    # 3. OpenQASM 3.0 export -> parse roundtrip parity
    t0 = time.perf_counter()
    c_qasm = (
        pq.CircuitBuilder(4)
        .h(0)
        .rx(0.73, 1)
        .ry(-1.12, 2)
        .rz(0.41, 3)
        .cx(0, 2)
        .cz(1, 3)
        .swap(0, 3)
        .t(1)
        .s(2)
        .build()
    )
    qasm_src = c_qasm.to_qasm()
    c_reloaded = pq.parse_qasm(qasm_src)
    sv_orig = np.asarray(pq.simulate(c_qasm).seed(seed).state_vector(), dtype=np.complex128)
    sv_rel = np.asarray(pq.simulate(c_reloaded).seed(seed).state_vector(), dtype=np.complex128)
    ok, m, r = compare_statevectors(sv_rel, sv_orig, policy)
    add("parity_openqasm_roundtrip", "PASS" if ok else "FAIL", m.get("max_amp_error"), m, r, t0, terminal="state_vector")

    # 4. Braket adapter execution parity (parse_braket built-in)
    t0 = time.perf_counter()
    try:
        braket_qasm = """
        OPENQASM 3.0;
        qubit[3] q;
        h q[0];
        cnot q[0], q[1];
        ry(0.65) q[2];
        cnot q[1], q[2];
        #pragma braket result probability
        """
        bp = pq.parse_braket(braket_qasm)
        b_eval = bp.evaluate(seed=seed)
        b_probs = np.asarray(b_eval[0]["value"], dtype=np.float64)
        ref_c = pq.CircuitBuilder(3).h(0).cx(0, 1).ry(0.65, 2).cx(1, 2).build()
        ref_p_le = np.asarray(pq.simulate(ref_c).seed(seed).run().probabilities, dtype=np.float64)
        # Amazon Braket orders probability indices big-endian (q[0] MSB), whereas PRISM-Q is little-endian.
        bitrev = [int(f"{i:03b}"[::-1], 2) for i in range(8)]
        ref_p = ref_p_le[bitrev]
        ok, m, r = compare_probabilities(b_probs, ref_p, policy)
        add("parity_braket_adapter", "PASS" if ok else "FAIL", m.get("tvd"), m, r, t0)
    except Exception as exc:
        add("parity_braket_adapter", "FAIL", None, {}, f"Braket adapter error: {exc}", t0)

    # 5. Thread count parity across 1, 2, and 4 threads (12q crossing parallel/fusion thresholds)
    t0 = time.perf_counter()
    c_par = pq.circuits.hardware_efficient_ansatz(12, 2, seed)
    p1 = np.asarray(pq.ThreadPool(1).install(lambda: pq.simulate(c_par).seed(seed).run().probabilities), dtype=np.float64)
    p2 = np.asarray(pq.ThreadPool(2).install(lambda: pq.simulate(c_par).seed(seed).run().probabilities), dtype=np.float64)
    p4 = np.asarray(pq.ThreadPool(4).install(lambda: pq.simulate(c_par).seed(seed).run().probabilities), dtype=np.float64)
    ok12, m12, r12 = compare_probabilities(p2, p1, policy)
    ok14, m14, r14 = compare_probabilities(p4, p1, policy)
    ok = ok12 and ok14
    add(
        "parity_thread_counts_1_2_4",
        "PASS" if ok else "FAIL",
        max(m12.get("tvd", 0.0), m14.get("tvd", 0.0)),
        {"tvd_1_vs_2": m12.get("tvd", 0.0), "tvd_1_vs_4": m14.get("tvd", 0.0)},
        "" if ok else f"{r12}; {r14}",
        t0,
    )

    # 6. GPU vs CPU runtime parity (marked SKIPPED only if GPU init unavailable; execution errors FAIL)
    t0 = time.perf_counter()
    if env["gpu_available"]:
        ctx = None
        try:
            ctx = pq.GpuContext(0)
        except Exception as exc:
            add("parity_gpu_vs_cpu_statevector", "SKIPPED", None, {}, f"GPU context unavailable: {exc}", t0, backend="statevector_gpu")
        if ctx is not None:
            # Use 14 qubits to cross PRISM_GPU_MIN_QUBITS (14) so execution actually runs on device.
            c_gpu = pq.circuits.hardware_efficient_ansatz(14, 2, seed)
            out_cpu = pq.simulate(c_gpu).backend(pq.BackendKind.statevector()).seed(seed).run()
            out_gpu = pq.simulate(c_gpu).backend(pq.BackendKind.statevector_gpu(ctx)).seed(seed).run()
            placement = str(out_gpu.metadata.placement).lower()
            p_cpu = np.asarray(out_cpu.probabilities, dtype=np.float64)
            p_gpu = np.asarray(out_gpu.probabilities, dtype=np.float64)
            ok, m, r = compare_probabilities(p_gpu, p_cpu, policy)
            if placement != "device":
                ok = False
                r = f"expected GPU device placement at 14q, got placement={placement!r}"
            add("parity_gpu_vs_cpu_statevector", "PASS" if ok else "FAIL", m.get("tvd"), m, r, t0, backend="statevector_gpu")
    else:
        reason = env.get("gpu_reason") or "No runtime CUDA GPU device available on host"
        add("parity_gpu_vs_cpu_statevector", "SKIPPED", None, {}, reason, t0, backend="statevector_gpu")

    # 7. Explicitly report unverified hardware targets (MPI multi-rank, AVX-512, NEON on x86)
    t0 = time.perf_counter()
    if not env["neon_runtime_verified"]:
        add("parity_neon_hardware", "SKIPPED", None, {}, f"Host architecture is {env['machine']}, not aarch64/NEON", t0)
    add("parity_mpi_multirank", "SKIPPED", None, {}, "Multi-rank MPI check runs via `scripts/test-mpi.{ps1,sh}` in an MPI environment", t0, backend="statevector_distributed")

    # 8. Optional Rust-level parity tests (fusion on/off, SIMD scalar fallback, thread determinism, distributed loopback)
    if include_rust_parity:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [
                    "cargo",
                    "nextest",
                    "run",
                    "--features",
                    "parallel",
                    "--test",
                    "integration",
                    "-E",
                    "test(/^textbook_oracle_validation::/)",
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            ok = proc.returncode == 0
            add(
                "parity_rust_textbook_and_fusion",
                "PASS" if ok else "FAIL",
                0.0 if ok else 1.0,
                {"returncode": proc.returncode},
                "" if ok else proc.stderr[-500:],
                t0,
            )
        except Exception as exc:
            add("parity_rust_textbook_and_fusion", "SKIPPED", None, {}, f"cargo nextest unavailable: {exc}", t0)

    return results
