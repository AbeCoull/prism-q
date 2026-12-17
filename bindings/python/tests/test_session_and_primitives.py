"""End-to-end Python tests for arbitrary-width unitaries, arbitrary-width Kraus
channels, native projection/measurement/reset, persistent sessions, and
checkpointing/branching.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import prism_q as pq


def _random_unitary(num_qubits: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dim = 1 << num_qubits
    z = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = diag / np.abs(diag)
    return (q * phases).astype(np.complex128)


def _random_cptp_kraus(num_qubits: int, num_ops: int, seed: int) -> list[np.ndarray]:
    extra = int(math.log2(num_ops))
    assert (1 << extra) == num_ops
    big_u = _random_unitary(num_qubits + extra, seed)
    dim = 1 << num_qubits
    return [big_u[m * dim : (m + 1) * dim, :dim].copy() for m in range(num_ops)]


def _ref_apply_unitary_sv(state: np.ndarray, targets: list[int], mat: np.ndarray) -> np.ndarray:
    n = int(math.log2(state.size))
    k = len(targets)
    # State index has q[0] as LSB; reshape in big-endian bit order [q_{n-1}, ..., q_0].
    tensor = state.reshape([2] * n)
    axes = [n - 1 - t for t in targets]
    other = [ax for ax in range(n) if ax not in axes]
    perm = axes + other
    inv_perm = np.argsort(perm)
    moved = np.transpose(tensor, perm).reshape(1 << k, -1)
    updated = (mat @ moved).reshape([2] * n)
    return np.transpose(updated, inv_perm).reshape(-1)


def _ref_apply_kraus_dm(
    rho: np.ndarray, targets: list[int], kraus: list[np.ndarray]
) -> np.ndarray:
    d = rho.shape[0]
    out = np.zeros_like(rho)
    for k_op in kraus:
        tmp = np.zeros_like(rho)
        for c in range(d):
            tmp[:, c] = _ref_apply_unitary_sv(rho[:, c], targets, k_op)
        for r in range(d):
            out[r, :] += _ref_apply_unitary_sv(tmp[r, :], targets, k_op.conj())
    return out


def _prep_circuit(n: int, seed: int) -> pq.Circuit:
    rng = np.random.default_rng(seed)
    b = pq.CircuitBuilder(n)
    for q in range(n):
        b.ry(float(rng.uniform(0, math.pi)), q).rz(float(rng.uniform(0, 2 * math.pi)), q)
    for q in range(n - 1):
        b.cx(q, q + 1)
    return b.build()


def test_arbitrary_width_unitaries_python_numpy_reference():
    for n, targets, seed in [
        (6, [4, 3, 2, 1, 0], 11),
        (7, [6, 1, 4, 0, 3], 12),
        (7, [5, 3, 1, 6, 4, 2], 13),
        (8, [7, 2, 5, 0, 4, 6, 1], 14),
        (8, [7, 6, 5, 4, 3, 2, 1, 0], 15),
    ]:
        u = _random_unitary(len(targets), seed)
        prep = _prep_circuit(n, seed + 100)
        base = pq.simulate(prep).backend(pq.BackendKind.statevector()).seed(42).state_vector()
        expected = _ref_apply_unitary_sv(base, targets, u)

        # Gate.unitary + Circuit.add_gate
        c1 = pq.Circuit(n)
        for q in range(n):
            pass
        c_gate = prep.compose(pq.Circuit(n))
        gate = pq.Gate.unitary(u)
        c_gate.add_gate(gate, targets)
        got1 = pq.simulate(c_gate).backend(pq.BackendKind.statevector()).seed(42).state_vector()
        assert np.max(np.abs(got1 - expected)) < 1e-12

        # Circuit.add_unitary
        c2 = prep.compose(pq.Circuit(n))
        c2.add_unitary(u, targets)
        got2 = pq.simulate(c2).backend(pq.BackendKind.statevector()).seed(42).state_vector()
        assert np.max(np.abs(got2 - expected)) < 1e-12

        # Session.apply_unitary + adjoint roundtrip
        with pq.Session(n, backend="statevector", seed=42) as session:
            session.apply_circuit(prep)
            session.apply_unitary(u, targets)
            assert np.max(np.abs(session.state_vector() - expected)) < 1e-12
            session.apply_unitary(u.conj().T, targets)
            assert np.max(np.abs(session.state_vector() - base)) < 1e-12


def test_controlled_and_negative_controlled_unitary_python():
    n = 5
    prep = _prep_circuit(n, 21)
    u2 = _random_unitary(2, 22)
    c = prep.compose(pq.Circuit(n))
    c.add_controlled_unitary(u2, [0, 4], [2, 1], control_values=[False, True])
    sv_c = pq.simulate(c).backend(pq.BackendKind.statevector()).seed(42).state_vector()

    with pq.Session(n, backend="statevector", seed=42) as s:
        s.apply_circuit(prep)
        s.apply_controlled_unitary(u2, [0, 4], [2, 1], control_values=[False, True])
        assert np.max(np.abs(s.state_vector() - sv_c)) < 1e-12


def test_arbitrary_width_kraus_3q_and_4q_and_pickle():
    for n, targets, num_ops, seed in [
        (5, [0, 2, 4], 4, 31),
        (5, [4, 1, 3, 0], 2, 32),
    ]:
        kraus = _random_cptp_kraus(len(targets), num_ops, seed)
        ch = pq.NoiseChannel.kraus(kraus)
        assert ch.num_qubits == len(targets)

        # Round-trip pickle support for wide Kraus channel.
        unpickled = pickle.loads(pickle.dumps(ch))
        assert unpickled.num_qubits == len(targets)

        prep = _prep_circuit(n, seed + 100)
        with pq.Session(n, backend="density_matrix", seed=42) as s:
            s.apply_circuit(prep)
            rho0 = s.density_matrix()
            expected = _ref_apply_kraus_dm(rho0, targets, kraus)
            s.apply_channel(unpickled, targets)
            rho1 = s.density_matrix()
            assert np.max(np.abs(rho1 - expected)) < 1e-12
            assert abs(np.trace(rho1) - 1.0) < 1e-12
            assert np.max(np.abs(rho1 - rho1.conj().T)) < 1e-12


def test_projection_measurement_reset_and_teleportation():
    bell = pq.CircuitBuilder(2).h(0).cx(0, 1).build()
    with pq.Session(2, backend="statevector", seed=42) as s:
        s.apply_circuit(bell)
        p = s.project(0, 1)
        assert abs(p - 0.5) < 1e-12
        # Impossible postselection raises PrismError and preserves state.
        before = s.state_vector()
        try:
            s.project(1, 0)
            raise AssertionError("expected PrismError on impossible postselection")
        except pq.PrismError:
            pass
        assert np.array_equal(s.state_vector(), before)

    # Exact mixed-state reset on entangled density matrix.
    with pq.Session(2, backend="density_matrix", seed=42) as dm:
        dm.apply_circuit(bell)
        dm.reset(0)
        probs = dm.probabilities()
        assert abs(probs[0] - 0.5) < 1e-12 and abs(probs[2] - 0.5) < 1e-12

    # Quantum teleportation with dynamic measurement and reset.
    ref_sv = (
        pq.simulate(pq.CircuitBuilder(1).ry(0.8, 0).rz(1.3, 0).build())
        .backend(pq.BackendKind.statevector())
        .seed(1)
        .state_vector()
    )
    with pq.Session(3, backend="statevector", seed=42) as s:
        prefix = (
            pq.CircuitBuilder(3)
            .ry(0.8, 0)
            .rz(1.3, 0)
            .h(1)
            .cx(1, 2)
            .cx(0, 1)
            .h(0)
            .build()
        )
        s.apply_circuit(prefix)
        m0 = s.measure(0)
        m1 = s.measure(1)
        if m1:
            s.apply_gate(pq.Gate.x(), [2])
        if m0:
            s.apply_gate(pq.Gate.z(), [2])
        s.reset(0)
        s.reset(1)
        full = s.state_vector()
        overlap = abs(np.vdot(ref_sv, np.array([full[0], full[4]])))
        assert abs(overlap - 1.0) < 1e-12


def test_session_auto_migration_checkpoints_and_branching():
    # 1000-qubit auto session never allocates 2^1000.
    with pq.Session(1000, backend="auto", seed=42) as big:
        assert big.backend() == "ProductState"
        big.apply_circuit(pq.CircuitBuilder(1000).h(0).cx(0, 1).cx(1, 999).build())
        assert big.backend() == "Stabilizer"
        cp_big = big.checkpoint()
        assert cp_big.backend() == "Stabilizer"
        try:
            big.apply_circuit(pq.CircuitBuilder(1000).t(0).build())
            raise AssertionError("expected ResourceLimit on 1000-qubit non-Clifford")
        except pq.PrismError as err:
            assert err.kind == "resource_limit"
        assert big.backend() == "Stabilizer"

    # Shared-prefix parameter sweep + measurement branching + survival after close.
    n = 6
    prefix = _prep_circuit(n, 401)
    obs = pq.PauliObservable([(1.0, [(0, "Z"), (5, "Z")]), (0.5, [(2, "X")])])
    session = pq.Session(n, backend="statevector", seed=42)
    session.apply_circuit(prefix)
    cp = session.checkpoint()

    # Deterministic replay.
    a = session.sample(shots=200)
    session.restore(cp)
    b = session.sample(shots=200)
    assert np.array_equal(a, b)

    # Independent stochastic branch via restore_rng=False.
    session.restore(cp, restore_rng=False)
    c = session.sample(shots=200)
    assert not np.array_equal(a, c)

    # Measurement branching p0 + p1 == 1 and independent forks.
    branch0 = pq.Session.from_checkpoint(cp, seed=1)
    branch1 = session.fork(seed=2)
    p0 = branch0.project(0, 0)
    p1 = branch1.project(0, 1)
    assert abs(p0 + p1 - 1.0) < 1e-12
    e0 = branch0.expectation(obs)
    e1 = branch1.expectation(obs)
    assert np.isfinite(p0 * e0 + p1 * e1)

    # Checkpoint survives closing and deleting original session.
    session.close()
    del session
    revived = pq.Session.from_checkpoint(cp)
    assert revived.num_qubits == n
    assert abs(revived.expectation(obs) - (p0 * e0 + p1 * e1)) < 1e-12


def test_gpu_session_and_deferred_restore_python() -> None:
    # Verify deferred/fused restore at n=14 matches eager execution.
    n = 14
    prefix = _prep_circuit(n, 611)
    obs = pq.PauliObservable([(1.0, [(0, "Z"), (n - 1, "Z")])])
    with pq.Session(n, backend="statevector", seed=42) as s:
        s.apply_circuit(prefix)
        cp = s.checkpoint()
        ref_exp = s.expectation(obs)
        s.apply_gate(pq.Gate.x(), [0])
        s.restore(cp)
        assert abs(s.expectation(obs) - ref_exp) < 1e-12
        s.apply_gate(pq.Gate.ry(0.5), [0])
        fused_exp = s.expectation(obs)
        ref = pq.Session.from_checkpoint(cp)
        ref.apply_gate(pq.Gate.ry(0.5), [0])
        assert abs(fused_exp - ref.expectation(obs)) < 1e-12

    if not pq.GpuContext.is_available():
        return

    with (
        pq.Session(6, backend="statevector", seed=42) as cpu,
        pq.Session(6, backend="statevector_gpu", seed=42) as gpu,
    ):
        c = _prep_circuit(6, 709)
        cpu.apply_circuit(c)
        gpu.apply_circuit(c)
        assert np.allclose(gpu.state_vector(), cpu.state_vector(), atol=1e-11)
        gpu_cp = gpu.checkpoint()
        p_cpu = cpu.project(0, 1, normalize=False)
        p_gpu = gpu.project(0, 1, normalize=False)
        assert abs(p_gpu - p_cpu) < 1e-12
        assert abs(gpu.normalize() - cpu.normalize()) < 1e-12
        assert np.allclose(gpu.state_vector(), cpu.state_vector(), atol=1e-11)
        gpu.restore(gpu_cp)
        gpu_fork = gpu.fork(seed=11)
        assert np.allclose(gpu_fork.state_vector(), gpu.state_vector(), atol=1e-11)


if __name__ == "__main__":
    test_arbitrary_width_unitaries_python_numpy_reference()
    test_controlled_and_negative_controlled_unitary_python()
    test_arbitrary_width_kraus_3q_and_4q_and_pickle()
    test_projection_measurement_reset_and_teleportation()
    test_session_auto_migration_checkpoints_and_branching()
    test_gpu_session_and_deferred_restore_python()
    print("ALL PYTHON SESSION AND PRIMITIVES TESTS PASSED")
