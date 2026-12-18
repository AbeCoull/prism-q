# Persistent Sessions, Native Primitives and Checkpointing

`Session` retains the quantum state, active backend, RNG stream, classical
register and resource limits across multiple API calls. Use it when a workflow
applies gates incrementally, branches on mid-circuit measurement outcomes,
evaluates custom wide unitaries or Kraus channels, or reuses a shared circuit
prefix through `SessionCheckpoint`.

## When to choose `simulate`, `Session` or `checkpoint`

- Use `simulate(circuit)` for static runs across a full circuit, compiled shot
  sampling, adjoint gradients, and automatic routing across all 14 backends.
  Static runs see the entire circuit upfront and apply fusion across the whole
  circuit, subsystem decomposition, and compiled Clifford sampling.
- Use `Session` when operations arrive incrementally (interactive feedback,
  adaptive measurement loops, external simulator adapters, or dynamic reset and
  postselection without extracting the state vector between calls).
- Use `session.checkpoint()` and `session.restore(cp)` when `N` branches share
  an expensive prefix and `T_prefix + T_save + N * (T_restore + T_suffix)` is
  smaller than `N * (T_prefix + T_suffix)`. For cheap prefixes (one or two gate
  layers) recomputation can match or beat checkpointing because restoration still
  copies `2^n` complex amplitudes.

## Ordering and semantics

- **Qubit ordering**: `q[0]` is the least significant bit of every statevector
  and density matrix basis index (`x q[0]` maps `|0...0>` to index `1`).
- **Matrix ordering**: row-major `2^k x 2^k` complex128 matrices with
  `targets[0]` as the most significant bit of both row and column indices,
  matching `Gate::matrix_4x4`.
- **Normalization**: `project(qubit, outcome, normalize=True)` divides the
  surviving state by `sqrt(p)` (statevector) or `p` (density matrix). Calling
  `project(..., normalize=False)` marks `session.is_normalized == False`;
  unitary operations, state extraction and checkpointing stay valid, while
  operations that depend on probabilities (`measure`, `sample`, `probabilities`,
  `expectation`, `project`, `reset`) return an error until `normalize()` is
  called. Impossible outcomes (`p <= 1e-15`) return an error and leave the
  state unchanged.
- **Exact vs stochastic channels**: `apply_channel(channel, targets)` runs exact
  density matrix evolution `rho -> sum_i K_i rho K_i^dagger`. Explicit pure state
  sessions reject `apply_channel` instead of substituting stochastic trajectories;
  call `apply_channel_trajectory(channel, targets)` to request one Born rule
  quantum jump explicitly.
- **Exact vs trajectory reset**: `reset(qubit)` applies the exact reset channel
  `|0><0| (x) Tr_q(rho)` on `DensityMatrix`, and sampled measurement collapse
  followed by conditional `X` on pure state backends.
- **Auto dispatch and migration**: `Session(n, backend="auto")` starts in
  `ProductState` (`O(n)` memory). On the first entangling Clifford gate it
  migrates in `O(n)` to `Stabilizer`. On a non-Clifford entangling operation it
  migrates to `Statevector` only when `n` fits inside `Limits`; otherwise it
  returns a `ResourceLimit` error and leaves the state untouched. On
  `apply_channel` it promotes pure states to `DensityMatrix` only within
  `max_density_matrix_qubits`.
- **State ownership and thread safety**: `state_vector()` and `density_matrix()`
  return owned copies; Python never aliases mutable Rust buffers. Rust `Session`
  is `Send` and requires `&mut self` for execution; `SessionCheckpoint` is
  immutable (`Arc` backed) and `Send + Sync`, and survives dropping the original
  session. Python calls release the GIL during Rust execution.
- **RNG semantics**: `restore(cp)` rewinds the RNG to the checkpoint's exact
  state for deterministic replay. Pass `restore(cp, restore_rng=False)` or
  `fork(seed=...)` for independent stochastic branches. `sample()` and
  `sample_counts()` are non-destructive to the quantum state while advancing the
  RNG stream.

## Backend compatibility

| Backend | Wide unitary (5q-12q) | Wide Kraus (3q-8q) | Projection | Reset | Session | Checkpoint and fork |
|---|---|---|---|---|---|---|
| CPU Statevector | Native | Trajectory | Native | Sampled | Native | Native (deferred/fused host restore) |
| CPU DensityMatrix | Native | Native exact | Native | Exact channel | Native | Native (in-place buffer restore) |
| CUDA StatevectorGpu | 1q-4q native | Unsupported | Native | Sampled | Native | Native (device D2D copy) |
| CUDA DensityMatrixGpu | 1q-4q native | 1q-2q native | Native | Exact channel | Native | Native (device D2D copy) |
| Stabilizer | Auto migrates | Auto migrates | Native (normalized) | Sampled | Native | Native (`O(n^2)`) |
| ProductState | Auto migrates | Auto migrates | Native | Exact `|0>` | Native | Native (`O(n)`) |
| Sparse | Native | Auto migrates | Native | Sampled | Native | Native (`O(nnz)`) |
| MPS | Native | Auto migrates | Native | Sampled | Native | Native (site tensors) |

## Python examples

```python
import numpy as np
import prism_q as pq

# 1. Five-qubit custom unitary application
rng = np.random.default_rng(7)
z = rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32))
u5, _ = np.linalg.qr(z)
c = pq.Circuit(6)
c.add_unitary(u5, [0, 2, 4, 1, 5])
sv = pq.simulate(c).backend(pq.BackendKind.statevector()).seed(42).state_vector()
assert np.isclose(np.linalg.norm(sv), 1.0)

# 2. Three-qubit Kraus channel application (exact mixed state)
p = 0.2
k0 = np.sqrt(1.0 - p) * np.eye(8, dtype=np.complex128)
k1 = np.sqrt(p) * np.diag([1, -1, -1, 1, -1, 1, 1, -1]).astype(np.complex128)
ch3 = pq.NoiseChannel.kraus([k0, k1])
with pq.Session(4, backend="density_matrix", seed=42) as dm:
    dm.apply_circuit(pq.CircuitBuilder(4).h(0).cx(0, 1).cx(1, 2).build())
    dm.apply_channel(ch3, [0, 2, 3])
    assert np.isclose(np.trace(dm.density_matrix()), 1.0)

# 3. Bell-state postselection
bell = pq.CircuitBuilder(2).h(0).cx(0, 1).build()
with pq.Session(2, backend="statevector", seed=42) as s:
    s.apply_circuit(bell)
    prob = s.project(0, 1)
    assert abs(prob - 0.5) < 1e-12

# 4. Entangled qubit reset (exact mixed-state channel)
with pq.Session(2, backend="density_matrix", seed=42) as dm:
    dm.apply_circuit(bell)
    dm.reset(0)
    probs = dm.probabilities()
    assert abs(probs[0] - 0.5) < 1e-12 and abs(probs[2] - 0.5) < 1e-12

# 5. Quantum teleportation with adaptive measurement and reset
with pq.Session(3, backend="statevector", seed=42) as s:
    s.apply_circuit(
        pq.CircuitBuilder(3).ry(0.7, 0).h(1).cx(1, 2).cx(0, 1).h(0).build()
    )
    m0 = s.measure(0)
    m1 = s.measure(1)
    if m1:
        s.apply_gate(pq.Gate.x(), [2])
    if m0:
        s.apply_gate(pq.Gate.z(), [2])
    s.reset(0)
    s.reset(1)
    assert np.isclose(np.linalg.norm(s.state_vector()), 1.0)

# 6-14. Checkpointing, parameter sweep, independent branches, measurement
# branching, RNG replay, and memory introspection
prefix = pq.CircuitBuilder(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3).build()
obs = pq.PauliObservable([(1.0, [(0, "Z"), (3, "Z")])])
with pq.Session(4, backend="statevector", seed=42) as s:
    s.apply_circuit(prefix)
    cp = s.checkpoint()
    assert cp.memory_usage() == 16 * 16

    # Shared-prefix parameter sweep
    energies = []
    for theta in [0.1, 0.4, 0.9]:
        s.restore(cp)
        s.apply_gate(pq.Gate.ry(theta), [0])
        energies.append(s.expectation(obs))

    # Reproducible stochastic replay vs independent stochastic branch
    s.restore(cp)
    draw_a = s.sample(shots=100)
    s.restore(cp)
    draw_b = s.sample(shots=100)
    assert np.array_equal(draw_a, draw_b)
    s.restore(cp, restore_rng=False)
    draw_c = s.sample(shots=100)
    assert not np.array_equal(draw_a, draw_c)

    # Exact measurement outcome branching
    s.restore(cp)
    p0 = s.project(0, 0)
    e0 = s.expectation(obs)
    s.restore(cp)
    p1 = s.project(0, 1)
    e1 = s.expectation(obs)
    assert np.isclose(p0 + p1, 1.0)

    # Independent forked branches with distinct seeds
    branch_a = s.fork(seed=101)
    branch_b = pq.Session.from_checkpoint(cp, seed=202)
    branch_a.apply_gate(pq.Gate.x(), [1])
    branch_b.apply_gate(pq.Gate.z(), [1])
```
