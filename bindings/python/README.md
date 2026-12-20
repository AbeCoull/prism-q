# PRISM-Q for Python

A quantum circuit simulator with a Rust core. PRISM-Q picks a state representation from
each circuit's structure: a stabilizer tableau for Clifford circuits, a dense statevector
for general ones, and a sparse map, matrix product state, product state or factored form
where the circuit allows. The result names the backend that ran.

- Source, issues and discussions: <https://github.com/AbeCoull/prism-q>
- Documentation: <https://abecoull.github.io/prism-q/>

## Install

```bash
pip install prism-q
pip install "prism-q[cuda12]"        # optional: installs CUDA 12 NVRTC from PyPI
pip install "prism-q[cuda13]"        # optional: installs CUDA 13 NVRTC from PyPI
pip install "prism-q[cuda12-linalg]" # optional: adds CUDA 12 cuBLAS and cuSOLVER
pip install "prism-q[braket]"        # optional: registers LocalSimulator("prism_q") for Amazon Braket
```

Wheels cover CPython 3.11 and newer on Linux (`x86_64`, `aarch64`), macOS (`arm64`) and
Windows (`x64`). Other platforms build from the source distribution, which needs a Rust
toolchain.

## Quick start

```python
import prism_q

# Exact probabilities of a Bell state.
bell = prism_q.CircuitBuilder(2).h(0).cx(0, 1).build()
print(prism_q.simulate(bell).seed(42).run().probabilities)  # [0.5 0.  0.  0.5]

# Parse OpenQASM and sample shots. Counts are sampled, so they move with the seed.
qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""
result = prism_q.simulate(prism_q.parse_qasm(qasm)).seed(42).shots(1000)
print(result.counts())  # {'11': 493, '00': 507}

# The exact statevector as a NumPy array.
sv = prism_q.simulate(prism_q.circuits.ghz(3)).seed(42).state_vector()
print(sv.dtype, sv.shape)  # complex128 (8,)
```

## Why the backend choice matters

```python
from prism_q import CircuitBuilder, Query, circuits, simulate

def backend(circuit):
    return simulate(circuit).seed(42).run().metadata.backend

print(backend(circuits.qft(16)))    # Statevector
print(backend(circuits.ghz(1000)))  # Stabilizer

ghz_t = CircuitBuilder(60).h(0)
for q in range(59):
    ghz_t.cx(q, q + 1)
print(backend(ghz_t.t(0).build()))  # Sparse

plan = simulate(circuits.ghz(1000)).plan(Query.run())
print(plan.backend, plan.exactness, plan.rule)
```

A 1,000-qubit GHZ circuit is all Clifford, so a stabilizer tableau holds it. One T gate
on a 60-qubit GHZ circuit rules out the tableau, but only two of its 2^60 basis states
are ever nonzero, so a sparse map holds it.

Selection follows structural rules, query type and host memory without timing
alternatives. Call `.plan(...)` to inspect the route before running, read
`metadata.reason` and `metadata.is_exact` afterward, add `.require_exact()` to reject
approximate fallbacks past the memory cap, or override with
`.backend(prism_q.BackendKind.statevector())` and its siblings.

## What the package covers

- `CircuitBuilder`, OpenQASM 3.0 parsing and export (`Circuit.to_qasm`), Amazon Braket
  OpenQASM programs (`parse_braket`) and `LocalSimulator("prism_q")` via the `braket`
  extra, and text, heatmap, SVG and Jupyter circuit drawing.
- Classical control on measured bits (`ClassicalCondition`, `guarded` with an else
  branch), mid-circuit reset, and measurement in a Pauli basis or of a Pauli product.
- Circuit generators in `prism_q.circuits`: QFT, GHZ, QAOA, hardware-efficient ansatz,
  quantum volume and more.
- Hamiltonian evolution (`trotter`, `pauli_rotation`), parameter sweeps without a
  rebuild (`Parameters`, `PreparedCircuit`, `PreparedAdjoint`), adjoint, VJP
  (`expectation_vjp`), Jacobian (`expectation_jacobian`) and parameter-shift gradients,
  and noisy Pauli-DAG and spectral density matrix gradients (`PauliDagAd`,
  `run_noisy_expectation_gradient`, `run_spectral_dm_gradient`).
- Classical shadows (`ClassicalShadow`, `ShadowEnsemble`, `RobustShadowCalibration`)
  for local Pauli, global Clifford, and derandomized Pauli estimation with robust noise
  calibration.
- Persistent `Session` and `SessionCheckpoint` (`checkpoint`, `restore`,
  `fork`, `project`, `reset`) plus circuit feasibility analysis (`analyze`).
- Automatic and explicit backends: complex and real statevector, stabilizer and factored
  stabilizer, sparse, factored, MPS, MPO (`BackendKind.mpo()`), CAMPS
  (`BackendKind.camps()`), tensor networks and belief propagation
  (`BackendKind.tensor_network_bp()`), density matrix, and Pauli propagation
  (`BackendKind.pauli_path()`).
- Noise models (`NoiseModel`, `NoiseBuilder`, `DeviceCalibration`, `NoiseChannel`,
  wide custom unitaries up to 12 qubits, multi-qubit Kraus channels up to 8 qubits,
  leakage, drift and timed idle noise), exact and sampled noisy expectations
  (`expectation_sampled()`), and pulse compilation (`prism_q.pulse` when built with
  `unstable-pulse`).
- Compiled Clifford samplers (`CompiledSampler`) with streamed marginals, parities and
  correlators, plus analytic noisy marginals (`noisy_marginals_analytical`).
- QEC programs (`QecProgram`) with detector and observable sampling, feed-forward
  corrections, built-in decoders (`UnionFindDecoder`, `MatchingDecoder`, `BpOsdDecoder`
  with BP+LSD and Relay-BP via `relay_legs`, `TesseractDecoder`), heralded erasure
  decoding, and Bravyi-Vargo multilevel splitting (`SplittingOptions`,
  `estimate_logical_error_rate_splitting`).
- NumPy output for probabilities, statevectors and QEC bit matrices. Circuits,
  parameters, noise models and QEC programs pickle, so they cross `multiprocessing`, Ray
  and Dask boundaries.

## GPU

The Linux and Windows wheels include the CUDA backends; the macOS wheel does not.
Nothing CUDA loads at import, so the package runs on the CPU anywhere. A GPU run needs an
NVIDIA device with a CUDA 12 driver installed on the system, and NVRTC from a CUDA 12 or
13 toolkit (the `cuda12` and `cuda13` extras install NVRTC from PyPI, and `cuda12-linalg`
adds cuBLAS and cuSOLVER for optional GPU GEMM and MPS SVD offload):

```bash
pip install "prism-q[cuda12]"
```

Pass `BackendKind.auto_gpu(GpuContext())` to place eligible statevector, real statevector
and stabilizer runs on the device with host fallback, or pick `statevector_gpu`,
`stabilizer_gpu` or `density_matrix_gpu` explicitly. Without a driver or NVRTC, only
`GpuContext(...)` raises. `prism_q.gpu_info()` reports the device or why it cannot be
used. Distributed MPI execution is a Rust feature and is not in the wheels.

## Bit ordering

Count keys and measurement bit indices are LSB-first: the leftmost character of a key
is classical bit 0, and `q[0]` is the least significant qubit of a statevector index.
Measuring `q[i]` into `c[i]`, the state with only `q[0]` set reads `"10..."`, not
`"...01"`.

## Documentation

- [Python guide](https://abecoull.github.io/prism-q/guides/python.html)
- [Tutorials](https://abecoull.github.io/prism-q/tutorials/index.html) and
  [example scripts](https://github.com/AbeCoull/prism-q/tree/main/bindings/python/examples)
- [Choosing a backend](https://abecoull.github.io/prism-q/getting-started/choosing-a-backend.html)
- [Capability matrix](https://abecoull.github.io/prism-q/guides/capabilities.html), for
  what runs where and declared limits
- [OpenQASM](https://abecoull.github.io/prism-q/guides/openqasm.html),
  [Classical Shadows](https://abecoull.github.io/prism-q/guides/classical-shadows.html),
  [Persistent Sessions](https://abecoull.github.io/prism-q/guides/sessions.html),
  [Circuit Feasibility Analysis](https://abecoull.github.io/prism-q/guides/circuit-analysis.html),
  [Noise models](https://abecoull.github.io/prism-q/guides/noise.html) and
  [QEC guide](https://abecoull.github.io/prism-q/guides/qec.html)
- [Interactive atlas](https://abecoull.github.io/prism-q/atlas/) and
  [Lichen circuit viewer](https://abecoull.github.io/prism-q/viewer/)
- [Performance](https://abecoull.github.io/prism-q/performance/index.html) and the
  [method behind them](https://abecoull.github.io/prism-q/guides/benchmarking.html)
- [Compatibility and versioning](https://abecoull.github.io/prism-q/guides/compatibility.html)
  and [Changelog](https://github.com/AbeCoull/prism-q/blob/main/CHANGELOG.md)

## Contributing

Bug reports, questions and pull requests go to
[GitHub](https://github.com/AbeCoull/prism-q).

## License

MIT OR Apache-2.0
