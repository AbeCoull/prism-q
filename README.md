# PRISM-Q: quantum circuit simulator for Rust and Python

PRISM-Q picks a state representation from each circuit's structure: a stabilizer
tableau for Clifford circuits, a dense statevector for general ones, and a sparse map,
matrix product state, product state or factored form where the circuit allows. One
`simulate` call covers all of them, and the result names the backend that ran.

[![Crates.io](https://img.shields.io/crates/v/prism-q?logo=rust)](https://crates.io/crates/prism-q)
[![PyPI](https://img.shields.io/pypi/v/prism-q?logo=pypi&logoColor=white)](https://pypi.org/project/prism-q/)
[![docs.rs](https://img.shields.io/docsrs/prism-q?logo=docsdotrs&logoColor=white)](https://docs.rs/prism-q)
[![CI](https://github.com/AbeCoull/prism-q/actions/workflows/ci.yml/badge.svg)](https://github.com/AbeCoull/prism-q/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue)

![PRISM-Q quantum circuit simulator for Rust and Python](https://abecoull.github.io/prism-q/social-preview.png)

## Install

```bash
pip install prism-q                 # Python 3.11+, wheels for Linux, macOS arm64, Windows
pip install "prism-q[cuda12]"       # adds NVRTC from PyPI for CUDA runs on Linux and Windows
pip install "prism-q[braket]"       # registers LocalSimulator("prism_q") for Amazon Braket

cargo add prism-q                   # Rust 1.89+, Rayon parallelism + faer SVD by default
cargo add prism-q --features gpu    # optional CUDA backends (builds without a CUDA toolkit)
```

Python wheels cover CPython 3.11 and newer on Linux (`x86_64`, `aarch64`), macOS
(`arm64`) and Windows (`x64`). Linux and Windows wheels include the CUDA paths and load
the NVIDIA driver and NVRTC at run time, so the package still runs on CPU machines
without CUDA installed.

In Rust, `parallel` is on by default (`--no-default-features` gives a single-threaded
core). `distributed` adds a sharded statevector backend without external dependencies,
and `distributed-mpi` adds the MPI transport, which needs a system MPI installation and
`libclang`.

## Quick start

```python
import prism_q

bell = prism_q.CircuitBuilder(2).h(0).cx(0, 1).build()
print(prism_q.simulate(bell).seed(42).run().probabilities)  # [0.5 0.  0.  0.5]

qasm = """
OPENQASM 3.0;
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""
measured = prism_q.parse_qasm(qasm)
print(prism_q.simulate(measured).seed(42).shots(1000).counts())
# {'00': 507, '11': 493}: sampled, so the split moves with the seed
```

```rust
use prism_q::{circuit::openqasm, simulate, CircuitBuilder};

let bell = CircuitBuilder::new(2).h(0).cx(0, 1).build();
let result = simulate(&bell).seed(42).run().unwrap();
println!("{:?}", result.probabilities.unwrap().to_vec()); // [0.5, 0.0, 0.0, 0.5]

let qasm = "OPENQASM 3.0; qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; c = measure q;";
let measured = openqasm::parse(qasm).unwrap();
let shots = simulate(&measured).seed(42).shots(1000).unwrap();
print!("{shots}");
```

Count keys and measurement bit indices are LSB-first: the leftmost character is classical
bit 0, and `q[0]` is the least significant bit of a statevector index. Measuring `q[i]`
into `c[i]`, the state with only `q[0]` set prints `"10..."`, not `"...01"`. The Python
package wraps the same Rust engine and returns NumPy arrays.

## Backend selection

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

The 1,000-qubit GHZ circuit is all Clifford, so a 2n × 2n bit tableau replaces 2^1000
amplitudes. One T gate rules out the tableau, but only two basis states are ever nonzero,
so the sparse map runs it.

Auto dispatch reads circuit structure, query type and the host memory cap without timing
alternatives. Call `.plan(...)` to see the route before running, inspect
`metadata.reason` and `metadata.exactness` (`metadata.is_exact` in Python) afterward,
add `.require_exact()` to reject approximate fallbacks past the memory cap, or force a
backend with `.backend(...)`. Every route is mapped in the
[decision tree](https://abecoull.github.io/prism-q/architecture/engine.html#auto-dispatch-decision-tree).

## Circuit feasibility analysis

Inspect whether a circuit can be simulated, how much memory the route and dense baselines
require, and what changes resolve a limit before running any state evolution:

```python
import prism_q as pq

report = pq.analyze(pq.circuits.ghz(1000))
print(report.feasibility.status, report.plan.backend)  # feasible Stabilizer
print(report.resources.reference["complex_statevector"]["display"])  # 2^1004 bytes
```

```rust
use prism_q::{circuits::ghz_circuit, analyze};

let report = analyze(&ghz_circuit(1000)).unwrap();
println!("{report}");
```

Configured requests share the same builder (`simulate(&circuit).require_exact().analyze(Query::Marginals)`),
and detailed mode (`analyze_detailed` / `detailed=True`) compares all explicit candidate
backends. See the [Circuit Feasibility Analysis guide](https://abecoull.github.io/prism-q/guides/circuit-analysis.html).

### Automatic or explicit

| Backend | Best for | Scaling |
| --- | --- | --- |
| Statevector | General dense circuits | O(2ⁿ) |
| Real Statevector | Strictly real dense circuits, half memory (CPU and CUDA) | O(2ⁿ) (`f64`) |
| Stabilizer | Clifford circuits | O(n²) |
| Factored Stabilizer | Clifford circuits with independent blocks | O(n²) per block |
| Sparse | Few live amplitudes (up to 128 qubits) | O(k) |
| MPS | Low entanglement or 1D (automatic U(1) symmetry blocks) | O(nχ²) |
| Product State | No entanglement | O(n) |
| Tensor Network | Low treewidth, expectation and marginal queries | Contraction order |
| Factored | Partial entanglement split into disjoint blocks | O(2ᵏ) per block |

### Explicit

| Backend | Best for | Scaling |
| --- | --- | --- |
| CAMPS | Clifford-heavy circuits with moderate magic | O(n² + nχ²) |
| TN-BP | 25 to 127+ qubit sparse and heavy-hex graphs | O(n·χᵈᵉᵍ) |
| Density Matrix | Exact noisy evolution (CPU and CUDA) | O(4ⁿ) |
| MPO | Noisy 1D or weakly entangled chains past the DM cap (with DAOE) | O(nχ²) real |
| Distributed Statevector | Exact dense states wider than one host (`distributed` feature) | O(2ⁿ / ranks) per rank |

Past those backends, PRISM-Q includes Clifford+T and Pauli propagation engines:
stabilizer rank, stochastic and deterministic Pauli propagation, Pauli path, and ZX phase
teleportation. Standalone engines handle permutation symmetry, Clifford+CCZ hypergraphs,
noisy Pauli-DAG and spectral density matrix gradients, and coherent surface codes. See
[Choosing a Backend](https://abecoull.github.io/prism-q/getting-started/choosing-a-backend.html)
for the full decision guide.

## Features

- OpenQASM 3.0 and the compatible 2.0 subset in, OpenQASM 3.0 out
  ([support table](https://abecoull.github.io/prism-q/guides/openqasm.html)).
  `parse_braket` reads the Amazon Braket dialect, including `#pragma braket noise` and
  `#pragma braket result` lines
  ([Braket guide](https://abecoull.github.io/prism-q/guides/braket.html)).
- Mid-circuit measurement, reset, measurement in a Pauli basis, and classical
  `if`/`else` feed-forward through the same `simulate` call.
- Shots, probabilities, marginals and Pauli expectations from one builder, plus
  Lie-Trotter and Suzuki-Trotter evolution with native Pauli rotations
  ([Hamiltonians](https://abecoull.github.io/prism-q/guides/hamiltonians.html)).
- Parameter binding, a reusable fusion plan across parameter sweeps (`PreparedCircuit`),
  and adjoint, VJP, Jacobian, parameter-shift and noisy Pauli-DAG gradients.
- Classical shadows (`LocalPauli`, `GlobalClifford`, `DerandomizedPauli`) for Pauli,
  Hamiltonian, RDM, purity, Renyi-2 entropy, overlap, and fidelity estimation with
  robust noise calibration
  ([Classical Shadows](https://abecoull.github.io/prism-q/guides/classical-shadows.html)).
- Persistent `Session` and `SessionCheckpoint` for incremental evolution,
  postselection, branching, and shared prefix sweeps within one process
  ([Sessions](https://abecoull.github.io/prism-q/guides/sessions.html)).
- Noise models built from rules or device calibration tables, with wide custom unitaries
  (up to 12 qubits), multi-qubit Kraus channels (up to 8 qubits), leakage, drift and
  timed idle noise ([Noise](https://abecoull.github.io/prism-q/guides/noise.html)).
- Native QEC programs with compiled detector and observable sampling, heralded erasures,
  Bravyi-Vargo multilevel splitting, and built-in MWPM, Union-Find, BP+OSD (with BP+LSD
  and Relay-BP) and Tesseract decoders
  ([QEC](https://abecoull.github.io/prism-q/guides/qec.html)).
- Circuit drawing as Unicode wire diagrams, heatmaps of gate density, or SVG, with
  Jupyter display in Python ([Drawing](https://abecoull.github.io/prism-q/guides/drawing.html))
  and the interactive [Lichen viewer](https://abecoull.github.io/prism-q/viewer/).
- `gpu`: CUDA complex and real statevector, density matrix, stabilizer, Pauli path,
  spectral DM adjoint gradients, `AutoGpu` host fallback, and opt-in cuSOLVER MPS SVD
  offload ([GPU](https://abecoull.github.io/prism-q/guides/gpu.html)).
- `distributed` and `distributed-mpi`: one exact statevector sharded across MPI ranks,
  with optional GPU shards
  ([Distributed](https://abecoull.github.io/prism-q/guides/distributed.html)).
- Circuit generators in `circuits`, plus NumPy outputs and pickle support for
  `multiprocessing`, Ray and Dask in Python.

<details>
<summary>Examples: dynamic OpenQASM, variational gradients, and terminal drawing</summary>

Teleportation with mid-circuit measurement and classical feed-forward:

```python
import math
from prism_q import parse_qasm, simulate

theta = 1.2
teleport = parse_qasm(f"""
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
ry({theta}) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1]) x q[2];
if (c[0]) z q[2];
c[2] = measure q[2];
""")
shots = simulate(teleport).seed(42).shots(100_000).shots
print(f"P(1) on q[2]: {shots[:, 2].mean():.4f} (expected {math.sin(theta / 2) ** 2:.4f})")
```

Adjoint gradient and reusable fusion plan for a variational sweep:

```python
import numpy as np
from prism_q import BackendKind, CircuitBuilder, PauliObservable, PreparedCircuit

builder = CircuitBuilder(4)
for q in range(4):
    builder.ry(0.1, q).param(q)
for q in range(3):
    builder.cx(q, q + 1)
circuit, params = builder.build(), builder.parameters()

h = PauliObservable([(-1.0, [(q, "Z"), (q + 1, "Z")]) for q in range(3)])
prepared = PreparedCircuit(circuit, params, BackendKind.statevector())
energy, grad = prepared.expectation_gradient(np.full(4, 0.2), h, seed=42)
```

Terminal wire diagram (`print(circuit.draw())` in Python or `println!("{circuit}")` in Rust):

```text
q[0]: ─H──@───────────────────────@──────M0────
          │                       │
q[1]: ────X───Rz(0.2500)──@───────Z──────M1────
                          │
q[2]: ────────────────────X───Ry(0.5000)──T─M2─
```

</details>

## Execution and performance

Before running, circuits go through a multi-pass gate fusion pipeline. Statevector
kernels dispatch at run time to AVX-512, AVX2, FMA and BMI2 on x86-64 and NEON on ARM64,
and split across Rayon threads from 15 qubits. Compiled shot samplers reuse the prepared
structure rather than rebuilding the state for each shot.

Published timings and methodology are on
[Performance](https://abecoull.github.io/prism-q/performance/index.html); the harness
that produces them lives in
[`comparison/`](https://github.com/AbeCoull/prism-q/blob/main/comparison/README.md).

## Documentation

| Task | Page |
| --- | --- |
| Install and first steps | [Installation](https://abecoull.github.io/prism-q/getting-started/install.html) |
| Work through a task end to end | [Tutorials](https://abecoull.github.io/prism-q/tutorials/index.html) |
| Use the simulator from Python | [Python Bindings](https://abecoull.github.io/prism-q/guides/python.html) |
| Look up the Rust API | [docs.rs/prism-q](https://docs.rs/prism-q) |
| Pick or override a backend | [Choosing a Backend](https://abecoull.github.io/prism-q/getting-started/choosing-a-backend.html) |
| Check what runs where | [Capability Matrix](https://abecoull.github.io/prism-q/guides/capabilities.html) |
| Add noise, leakage and drift | [Noise Models](https://abecoull.github.io/prism-q/guides/noise.html) |
| Acquire and query classical shadows | [Classical Shadows](https://abecoull.github.io/prism-q/guides/classical-shadows.html) |
| Keep state across incremental calls and checkpoints | [Persistent Sessions](https://abecoull.github.io/prism-q/guides/sessions.html) |
| Run QEC programs and decoders | [Quantum Error Correction](https://abecoull.github.io/prism-q/guides/qec.html) |
| Simulate Clifford+T past the dense limit | [Clifford+T Simulation](https://abecoull.github.io/prism-q/guides/clifford-t.html) |
| Tune threads, tiles and memory caps | [Performance and SIMD](https://abecoull.github.io/prism-q/guides/performance.html) |
| Read how the layers fit together | [Architecture](https://abecoull.github.io/prism-q/architecture/overview.html) |
| Watch one gate go from matrix to SIMD lanes | [Interactive atlas](https://abecoull.github.io/prism-q/atlas/) |
| Pan and zoom a circuit of one million gates in the browser | [Lichen circuit viewer](https://abecoull.github.io/prism-q/viewer/) |

Runnable scripts are in
[`bindings/python/examples`](https://github.com/AbeCoull/prism-q/tree/main/bindings/python/examples)
and [`examples`](https://github.com/AbeCoull/prism-q/tree/main/examples). The crate and
Python wheel share one version number, and below 1.0 minor releases carry breaking
changes; see [Compatibility](https://abecoull.github.io/prism-q/guides/compatibility.html),
[`CHANGELOG.md`](https://github.com/AbeCoull/prism-q/blob/main/CHANGELOG.md) and the
[roadmap](https://abecoull.github.io/prism-q/roadmap.html).

## Contributing

[`CONTRIBUTING.md`](https://github.com/AbeCoull/prism-q/blob/main/CONTRIBUTING.md) has
the build, test and benchmark workflow. Bug reports go to
[issues](https://github.com/AbeCoull/prism-q/issues); questions, circuit workloads, and
feature ideas go to [discussions](https://github.com/AbeCoull/prism-q/discussions). Feel
free to post an idea or workflow request even without knowing how to implement it. If
PRISM-Q is useful in your work, starring the repository or sharing what you are
simulating in discussions helps others find it.

## Citation

If you use PRISM-Q in published work, cite the release version used via
[`CITATION.cff`](https://github.com/AbeCoull/prism-q/blob/main/CITATION.cff) or the
BibTeX entry below:

```bibtex
@software{coull_prism_q,
  author  = {Coull, A.},
  title   = {PRISM-Q: quantum circuit simulator in Rust},
  url     = {https://github.com/AbeCoull/prism-q},
  version = {0.40.0},
  license = {MIT OR Apache-2.0}
}
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
