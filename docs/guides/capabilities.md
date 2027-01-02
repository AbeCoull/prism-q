# Capability and Support Matrix

Which CPU and GPU architectures each backend supports, what each answers past the dense
memory cap, and which limits decline by name. CPU backends are portable Rust. A SIMD
kernel (AVX2/FMA/BMI2 on x86-64, NEON on ARM64) is selected at runtime where one exists,
and a scalar path runs otherwise.

## Legend

| Mark | Meaning |
| --- | --- |
| Yes | Supported |
| SIMD | Supported with a dedicated SIMD-accelerated kernel on this architecture |
| Scalar | Runs on the portable path, with no dedicated SIMD kernel |
| No | Not available for this backend |
| Roadmap | Not implemented yet; the [roadmap](../roadmap.md) carries it and says what it waits on |

## Backend support by architecture

The CPU backends implement the `Backend` trait, and the feature-gated distributed
statevector adds a sharded implementation covered by the Distributed column. `Roadmap` here marks a ROCm
port of the existing CUDA kernels. A backend without a CUDA kernel has nothing to port,
so its ROCm cell is `No`. The roadmap carries no distributed execution for any backend
but the statevector; multi-GPU and distributed GPU work is under
[Not yet supported](#not-yet-supported).

| Backend | x86-64 | AVX2/FMA/BMI2 | ARM64 | NEON | CUDA (NVIDIA) | ROCm (AMD) | Distributed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Statevector | Yes | SIMD | Yes | SIMD | Yes | Roadmap | Yes |
| Real Statevector | Yes | SIMD | Yes | SIMD | Yes | No | No |
| Stabilizer | Yes | SIMD | Yes | SIMD | Yes | Roadmap | No |
| Factored Stabilizer | Yes | SIMD | Yes | SIMD | No | No | No |
| Sparse | Yes | Scalar | Yes | Scalar | No | No | No |
| MPS | Yes | SIMD | Yes | SIMD | Optional SVD | No | No |
| CAMPS | Yes | SIMD | Yes | SIMD | No | No | No |
| Product State | Yes | Scalar | Yes | Scalar | No | No | No |
| Tensor Network | Yes | Scalar | Yes | Scalar | No | No | No |
| TN-BP | Yes | Scalar | Yes | Scalar | No | No | No |
| Factored | Yes | SIMD | Yes | SIMD | No | No | No |
| Density Matrix | Yes | SIMD | Yes | SIMD | Yes | No | No |
| MPO | Yes | Scalar | Yes | Scalar | No | No | No |

The non-`Backend` engines serve probability, shot, observable, gradient, or QEC queries
through their own routes or standalone APIs (see
[Choosing a Backend](../getting-started/choosing-a-backend.md) and
[Clifford+T Simulation](./clifford-t.md)):

| Engine | x86-64 | AVX2/FMA/BMI2 | ARM64 | NEON | CUDA (NVIDIA) | ROCm (AMD) | Distributed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stabilizer Rank / FastNorm | Yes | SIMD | Yes | SIMD | No | No | No |
| Fermionic Gaussian | Yes | Scalar | Yes | Scalar | No | No | No |
| Stochastic Pauli (SPP) | Yes | Scalar | Yes | Scalar | No | No | No |
| Deterministic Pauli (SPD) | Yes | Scalar | Yes | Scalar | No | No | No |
| Pauli Path / MitM / PauliDagAd / Pauli Quotient / Surrogate | Yes | Scalar | Yes | Scalar | No | No | No |
| Spectral DM | Yes | SIMD | Yes | SIMD | Yes (adjoint) | No | No |
| Amplitude evaluator | Yes | SIMD (word kernels) | Yes | SIMD (word kernels) | No | No | No |
| SuperSite | Yes | Scalar | Yes | Scalar | Yes | No | No |
| Orbit / CubicPhase / HyperTableau / Coherent bMPS / Majorana | Yes | Scalar | Yes | Scalar | No | No | No |

Notes:

- **AVX2/FMA/BMI2**: the x86-64 tier is chosen at runtime: AVX-512 (automatic when
  `avx512f` and `avx512vpopcntdq` are detected, or disabled with `PRISM_AVX512=0`), then
  AVX2+FMA, then FMA, then the SSE2 baseline. See
  [Threading, SIMD, and Memory Layout](../architecture/threading-simd.md).
- **NEON**: a `SIMD` backend's NEON kernel mirrors its x86-64 path.
- **CUDA**: the optional `gpu` feature. The complex statevector, real statevector,
  stabilizer, density matrix, and spectral density-matrix adjoint gradient have device
  kernels, as does the super-site engine through `SuperSiteState::new_with_gpu`. MPS
  supports opt-in cuSOLVER SVD offload at high bond dimension, and every other backend
  runs on CPU. The density matrix runs on the device only when selected
  explicitly (`BackendKind::DensityMatrixGpu`). Exact noisy density-matrix requests of at
  least 8 qubits starting from `|0...0>` with one-qubit and two-qubit gates use the
  internal real Pauli transfer matrix path automatically on both CPU and CUDA. See the
  [GPU Backend](./gpu.md) guide.
- **Distributed**: the optional `distributed` and `distributed-mpi` features. The
  statevector splits the state across MPI ranks with exact results, gates, measurement,
  reset and multi-shot sampling included, without gathering the dense state. Noisy shots
  run every trajectory channel in lockstep, one shot at a time on every rank. Use
  `simulate(&circuit).distributed(context)`. `.initial_state(...)` starts a run from an
  injected amplitude vector: every rank receives the full `2^n` vector and keeps only its
  own slice.

## Dense multi-qubit unitaries

`Gate::unitary` takes a caller-supplied `2^k x 2^k` matrix up to `MAX_UNITARY_QUBITS`
(12 qubits) and lowers it into the existing gate set wherever a specialized variant
carries it. Dense matrices from 3 to 12 qubits become `Gate::Unitary`, and the table
covers that form alone.

| Backend | Dense `Gate::Unitary` (3 to 12 qubits) |
| --- | --- |
| Statevector (CPU) | Native, one gather-scatter pass over the state (3q to 12q) |
| Statevector (CUDA) | Native for 3q to 4q via `apply_unitary_nq`; declines 5q to 12q (`BackendUnsupported`) |
| Real Statevector (CPU / CUDA) | Native for strictly real unitaries (CPU 3q to 12q; CUDA 3q to 4q); declines complex entries or 5q to 12q on CUDA |
| Factored | Native, on the merged block holding the targets |
| Density Matrix (CPU) | Native, `U rho U^dagger` on the doubled register (3q to 12q within DM width cap) |
| Density Matrix (CUDA) | Native for 3q to 4q via `apply_unitary_nq`; declines 5q to 12q (`BackendUnsupported`) |
| MPS | Native, through the same swap network a multi-controlled gate uses |
| CAMPS | Native, localizing target qubits in the Clifford frame before applying to the MPS core |
| Tensor Network | Native, as one `k`-leg tensor |
| TN-BP | Declines 3+ qubit dense unitaries (`BackendUnsupported`) |
| Sparse | Native, sparse block action on stored basis amplitudes up to 128 qubits |
| MPO | Declines, 3+ qubit dense unitaries have no Pauli transfer kernel |
| Product State | Declines, it entangles its targets |
| Stabilizer, Factored Stabilizer | Decline, not Clifford |
| Stabilizer Rank, Stochastic Pauli, Deterministic Pauli, Pauli Path | Decline, no Clifford+T lowering |
| Fermionic Gaussian | Declines, requires parity-preserving Gaussian or quartic gates |
| Distributed statevector | Native once the targets are relabelled local; declines when they cannot be, since no exchange path carries a dense `k`-qubit gate |

Every decline is a `BackendUnsupported` naming the backend and the gate. The gate has no
OpenQASM spelling either: exporting a circuit that holds one raises `ExportUnsupported`.

## Shot and observable queries above the dense cap

`simulate(...).shots(n)`, `.sample_counts(n)` and `.expectation_values(...)` answer from a
dense `2^n` vector unless the backend has its own path. System memory caps the dense route
(roughly 29 qubits on a 16 GiB host; see `Limits::max_statevector_qubits` or
`PRISM_MAX_SV_QUBITS`). Backends marked `Native` answer without it and are bounded only by
their own representation. Which engine `Auto` picks for each terminal is in
[routes the tree does not show](../architecture/engine.md#routes-the-tree-does-not-show).

| Backend | Shots and counts | Expectation values |
| --- | --- | --- |
| Sparse | Native, CDF over the stored amplitudes | Native, `O(k)` over the stored amplitudes |
| MPS | Native, sequential conditional sampling | Native, one contraction over each observable's span between shared identity environments |
| CAMPS | Native, Clifford-frame sampling over the MPS core | Native, Pauli conjugated through the Clifford frame onto the MPS core |
| Factored | Native, one draw per sub-state | Native, product over the blocks |
| Product State | Native, one Bernoulli draw per qubit | Native, one closed-form factor per qubit |
| Distributed Statevector | Native, a CDF on each rank plus one scalar per rank | Native, a sandwich on each rank plus one `Allreduce` |
| Statevector | Dense (streams from amplitudes, no probability vector) | Dense |
| Real Statevector | Native, inverse-CDF walk over real amplitudes (CPU and CUDA) | Native, real amplitude Pauli sweeps (odd Y returns 0) |
| Stabilizer, Factored Stabilizer | Compiled Clifford sampler | Sparse Pauli Dynamics, exact |
| Fermionic Gaussian | Native, parallel autoregressive bitstring sampling | Native, O(R^2) for Z, ZZ, and Jordan-Wigner strings; exact overlap for general Pauli strings |
| Stochastic, Deterministic Pauli, Pauli Path | Not applicable | Native Pauli propagation |
| Tensor Network | Dense below `PRISM_MAX_PROB_QUBITS`, then native conditional sampling, one doubled-network contraction per qubit per shot | Native, one doubled-network contraction per observable over its backward light cone |
| TN-BP | Native, BFS conditional Born sampling with one-hop collapse propagation | Native, local BP environments (with 2x2 plaquette 1-loop readout) and Steiner-tree contraction |
| Density Matrix | Dense | Native, `Tr(rho P)` per observable |
| MPO | Native, sequential conditional Born sampling | Native, real Pauli basis contraction across the chain |

Native sampling is deterministic from the seed alone: the same seed and shot count give
the same bitstrings at any thread count. It does not match the dense route shot for shot,
since that route consumes its randomness on a different schedule; the distributions agree.

Every backend the crate ships has an observable path. One added later without it declines
with `BackendUnsupported` naming the engine, not the route that selected it.

`simulate(...).marginals()` escapes the dense output cap when the circuit routes straight
to an observable path, so a Clifford circuit with measurements reads its marginals off the
tableau at any width. The
[routing rules](../architecture/engine.md#routes-the-tree-does-not-show) list the cases
that fall back to the dense distribution.

Under a noise model `run()` and `marginals()` answer from the exact mixture, so both
reject a model that carries readout error: readout acts on the measurement record, not
the state, and is indexed by classical bit where a marginal is indexed by qubit. `shots`
and `sample_counts` apply it.

Expectation terminals need a unitary circuit, except on `BackendKind::DensityMatrix` and
its device sibling, which evolve a reset as a channel, with or without a noise model. The
run honours `.limits()`, `.require_exact()` and a start state, and reports the same
metadata as the circuit without its resets. A measurement, conditional or `Region` is
still rejected there.

On the distributed backend `simulate(...).run()`, the one terminal that needs the whole
distribution, rejects a register past the dense cap before running.

## What kind of answer a result is

Every result type carries a `metadata` field describing how it was produced:

| Field | Reads |
| --- | --- |
| `backend` | The engine that answered, after `Auto` routing |
| `exactness` | `Exact`, or `Approximate` with a fidelity lower bound when the engine reports one |
| `placement` | `Host` or `Device` |
| `shots` | Shots drawn, `None` for an analytic result |
| `bond` | Peak bond dimension against the cap, `None` unless MPS or MPO ran |
| `blocks` | The engine of each independent block when `backend` is `Decomposed`, ordered by each block's lowest qubit; empty otherwise |

An MPS reports the run. When its cuts discarded no more than rounding, a summed squared
weight of at most 1e-24 (one singular value at the default 1e-12 cutoff), the result is
`Exact` at any bond cap; past that it is `Approximate` with the bound from the discarded
weight. The sparse backend at a raised threshold and the bounded tensor network report the
route instead: a run of theirs that dropped nothing is still `Approximate`, with a bound
of 1.0.

For an MPS run, `bond` carries `peak`, the widest bond any cut kept over the run, and
`cap`, the configured maximum; `saturated()` reads `peak >= cap`. A run whose peak stayed
under the cap truncated nothing on the cap's account.

The bound describes the normalized state, which every read returns. A truncating MPS does
not renormalize its chain, but expectation values, shot sampling, the probability vector
and the exported statevector all rescale on read, so probabilities sum to 1 at any bond
cap. The discarded weight the bound reports is error in that state, not weight missing
from it. How the MPS computes the bound, and how a decomposed run merges its blocks'
claims, is on
[Backends](../architecture/backends.md#what-a-backend-reports-about-its-own-result).

Two tensor-network kinds decide what happens at the tensor-network memory cap. Under
`BackendKind::TensorNetwork` a contraction over the cap is sliced: legs are fixed, the
network is contracted once per assignment and summed, and the answer stays `Exact`. Every
slice repeats the whole contraction, so a query over the cap can take many times longer
than one that fits. `BackendKind::TensorNetworkBounded { tolerance }` first factors an
intermediate and keeps the new bond only as far as discarding `tolerance` of that cut's
squared weight allows, then slices whatever is still over the cap. It reports
`Approximate`, with a bound of 1 minus the discarded weights summed over the cuts of the
worst single query, and `require_exact()` rejects it by name. A query is one shot of the
sampling sweep, one observable together with the norm it is divided by, or one other
contraction such as an export. Each truncates its own copy of the network, so the loss
does not accumulate across shots or observables, though a later shot whose outcomes cut
more can still lower the bound. Cuts made drawing mid-circuit
measurements and resets count against every query.

Past the statevector cap `Auto` takes an MPS at a bounded bond dimension, unless an
expectation or marginals terminal finds the exact tensor route cheaper, since refusing
the MPS would leave an oversize circuit that is not sparse with no route at all. The
result says so. `simulate(...).require_exact()` rejects it with an error naming the
engine it would have used, and the
[engine page](../architecture/engine.md#result-provenance) says when that check runs.

`Simulate::expectation_values_reported` returns a standard error per value on a route that
estimates rather than evaluates. An evaluated route reports `Exact` and no interval, so a
caller can tell "converged" from "not estimated" without comparing a float against zero.

## Declared limits

A limit either declines by name or has no form to write; nothing here truncates an input
and answers anyway.

| Limit | What it returns |
| --- | --- |
| Kraus sets reach eight qubits | `NoiseChannel::kraus` accepts 1 to 8 qubits (`MAX_KRAUS_QUBITS = 8`), using `NoiseChannel::Kraus` for 3 to 8 qubits alongside 1q `Custom` and 2q `Kraus2q`. CPU `DensityMatrix` applies 3q to 8q channels exactly and pure state CPU backends run them as trajectory jumps; CUDA `DensityMatrixGpu` supports 1q to 2q natively and declines 3q to 8q with `BackendUnsupported` |
| Readout error acts on measurement records | `InvalidParameter` from `run`, `marginals`, `expectation_values`, and `observable_expectation` (apply via `shots` or `sample_counts`) |
| `EXP_VAL` in QEC programs must be terminal and live | `InvalidParameter` if an op follows it or its qubit was measured since its last reset |
| Subset expansion conditional expectation reaches 16 independent postselection rows | SPD and tensor-network fallback return `BackendUnsupported` past 16 rows after GF(2) reduction; CAMPS handles arbitrary row counts |
| Start mixtures require the density matrix | `IncompatibleBackend` from `initial_density_matrix` on any other backend (`Auto` included); checks `4^n` size, Hermiticity (`1e-12`), and unit trace (`1e-9`) with `InvalidParameter` (PSD is not checked) |
| Save points require `run` and a stateful route | `IncompatibleBackend` on other terminals or stateless routes (compiled samplers, stabilizer rank, Pauli propagation); `ExportUnsupported` on OpenQASM export |
| Noise inside guarded bodies needs per-shot state | `IncompatibleBackend` on density matrix (any guard), `compile_noisy`, and `ErrorChainComplex`; trajectories, stabilizer replay, and deferred Clifford shot routes support it |
| `ErrorChainComplex` and `noisy_marginals_analytical` require named Cliffords and 1q Pauli channels | `IncompatibleBackend` for conditionals, rotations (even at Clifford angles), damping, Kraus, or two-qubit channels |
| Schedule rules need static timing | `IncompatibleBackend` from `NoiseBuilder::build` when idle, detuning, or pre-measurement schedule rules meet a `Region` |

Backend width and memory caps live with the terminals that raise them, under
[Shot and observable queries above the dense cap](#shot-and-observable-queries-above-the-dense-cap).
A cap overrun raises `PrismError::ResourceLimit`, whose `knob` names the `Limits` field
that raises the cap and whose `limit_source` says whether detection, the environment, the
process default or the request set it.

## Not yet supported

| Target | Status | Notes |
| --- | --- | --- |
| ROCm (AMD GPU) | Roadmap, needs hardware | No AMD device kernels; the GPU path is CUDA-only |
| Distributed GPU | Roadmap, research | No multi-node GPU execution; it follows multi-GPU on one host |
| Multi-GPU | Roadmap, needs hardware | A GPU context binds a single device; sharding one statevector across devices also needs peer access between them to stay ahead of the host path |
