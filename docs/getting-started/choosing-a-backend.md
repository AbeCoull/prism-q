# Choosing a Backend

By default PRISM-Q inspects each circuit and terminal query and picks a backend
automatically (`BackendKind::Auto`). Override it with an explicit `BackendKind` when a
workload has known structure outside the automatic rules, or reach for a standalone
specialized engine when solving a targeted physics, variational, or QEC problem.

The engines are organized into three tiers:

1. **Tier 1 (Automatic `Auto` / `AutoGpu`)**: engines selected silently from circuit
   shape, memory caps, and terminal type.
2. **Tier 2 (Explicit `BackendKind::*`)**: backends and propagation engines that require
   naming through `.backend(...)`.
3. **Tier 3 (Standalone Specialized Engines)**: dedicated Rust and Python APIs outside
   the `Simulate` builder for targeted workloads.

## Quick start: let `Auto` choose

```rust
use prism_q::simulate;

let result = simulate(&circuit).seed(42).run().unwrap();   // BackendKind::Auto
```

Inspect what `Auto` would choose before running via `simulate(&circuit).plan(query)`, or
read `result.metadata.backend` and `result.metadata.reason` after execution. To force an
exact answer and refuse any approximate fallback past the memory cap, add
`.require_exact()`.

## Tier 1: What `Auto` and `AutoGpu` pick silently

`Auto` checks specialized structural passes first, then falls through one shared
selection waterfall. `AutoGpu` makes the same structural choices and accelerates cleared
dense, real, and stabilizer workloads on CUDA with soft host fallback.

| Engine / Backend | When `Auto` picks it | Terminals | Key bounds and limits |
| --- | --- | --- | --- |
| `CompiledStabilizer` (compiled / frame / guarded sampler) | Clifford circuits whose measurements are terminal or defer to terminal | `shots`, `sample_counts` (noiseless and Pauli noise) | Pauli guards only; non-Clifford or general noise declines |
| `HyperTableau` (internal) | Dynamic Clifford circuits and programs up to 64 qubits | Per-shot dynamic Clifford runs | `n <= 64` qubits; wider circuits use `StabilizerBackend` |
| `FactoredStabilizer` | Clifford circuits from 16 qubits with independent blocks (at least one block of 2+ qubits) | `run`, `marginals`, diagnostics | Clifford only; cluster merge cap `PRISM_MAX_STABILIZER_CLUSTER_QUBITS` |
| `Decomposed` | Circuits from 8 qubits splitting into independent blocks whose widest block is at least 3 qubits below `n` | `run`, `shots`, `marginals` | Each block enters `Auto` independently |
| `StabilizerRank` (Clifford register / branches) | Clifford+T terminal shots from 16 qubits (or above cap), deferred mid-circuit shots, and unitary expectations/marginals from 12 qubits (or above cap) when cheaper than dense | `shots`, `sample_counts`, `expectation_values`, `marginals`, `probabilities_of` (`<= 10` qubits) | Register parts up to 26 qubits (or 20+20 cut, 64 total); in-place mid-circuit branches up to 6 T gates above cap; never auto for `run()` |
| `ZxPhaseTeleport` (`RouteRule::ZxPhaseTeleport`) | Discrete Clifford+T circuits (at most 2,000 ops, at least 2 odd `pi/4` angles) when bounded ZX teleportation strictly lowers T count and unlocks compiled Clifford or register execution | `shots`, `sample_counts`, `expectation_values`, `marginals` | Deterministic budget (`max_millis = 0`); terminal measurements only |
| `CubicPhase` (`HypergraphC3`) | Unitary circuits built from leading `H`, `CCZ` (or `H`-conjugated `CCX`), and trailing Cliffords (from 14 qubits below cap, any width above cap) | `expectation_values`, `marginals` | Exact; strict hypergraph Clifford+CCZ gate set |
| `OrbitQuotient` (`OrbitState`) | Non-Clifford circuits with exact permutation symmetry (`TwinBlocks` from 18 qubits below cap at reduced dim `<= 16,384` and `>= 64x` compression; `TwinBlocks`, `Ring`, `Torus` above cap) | `shots`, `sample_counts`, `marginals`, Z/ZZ `expectation_values` | Exact; diagonal 2q entanglers (`Cz`, `Rzz`, controlled phase) and 1q gates only |
| `DeterministicPauli` (exact SPD) | Unitary Clifford expectations; unitary Clifford+T marginals from 12 qubits after register parts decline | `expectation_values`, `marginals` | Exact; below cap falls back to the waterfall if term work exceeds dense work / 64 |
| `PauliPath` | Damped noisy expectations from 10 qubits (at most 64 observables) when channel damping outpaces non-Clifford rotations and the L1 truncation bound holds | `expectation_values`, `expectation_values_sampled`, `observable_expectation` | Approximate with L1 certificate; sampled mode falls back to trajectories if uncertified; `require_exact()` rejects |
| `ProductState` | Circuits with no entangling gates | All terminals | `O(n)` memory; rejects any 2+ qubit entangling gate |
| `Stabilizer` | Clifford circuits (`StabilizerGpu` from 1,000 qubits under `AutoGpu` when measurement runs stay batched) | All terminals | `O(n^2)` tableau; Clifford gates and Pauli noise only |
| `Sparse` | Above cap (`n <= 128`) when sparse friendly, `2^B <= sparse_cap`, or small/scaled probe fits; below cap (`16..=128` qubits) when `2^B <= 256` or 256-entry probe fits | All terminals | `n <= 128` (`u64` / `u128` keys); entry cap `PRISM_MAX_SPARSE_QUBITS` |
| `TensorNetwork` (bounded scalar) | Unitary expectations and marginals from 18 qubits below cap (`<= 2^12` peak) or above cap when cheaper than MPS within `PRISM_MAX_TN_PEAK_QUBITS` | `expectation_values`, `marginals` | Exact; declines if peak bound or MPS cost budget is exceeded |
| `Factored` | Below cap when partial subsystem independence is detected | All terminals | Merges blocks on demand up to `PRISM_MAX_FACTORED_MERGE_QUBITS` |
| `RealStatevector` | Under `AutoGpu` from 18 qubits when real and VRAM fits; on CPU at `cap + 1` (exact vs approximate MPS) and below cap from 20 qubits for eligible dense real circuits | `run`, `shots`, `sample_counts`, `expectation_values`, `marginals`, `state_vector` | Real `f64` amplitudes (half memory of complex); excludes `observable_expectation`, noisy trajectories, dynamic programs, RDM/entropy |
| `Mps` (exact below cap / bounded above cap) | Below cap from 20 qubits when nearest-neighbor 1D exact bond is at most 16 (`exact: true`, `shots` / `expectation_values` / `marginals`); above cap fallback (`auto_mps_bond_dim`, default 256). Automatically engages the internal `U(1)` block-sparse parallel TEBD prefix when gates conserve `Sz` | All terminals | Exact when discarded weight `<= 1e-24`; reports Fubini-Study `fidelity_lower_bound`; workspace cap `PRISM_MAX_MPS_WORKSPACE_QUBITS` |
| `Statevector` (with temporal Clifford prefix) | Default exact dense backend below `PRISM_MAX_SV_QUBITS` (approx 29 qubits on 16 GiB); runs leading Clifford prefixes of at least `max(2n, 16)` gates on `Stabilizer` first; CUDA from 14 qubits under `AutoGpu` | All terminals | `O(2^n)` complex `f64`; `PRISM_MAX_SV_QUBITS` |

## Tier 2: Explicit `BackendKind::*` selection

Pass `.backend(BackendKind::...)` in Rust (or `BackendKind.<name>()` in Python) to force
a backend or reach a backend that `Auto` never selects.

```rust
use prism_q::{simulate, BackendKind};

let result = simulate(&circuit)
    .backend(BackendKind::Camps { max_bond_dim: 64 })
    .seed(42)
    .run()
    .unwrap();
```

| `BackendKind` (Rust / Python) | Role | Best for | Key constraints and limits |
| --- | --- | --- | --- |
| `DensityMatrix` / `density_matrix()` | Exact `4^n` mixed state | Exact noisy probabilities, expectations, marginals, RDMs, and parameter-shift gradients | Explicit only; half the statevector cap (14 qubits on 16 GiB, `PRISM_MAX_DM_QUBITS`); no mid-circuit measurement under noise |
| `DensityMatrixGpu` / `density_matrix_gpu(ctx)` | CUDA `4^n` mixed state | Fast exact noisy simulation up to VRAM ceiling (14 qubits on 11 to 16 GiB) | Explicit only; `gpu` feature; no host fallback |
| `Mpo { max_bond_dim }` / `mpo(max_bond_dim=64)` | Real Pauli basis Matrix Product Operator | Noisy 1D and weakly entangled mixed states past the 14-qubit density matrix ceiling | Explicit only; memoryless 1q/2q channels; declines 3+ qubit dense unitaries, guarded regions, leakage/drift, pure state diagnostics |
| `Camps { max_bond_dim }` / `camps(max_bond_dim=64)` | Clifford-augmented MPS (`C \|phi>`) with OFD and 20-coset disentangling | Circuits with mostly Clifford gates and moderate magic (roughly `t <= n + 10` on 20 to 100 qubits) where plain MPS saturates | Explicit only; plain MPS is faster on dense rotation circuits (Trotter, HEA) |
| `TensorNetwork` / `tensor_network()` | Exact deferred contraction with slicing | Low treewidth circuits where contraction beats dense or MPS | Exact via slicing up to `PRISM_MAX_TN_SLICES` (default 1024); dense output capped by `PRISM_MAX_PROB_QUBITS` |
| `TensorNetworkBounded { tolerance }` / `tensor_network_bounded(tol)` | Truncated tensor network contraction | Treewidth slightly past exact peak cap | Approximate; truncates before slicing; rejected by `require_exact()` |
| `TensorNetworkBp { max_bond_dim }` / `tensor_network_bp(max_bond_dim=16)` | Graph-native tensor network with simple update SVD and belief propagation (plus 2x2 plaquette 1-loop readout) | 25 to 127+ qubit high girth heavy-hex and sparse graph approximate simulation at moderate depth | Explicit only; exact on trees; approximate on loopy girth-4 2D grids at deep circuits; dense export capped at 16 qubits |
| `StochasticPauli { num_samples }` / `stochastic_pauli(num_samples)` | Monte Carlo backward Pauli propagation (SPP) | Deep circuits with many non-Clifford rotations needing coarse marginals or expectations | Explicit only; unitary Clifford plus Pauli rotations; returns standard errors |
| `DeterministicPauli { truncation }` / `deterministic_pauli(...)` | Truncated or budgeted backward Pauli propagation (SPD) | Unitary observables with controlled L1 truncation error (`Threshold` or `Budget`) | Unitary Clifford plus Pauli rotations; `max_terms = 0` is exact up to internal term ceiling |
| `PauliPath { epsilon, max_terms }` / `pauli_path(...)` | Noisy Heisenberg Pauli propagation | Noisy expectation values and shift gradients on wide circuits (all 1q/2q channels including `Custom` and `Kraus2q`) | Expectations and observables only; rejects leakage, seepage, readout error; `max_terms = 0` is exact |
| `StatevectorGpu`, `StabilizerGpu` / `statevector_gpu(ctx)`, `stabilizer_gpu(ctx)` | Explicit CUDA statevector or tableau | Benchmarking or pinning device execution (`gpu` feature) | Hard VRAM error above crossover (`PRISM_GPU_MIN_QUBITS=14`, `PRISM_STABILIZER_GPU_MIN_QUBITS=1000`); falls back to host below crossover |
| `StatevectorDistributed` / `statevector_distributed(ctx)` | MPI sharded exact statevector | Exact dense states wider than one machine's RAM (`distributed` / `distributed-mpi` feature) | Explicit only; CPU only; rank count must be a power of two; SPMD collective calls |

Any Tier 1 backend (`Statevector`, `Stabilizer`, `FactoredStabilizer`, `Sparse`, `Mps`,
`ProductState`, `Factored`, `StabilizerRank`) can also be selected explicitly through
`BackendKind` for benchmarking or reproducibility.

## Tier 3: Standalone specialized engines (Rust and Python)

These engines live outside `Simulate::backend` because they expose specialized state
objects, cached parameter evaluators, or QEC and physics estimators.

| Engine | Rust entry point | Python entry point | Use case | Key constraints and limits |
| --- | --- | --- | --- | --- |
| `RealStatevectorBackend` | `RealStatevectorBackend::new(seed)` (plus `circuit_is_real`, `promote_to_complex`, `.with_gpu(ctx)`) | Automatic via `Auto` / `AutoGpu` | Direct control of real `f64` dense states, GPU real offload, or promotion to complex during a run | Strictly real gate matrices in computational basis |
| MPO + DAOE | `MpoBackend::infinite_temp_autocorrelator_daoe` (`DaoeOptions`) | Rust only | Late-time infinite-temperature Pauli autocorrelators on 1D noisy or chaotic chains | Applies artificial dissipation above Hamming weight `l_star` (`DaoeOptions`); 1D chain geometry |
| `SpectralDmState` + GPU adjoint | `SpectralDmState`, `run_spectral_dm_gradient`, `run_spectral_dm_gradient_with_gpu` (`gpu`) | Rust only | Exact low-rank noisy evolution and O(1) pass noisy adjoint gradients for variational circuits | Cost scales with spectral rank `r` (`r * 2^n`); best when noise keeps rank low or moderate |
| `MitM` (meet in the middle) | `run_mitm_observable`, `run_mitm_weighted_observable`, `run_mitm_hamiltonian_parallel` (`MitmOptions`) | Rust only | Exact or budgeted unitary expectations splitting depth between forward Schrödinger state and backward Heisenberg Pauli sum | Unitary Clifford plus Pauli rotations; trades forward state memory against backward Pauli branching |
| `TrigonometricSurrogate` | `TrigonometricSurrogate` (`SurrogateOptions`) | Rust only | Compile parameterized circuits once into a trigonometric polynomial (or TCI surrogate) for microsecond repeated parameter evaluations | Unitary parameterized Pauli rotations; build cost grows with Pauli branch count under truncation |
| `PauliDagAd` | `PauliDagAd`, `run_noisy_expectation_gradient` (`PauliDagOptions`) | `PauliDagAd`, `run_noisy_expectation_gradient` (`PauliDagOptions`) | Reverse-mode automatic differentiation on the Pauli propagation DAG for noisy variational gradients | Supports standard 1q/2q channels; exact when untruncated, L1 bounded when truncated |
| `SuperSiteState` | `SuperSiteState` (`SuperSiteOptions`) | Rust only | Super-site statevector tensor network grouping qubit clusters into dense blocks linked by MPS bonds | Explicit cluster partition; best for clustered topologies with dense intra-cluster and weak inter-cluster entanglement |
| `CoherentSurfaceSimulator` (bMPS) | `CoherentSurfaceSimulator`, `CoherentSurfaceCode`, `CoherentBmpsOptions` | Rust only | Coherent rotated surface code logical channels and syndrome sampling via boundary MPS contraction | Distance capped at `MAX_COHERENT_SURFACE_DISTANCE`; coherent Pauli and Z rotation errors |
| `MajoranaSurfaceOracle` | `MajoranaSurfaceOracle`, `MajoranaSplittingOptions` | Rust only | Exact fermionic Majorana Gaussian logical Kraus oracle and coherent rare-event splitting for surface codes | Distance capped at `MAX_MAJORANA_SURFACE_DISTANCE`; matchgate and coherent Z rotation noise |
| Bravyi-Vargo `Splitting` | `estimate_logical_error_rate_splitting` on `UnionFindDecoder`, `MatchingDecoder`, `BpOsdDecoder`, `TesseractDecoder`, `MajoranaSurfaceOracle` (`SplittingOptions`) | `estimate_logical_error_rate_splitting` on decoders (`SplittingOptions`, `SplittingEstimate`) | Estimating rare logical error rates (`10^-8` to `10^-15`) where direct Monte Carlo requires too many shots | Uses Metropolis-Hastings splitting chains across annealed error scales |
| `OrbitState` | `OrbitState`, `simulate_orbit` (`OrbitOptions`) | Automatic via `Auto` (`OrbitQuotient`) | Direct access to permutation symmetry quotient states (`TwinBlocks` Dicke, `Ring`, `Torus`) | Exact symmetry required; diagonal 2q entanglers (`Cz`, `Rzz`, controlled phase) |
| `CubicPhaseState` / `HypergraphC3` | `CubicPhaseState`, `HypergraphC3` (`CubicPhaseOptions`) | Automatic via `Auto` (`CubicPhase`) | Direct Clifford+CCZ hypergraph and cubic phase simulation | Clifford plus diagonal third-level (`CCZ`/`T` hypergraph) circuits |
| `ZxTeleport` | `Circuit::zx_phase_teleport` (`ZxTeleportOptions`) | Automatic via `Auto` (`ZxPhaseTeleport`) | Standalone ZX phase teleportation pass to reduce non-Clifford T and rotation counts before simulation | Best on discrete Clifford+T and phase gadget circuits; respects op, vertex, and time budgets |
| `U(1)` MPS | Automatic inside `MpsBackend` | Automatic inside `MpsBackend` | Particle number (`Sz`) conserving 1D chains (XXZ, Hubbard, number conserving ansatze) | Triggers automatically from `\|0...0>` on leading adjacent U(1) conserving layers; falls back directly to dense MPS if symmetry breaks |
| `HyperTableau` | Automatic inside `sim` dynamic Clifford runner | Automatic inside `sim` / `QecProgram` | Fast bit-packed dynamic Clifford circuits with mid-circuit measurements, resets, and conditionals | Automatic for `n <= 64` qubits; wider circuits use `StabilizerBackend` |

## Scaling overview

| Backend | Memory | Ceiling |
| --- | --- | --- |
| Statevector | $O(2^n)$ (`16 * 2^n` bytes) | Half of physical RAM (approx 29 qubits on 16 GiB, `PRISM_MAX_SV_QUBITS`) |
| Real Statevector | $O(2^n)$ (`8 * 2^n` bytes) | One qubit wider than complex statevector (`cap + 1`) |
| Stabilizer | $O(n^2)$ | Thousands of qubits |
| Factored Stabilizer | $O(n^2)$ per cluster | Thousands of qubits |
| Sparse | $O(k)$ nonzero | Up to 128 qubits (`u64` / `u128`), bounded by `PRISM_MAX_SPARSE_QUBITS` |
| MPS / CAMPS | $O(n\chi^2)$ | Large $n$, bounded $\chi$ (`PRISM_MAX_MPS_WORKSPACE_QUBITS`) |
| MPO | $O(n\chi^2)$ real `f64` | 14 to 100+ noisy qubits with bounded operator entanglement |
| Product State | $O(n)$ | Unbounded |
| Tensor Network | Set by contraction order | Peak intermediate under `PRISM_MAX_TN_PEAK_QUBITS`; dense readout under `PRISM_MAX_PROB_QUBITS` |
| TN-BP | $O(n \cdot 2\chi^{\text{deg}})$ | 25 to 127+ qubits on sparse / heavy-hex graphs |
| Factored | $O(2^k)$ per block | Largest merged block (`PRISM_MAX_FACTORED_MERGE_QUBITS`) |
| Density Matrix | $O(4^n)$ (`16 * 4^n` bytes) | Half the statevector cap (14 qubits on 16 GiB, `PRISM_MAX_DM_QUBITS`) |

Every cap derives from one detected [memory budget](../architecture/backends.md#memory-budget).
The [Capability and Support Matrix](../guides/capabilities.md) covers CPU, SIMD, CUDA, and
MPI support per backend, and the [architecture reference](../architecture/backends.md)
documents the internals.

Next: work through a task end to end in the [Tutorials](../tutorials/index.md).
