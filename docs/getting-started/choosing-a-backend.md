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

`Auto` runs structural pre-passes first, then one shared family waterfall (see
[engine.md](../architecture/engine.md#routes-the-tree-does-not-show) for exact cost
formulas). `AutoGpu` makes the same choices and places cleared dense, real, and
stabilizer workloads on CUDA with soft host fallback.

| Engine / Backend | When `Auto` picks it | Terminals | Key bounds and limits |
| --- | --- | --- | --- |
| `CompiledStabilizer` | Clifford circuits with terminal or deferrable measurements | `shots`, `sample_counts` (noiseless, Pauli noise) | Pauli guards only; non-Clifford or general noise declines |
| `HyperTableau` (internal) | Dynamic Clifford circuits/programs (`1..=256` qubits, `>= 16` shots) | Per-shot dynamic Clifford runs | 64 shots per `u64` lane; wider or `< 16` shots use `Stabilizer` |
| `FactoredStabilizer` | Clifford from 16 qubits with independent blocks (one `>= 2` qubits) | `run`, `marginals`, diagnostics | Clifford only; `PRISM_MAX_STABILIZER_CLUSTER_QUBITS` |
| `Decomposed` | From 8 qubits with independent blocks (widest `<= n - 3`) | `run`, `shots`, `marginals` | Each block enters `Auto` independently |
| `StabilizerRank` (register / branches / `FastNorm`) | Clifford+T shots from 16 qubits (or above cap), deferred shots, unitary expectations/marginals from 12 qubits when cheaper than dense | `shots`, `sample_counts`, `expectation_values`, `marginals`, `probabilities_of` (`<= 10`q) | Parts `<= 26`q (or 20+20 cut, 64 total); `FastNorm` fallback `<= 32` active T (`16,384` terms); non-deferred branches `<= 6` T above cap; never auto for `run()` |
| `ZxPhaseTeleport` | Discrete Clifford+T (`<= 2,000` ops, `>= 2` odd `pi/4`) when T count strictly drops and unlocks compiled/register execution | `shots`, `sample_counts`, `expectation_values`, `marginals` | Deterministic (`max_millis = 0`); terminal measurements only |
| `CubicPhase` (`HypergraphC3`) | Leading `H`, `CCZ`/`CCX`, trailing Cliffords (`>= 14`q below cap; any width above) | `expectation_values`, `marginals` | Exact; strict hypergraph Clifford+CCZ gate set |
| `OrbitQuotient` (`OrbitState`) | Non-Clifford with exact permutation symmetry (`TwinBlocks` from 18q below cap; `TwinBlocks`/`Ring`/`Torus` above) | `shots`, `sample_counts`, `marginals`, Z/ZZ `expectation_values` | Exact; diagonal 2q entanglers (`Cz`, `Rzz`, cphase) + 1q gates only |
| `DeterministicPauli` (exact SPD) | Clifford expectations; Clifford+T marginals from 12q after register declines | `expectation_values`, `marginals` | Exact; below cap falls back if term work exceeds dense / 64 |
| `PauliPath` | Damped noisy expectations from 10q (`<= 64` obs) when L1 bound holds | `expectation_values`, `expectation_values_sampled`, `observable_expectation` | Approximate with L1 bound; `require_exact()` rejects |
| `ProductState` | No entangling gates | All terminals | `O(n)` memory; rejects 2+ qubit entanglers |
| `Stabilizer` | All Clifford (`StabilizerGpu` from 1,000q under `AutoGpu` when batched) | All terminals | `O(n^2)` tableau; Clifford gates and Pauli noise only |
| `Sparse` | `n <= 128`: sparse-friendly or small/scaled support probe fits (from 16q below cap; any `<= 128` above, up to `2^20` entries when its gates guarantee that size and it is far cheaper than the MPS) | All terminals | `n <= 128` (`u64`/`u128`); `PRISM_MAX_SPARSE_QUBITS` |
| `TensorNetwork` (scalar) | Unitary expectations/marginals (`>= 18`q below cap at `<= 2^12` peak; above cap when cheaper than MPS) | `expectation_values`, `marginals` | Exact; `PRISM_MAX_TN_PEAK_QUBITS` |
| `Factored` | Below cap with partial subsystem independence | All terminals | `PRISM_MAX_FACTORED_MERGE_QUBITS` |
| `RealStatevector` | `AutoGpu` from 18q (real, VRAM fits); CPU at `cap + 1`, and from 20q below cap for dense real circuits | `run`, `shots`, `sample_counts`, `expectation_values`, `marginals`, `state_vector` | Real `f64` (half memory); excludes `observable_expectation`, noisy trajectories, dynamic programs, RDM/entropy |
| `Mps` | Exact 1D (`>= 20`q, bond `<= 16`, including permuted 1D paths) for shots/expectations/marginals; above-cap fallback (`auto_mps_bond_dim = 256`); auto `U(1)` TEBD prefix | All terminals | Exact if discard `<= 1e-24`; Fubini-Study bound; opt-in `Limits::min_fidelity_estimate`; `PRISM_MAX_MPS_WORKSPACE_QUBITS` |
| `Statevector` | Default exact dense below `PRISM_MAX_SV_QUBITS` (~29q on 16 GiB); leading Clifford prefix (`>= max(2n, 16)`) runs on `Stabilizer`; CUDA from 14q under `AutoGpu` | All terminals | `O(2^n)` complex `f64`; `PRISM_MAX_SV_QUBITS` |

## Tier 2: Explicit `BackendKind::*` selection

Pass `.backend(BackendKind::...)` in Rust (or `BackendKind.<name>()` in Python) to force
a backend or reach one that `Auto` never selects.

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
| `DensityMatrix` / `density_matrix()` | Exact `4^n` mixed state | Exact noisy probabilities, expectations, marginals, RDMs, shift gradients | Explicit only; half statevector cap (~14q on 16 GiB, `PRISM_MAX_DM_QUBITS`); no mid-circuit measurement under noise |
| `DensityMatrixGpu` / `density_matrix_gpu(ctx)` | CUDA `4^n` mixed state | Fast exact noisy runs up to VRAM ceiling (14q on 11 to 16 GiB) | Explicit only; `gpu` feature; no host fallback |
| `Mpo { max_bond_dim }` / `mpo(max_bond_dim=64)` | Real Pauli-basis MPO | Noisy 1D (including permuted 1D paths) and weakly entangled states past 14q | Explicit only; memoryless 1q/2q channels; no 3q+ dense unitaries, guards, leakage/drift, or pure-state diagnostics |
| `Camps { max_bond_dim }` / `camps(max_bond_dim=64)` | Clifford-augmented MPS (`C \|phi>`) | Clifford-heavy, moderate-magic circuits (`t <= n + 10` on 20 to 100q) | Explicit only; plain MPS is faster on dense rotations (Trotter, HEA) |
| `TensorNetwork` / `tensor_network()` | Exact deferred contraction with slicing | Low treewidth circuits | Slicing cap `PRISM_MAX_TN_SLICES` (default `1024`); dense output `PRISM_MAX_PROB_QUBITS` |
| `TensorNetworkBounded { tolerance }` / `tensor_network_bounded(tol)` | Truncated tensor network | Treewidth slightly past exact peak cap | Approximate; truncates before slicing; rejected by `require_exact()` |
| `TensorNetworkBp { max_bond_dim }` / `tensor_network_bp(max_bond_dim=16)` | Graph-native TN with BP + 2x2 plaquettes | 25 to 127+q heavy-hex and sparse graphs at moderate depth | Explicit only; exact on trees; approximate on deep girth-4 2D grids; dense export `<= 16`q |
| `StochasticPauli { num_samples }` / `stochastic_pauli(num_samples)` | Monte Carlo Pauli propagation (SPP) | Deep many-T circuits needing coarse marginals/expectations | Explicit only; unitary Clifford + Pauli rotations; returns standard errors |
| `DeterministicPauli { truncation }` / `deterministic_pauli(...)` | Truncated/budgeted SPD | Unitary observables with L1 error control | Unitary Clifford + Pauli rotations; `max_terms = 0` exact up to ceiling |
| `PauliPath { epsilon, max_terms }` / `pauli_path(...)` | Noisy Heisenberg Pauli propagation | Noisy expectations and shift gradients (all 1q/2q channels incl. `Custom`/`Kraus2q`) | Expectations/observables only; rejects leakage, seepage, readout; `max_terms = 0` exact |
| `StatevectorGpu`, `StabilizerGpu` | Explicit CUDA statevector / tableau | Pinning or benchmarking device runs (`gpu` feature) | Hard VRAM check above crossover (`PRISM_GPU_MIN_QUBITS=14`, `PRISM_STABILIZER_GPU_MIN_QUBITS=1000`); host fallback below |
| `StatevectorDistributed` / `statevector_distributed(ctx)` | MPI sharded exact statevector | Exact dense states wider than one host (`distributed` feature) | Explicit only; CPU only; power of two ranks; SPMD collectives |

Any Tier 1 backend can also be named explicitly via `BackendKind`.

### Permuted 1D order recovery for MPS and MPO

A nearest-neighbor 1D circuit whose qubit indices were permuted (for instance by a
compiler layout or interleaved register numbering) does not need manual relabeling before
running on `Mps` or `Mpo`. For circuits of at least 4 qubits whose two-qubit interaction
graph is a disjoint union of simple paths (maximum vertex degree 2, no cycles, and no
gates on three or more qubits, conditionals, guarded regions, or save points),
`recover_1d_order` (`src/circuit/reorder.rs`) finds the exact contiguous chain order in
$O(n + m)$ time.

On a fresh `|0...0>` state, `MpsBackend` and `MpoBackend` install that bijection directly
into `logical_to_site` and `site_to_logical` without cloning the circuit, avoiding SWAP
networks and keeping parallel nearest-neighbor TEBD active. `CircuitFingerprint` and the
`Auto` MPS cost model consult the same mapping, so permuted chains qualify for exact 1D
MPS automatic dispatch alongside natively ordered chains. Circuits already in
nearest-neighbor order, rings, stars, and graphs with vertex degree three or higher abort
the scan immediately.

## Tier 3: Standalone specialized engines (Rust and Python)

Dedicated state objects, parameter evaluators, and QEC/physics estimators outside `Simulate::backend`:

| Engine | Rust / Python entry point | Use case | Key constraints and limits |
| --- | --- | --- | --- |
| `RealStatevectorBackend` | Rust: `RealStatevectorBackend::new(seed)`, `.with_gpu(ctx)`, `promote_to_complex` (Python: auto) | Direct real `f64` dense state control | Strictly real computational-basis matrices |
| MPO + DAOE | Rust: `MpoBackend::infinite_temp_autocorrelator_daoe` (`DaoeOptions`) | Late-time infinite-temperature autocorrelators `2^{-n} Tr(B(t) A(0))` | Strictly infinite-temperature autocorrelators, never pure-state quenches `<0^n\|O(t)\|0^n>`; default `l_star = 3` |
| `SpectralDmState` + GPU adjoint | Rust: `SpectralDmState`, `run_spectral_dm_gradient`, `run_spectral_dm_gradient_with_gpu` (`gpu`) | Low-rank noisy evolution and reverse-mode noisy adjoint gradients | `n <= 26` (DM export `<= 12`); `O(r * 2^n)`, default `max_rank = 32`; `discarded_trace` L1 bound |
| `MitM` | Rust: `run_mitm_observable`, `run_mitm_weighted_observable`, `run_mitm_hamiltonian_parallel` | Split unitary depth between forward MPS and backward SPD | Unitary Clifford + Pauli rotations; certified bound; defaults `mps_max_bond_dim = 128`, SPD `16_384` |
| `TrigonometricSurrogate` | Rust: `PreparedCircuit::compile_surrogate`, `TrigonometricSurrogate` (`SurrogateOptions`) | Two-site TCI parameter surrogate for microsecond evals and analytic gradients | Deterministic oracle only (`StochasticPauli` rejected); defaults `max_degree_per_param = 8`, `max_bond_dim = 24`, `max_oracle_calls = 50_000` |
| `PauliDagAd` | Rust & Python: `PauliDagAd`, `run_noisy_expectation_gradient` (`PauliDagOptions`) | Reverse-mode noisy gradients on a compiled Pauli DAG | Standard 1q/2q channels (incl. `Custom`/`Kraus2q`); default `max_terms = 4096` (`0` exact) |
| `CompiledPauliQuotient` | Rust & Python: `PreparedCircuit::compile_pauli_quotient` (`PauliQuotientOptions`); Rust: `run_pauli_quotient` | Exact expectation and gradient replay over many bindings, past the statevector cap where few flips remain at each cut | Unitary Clifford + Pauli rotations on `\|0...0>`, no noise; hard limits, default `max_terms = 2^20` |
| `SuperSiteState` | Rust: `SuperSiteState::new`, `SuperSiteState::new_with_gpu` (`gpu`) (`SuperSiteOptions`) | Clustered dense patches linked by MPS bonds | Explicit partition; `<= 24`q/patch; default `max_bond_dim = 16`, 4 GiB cap |
| `CoherentSurfaceSimulator` | Rust: `CoherentSurfaceSimulator`, `CoherentSurfaceCode`, `CoherentBmpsOptions` | Coherent rotated surface-code logical channels and bMPS syndrome sampling | Odd `3 <= d <= 15` (`MAX_COHERENT_SURFACE_DISTANCE`); unitary + CPTP amplitude damping |
| `MajoranaSurfaceOracle` | Rust: `MajoranaSurfaceOracle`, `MajoranaSplittingOptions` | Exact fermionic Majorana logical Kraus oracle + coherent splitting | Odd `3 <= d <= 25` (`MAX_MAJORANA_SURFACE_DISTANCE`); coherent `Rz` noise |
| Bravyi-Vargo `Splitting` | Rust & Python: `estimate_logical_error_rate_splitting` on all four decoders (`SplittingOptions`) | Rare logical error rates (`10^-8` to `10^-15`) | Annealed Metropolis-Hastings splitting; `num_walkers >= 2` |
| `OrbitState` | Rust: `OrbitState`, `simulate_orbit` (`OrbitOptions`) (Python: auto) | Direct permutation symmetry quotient (`TwinBlocks`, `Ring`, `Torus`) | Exact symmetry; diagonal 2q entanglers; default `max_dimension = 2^22` |
| `CubicPhaseState` / `HypergraphC3` | Rust: `CubicPhaseState`, `HypergraphC3` (`CubicPhaseOptions`) (Python: auto) | Direct third-level Clifford+CCZ hypergraph and phase-polynomial states | Clifford + diagonal C3 gates; defaults `max_rank = 1024`, `max_cubic_terms = 16_384` |
| `AmplitudeEvaluator` | Rust: `AmplitudeEvaluator::new`, `.amplitudes` (Python: none) | Exact `<x\|U\|0^n>` for chosen bitstrings of circuits past the dense width that are mostly reversible or diagonal | Unitary circuits only; refuses past `max_amplitude_branches = 20` (`2^20` rays) |
| `ZxTeleport` | Rust: `Circuit::zx_phase_teleport` (`ZxTeleportOptions`) (Python: auto) | Standalone ZX phase teleportation to reduce T/rotation counts | Terminal measurements only; respects `max_ops` and `max_millis` |
| `U(1)` MPS | Automatic inside `MpsBackend` (Rust & Python) | Particle-number (`Sz`) conserving 1D chains (XXZ, Hubbard) | Auto from `\|0...0>` (`n >= 4`, `>= 2` entanglers); hands off to dense MPS if symmetry breaks |
| `HyperTableau` | Automatic inside dynamic Clifford runner (Rust & Python) | Branchless 64-shot packed dynamic Clifford runs | Auto for `1 <= n <= 256` and `>= 16` shots |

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
| Distributed Statevector | $O(2^{n-p})$ per rank (`2^p` ranks) | Aggregate RAM across a power of two MPI ranks (`distributed` feature) |

Every cap derives from one detected [memory budget](../architecture/backends.md#memory-budget).
The [Capability and Support Matrix](../guides/capabilities.md) covers CPU, SIMD, CUDA, and
MPI support per backend, and the [architecture reference](../architecture/backends.md)
documents the internals.

Next: work through a task end to end in the [Tutorials](../tutorials/index.md).
