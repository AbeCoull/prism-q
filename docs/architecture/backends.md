# Backends

PRISM-Q ships CPU backends for statevector, real statevector, stabilizer, factored
stabilizer, sparse, MPS, CAMPS, product state, tensor network, tensor-network belief
propagation (TN-BP), factored, density matrix and MPO. The statevector, real statevector,
stabilizer and density matrix also run on CUDA (with opt-in cuSOLVER SVD offload for MPS),
and the `distributed` feature adds a statevector sharded across MPI ranks. Four Clifford+T
engines (stabilizer rank, SPP, SPD and the Pauli path) hold no state and sit beside the
backends. The [simulation engine](./engine.md) picks a backend unless the caller names
one, and never picks CAMPS, the density matrix, MPO, TN-BP or the distributed backend.
[Choosing a Backend](../getting-started/choosing-a-backend.md) covers the same ground by
task.

Scroll wide circuit figures horizontally, or focus them and use the arrow keys.
Open the full SVG for gate tooltips; rotation angles are in radians.

<figure class="circuit-figure">
<div class="circuit-scroll" role="region" aria-label="GHZ circuit" tabindex="0">
<img src="../diagrams/ghz_5.svg" alt="A Hadamard followed by a chain of four controlled X gates across five qubits.">
</div>
<figcaption>GHZ preparation uses Clifford gates and routes to a stabilizer backend. <a href="../diagrams/ghz_5.svg">Open full SVG</a>.</figcaption>
</figure>

## Reset semantics

`reset` is the channel `rho -> |0⟩⟨0| ⊗ tr_q rho` on every backend: the qubit is traced
out and replaced by `|0⟩`, leaving the rest of the register in the mixture the trace
produces. Projecting onto `|0⟩` and renormalizing agrees with it only when the qubit is
unentangled; otherwise projection also collapses its partners into the branch correlated
with `|0⟩`. Resetting qubit 1 of a Bell pair leaves `⟨Z0⟩ = 0` under the channel and
`⟨Z0⟩ = 1` under projection.

A pure-state backend runs one trajectory instead: sample the outcome, collapse onto it,
and apply X when it is 1, consuming one draw from its RNG stream. Averaged over shots that
is the channel. The density matrix applies the channel directly, with no draw.
`tests/integration/reset_channel.rs` pins the contract across backends.

## Memory budget

A backend whose state would not fit returns `PrismError::ResourceLimit` instead of
handing work to another. The error names the backend, the requirement, the cap, the layer
that set the cap, and the `Limits` field and environment variable that override it.
`BackendKind::Auto` chooses from circuit structure before any backend is constructed. The
check lives in `Backend::init`, so `run_on` gets the same guard as `simulate`.

The statevector cap comes from detected physical memory: half of it is the budget, and
the cap is the widest register whose `2^n` `Complex64` amplitudes fit, so 29 qubits on a
16 GiB host and 30 on 32 GiB. `PRISM_MAX_SV_QUBITS` overrides it with a qubit count, and
an unparseable value warns and leaves detection in charge rather than disabling the cap.
When detection itself fails every cap is disabled, with a warning on stderr, since a
guessed budget is worse than an unknown one: a register too wide for the machine then
aborts on allocation rather than routing to another backend. `src/limits/memory.rs`
holds the derivation, and [Performance and SIMD](../guides/performance.md#limits-also-settable-in-code)
lists every `Limits` field, environment variable, and default.

Each cap resolves through four layers, highest first: the request's `Limits`
(`Simulate::limits`), the process default (`set_default_limits`), the environment, and
detection. A layer that sets `memory_budget_bytes` re-derives every cap from that budget
and discards the per-cap values below it, so a wide `PRISM_MAX_SV_QUBITS` cannot lift a
cap past a tenant budget. Other controls (`max_tn_slices`, `auto_mps_bond_dim`,
`max_qec_reference_qubits`, `max_amplitude_branches`, and `min_fidelity_estimate`)
survive a budget. Caps resolve once per request and travel with the backend. No gate
kernel reads them.

The five growth caps (sparse, factored, MPS, tensor network, factored stabilizer) are
independent of `PRISM_MAX_SV_QUBITS`. Those backends exist to run above the statevector
cap, so lowering it to steer routing must not shrink what they hold. Their defaults come
from the same detected budget. The factored stabilizer cap is the only one that is not a
`2^n` amplitude count: a cluster costs `O(n^2 / 64)` words, and a dense cap would hold it
to a qubit ceiling Clifford circuits pass routinely.

The density-matrix cap is the tighter of its own override and half the statevector cap,
computed in one place so dispatch validation and the `init` guard agree. Raising
`PRISM_MAX_DM_QUBITS` past that bound needs `PRISM_MAX_SV_QUBITS` raised too, and the
rejection says so, naming the density matrix rather than the statevector it allocates
internally.

Parallel noisy trajectories are the one path holding several states: each Rayon thread
runs its own backend, so peak memory is `threads * state(n)`. The path is limited to
circuits below 14 qubits; above that, trajectories run serially under the ordinary cap.
Pauli-noise runs grouped by error pattern follow the same rule and add a pattern table
plus 16 bytes a shot, with no `2^n` outcome table. Damping runs sharing a no-jump prefix
hold a walked state beside each shot state, so above the split width they run only where
two states fit. The distributed statevector runs trajectories serially at every width,
one slice per rank re-initialized per shot, and groups no error patterns.

Three backends grow after `init`, and each checks before allocating:

- a factored merge checks the merged block width against the merge cap;
- the sparse backend checks a branching gate's worst fan-out against the entry cap, so a
  rejection can fire one gate early on a state that would have deduplicated below it;
- MPS gate application checks its live contraction buffers against the workspace cap.
  That bounds the workspace, not `max_bond_dim`: a large bond cap is fine while bonds
  stay small.

## Statevector

Full-state simulation in a flat `Vec<Complex64>` of 2^n amplitudes. The primary backend
up to the memory cap, 29 qubits on a 16 GiB host.

Gate kernels use enum dispatch with specialized routines for CX, CZ, SWAP, Cu, MCU, Rzz,
BatchRzz, BatchPhase, DiagonalBatch, MultiFused and PauliRot. PauliRot is one pass over
`(j, j ^ xmask)` pairs for `exp(-i θ P / 2)`, or a parity-phase sweep for a Z-only
string; backends without the kernel receive the CNOT-ladder lowering from
`expand_pauli_rotations`. Single-qubit gates go through `PreparedGate1q` with FMA SIMD.

MultiFused runs a tiled kernel whose tile sizes come from the cache topology the OS
reports (see the [performance guide](../guides/performance.md)), with a cheaper path for
an all-diagonal batch.

Rayon parallelism starts at 15 qubits with `par_chunks_mut` and `MIN_PAR_ELEMS = 4096`
per task. BMI2 `_pext_u64` speeds BatchPhase, BatchRzz and DiagonalBatch LUT indexing.

Normalization is deferred: `pending_norm` accumulates the factors a measurement collapse
or a no-jump damping branch would rescale by, instead of sweeping the state each time.

## Real Statevector

Real `Vec<f64>` statevector holding 2^n amplitudes at 8 bytes per amplitude, half the
footprint of `StatevectorBackend`. Fits one extra qubit under the memory cap and packs
2^15 amplitudes into a 256 KiB L2 tile for subcube gather and scatter.

Supports circuits whose gate matrices are strictly real in the computational basis (`H`,
`X`, `Z`, `Ry`, `Cx`, `Cz`, `Swap`, odd `Y` `PauliRot`, and real fused, controlled, or
dense unitaries). Use `circuit_is_real` to screen a circuit before execution, and
`RealStatevectorBackend::promote_to_complex` to hand off a real state to
`StatevectorBackend` with zero precision loss.

## Stabilizer

Aaronson-Gottesman bit-packed tableau for Clifford circuits, O(n²) time and space,
scaling to thousands of qubits. Kernels use wordwise bit operations and `popcount` for
phases. Supports H, S, Sdg, SX, SXdg, X, Y, Z, Id, CX, CZ, SWAP, measurement, reset and
classical conditionals. Destabilizer rows materialize lazily, when probabilities are
requested.

On 256 qubits and up, a run of Clifford gates with at least one cross-word two-qubit
gate per tableau word moves to a column-major copy of the gate rows: one 64x64 bit-block
transpose each way, and each gate updates its qubits' columns, O(n/64) words, instead of
a pass over every row. The run ends at the first measurement, reset, region or
non-Clifford instruction.

Probability extraction is coset enumeration with GF(2) Gaussian elimination, O(2^k) in
the number k of non-diagonal generators rather than O(2^n).

`export_tableau` returns the rows as `(words, phases)` and `init_from_tableau` accepts the
same pair, for a warm start or a checkpoint. Packing: `2n + 1` rows of `2 * ceil(n / 64)`
`u64` words, destabilizer rows `0..n`, stabilizer rows `n..2n`, then a scratch row the
importer ignores. Each row is its X words then its Z words, with qubit `q` at bit `q % 64`
of word `q / 64`, and `phases[r]` is true when row `r` carries sign -1. The import checks
lengths and that destabilizer `i` anticommutes with stabilizer `i`, nothing more: rows
that break the rest of the commutation structure give wrong outcomes silently. The random stream restarts from the importing backend's seed. The factored stabilizer
imports the pair as one cluster, held to the merged-cluster cap, and exports every
cluster into the joint layout.

For multi-shot dynamic Clifford circuits and `DynamicProgram` runs of 1 to 256 qubits
and at least 16 shots, the runtime automatically dispatches to `HyperTableau`
(`src/engines/hyper_tableau.rs`): a qubit-major predicated tableau that packs 64
independent shots per `u64` word and evaluates conditional gates, guarded regions, and
dynamic branches branchlessly with exact RNG parity against `StabilizerBackend`.

## Factored Stabilizer

`FactoredStabilizerBackend` keeps one tableau per cluster, starting at one qubit per
cluster. A 2q gate across clusters merges their tableaux; measurement and reset can split
independent tableaux apart again, so product structure never pays for the joint tableau.
`Auto` takes it for Clifford circuits of at least 16 qubits that split into blocks.

## Sparse

Keys (`u64` up to 64 qubits, `u128` up to 128 qubits) with their amplitudes, for states
with few non-zero entries, O(k) memory. Permutation gates rewrite the keys of a flat list
in place. An `FxHashMap` (the crate's multiply-xor hasher) is built when a gate has to
merge amplitudes or a query has to look up a partner entry. After gates that can
shrink or cancel amplitudes, entries with |a|² at or below a pruning threshold (1e-28,
roundoff level) are removed and the rest rescaled to keep the norm. A run with the
threshold raised above the default reports `Approximate` with a fidelity bound from the
dropped weight. Dense `Gate::Unitary` gates up to four qubits act directly on the sparse
map.

An entry costs about 16 times a dense amplitude, so a state holding more than roughly a
sixteenth of its basis runs slower than a dense vector of the same width. There is no
mid-run handoff to the statevector: an explicitly selected sparse run on a densifying
circuit degrades in place. Automatic dispatch picks this backend above the statevector
cap and, from 16 qubits below the cap, when structural branching bounds or a bounded
256-entry dry-run probe prove the active support stays small. A run that branches past
the entry cap rejects the gate. Circuits wider than 128 qubits are rejected at `init`,
and automatic dispatch sends them to MPS.

## MPS (Matrix Product State)

Chain of rank-3 tensors with adaptive bond dimension (default max 256), O(n·χ²) memory.
Single-qubit gates absorb with FMA SIMD over bond-dimension slices. Two-qubit gates
contract adjacent sites, apply, and SVD-truncate back; non-adjacent gates route through
SWAP chains. Gauge moves use CholeskyQR2 when well conditioned and blocked Householder QR
otherwise. Two-qubit splits bypass SVD via a shifted Cholesky full-rank check on
unsaturated bonds, use one-sided Gram eigendecomposition where singular value separation
allows, and fall back to faer SVD (`m×n ≥ 256`), opt-in cuSOLVER GPU offload (`gpu`
feature) or Jacobi sweeps below.

A cut that can reach the bond cap first moves the orthogonality center to the cut, at any
bond, so the discarded singular weight is the state's 2-norm error. A threshold cut does
the same once any bond reaches 128. Below that, a threshold cut runs ungauged and treats
drops under four machine epsilons of the largest value as rounding; one that would drop a
larger value is thrown away and made again in gauge. Once a center is recorded, every
later two-qubit gate keeps it.

Setting `Limits::min_fidelity_estimate` (opt-in, no default) aborts an MPS run
mid-circuit with `IncompatibleBackend` if `fidelity_lower_bound()` drops below the
configured floor. When a freshly initialized `|0...0>` chain of at least 4 qubits starts
with a `U(1)` (`Sz`) conserving prefix containing at least two entangling gates,
`MpsBackend` automatically runs that prefix through a block-sparse parallel TEBD
accelerator (`src/backend/mps/u1/`) before materializing the dense chain if a later gate
breaks `U(1)` conservation. With the `gpu` feature and `MpsBackend::with_gpu(ctx)`,
two-site SVDs of at least `PRISM_GPU_MPS_SVD_MIN_ELEMS` complex elements (default
`65536`) offload to cuSOLVER when available.

## CAMPS (Clifford-Augmented MPS)

Pure-state representation `|psi> = C |phi>`, selected explicitly via
`BackendKind::Camps { max_bond_dim }`. A packed inverse Pauli tableau tracks the Clifford
frame `C` in O(n^2 / 64) words, while an `MpsBackend` holds the magic core `|phi>` capped
at `max_bond_dim` in O(n * chi^2) complex elements.

Clifford gates update `C` directly in O(n) word operations with zero entanglement growth
on `|phi>`. Non-Clifford Pauli rotations conjugate through `C` to `exp(-i theta/2 P)` on
`|phi>`. When a free `|0>` qubit sits on an X or Y site of `P`, Optimization-Free
Disentangling (OFD) absorbs the entangling cascade back into `C` with no two-qubit MPS
work. Otherwise, an exact bond-2 MPO applies the rotation and 20-coset local-Clifford
2-Renyi purity sweeps disentangle the affected bonds before and after SVD compression. The
20 right cosets of `(Cl_1 x Cl_1) \ Cl_2` (1 identity, 1 SWAP, 9 CZ class, 9 iSWAP class)
screen each bond through a pre-contracted `T[p, q, r, s]` tensor in 20 short dot products.
Single-qubit unitaries decompose via ZYZ, controlled unitaries via Barenco ABC, and dense
multi-qubit gates or Kraus operators localize their target qubits in `C`.

Prefer CAMPS for Clifford-heavy and moderate-magic circuits (roughly `t <= n + 10`
non-Clifford rotations on 20 to 100 qubits, such as brickwork Clifford+T and fault-tolerant
gadgets) where plain MPS saturates its bond dimension. Avoid CAMPS on dense rotation
circuits (Trotterized Hamiltonians, hardware-efficient ansatze, Kicked Ising) where every
layer breaks Clifford structure and plain MPS is faster.

## Product State

Per-qubit `[Complex64; 2]` storage, O(n) memory, O(1) per single-qubit gate. Rejects
entangling gates and is selected automatically for circuits with no 2q gates.

Shots and Pauli expectations read the per-qubit states instead of a `2^n` probability
vector, so both stay O(n) at widths no dense route reaches
([Sampling Architecture](./samplers.md)).

## Tensor Network

Deferred contraction planned on metadata: a greedy min-size pass, with seeded restarts
when its peak intermediate grows large, picks the pair order. Gates append tensors, and
contraction happens at probability extraction, where `PRISM_MAX_PROB_QUBITS` guards the
dense readout and an explicit run past it errors naming the cap rather than reporting
`probabilities: None`.

Every contraction checks its planned peak intermediate against `PRISM_MAX_TN_PEAK_QUBITS`
before allocating. A plan over the cap is sliced and stays exact, holding no more memory
than an unsliced run. Only a plan still over the cap at `PRISM_MAX_TN_SLICES`
assignments is rejected, naming the cap. `BackendKind::TensorNetworkBounded { tolerance }`
truncates before it slices, with the same first-order bound as the MPS; the
[Capability and Support Matrix](../guides/capabilities.md#what-kind-of-answer-a-result-is)
gives both kinds' contract.

Measurement and reset draw from the single-qubit reduced density matrix and absorb the
renormalizing projector into the tensor holding the measured qubit's output leg, so
mid-circuit measurement has no width ceiling and the tensor count does not grow across
measurements.

A one-qubit reduced density matrix and a Pauli expectation contract the network against
its conjugate, so they cost what the doubled network costs. An identity factor is a
closed leg: a weight-`k` observable adds `k` tensors, not `n`.

The trajectory engine draws general noise from the one- and two-qubit reductions, so
amplitude damping, phase damping, thermal relaxation and custom Kraus channels on one or
two qubits run here under explicit dispatch. The two-qubit reduction is the same doubled
contraction with both qubits' ket and bra legs left open.

## Tensor Network Belief Propagation (TN-BP)

Graph-native tensor network with simple-update SVD truncation and belief-propagation
message passing, selected explicitly via `BackendKind::TensorNetworkBp { max_bond_dim }`.
`Auto` never selects it. Each qubit holds a local tensor `[2, d_0, ..., d_{deg-1}]` on
the interaction graph discovered from two-qubit gates, avoiding 1D SWAP chains on
heavy-hex and 2D topologies. Total state memory scales as `O(n * 2 * chi^deg)`.

Single-qubit gates absorb into the site tensor without changing belief-propagation
messages. Two-qubit gates run reduced QR on both endpoints, contract the reduced cores
through the 4x4 gate, and SVD-truncate back to `max_bond_dim` weighted by incoming
message square roots when truncation can occur. Messages refresh locally after truncating
gates and sweep globally at layer boundaries and before readout; forests converge in one
exact two-pass sweep, and cyclic graphs run damped Gauss-Seidel sweeps.

Expectations read single-qubit and adjacent two-qubit observables from converged local
environments, with optional 2x2 plaquette 1-loop readout wherever 4-cycles exist, and
evaluate wider Pauli strings by contracting a BFS Steiner tree against BP boundaries.
Native Born sampling walks qubits in BFS order with one-hop collapse propagation.
Full dense statevector and probability contraction is available up to 16 qubits and
declines past that width with `BackendUnsupported`.

When a memoryless `NoiseModel` is attached to `marginals`, `expectation_values`, or
`observable_expectation` on `BackendKind::TensorNetworkBp { max_bond_dim }`, the backend
switches to a real Pauli transfer representation on the interaction graph (PEPO BP) where
each site holds `[4, d_0, ..., d_{deg-1}]` in the orthonormal Pauli basis
`{I, X, Y, Z} / sqrt(2)`. One-qubit and two-qubit noise channels fold into the gate
transfer matrices, truncating two-site updates use Gram Hilbert-Schmidt BP messages and
pin the rank-1 trace leg by Wedderburn deflation before SVD truncation of the remaining
modes, and expectations read from single-layer trace vector BP environments.

Prefer TN-BP for 25 to 127+ qubit high-girth heavy-hex and sparse-graph approximate
simulation at moderate depth. Do not use it for exact Clifford circuits (use
`Stabilizer`), small dense circuits (use `Statevector`), or deep girth-4 2D square grids
(`d >= 5`) requiring `< 1e-3` error, where length-6 and length-8 loops leave a readout
floor beyond 2x2 plaquette correction.

## Factored

Starts with n independent 1-qubit states and merges by tensor product only when a 2q gate
bridges groups. Sub-states of 15 qubits or more use the statevector's parallel kernels.
Selected when subsystem decomposition detects partial independence.

## Density Matrix

Exact mixed-state evolution. The density operator `rho` for `n` qubits is a `4^n`
`Complex64` buffer, row-major: index `(r << n) | c` holds `⟨r|rho|c⟩`. That is a
`2n`-qubit statevector whose high `n` qubits index the ket (row) and low `n` the bra
(column), so `U rho U^dagger` is two statevector passes: `U` on the ket register, and the
gate's conjugate form on the bra register, or a conjugation of the buffer around the
pass for a variant with no conjugate form.

`Rzz` and the batched diagonal families (`BatchPhase`, `BatchRzz`, `DiagonalBatch`) take
one pass per sandwich over a combined table, and a `MultiFused` or `Multi2q` block runs
its ket constituents and their bra conjugates through the statevector tiled kernels
together.

Memory is `16 * 4^n` bytes: about 14 qubits on a 16 GiB host and 15 on 32 GiB
(`PRISM_MAX_DM_QUBITS` moves it within the statevector budget). With a device attached
(`BackendKind::DensityMatrixGpu`, or `with_gpu` on the backend) the buffer lives in VRAM,
budgeted against free memory at `init`. An 11 GiB card holds 14 qubits, so the device is
for throughput, not width. `Auto` and `AutoGpu` never select either kind, and the device
kind has no host fallback.

With a noise model attached it is the exact route for every `Simulate` terminal that
reads a mixture. Four decline because they need a pure state: the adjoint gradient,
which walks one backward, and `state_vector`, `overlap` and `entanglement_entropy`,
whose answers a mixture does not define. `run` and `marginals`
reject a model carrying readout error and point at `sample_counts`.
[Noise across the terminals](./engine.md#noise-across-the-terminals) has the full rules.

Noisy exact density matrix requests of at least 8 qubits with a `|0...0>` start state
and one-qubit or two-qubit gates run through `PtmDensityMatrixBackend`
(`src/backend/ptm_density_matrix/`). It stores `rho` as `4^n` real `f64` coordinates
`c_P = Tr(P rho) / sqrt(2^n)` in the orthonormal Pauli basis `{I, X, Y, Z}^n`, using
`8 * 4^n` bytes (half the footprint of the complex buffer). Consecutive single-qubit
gates, resets, and single-qubit noise channels compose per qubit, controlled phase gates
lower to `Rzz` and `Rz`, and both CPU and CUDA paths pack gates and noise channels into
six-qubit tiles (32 KiB) so each tile completes many operations before writing back.
Pauli expectations read in `O(1)` per observable from the PTM array. Circuits with
explicit start states, save points, or undecomposed wider gates, as well as
`reduced_density_matrix`, fall back to the complex density matrix buffer.

## MPO (Matrix Product Operator)

Mixed-state tensor train in the orthonormal Pauli basis `{I, X, Y, Z} / sqrt(2)`, selected
explicitly via `BackendKind::Mpo { max_bond_dim }`. Every Hermitian density operator has
real coordinates in this basis, so each site stores a real `f64` rank-3 tensor of shape
`(bond_left, 4, bond_right)` in O(n·χ²) memory. Unitary gates, `Reset`, and memoryless
one- and two-qubit noise channels act through real 4x4 and 16x16 Pauli transfer matrices;
non-adjacent two-qubit operations route via virtual SWAP chains.

MPO targets noisy 1D and weakly entangled circuits past the dense `DensityMatrix` qubit
ceiling (14 to 100+ qubits) where dissipation bounds the operator Schmidt rank. It answers
expectation values, marginals, reduced density matrices and conditional Born sampling
natively without forming a `4^n` buffer, and declines dense 3+ qubit unitaries, shot memory
channels (`Leakage`, `Seepage`, `LeakageTransport`, `QuasiStatic`), and pure-state
diagnostics (`state_vector`, `overlap`, `entanglement_entropy`).

For infinite-temperature autocorrelators `C_{BA}(t) = 2^{-n} Tr(B(t) A(0))` of low-weight
observables, `MpoBackend::infinite_temp_autocorrelator_daoe` (`src/backend/mpo/daoe.rs`)
adds opt-in Dissipation Assisted Operator Evolution (DAOE), damping Pauli strings of
weight above `l_star` through an exact bond `l_star + 1` zip-up weight automaton. DAOE is
valid strictly for infinite-temperature autocorrelators and must not be applied to
pure-state quenches `<0^n|O(t)|0^n>`.

## Amplitude evaluator

`src/engines/amplitude/` answers `<x|U|0^n>` for chosen bitstrings and holds no state.
`AmplitudeEvaluator::new` compiles the circuit once and `amplitudes` walks each bitstring
back from the output.

- **Rays.** A permutation or diagonal gate carries one bitstring to one bitstring. A gate
  that superposes basis states splits it, a Pauli rotation of any weight into two. Rays
  that meet at one bitstring are summed.
- **Schedule.** A split runs only when a gate that does not commute with it is next, so
  diagonal gates meet few rays and an ancilla that must return to zero discards rays
  before the next split. A qubit past its first gate leaves the comparison between rays.
- **Free prefix.** A gate on qubits still in a product state updates that state instead of
  the walk, so a leading Hadamard layer adds no rays at any width.
- **Representation.** One word holds one wire of 64 rays. Phases that are multiples of
  `pi / 4` go to a three-bit counter for each ray; other angles are batched eight at a time
  through a 256-entry table.
- **Budget.** The planner bounds the ray count by the number of splits and by the GF(2)
  rank of the wires that vary between rays, less those computed from others. It stops at
  the first gate that passes `Limits::max_amplitude_branches` (default `2^20` rays) with a
  `ResourceLimit` error and has allocated no ray by then. A dense unitary on many qubits
  also counts the copies it makes of each ray, less a factor of four. The bound can
  overstate a circuit whose rays collapse for reasons rank does not see; raising the
  limit admits it. The rank is taken over 64-bit hashes of the wires, so it saturates at
  `2^64`, and a collision could understate it. Amplitudes do not depend on it.
- **Scope.** Results are exact to rounding, and nothing is pruned. Gate matrix entries of
  modulus below `1e-15` are read as zero, and a fused two-qubit gate counts as diagonal
  when its other entries are all below `1e-12`. Measurement, reset, classical control and
  save points are rejected. `simulate` does not route here.

The tensor network serves circuits that mix every qubit but keep a small cut, such as
shallow nearest-neighbor layers. The sparse backend serves circuits with few nonzero
amplitudes throughout and returns all of them.

## Fermionic Gaussian

`src/engines/fermionic_gaussian/` represents an `n`-qubit fixed-parity pure state as a
weighted superposition of `R` log-scaled pivoted-Thouless fermionic Gaussian states.
Rank-preserving single-qubit diagonal or antidiagonal gates, nearest-neighbor matchgates,
and arbitrary-distance Jordan-Wigner quadratic Pauli rotations update every branch in
`O(n^2)` with zero rank growth. Non-Gaussian quartic `Rzz` and diagonal two-qubit phases
branch into adaptive bounded-condition Gaussian decompositions and compress back to
`max_rank` through residual-pivoted Cholesky and OMP projection with incremental rank-4
Woodbury Gram updates refreshed every 8 compressions.

Free-fermion circuits (`M_int = 0`) stay at `R = 1` and run in polynomial `O(depth * n^2)`
time and `O(n^2)` memory with exact results at any depth or entanglement volume. Interacting
circuits report `Exact` when zero compressions occurred and `Approximate` with the certified
Fubini-Study fidelity lower bound `F_lb = cos^2(min(pi/2, sum theta_t))` otherwise, honoring
`Limits::min_fidelity_estimate`. `BackendKind::Auto` selects this engine past the
statevector cap on noiseless unitary or terminal-measurement circuits that lower cleanly
with at least one non-diagonal Gaussian entangling gate. The run is exact when
`2^{M_int} <= 32` and approximate up to 64 quartic gates otherwise, unless every
two-qubit gate is adjacent on a chain whose bond bound fits `Limits::auto_mps_bond_dim`,
where `Auto` runs an exact MPS instead. When the bound passes the cap by at most 64 times
and the quartic angles predict that compression keeps less than 0.99 of the state, `Auto`
runs the MPS at the cap. Explicit `BackendKind::FermionicGaussian {
max_rank }` runs at any qubit count and answers `run`, `shots`, `sample_counts`,
`marginals`, `expectation_values`, `observable_expectation`, `observable_variance`,
`state_vector`, and `overlap`.

## Stabilizer Rank

`src/engines/stabilizer_rank.rs` expands each T gate as `T = αI + βZ` over one shared
Clifford tableau `C`, keeping Clifford gates at O(n²) across all branches. Usage, caps,
and fidelity bounds are in [Clifford+T Simulation](../guides/clifford-t.md#stabilizer-rank-srcenginesstabilizer_rankrs).

- **Clifford register** (`src/engines/clifford_register/`): merges branches that differ
  by a base-state stabilizer into a dense register of up to 20 qubits for exact or
  pruned probabilities (`run_stabilizer_rank`, `run_stabilizer_rank_approx`).
- **Split terminal sampling** (`src/engines/clifford_register/split.rs`): partitions the
  register into parts of at most 26 qubits (or 20+20 cuts across up to 12 anticommuting
  row pairs, 64 register qubits total), reading fixed words per shot from one ChaCha8
  stream per 256 shots. Past the split cap, circuits up to 32 active T gates (at most
  `16,384` terms) can take the Chained-Cat `FastNorm` sequential Born sampler
  (`src/engines/fastnorm/`). Non-deferrable mid-circuit measurements evolve coherent
  weighted MPS branches instead.
- **Product-gauge expectations** (`src/engines/clifford_register/parts.rs`): factors each
  observable across independent register parts so an oversized part does not block the
  rest.

## SPP, SPD, MitM, and Pauli Path

Heisenberg Pauli propagation engines (`src/engines/unified_pauli/`) hold no state and are
not `Backend` implementations; dispatch calls them directly. See
[Clifford+T Simulation](../guides/clifford-t.md) for APIs, truncation policies, and
channel support.

- **SPP** (`spp.rs`): Monte Carlo backward walks sampling one branch per anticommuting
  rotation; cost scales with samples and depth, returning standard errors.
- **SPD** (`spd.rs`): deterministic weighted Pauli sum with threshold or fixed-budget
  pruning (`|error| <= sum |discarded|`).
- **A* pruning** (`astar.rs`): engaged lazily by SPD and `PauliPath` from 128 active
  terms, tracking reachable Pauli letters from `|0^n>` and remaining flip budgets to
  discard provably zero branches exactly.
- **MitM `MPS x SPD`** (`mitm/`): meets forward `MpsBackend` evolution against backward
  SPD propagation at an adaptive or fixed layer cut with a certified composite bound.
- **Pauli Path** (`pauli_path.rs`): applies exact adjoint Pauli transfer matrices for
  all 1q and 2q channels (including non-unital `AmplitudeDamping` / `ThermalRelaxation`
  identity branches and sparse `Custom` / `Kraus2q` PTMs). Every channel and Clifford
  conjugation contracts the Pauli 1-norm, so discarded weight bounds expectation error.

## State diagnostics

`Simulate::reduced_density_matrix`, `Simulate::entanglement_entropy` and
`Simulate::overlap` read the output state, so all three require a unitary circuit: a
measurement, reset or conditional leaves one seeded branch. Each asks a single backend
for the answer in its own representation. An explicitly selected
backend with no kernel reports `BackendUnsupported` naming itself and the diagnostic,
with no dense export fallback. Under `BackendKind::Auto` a backend that cannot answer is
replaced by the statevector while the circuit fits its cap; a partially independent
circuit keeps the factored backend and a Clifford circuit its tableau.

| Backend | Reduced density matrix | Entanglement entropy | State overlap |
| --- | --- | --- | --- |
| Statevector (host or device) | Partial trace over the complement | One thin SVD of the reshaped amplitudes, with the Schmidt spectrum | Dense dot product |
| Sparse | Grouped over the traced index | Eigenvalues of the smaller side's reduced density matrix | Lookup join over the nonzeros against another sparse state, at any width |
| Factored | Kronecker of the per-block traces | One thin SVD per block the cut splits, summed; the Schmidt spectrum is their sorted Kronecker product | Union connected components across the two block partitions |
| Product state | Kronecker of the per-qubit factors | `0`, with the single Schmidt value `1` | Product of the per-qubit inner products against another product state, at any width |
| Density matrix | Partial trace of the mixture | Declines: a mixture has no Schmidt decomposition | Declines: the fidelity of two mixtures is not an inner product |
| MPO | Partial trace over the Pauli basis chain | Declines: a mixture has no Schmidt decomposition | Declines: the fidelity of two mixtures is not an inner product |
| MPS | One environment sweep over the span of the named sites, tracing the rest | One SVD at the cut, or the eigenvalues of the reduced density matrix when the subsystem is not contiguous in chain order | Chain contraction at any width, aligning differing site orders with virtual SWAPs on a clone of the narrower chain |
| CAMPS | Batched Pauli tomography over the Clifford frame for up to 4 qubits; dense export past that | Dense SVD within the export cap, or eigenvalues of the Pauli-tomography reduced density matrix when the smaller side is at most 4 qubits | Dense export |
| Tensor network | One doubled contraction with the named qubits' ket and bra legs open | Eigenvalues of the smaller side's reduced density matrix | Dense export |
| TN-BP | Local BP environment (with optional 2x2 plaquette correction) for 1-2 qubits; dense contraction up to 16 qubits | Dense contraction up to 16 qubits; declines past that width | Dense export up to 16 qubits |
| Stabilizer, factored-stabilizer | Projector onto the generators supported inside the subsystem | Rank of the generators restricted to the cut, less the subsystem size, in units of `ln 2`, with a flat spectrum | Rank of the two tableaux merged, at any width, across host, device, and factored tableaux |
| Fermionic Gaussian | Declines (`BackendUnsupported`) | Declines (`BackendUnsupported`) | Exact `O(R_L R_R n^3)` reduced-Pfaffian inner product against another fermionic Gaussian state at any width; dense export against other backends |
| Distributed statevector | Rank-local partial trace after relabeling the kept qubits local, summed across ranks; a subsystem wider than the slice reads the gathered state | Eigenvalues of the smaller side's reduced density matrix | Dense export |

Entropy is von Neumann in nats (a Bell pair reads `ln 2`). Schmidt values come back
descending, squares summing to one. A stabilizer cut of rank `r` has `2^r` equal weights.
Past the dense export cap that list no longer fits, so the entropy comes back alone with
`EntropyResult::schmidt_values` at `None`, as it does on the factored backend when the
product of its blocks' spectra no longer fits. The reduced density matrix is row major
with side `2^k` and trace one, priced as a `2k`-qubit statevector against the export cap.
A noise model sends the marginal and the entropy to the density matrix, which answers the
marginal of the exact mixture and declines the entropy.

`Simulate::overlap` takes a second seeded builder, so each side has its own backend, seed
and start state; both circuits must declare the same width. The result is the squared
modulus of the inner product of the two normalized states, not the amplitude, since a
tableau keeps no global phase and every MPS truncation moves one. Every route divides by
both norms, so an unnormalized chain answers like a unit-norm state. Two states in the
same representation take the native route at any width; any other pair uses a dense
export of both, up to the export cap. A noise model on either side is rejected.

## What a backend reports about its own result

Four `Backend` methods fill the result's
[metadata](../guides/capabilities.md#what-kind-of-answer-a-result-is): `resolved`,
`exactness`, `placement` and `bond_report`. All four have defaults, and a backend keeping
the `resolved` default is named by `Backend::name`. They are reports, not predictions:
`exactness` is read after the run, from the singular values actually discarded, and
`placement` after any device fallback.

The MPS tracks both summed discarded weight per SVD and the cumulative Fubini-Study
truncation angle `Theta = sum_i arcsin(sqrt(d_i))`. A summed discard at or under 1e-24,
the weight of one singular value at the default 1e-12 cutoff, reports `Exact` at any bond
cap; a larger total reports `Approximate` with the certified Fubini-Study fidelity lower
bound `cos^2(min(Theta, pi/2))`. `MpsBackend` also exposes `truncation_angle()` and
`truncation_2norm_bound()`.

The decomposed route runs one backend per independent block and merges: exactness is the
weakest of the parts, the fidelity bound is the product, the bond report is the peak over
the MPS blocks against their shared cap, and placement is `Device` only when every block
was. Per-shot routes evolve one state per shot and keep the weakest claim, with the bound
a minimum rather than a product.

The [GPU backend](../guides/gpu.md) has its own guide, and the distributed statevector is
covered in the [Capability and Support Matrix](../guides/capabilities.md).
