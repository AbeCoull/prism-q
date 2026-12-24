# Clifford+T Simulation

Circuits that mix Clifford gates with a modest number of `T` gates sit between the
polynomial stabilizer regime and the exponential statevector regime. Four engines cover
them.

```admonish tip title="Which engine?"
- Exact shots or probabilities with T gates that reach at most 20 qubits, or shots from a
  register that splits into parts of at most 26: stabilizer rank (`run_stabilizer_rank`,
  `run_stabilizer_rank_shots`).
- Many T gates, marginals only: stochastic Pauli propagation, SPP (`run_spp`).
- Moderate T count, exact or bounded-error expectation values: deterministic Pauli
  propagation, SPD (`run_spd`).
- Expectation values under a noise model: Pauli path (`BackendKind::PauliPath`).
```

`Auto` reaches three of the four engines ahead of the
[dispatch tree](../architecture/engine.md#auto-dispatch-decision-tree):

- **Stabilizer rank**: terminal Clifford+T shots from 16 qubits (or above the statevector
  cap) when the Clifford register splits and beats the dense cost; deferred mid-circuit
  shots under the same test; non-deferrable mid-circuit branches up to 6 T gates above
  the cap; and unitary expectations/marginals from 12 qubits.
- **SPD**: unitary Clifford expectations, and Clifford+T marginals from 12 qubits when
  the register parts decline.
- **`PauliPath`**: damped noisy expectations from 10 qubits when channel damping outpaces
  non-Clifford rotations and the L1 truncation bound holds.

Only SPP requires explicit selection. See
[routes the tree does not show](../architecture/engine.md#routes-the-tree-does-not-show)
for exact cost formulas and cut caps.

## Accepted gate forms

All four engines take Clifford gates, `T`, `Tdg`, `Rz`, `P` and `Rzz` as they are. SPD
and Pauli path branch on `Rx`, `Ry` and `PauliRot` too, and SPP on `PauliRot`. SPP lowers
`Rx` and `Ry`, and stabilizer rank lowers all three, to Clifford conjugation around one
`Rz`. A `Fused` matrix (the parser's `u`, `u3`, `u2`, `r`, `gpi` and `gpi2`) lowers to the
named gate or `Rz` it equals up to a global phase, or else to its Rz-Ry-Rz Euler triple. A
`cu` lowers when its target is diagonal or a Pauli up to phase (`cy`, `cp`, `crz`, `cs`)
and is rejected otherwise, as are `ccx` and the other multi-controlled forms. The Pauli
engines take any rotation angle. Stabilizer rank needs every lowered Z rotation on the
pi/4 grid; `Rz(pi/4)`, `P(pi/4)` and their odd multiples count as one T each, so
`is_clifford_plus_t` and the automatic route treat them like `T`.

A circuit that lowers with no `T` at all is Clifford. From 16 qubits, or past the
statevector cap, `Auto` runs it as the same circuit in named gates: `U(pi/2,0,pi)` or
`rz(pi/2)` reaches the stabilizer engines as `h` or `s` does. Requests that can show a
global phase or that index instructions keep the circuit as written: `state_vector`,
`overlap`, gradients, save points and noise models. So does `observable_expectation` within
the cap, where the dense run also reports a variance.
`is_clifford_only` and an explicit `Stabilizer` backend still accept named gates only.

## Stabilizer rank (`src/engines/stabilizer_rank.rs`)

Exact probability output is capped because it returns a dense vector of 2^n entries.
Shot sampling is not bound by the statevector cap and takes one of two forms.

For terminal measurements of a unitary circuit, the state is a Clifford tableau `C`
applied to `|0>` on most qubits and a dense register `φ` on the rest. A T gate on qubit
`q` rotates about `P = C† Z_q C`. When `P` flips a qubit still in `|0>`, CX gates
controlled on that qubit clear `P` from the other `|0>` qubits, fold into `C`, and move
the qubit into the register, so the register grows by at most one qubit per T gate and
holds at most `2^t` amplitudes. Sampling reduces each measured `C† Z_q C` once: an outcome
that flips a `|0>` qubit is a fair coin, and the rest are read from tables of register
marginals. Shots fold each new register qubit's rotation into `C` as well, so it joins
as a one-qubit state, and split the register into parts: the qubits that a T rotation
over earlier register qubits links, joined where the measured rows anticommute part by
part. Each part up to 26 qubits draws from its own table, small tables packed into one,
and a wider part, or one past 24 whose cut prices lower, is cut in two sides of at most
20 that no rotation crosses, each shot correcting the draw over the row pairs that
anticommute across the cut, at most 12. A cut
with `E` such pairs costs each shot `(E + 3) 2^E` amplitude units, which
`Simulate::plan` reports as `units_per_shot` before any table is built. A
register that does not split that way, or holds more than 64 qubits, returns
`BackendUnsupported`, and `Auto` plans the split from the tableau alone and sends such a
circuit to the dispatch tree instead. For terminal Clifford+T circuits past the split
register cap with up to 32 active T gates (at most `16,384` stabilizer terms), the
internal Chained-Cat `FastNorm` sampler (`src/engines/fastnorm/`) provides a sequential
Born sampling fallback using equatorial stabilizer samples (`L = 64`) down to an exact
8-qubit tail contraction.

A circuit with mid-circuit measurements, guards or resets first moves its measurements to
the end: a reset hands the qubit's later gates to a fresh qubit in `|0>`, a measured qubit
used again copies its record onto a fresh qubit with a CX, and a guarded Pauli becomes the
same Pauli controlled by the measured qubit. The rewritten circuit is unitary with
terminal measurements and the same T count, so the register above samples it. A guard on
a gate other than a Pauli, a guard comparing two measured bits, or a guarded body holding
a measurement keeps the measurements in place.

Those circuits carry coherent weighted MPS branches instead. Clifford gates mutate each
branch, `T` and `Tdg` split branches, and a measurement computes outcome probabilities
from the weighted ensemble before projecting every branch onto the sampled outcome.
Branch count, MPS bond growth and measurement count set how far this form scales; past 20
T gates, guarded ones included, the branch count would pass its cap and the run returns
`BackendUnsupported` before the first shot.

The dense probability path reads its probabilities off the same Clifford register the
terminal shots use. Branches of `T = alpha*I + beta*Z` that land on one basis state of the
register merge into one coefficient, so a circuit holds `2^k` terms, where `k` is the
number of qubits the T gates reach and `k <= min(n, t)`. The T count sets no limit. A
register wider than 20 qubits falls back to one branch per T choice, capped at `2^20`.

| Function | Use |
|----------|-----|
| `run_stabilizer_rank` | Exact probabilities (register width ≤ 20, n ≤ 25) |
| `run_stabilizer_rank_approx` | Approximate under a coefficient budget (register width ≤ 20, n ≤ 25) |
| `run_stabilizer_rank_shots` | Shot sampling past the statevector cap (register parts of at most 26 qubits, up to 64 in all) |
| `stabilizer_overlap_sq` | Inner product between stabilizer states |

`run_stabilizer_rank_approx` runs the same register and, after each `T`, zeroes all but
the budget's largest coefficients, ties kept in index order. The coefficients are
orthonormal, so each cut drops a known norm `d_j`. The result reports:

- `discarded_weight`: `D = sum d_j`. The exact state lies within `D` of the kept one.
- `kept_norm_sqr`: `N^2 = 1 - sum d_j^2`, the kept norm before the probabilities are
  renormalized.
- `fidelity_bound()`: `F >= ((1 + N^2 - D^2) / (2N))^2`, never below `1 - D^2`. The
  returned distribution differs from the exact one by at most `2 sqrt(1 - F)` in summed
  absolute difference. A single cut gives `F = N^2` exactly.

On the 10-qubit benchmark circuits at budget 128 the floor is 0.880 at 16 T and 0.744 at
20 T. A register wider than 20 qubits is refused. `Auto` never selects this function, nor
the exact expansion for probabilities: while the register fits, the exact route answers
without error, and past it a statevector also fits.

## Stochastic Pauli Propagation (`src/engines/unified_pauli/spp.rs`)

Backward-propagates measurement observables as Pauli strings. Clifford gates conjugate in
O(1), and T gates branch stochastically into two weighted Pauli paths. A path costs
O(d×n/64) whatever the T-count. Marginal probabilities come from Monte Carlo estimation.

```rust
# use prism_q::{circuits::clifford_t_circuit, run_spp};
# let circuit = clifford_t_circuit(8, 10, 0.1, 42);
# let (num_samples, seed) = (1000, 42);
let result = run_spp(&circuit, num_samples, seed)?; // SppResult
# Ok::<(), prism_q::PrismError>(())
```

## Deterministic Sparse Pauli Dynamics (`src/engines/unified_pauli/spd.rs`)

Backward-propagates a weighted sum of Pauli strings stored in a HashMap. T gates branch
X and Y terms deterministically, and identical strings merge. The result is exact for
small T-counts and approximate with bounded error for larger ones.

```rust
# use prism_q::{SpdTruncation, circuits::clifford_t_circuit, run_spd, run_spd_with};
# let circuit = clifford_t_circuit(8, 10, 0.1, 42);
# let (epsilon, max_terms) = (1e-8, 1 << 16);
# let truncation = SpdTruncation::Budget { max_terms };
let result = run_spd(&circuit, epsilon, max_terms)?; // SpdResult
let result = run_spd_with(&circuit, &truncation)?;   // SpdResult, any policy
# Ok::<(), prism_q::PrismError>(())
```

The builder takes both truncation policies too:

```rust
# use prism_q::{BackendKind, PauliTerm, SpdTruncation, simulate};
# use prism_q::circuits::clifford_t_circuit;
# let circuit = clifford_t_circuit(8, 10, 0.1, 42);
# let observables = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(0), PauliTerm::z(1)]];
let values = simulate(&circuit)
    .seed(42)
    .backend(BackendKind::DeterministicPauli {
        truncation: SpdTruncation::Budget { max_terms: 1 << 16 },
    })
    .expectation_values(&observables)?;
# Ok::<(), prism_q::PrismError>(())
```

`SpdTruncation::Threshold { epsilon, max_terms }` drops terms below `epsilon` once the sum
passes `max_terms`, and `max_terms = 0` disables pruning for an exact run. With an
`epsilon` too small to hold the growth, the sum climbs to the engine's internal ceiling
and the run errors there rather than returning an over-truncated value.

`SpdTruncation::Budget { max_terms }` instead drops exactly enough of the smallest terms
to return to the budget. It has no threshold to guess and never reaches the ceiling, so
it suits runs where the term count is the binding constraint. A budget of zero is
rejected.

Both report the discarded coefficient magnitude on the engine result, which bounds the
error as `|error| <= sum |discarded|`. It is not a fidelity bound.

`observable_expectation` propagates a weighted `PauliObservable` as one sum, with each
term's weight on its coefficient. `max_terms` caps that whole sum rather than each term,
`epsilon` compares weighted coefficients (so a term weighted below `epsilon` can drop
whole), and the bound applies to the weighted value. The same holds on `PauliPath`. A
merged sum past the internal ceiling falls back to one propagation per term.

Both SPD and `PauliPath` engage lazy exact A* pruning (`src/engines/unified_pauli/astar.rs`)
once the active sum reaches 128 terms: the planner tracks Pauli letters reachable from
`|0^n>` and an upper bound on how many letters outside the initial stabilizer basis the
remaining prefix can clear, discarding branches whose terminal expectation on `|0^n>` is
provably zero without introducing approximation error.

## Pauli path propagation under noise (`src/engines/unified_pauli/pauli_path.rs`)

The same weighted Pauli sum, carried through a noise model. Select
`BackendKind::PauliPath { epsilon, max_terms }` and attach a noise model, or let `Auto`
select it for damped noisy expectations from 10 qubits; the engine
answers `expectation_values` and `observable_expectation` and nothing else.

```rust
# use prism_q::{BackendKind, NoiseModel, PauliTerm, simulate};
# use prism_q::circuits::clifford_t_circuit;
# let circuit = clifford_t_circuit(8, 10, 0.1, 42);
# let observables = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(0), PauliTerm::z(1)]];
let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
let values = simulate(&circuit)
    .seed(42)
    .backend(BackendKind::PauliPath { epsilon: 1e-8, max_terms: 1 << 16 })
    .noise(&noise)
    .expectation_values(&observables)?;
# Ok::<(), prism_q::PrismError>(())
```

Only the truncation is approximate. Each channel applies as its exact adjoint on the
Pauli basis, not as a twirl, so depolarizing, dephasing, thermal relaxation, amplitude
damping, `Custom` one-qubit Kraus, and `Kraus2q` two-qubit Kraus channels reproduce the
density matrix to machine precision at `max_terms = 0`. Amplitude damping is not unital,
and the identity term its adjoint produces from `Z` is carried; `Custom` and `Kraus2q`
channels enter through their sparse adjoint Pauli transfer matrices. Channels with no
computational Pauli-basis form (`Leakage`, `Seepage`, and readout error) are rejected
rather than approximated.

With a budget set, terms whose magnitude falls below `epsilon` are dropped once the sum
exceeds the budget, and the total dropped magnitude bounds the error in the returned
value. The bound is a worst case, and it holds because every remaining operation is a
contraction in the Pauli 1-norm.

The term count, not the qubit count, decides whether the engine is usable. Every
non-Clifford rotation in the observable's backward light cone can double the sum, and
every channel shrinks it. Where noise wins, a circuit stays cheap at widths no dense
representation reaches. Where it does not, the run hits the budget and reports a large
discarded mass: use the density matrix or trajectory averaging instead.

The observable's weight moves that count more than width or depth, since the light cone
opens from every letter it starts with. On a two-layer hardware-efficient
ansatz under 1% depolarizing, `Z` on one qubit stays at 11 terms at 20 qubits or 100; `Z`
on two adjacent qubits fills a 16384-term budget by 30 qubits; a `Z` on every qubit fills
it at 20 and returns a discarded mass larger than the observable's own norm, which flags
the answer as unusable instead of returning a wrong one quietly. Check the reported
discarded mass against the precision needed before trusting a truncated run.

## MitM MPS x SPD

For unitary circuits where forward entanglement growth saturates MPS and backward Pauli
branching fills SPD, the meet in the middle engine (`src/engines/unified_pauli/mitm/`)
evolves the leading layers forward on an `MpsBackend`, propagates the observable
backward on SPD, and contracts the two at a meeting slice:

- `run_mitm_observable(&circuit, &terms, options)`: single Pauli string expectation.
- `run_mitm_weighted_observable(&circuit, &observable, options)`: combined propagation
  for a weighted `PauliObservable`.
- `run_mitm_hamiltonian_parallel(&circuit, &observable, split_layer, per_term_truncation, options)`:
  shares one forward MPS up to `split_layer`, runs each term's backward light-cone SPD
  pass in parallel, merges the Pauli strings, and contracts once against the shared MPS.

`MitmOptions` configures `mps_max_bond_dim` (default `128`), `mps_svd_epsilon` (`1e-12`),
`spd_truncation` (`Budget { max_terms: 16_384 }`), `target_error` (`1e-2`),
`enable_light_cone` (`true`), and `schedule` (`MitmScheduleMode::OnlinePingPong`,
`FixedFraction(f64)`, or `FixedLayer(usize)`). `MitmResult` reports `value` alongside
`certified_error_bound`, combining backward L1 Pauli discard with the forward Fubini-Study
MPS truncation angle.

```rust
use prism_q::engines::unified_pauli::{MitmOptions, run_mitm_observable};
use prism_q::{CircuitBuilder, PauliTerm};

let circuit = CircuitBuilder::new(4)
    .h(0)
    .rx(0.4, 1)
    .cx(0, 1)
    .cx(1, 2)
    .rz(0.3, 2)
    .cx(2, 3)
    .build();
let res = run_mitm_observable(&circuit, &[PauliTerm::z(3)], MitmOptions::default())?;
assert!(res.certified_error_bound < 1e-10);
# Ok::<(), prism_q::PrismError>(())
```

## ZX phase teleportation and cubic phase states

Two standalone Rust APIs target non-Clifford simplification and third-level Clifford
hierarchy circuits (both are also reachable automatically through `BackendKind::Auto`
when a circuit matches their routing predicates):

- **`Circuit::zx_phase_teleport(&options)`** reduces non-Clifford rotation counts by
  budgeted ZX phase teleportation while preserving the unitary up to global phase and
  never increasing two-qubit gate count. `ZxTeleportOptions` sets `max_millis`, `max_ops`,
  and `angle_tolerance`; `ZxTeleportReport` reports `t_count_before`, `t_count_after`,
  `teleports`, and `budget_reached`.
- **`CubicPhaseState` and `HypergraphC3`** (`src/engines/cubic_phase/`) lift GF(2)
  stabilizer arithmetic natively to the third level of the Clifford hierarchy (`CCZ`,
  `Toffoli`, `CS`, `T`, `CZ`, `S`, `Z`, `CNOT`, `X`, `H`) without expanding `CCZ` or
  `Toffoli` into T gates. `CubicPhaseOptions` caps `max_rank` (default `1024`) and
  `max_cubic_terms` (default `16_384`); `HypergraphC3::from_circuit` evaluates exact
  Pauli expectations via hypergraph Arf-Gauss reduction.

```rust
use prism_q::engines::cubic_phase::{CubicPhaseOptions, CubicPhaseState, HypergraphC3};
use prism_q::{CircuitBuilder, PauliTerm, ZxTeleportOptions};

let circuit = CircuitBuilder::new(3).h(0).h(1).h(2).ccx(0, 1, 2).build();
let state = CubicPhaseState::from_circuit(&circuit, CubicPhaseOptions::default())?;
assert_eq!(state.num_qubits(), 3);

if let Some(hg) = HypergraphC3::from_circuit(&circuit) {
    let _z2 = hg.expect_pauli(&[PauliTerm::z(2)])?;
}

let t_circuit = CircuitBuilder::new(2).t(0).cx(0, 1).t(0).cx(0, 1).build();
let (_reduced, report) = t_circuit.zx_phase_teleport(&ZxTeleportOptions::default())?;
assert!(report.t_count_after <= report.t_count_before);
# Ok::<(), prism_q::PrismError>(())
```

[`clifford_t_circuit`](../reference/builders.md) builds random Clifford+T test circuits.
