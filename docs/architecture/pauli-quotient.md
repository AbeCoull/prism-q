# Pauli Quotient Propagation

`prism_q::engines::unified_pauli::quotient` computes `⟨0ⁿ| U† H U |0ⁿ⟩` by backward Pauli
propagation that merges strings the rest of the circuit cannot tell apart. It truncates
nothing. `run_pauli_quotient` evaluates at the angles a circuit holds, and
`CompiledPauliQuotient` keeps the propagation as a graph over symbolic sines and cosines
that answers values and gradients at any binding.

Write `(x, z)` for the Hermitian string `i^{|x ∧ z|} XˣZᶻ`, with `x` and `z` bit vectors
over GF(2), `x·z` for their inner product and `|x ∧ z|` for the number of `Y` letters.

## Normal form

A circuit of Clifford gates and Pauli rotations equals `C R_m … R_1` up to global phase,
where `R_t = exp(-iθ_t P_t / 2)`, once every Clifford moves past the rotations towards the
observable. `P_t` is the original generator conjugated by the Cliffords before it, and the
observable becomes `C† O C`. The start state stays `|0ⁿ⟩`.

A gate that drives a parameter stays a rotation at every template angle. A fixed rotation
at a multiple of `π/2` joins `C`, and two fixed rotations about one string merge when every
rotation between them commutes with it. Rotations that commute with the observable and
with every kept generator after them drop out.

## Remaining span

Let `a_t` be the X mask of `P_t` and `F_t = span(a_1, …, a_t)`. The state after the first
`t` rotations is supported on basis states in `F_t`, because each rotation maps `|f⟩` to a
combination of `|f⟩` and `|f ⊕ a_t⟩`. Two facts about a string `(x, z)` met while
propagating backward through step `t` follow.

**Elimination.** If `x ∉ F_t`, the string maps the support of the state to a disjoint set of
basis states, so its expectation is zero at every angle.

**Equivalence.** If `x ∈ F_t` and `z ⊕ z′` is orthogonal to all of `F_t`, then
`Zᶻ` and `Z^{z′}` agree on the support, so `XˣZᶻ` and `XˣZ^{z′}` have the same expectation.
The Hermitian strings then agree up to `i^{|x ∧ z| - |x ∧ z′|}`. The exponent is even,
since both counts have the parity of `x·z = x·z′`, so the factor is a sign.

The restricted coefficients therefore live on pairs of an `x` in `F_t` and a functional on
`F_t`, at most `4^{dim F_t}` of them, and the count depends on `dim F_t`, not on `n`.

Replacing a string by another member of its class before applying `P_t` is also sound. The
commutation test needs `a_t·z`, which the class fixes because `a_t ∈ F_t`, and the product
with `P_t` stays in the class the original product would reach.

## Flag coordinates

The spans are nested, `F_0 = 0 ⊆ F_1 ⊆ … ⊆ F_m`, and grow by at most one dimension per
step. Taking each mask that enlarges the span, in circuit order, gives a basis
`v_1, …, v_r` in which every `F_t` is spanned by a prefix. Write `|f⟩` as `|c⟩` with
`f = Σ c_i v_i`. Then `XˣZᶻ` acts as `X^{c(x)} Z^{(z·v_1, …, z·v_r)}`.

In these coordinates a string is canonical as soon as the bits past the current prefix are
zero. Passing a step that lowers the dimension closes the last open coordinate `k`: strings
that flip `k` vanish and the rest drop their Z bit on `k`. All sign corrections happen once,
in the change of basis, because clearing a Z bit where the X bit is zero leaves the number
of `Y` letters alone. Keys have `2r` bits, so a wide circuit with a small span uses short
keys. The coordinates are one CNOT network, which also shows that the method equals
eliminating computational coordinates after the right CNOT circuit.

The step that closes `k` never adds a string. Its generator flips `k` alone, so of the
cosine and sine branches of an anticommuting string exactly one leaves `k` unflipped. Only
the `m - r` other rotations branch, and no propagation holds more than `2^{m-r}` strings.

## Width bound

After the rotations in a set `B` have been applied, every string alive has the form
`O · Π_{t∈S} P_t` with `S ⊆ B`. Let `T` send a string to its class under the span `F` of the
rotations left. The labels reachable from `O` are a coset of the span of `T(B)`, and
requiring the X part to lie in `F` costs one dimension for each coordinate `B` closed:

```text
width(B) = rank T(B) - r + rank F        strings alive ≤ 2^width(B)
```

An equivalent form splits `T(B)` by its X part `A`:
`dim(A ∩ F) + rank{z restricted to F : (0, z) ∈ span(B)}`.

The bound reads only the set `B`, never the order inside it. The number of strings can stay
far below it, since `S` must also survive the commutation tests, and it is a worst case
rather than an estimate of run time.

## Order

Rotations that commute may trade places without changing the unitary. A legal order keeps
every anticommuting pair in sequence. The best peak width over legal orders is a path
problem over sets, and the searches here approximate it:

- `Greedy` applies the ready rotation that adds least to the width.
- `Wavefront` picks the light combination of masks that the fewest unapplied rotations
  stand in front of, applies those rotations, and so closes one coordinate at a time.
- `Beam` runs the wavefront search over several partial orders. Two orders of one set have
  the same future, so only the cheaper is kept.
- A local pass then swaps neighbours that commute while that lowers the width between them.
- `Auto` keeps the circuit's order as a candidate and tries none other when the bound on
  total strings is small. Otherwise it ranks the candidates by peak and total bound and runs
  them under growing caps until one finishes, so a misleading bound costs a constant factor.
  A compile for few evaluations first gives the circuit's order 32 edges a rotation, and
  searches when that runs out. At `expected_evaluations` of 16 or more it adds the beam
  search, compiles the rivals and keeps the graph with the fewest edges among those no
  larger to build than the first.

A layered chain shows the effect. Three rounds of `RX`, `RZ` and `RXX` on neighbours, read
through the global Z parity, have a width of `2n` bits in layer order and 8 bits at every
`n` in the order the wavefront search finds. The searches read commutation and the row space
of the masks alone. Neither knows any circuit family, and a CNOT network in front changes no
decision.

Search effort counts word operations and stops at `search_work`. No clock takes part, so
one input always gives one order.

## Compiled graph

`CompiledPauliQuotient` runs the propagation once with a node for each coefficient and an
edge for each cosine or sine factor. The edges carry sources and destinations, and
evaluation needs no hashing, no GF(2) arithmetic and no allocation inside the edge loop.

A reverse pass removes nodes that reach no readout. A value sweep reuses the register of a
node after its last read, so its workspace is the peak of live values. A gradient holds the
value of every node and then runs the edges backward once, at a cost that does not grow with
the number of parameters. Several angles driving one slot add into one gradient entry with
their own scale. Batches of values fill eight lanes at a time and split across threads once
they are large enough.

**Rank.** Expand the expectation over `{1, cos θ, sin θ}` of each rotation, with every angle
independent, and reshape the coefficient tensor at the boundary after `t` backward steps
into applied against remaining angles. Its rank equals the number of classes alive at that
boundary that some choice of later branches carries to a nonzero readout.

The tensor is `Σ_k c_k(applied) g_k(remaining)` over those classes, so it suffices that no
monomial occurs under two of them. In `c_k` a factor of 1, `cos` or `sin` at each step says
whether the string commuted and which branch it took, and from the observable that leads to
one class. In `g_k` read the factors from the readout upward: the branch gives the string
before the step from the one after it, and whether the string commuted gives `a_t·z`, the
one bit that a step lowering the dimension erases. Each monomial again names one class.
Both families are then linearly independent.

No exact scheme that passes a linear state across the boundary can therefore use fewer
values for that order. The statement covers independent angles only. Slots that share an
angle can lower the rank, and the graph does not look for that.

## Antiunitary pruning

If every rotation left commutes with some `Θ = Z^μ K`, with `K` complex conjugation, then
`Θ` fixes the state up to phase and forces the expectation of each string it negates to
zero. `Θ` commutes with the rotation about `(a, b)` when `μ·a = 1 ⊕ a·b`. In flag
coordinates the step that closes a coordinate determines one bit of `μ`, so one scan from
the start of the circuit finds the longest stretch with a solution. Rotations in that
stretch map negated strings to negated strings, hence a single sweep where it begins
removes them all.

The option `use_antiunitary` is on by default because the scan and the sweep cost less than
one propagation step. On the measured workloads it seldom removed a string that the reverse
pass would have kept. It helps observables with an odd number of `Y` letters on real
circuits, which it finds to be zero without building a graph.

## Limits and refusals

Options cap the strings held, nodes, edges, compile memory and gradient workspace. A run
past a cap returns `PrismError::ResourceLimit` with the resource, the size reached and the
cap. Measurement, reset, feedback, saves, noise and start states return
`PrismError::IncompatibleBackend`; a gate with no Pauli rotation form returns
`PrismError::BackendUnsupported`. Values must be finite.

An observable whose X mask lies outside the span of all masks is zero at every angle and is
found so before any propagation. `PauliQuotientReport::vanishing_terms` counts those terms.

## Dispatch

`PreparedCircuit::compile_pauli_quotient` compiles on request, whatever backend the circuit
was prepared for, and holds the latest graph or the limit it ran into. There is no
`BackendKind` for this engine: it has no state to sample or to read amplitudes from.

One automatic route uses it. Under `BackendKind::Auto` the
[parameter-shift gradient](./parameters.md#parameter-shift) compiles each term this way
under a budget set by the price of the shifted evaluations. `Simulate::plan` reports
`DeterministicPauli`, and the result is exact, so `require_exact` accepts it.
Other expectation routes under `Auto` do not consider it.

## When it helps

The method pays where the rotations left span few independent flips at some cut through a
legal order, and where the values are asked for many times:

- gradients past the statevector cap for shallow lattices, chains and ansätze;
- many evaluations of one circuit and observable, since replay runs in microseconds;
- parity structure hidden from qubit supports, such as pairs of known `ZZ` parity that
  steer one probe, where plain propagation doubles with every pair and this holds two
  strings.

It does not remove the exponential cost of generic circuits. Deep circuits on a connected
lattice, deep QAOA on expanders and long random strings still grow with depth, and on
registers a statevector holds that simulation is faster. For one value of a one-dimensional
circuit an MPS is usually faster too. `quotient_report` in the tools crate prints the
comparison for each workload:

```bash
cargo run -p prism-q-tools --release --bin quotient_report -- chain_parity
```

One run of it on a Core Ultra 7 270K Plus under Windows 11, for gradients. Width is in bits,
in the circuit's order and then in the order found. The last column counts the gradients
after which compiling and replaying took less time than that many adjoint gradients:

| Workload | Qubits | Width | Compile | Gradient from the graph | Adjoint gradient | Pays from |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Ising lattice 6x6, 3 steps | 36 | 17, 9 | 0.48 ms | 4.1 µs | past the cap | 1 |
| Chain parity, 3 rounds | 128 | 256, 8 | 48 ms | 0.69 ms | past the cap | 1 |
| Ising lattice 4x5, 3 steps | 20 | 16, 9 | 0.23 ms | 3.6 µs | 7.1 ms | 1 |
| Weighted QAOA on a cubic graph, p=2 | 20 | 13, 9 | 0.83 ms | 22 µs | 9.7 ms | 1 |
| Layered ansatz, 4 layers | 12 | 24, 9 | 1.1 ms | 32 µs | 0.66 ms | 2 |
| Chain parity, 3 rounds | 12 | 24, 8 | 2.4 ms | 80 µs | 0.93 ms | 3 |
| Weighted QAOA on a complete graph, p=1 | 12 | 12, 9 | 1.5 ms | 19 µs | 0.18 ms | 10 |
| QAOA on the Petersen graph, p=3 | 10 | 18, 15 | 64 ms | 3.8 ms | 0.12 ms | never |
| Chain parity, 6 rounds | 12 | 24, 14 | 166 ms | 7.8 ms | 2.0 ms | never |
| Layered ansatz, 6 layers | 12 | 24, 18 | 523 ms | 61 ms | 1.1 ms | never |

## Related work

The width bound counts ranks across a cut through the circuit, and so do several exact
simulators built on other representations: decision diagrams governed by linear rank-width
([2510.06775](https://arxiv.org/abs/2510.06775)), dynamic programming over a rank
decomposition of quadratic sums of powers
([2605.29944](https://arxiv.org/abs/2605.29944)), and contraction of ZX diagrams of low
rank-width ([2603.06764](https://arxiv.org/abs/2603.06764)). Those compute amplitudes or
probabilities from a graph of the circuit. Here the cut separates backward Pauli strings
from the flips still to come, and depends on the observable.

[2604.15043](https://arxiv.org/abs/2604.15043) also gives exact expectations as symbolic
functions of rotation angles, from a stabilizer simulator with auxiliary qubits.
[2304.03787](https://arxiv.org/abs/2304.03787) computes the trigonometric expansion of a
variational loss for Clifford circuits with Pauli rotations.
[Tapering](https://arxiv.org/abs/1701.08213) removes qubits by the symmetries of a whole
Hamiltonian, where the span here shrinks step by step.
