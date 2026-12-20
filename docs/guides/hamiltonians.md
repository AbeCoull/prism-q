# Hamiltonian Evolution

A Hamiltonian is a `PauliObservable`, `H = sum c_j P_j`, the same type the expectation
terminals read. Evolving under it appends Pauli rotations to a circuit, so the result runs
on any backend and fuses like any other gate.

## Single rotations

`Circuit::add_pauli_rotation(theta, factors)` and `CircuitBuilder::pauli_rotation` append
`exp(-i theta P / 2)` for one Pauli string `P`. A weight-1 string lands as `rx`, `ry` or
`rz`, `ZZ` as `rzz`, and any other string as the native `PauliRot`, which the statevector
applies in one pass and fusion batches at 16 qubits and above.

## Trotter product formulas

`Circuit::add_trotter` and `CircuitBuilder::trotter` append a product-formula
approximation of `exp(-i H t)`: `steps` steps of length `dt = t / steps`, each term as
the rotation `exp(-i c_j P_j dt)`. `TrotterOrder::First` is the Lie-Trotter formula,
`Second` the symmetric one, and `Suzuki(k)` the recursive formula of order `2k` at
`5^(k - 1)` second-order substeps per step.

Identity terms are dropped, since they contribute only a global phase, and so are zero
coefficients. Consecutive rotations of one string merge, so a second-order step over `m`
terms emits `2m - 1` rotations and adjacent steps share their boundary rotation.

```rust
# use prism_q::{CircuitBuilder, PauliObservable, PauliTerm, TrotterOrder, simulate};
let ising = PauliObservable::from_terms([
    (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
    (0.5, vec![PauliTerm::x(0)]),
    (0.5, vec![PauliTerm::x(1)]),
])?;
let evolved = CircuitBuilder::new(2)
    .h(0)
    .h(1)
    .trotter(&ising, 1.0, 8, TrotterOrder::Second)
    .build();
let energy = simulate(&evolved).seed(42).observable_expectation(&ising)?.mean;
assert!((energy - 1.0).abs() < 1e-2); // <H> is conserved up to the Trotter error
# Ok::<(), prism_q::PrismError>(())
```

Wider Pauli strings export to OpenQASM as the `r` spelling PRISM-Q reads back (see
[Supported gates](./openqasm.md#supported-gates)); run `circuit::expand_pauli_rotations`
first for output another toolchain reads.

## Automatic Z2 symmetry qubit tapering

Unitary circuits starting from `|0...0>` that conserve $Z_2$ Pauli symmetries (such as
fermionic parity or spin sector conservation in Jordan-Wigner and lattice Hamiltonians)
are tapered automatically before dense execution (`src/circuit/tapering.rs`). The pass
peels any leading weight 1 single-qubit Clifford prefix, conjugates Pauli rotation
generators through interior Clifford frames, and computes the nullspace of the resulting
GF(2) symplectic constraint matrix (up to 128 qubits) to discover mutually commuting
symmetry generators.

When symmetries exist, PRISM-Q builds a minimal native basis Clifford $V$, projects the
$r$ tapered qubits onto their initial state eigenvalues, and rewrites the circuit,
parameter links (including sign flips on affine bindings), and observables onto $n - r$
qubits. Observable terms that anticommute with a conserved symmetry have exact zero
expectation and are dropped outright.

Tapering runs automatically on `Auto` statevector, real statevector, and MPS fallback
expectation queries past the memory cap, explicit `DensityMatrix` expectations,
`observable_variance` (where symmetries are additionally constrained to commute with
every Hamiltonian term so $V H^2 V^\dagger = (V H V^\dagger)^2$), and CPU/CUDA adjoint
gradients (`expectation_gradient`, `expectation_vjp`, `expectation_jacobian`, and
`PreparedAdjoint`). Width floors are 12 qubits for statevector routes and 10 qubits for
noiseless density matrices, up to 128 qubits. Because conjugation can raise Pauli gate
weights, a sweep cost guard accepts a tapered candidate only when it brings an oversize
circuit inside the dense cap or lowers estimated sweep cost below 78% of the original;
otherwise it drops the highest weight symmetry generator and retries.

## Tiled Walsh-Hadamard evaluation for large Hamiltonians

Evaluating a dense statevector expectation, variance, or adjoint gradient against a
large Hamiltonian avoids scanning the full statevector once per Pauli string
(`src/backend/tiled_pauli/`, `src/backend/pauli_eval.rs`). Once a statevector has at
least 256 amplitudes (8 qubits) and a query carries at least 16 Pauli terms, PRISM-Q
switches automatically to a tiled Walsh-Hadamard evaluator on both complex and real
statevectors.

Each basis index splits into high bits and 8 low bits ($2^8 = 256$ amplitudes, 4 KiB per
complex tile or 2 KiB real), and Pauli terms are partitioned by `(x_hi, x_lo, z_lo)`.
Each tile loads its partner slice `phi[i_hi ^ x_hi .. +256]` once into L1 cache,
computes the `z_hi` parity once per tile instead of once per amplitude, and expands the
`z_lo` weights across the tile via a direct loop (up to 4 distinct `z_lo` patterns), a
pruned Walsh-Hadamard transform (up to 6 active low bits), or a full 256 point transform.
For commuting group moments in `observable_expectation`, qubits measured in `X` or `Y`
rotate to the `Z` basis in 16 KiB L1 blocks (`1,024` amplitudes) and evaluate first and
second moments in 64 entry Walsh-Hadamard blocks. Transforms over the whole register use
an AVX2+FMA kernel blocked for L1 and L2 (`2^11` and `2^14` entries, parallelized from
16 qubits).

## MPO mixed states and DAOE autocorrelators

For 1D noisy or weakly entangled chains past the density matrix qubit ceiling,
`BackendKind::Mpo { max_bond_dim }` evolves the density operator in the real Pauli basis.
For late-time infinite-temperature autocorrelators
`C_{BA}(t) = 2^{-n} Tr(B(t) A(0))` of low-weight observables,
`MpoBackend::infinite_temp_autocorrelator_daoe` applies Dissipation Assisted Operator
Evolution (DAOE): a zip-up weight automaton of bond dimension `l_star + 1` damps Pauli
strings of Hamming weight `w > l_star` by `exp(-gamma * (w - l_star))` every
`damping_stride` unitary layers while leaving strings of weight `w <= l_star` untouched.

```admonish warning title="Infinite-temperature autocorrelators only"
DAOE is valid strictly for infinite-temperature and hydrodynamic autocorrelators
`2^{-n} Tr(B(t) A(0))` of low-weight observables. Do not apply it to pure-state quenches
`<0^n|O(t)|0^n>`, where `|0^n><0^n|` overlaps damped high-weight `Z` strings.
```

`DaoeOptions` defaults to `max_bond_dim = 64`, `l_star = 3`, `gamma = 0.05`,
`damping_stride = 2`, `svd_epsilon = 1e-12`, `check_convergence = true`, and
`convergence_warn_threshold = 0.10`. When `check_convergence` is enabled, a companion
`l_star + 1` evolution runs and sets `DaoeAutocorrelatorReport::echo_warning` if the
final relative difference exceeds the threshold (flagging unconverged or echo regimes).

```rust
use prism_q::{CircuitBuilder, DaoeOptions, MpoBackend, PauliTerm};

let layer = CircuitBuilder::new(4)
    .rzz(0.2, 0, 1)
    .rzz(0.2, 2, 3)
    .rx(0.3, 0)
    .rx(0.3, 1)
    .rx(0.3, 2)
    .rx(0.3, 3)
    .build();
let layers = vec![layer; 4];
let z0 = [PauliTerm::z(0)];
let report = MpoBackend::infinite_temp_autocorrelator_daoe(
    &layers,
    &z0,
    &z0,
    DaoeOptions::default(),
)?;
assert_eq!(report.values.len(), layers.len() + 1);
assert!((report.values[0] - 1.0).abs() < 1e-12);
# Ok::<(), prism_q::PrismError>(())
```

## Permutation symmetry reduction (`OrbitState`)

Symmetric Trotter, QAOA, and spin models built from single-qubit gates and diagonal
two-qubit entanglers (`Cz`, `Rzz`, controlled phase) admit exact symmetry reduction via
1-WL color refinement. `Auto` selects `OrbitQuotient` automatically when symmetry fits
its routing bounds; `simulate_orbit` and `OrbitState::simulate` expose the reduced space
directly in Rust for `OrbitSymmetryKind::TwinBlocks` (Dicke tensor space), `Ring`, and
`Torus` topologies. `OrbitOptions` sets `max_dimension` (default `2^22`), `max_csr_bytes`
(default 128 MiB), and `angle_tolerance` (`1e-11` rad).

```rust
use prism_q::CircuitBuilder;
use prism_q::engines::orbit::{OrbitOptions, simulate_orbit};

let mut b = CircuitBuilder::new(6);
for q in 0..6 {
    b.h(q);
}
for q in 0..6 {
    b.rzz(0.3, q, (q + 1) % 6);
}
for q in 0..6 {
    b.rx(0.4, q);
}
let circuit = b.build();
let state = simulate_orbit(&circuit, &OrbitOptions::default())?;
assert!(state.report().compression_ratio > 1.0);
let _z0 = state.expect_z(0)?;
let _zz = state.expect_zz(0, 1)?;
let _counts = state.sample_counts(128, 42);
# Ok::<(), prism_q::PrismError>(())
```

For unitary expectation values that split circuit depth between a forward MPS and
backward sparse Pauli dynamics, see
[MitM MPS x SPD](./clifford-t.md#mitm-mps-x-spd).
