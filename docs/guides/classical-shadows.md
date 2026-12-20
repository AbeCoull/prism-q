# Classical Shadows

Classical shadows draw randomized measurement snapshots from a prepared quantum state
and store them in a compact bit matrix (`ClassicalShadow`). One acquired shadow answers
many queries afterward without rerunning the circuit: Pauli expectation values,
Hamiltonian energies, reduced density matrices, subsystem purities, Renyi-2 entropies,
paired shadow overlaps, and target state fidelities.

## Ensembles and sample scaling

`ShadowEnsemble` selects the random measurement unitary applied to each snapshot before
computational basis readout:

| Ensemble | Rust / Python constructor | Sample scaling | Best for |
| --- | --- | --- | --- |
| Local Pauli | `ShadowEnsemble::LocalPauli` / `ShadowEnsemble.local_pauli()` | $O(3^k / \varepsilon^2)$ for weight $k$ Paulis; $O(4^{\lvert A \rvert} / \varepsilon^2)$ for purity on subsystem $A$ | Local observables, low weight Hamiltonians, reduced density matrices, small subsystems |
| Global Clifford | `ShadowEnsemble::GlobalClifford` / `ShadowEnsemble.global_clifford()` | $O(1 / \varepsilon^2)$ for pure state fidelity (shadow norm bounded by 3, independent of $n$) | Fidelity against stabilizer, dense, or MPS targets; full register purity |
| Derandomized Pauli | `ShadowEnsemble::derandomized_pauli(obs)` / `ShadowEnsemble.derandomized_pauli(obs, eta=0.9)` | Greedy schedule tuned to the terms in `obs` | Known `PauliObservable` Hamiltonians where uniform local bases waste shots on mismatched axes |

`LocalPauli` samples an independent uniform `X`, `Y`, or `Z` basis on each qubit. Its
sample complexity for weight $k$ observables depends on $k$ rather than the register
width $n$, and median of means aggregation lets $L$ observables converge together in
$O(\log L)$ snapshots. `GlobalClifford` draws exact Haar uniform $n$ qubit Clifford
circuits using the Bravyi-Maslov algorithm. Call `prepare_tableaux()` once on a global
Clifford shadow before repeated estimation calls so the inverted stabilizer
tableaux $U_i^\dagger |b_i\rangle$ are built and cached once.

`DerandomizedPauli` runs the greedy derandomization pass of Huang, Kueng, and Preskill
over a fixed `PauliObservable` with confidence parameter `eta` in `(0, 1)` (default `0.9`).
Because its bases are not drawn uniformly, nonlinear estimators (`estimate_purity`,
`estimate_renyi2_entropy`, `estimate_overlap`) and `RobustShadowCalibration` accept only
uniform `LocalPauli` or `GlobalClifford` shadows.

## Acquiring a shadow

Acquire a shadow through the same `simulate` builder used for shots and expectations.
Noiseless runs prepare the circuit once on `Statevector`, `RealStatevector`,
`Stabilizer`, `Mps`, `DensityMatrix`, or `ProductState` (`LocalPauli` and
`DerandomizedPauli` only) and reuse that state across all `num_snapshots` draws.
Attaching `.noise(...)` on `DensityMatrix` evolves the exact mixture once and applies
readout flips directly to the snapshot bits; attaching `.noise(...)` on a pure state
backend or `.shadow_noise(...)` for measurement layer noise runs one trajectory per
snapshot.

Only state preparation circuits qualify: unitary gates, barriers, and resets on
`DensityMatrix` or noisy trajectory routes. Mid-circuit measurements, conditionals,
guarded regions, and save points return `IncompatibleBackend`. Inspect the selected
backend and memory upper bound beforehand with `plan(Query::ClassicalShadows { ... })`
in Rust or `plan(Query.classical_shadows(ensemble, num_snapshots))` in Python.

### Python

```python
import prism_q as pq

ghz = pq.circuits.ghz(4)

# Local Pauli shadow for Pauli strings, Hamiltonians, RDMs, and purity.
local = pq.simulate(ghz).seed(42).classical_shadows(pq.ShadowEnsemble.local_pauli(), 12_000)
zz = local.estimate_pauli("ZZII", num_batches=11)
obs = pq.PauliObservable([(0.5, "IIII"), (1.0, "ZZII"), (1.0, "IIZZ")])
energy = local.estimate_observable(obs, num_batches=11)
rdm = local.estimate_reduced_density_matrix([0, 1])
purity = local.estimate_purity([0], num_batches=9)
renyi2 = local.estimate_renyi2_entropy([0], num_batches=9)

# Global Clifford shadow for target state fidelity independent of qubit count.
cliff = pq.simulate(ghz).seed(7).classical_shadows(pq.ShadowEnsemble.global_clifford(), 3_000)
cliff.prepare_tableaux()
target = pq.StabilizerBackend(0)
target.run(ghz)
fidelity = cliff.estimate_fidelity_stabilizer(target, num_batches=11)

# Derandomized local Pauli schedule tailored to one Hamiltonian.
derand = (
    pq.simulate(ghz)
    .seed(55)
    .classical_shadows(pq.ShadowEnsemble.derandomized_pauli(obs, eta=0.9), 2_000)
)
derand_energy = derand.estimate_observable(obs, num_batches=9)
```

### Rust

```rust
use prism_q::backend::Backend;
use prism_q::{
    PauliObservable, PauliTerm, ShadowEnsemble, StabilizerBackend,
    circuits::ghz_circuit, simulate,
};

let ghz = ghz_circuit(4);
let local = simulate(&ghz)
    .seed(42)
    .classical_shadows(ShadowEnsemble::LocalPauli, 12_000)?;

let zz = local.estimate_pauli(&[PauliTerm::z(0), PauliTerm::z(1)], 11)?;
let obs = PauliObservable::from_terms([
    (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
    (1.0, vec![PauliTerm::z(2), PauliTerm::z(3)]),
])?;
let energy = local.estimate_observable(&obs, 11)?;
let rdm = local.estimate_reduced_density_matrix(&[0, 1])?;
let purity = local.estimate_purity(&[0], 9)?;
assert!((zz.median_of_means - 1.0).abs() < 0.1);
assert!((energy.median_of_means - 2.0).abs() < 0.15);
assert!((purity.median_of_means - 0.5).abs() < 0.1);
assert_eq!(rdm.qubits, vec![0, 1]);

let cliff = simulate(&ghz)
    .seed(7)
    .classical_shadows(ShadowEnsemble::GlobalClifford, 3_000)?;
cliff.prepare_tableaux();
let mut target = StabilizerBackend::new(0);
target.init(4, 0)?;
target.apply_instructions(&ghz.instructions)?;
let fidelity = cliff.estimate_fidelity_stabilizer(&target, 11)?;
assert!((fidelity.median_of_means - 1.0).abs() < 0.15);
# Ok::<(), prism_q::PrismError>(())
```

## Estimators and `ShadowEstimate`

Every scalar estimator returns a `ShadowEstimate` with six fields:

- `mean`: arithmetic mean over all snapshots (or matching snapshots under a derandomized
  schedule).
- `median_of_means`: median across `num_batches` contiguous deterministic batch means
  (Python defaults `num_batches` to `9`; Rust takes it explicitly).
- `std_error`: standard error of `mean`.
- `batch_spread`: empirical standard deviation across the batch means.
- `shadow_norm_bound`: theoretical shadow norm uncertainty bound
  $\sqrt{\|O\|_{\text{shadow}}^2 / M}$.
- `num_batches`: batch count used for the median of means split.

| Method | Supported ensembles | Notes |
| --- | --- | --- |
| `estimate_pauli`, `estimate_paulis` | All three | Evaluates one or a batch of Pauli strings |
| `estimate_observable` | All three | Weighted sum over a `PauliObservable`, preserving covariance across terms inside each batch |
| `estimate_reduced_density_matrix` | `LocalPauli`, `GlobalClifford` | Returns `ReducedDensityMatrix` (`qubits[0]` LSB); capped at 12 qubits (256 MiB) |
| `estimate_fidelity_stabilizer`, `estimate_fidelity_stabilizers` | `GlobalClifford` | Computes $(2^n + 1)\lvert\langle\phi \vert U_i^\dagger \vert b_i\rangle\rvert^2 - 1$ against one or more `StabilizerBackend` targets |
| `estimate_fidelity_statevector` | `GlobalClifford` | Fidelity against a dense `2^n` statevector |
| `estimate_fidelity_mps` (Rust) | `GlobalClifford` | Fidelity against an `MpsBackend` target |
| `estimate_purity` | Uniform `LocalPauli`, `GlobalClifford` | Unbiased U-statistic for $\mathrm{Tr}(\rho_A^2)$; needs at least 2 snapshots per batch |
| `estimate_renyi2_entropy` | Uniform `LocalPauli`, `GlobalClifford` | $-\ln \mathrm{Tr}(\rho_A^2)$, with purity floored at `1e-12` before taking the logarithm |
| `estimate_overlap` | Matching uniform ensembles | Paired shadow U-statistic $\mathrm{Tr}(\rho_A \sigma_A)$ over `subsystem` (or all qubits when omitted / `None`) |

`stabilizer_overlap_sq` is also exposed at the crate root and Python module root for
computing $|\langle\phi_1|\phi_2\rangle|^2$ directly between two stabilizer tableaux of
equal width.

## Robust noise mitigation

Measurement layer gate errors and readout errors attenuate shadow expectation values.
`RobustShadowCalibration` implements the calibration protocol of Chen, Yu, Zeng, and
Flammia: it acquires calibration snapshots on $|0\rangle^{\otimes n}$ under the same
measurement noise and estimates the channel attenuation factors.

- For uniform `LocalPauli` shadows, calibration estimates attenuation factors $f_k$ for
  weights $k = 0 \dots \text{max\_weight}$ using an $O(n \cdot \text{max\_weight})$
  elementary symmetric polynomial pass per snapshot that averages over all $\binom{n}{k}$
  subsets simultaneously.
- For `GlobalClifford` shadows, calibration estimates a single `global_factor` $f$ and
  rescales the traceless part of fidelity estimates as
  $F_{\text{mit}} = 2^{-n} + (F_{\text{raw}} - 2^{-n}) / f$.

An attenuation factor with $|f| < 10^{-4}$ is rejected with `InvalidParameter` so noise
amplification cannot blow up silently. Build a calibration directly with
`RobustShadowCalibration::calibrate` (from a `NoiseBuilder`), `calibrate_with_readout`
(from `(p01, p10)` readout error tuples for each qubit), or `from_calibration_shadow` (from
an existing $|0\rangle^{\otimes n}$ shadow).

```python
import prism_q as pq

ghz = pq.circuits.ghz(4)
readout = [(0.08, 0.08)] * 4
cal = pq.RobustShadowCalibration.calibrate_with_readout(
    4,
    pq.ShadowEnsemble.local_pauli(),
    readout,
    num_snapshots=16_000,
    max_weight=2,
    seed=77,
)

noise_builder = pq.NoiseBuilder().uniform_readout_error(0.08, 0.08)
noisy = (
    pq.simulate(ghz)
    .shadow_noise(noise_builder)
    .seed(88)
    .classical_shadows(pq.ShadowEnsemble.local_pauli(), 16_000)
)
mitigated = noisy.estimate_pauli_mitigated("ZZII", cal, num_batches=11)
```

Note the argument order difference between the two languages: Python takes `calibration`
before `num_batches=9` (and `max_weight` before `seed` on calibration constructors),
whereas Rust takes `num_batches` before `&calibration` (`estimate_pauli_mitigated(&terms, 11, &cal)`)
and `seed` before `max_weight` (`calibrate(n, ensemble, &builder, num_snapshots, seed, max_weight)`).
The mitigated family covers `estimate_pauli_mitigated`, `estimate_paulis_mitigated`,
`estimate_observable_mitigated`, `estimate_fidelity_stabilizer_mitigated`, and
`estimate_fidelity_statevector_mitigated`.
