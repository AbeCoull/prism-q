# Observables and Gradients

## Expectation values

An observable is a Pauli string or a list of `(qubit, axis)` factors. In a string,
character `i` acts on qubit `i`, so `"ZIX"` is `Z0 ⊗ I1 ⊗ X2`: the leftmost character is
qubit 0, the order count keys use. A short string leaves the remaining qubits as
identity, and a string longer than the register raises `PrismError`. The factor form
names only non-identity qubits, so `[(0, "Z"), (2, "X")]` is the same observable and the
shorter spelling on a wide register. Both forms mix in one list, and Hamiltonian terms
take either as `(coefficient, observable)`.

`expectation()` is the one expectation terminal. A list of observables returns an
`ExpectationResult`: `.values` holds one `⟨ψ|P|ψ⟩` per observable as a `float64` array,
`.std_errors` the standard errors of a sampling route (else `None`), and `.metadata` the
route that served them. The result also indexes, slices to a `float64` array, has a
length, converts with `np.asarray` as its `.values`, and pickles with its metadata.

A `PauliObservable` returns an `ObservableExpectation` for the weighted sum. `mean` is
`<H>`. `group_variances` holds `Var(H_g)` for each commuting group and `variance` their
sum, the variance of an estimate drawing one shot per group, or `None` on a route without
grouping. `std_error` is set only when a sampling route estimated the terms. Weighted
terms must be wrapped in `PauliObservable([...])`. A bare `(coefficient, observable)`
list raises `TypeError`, as does a single factor list such as `[(0, "Z")]`, which is
written `[[(0, "Z")]]`. The circuit must be unitary, except on the density matrix below.
`observable_variance(hamiltonian)` returns `<H^2> - <H>^2` with the mean.

```python
from prism_q import CircuitBuilder, PauliObservable, simulate

circuit = CircuitBuilder(2).h(0).cx(0, 1).build()
observables = ["Z", "ZZ", [(0, "X"), (1, "X")]]
values = simulate(circuit).seed(42).expectation(observables).values
energy = simulate(circuit).seed(42).expectation(PauliObservable([(1.0, "ZZ"), (0.5, "XI")])).mean
```

On `BackendKind.density_matrix()` the circuit and any attached noise model evolve the
density matrix, and the values are exact `Tr(rho P)`, with none of the variance of
averaging trajectories. A reset evolves as a channel there, while a circuit with a
measurement raises `PrismError`, so strip measurements first:

```python
model = NoiseModel.empty(circuit)
model.add_event(0, NoiseChannel.amplitude_damping(0.3), [0])
dm = BackendKind.density_matrix()
exact = simulate(circuit).seed(42).noise(model).backend(dm).expectation([[(0, "Z")]]).values
```

Past the density-matrix qubit ceiling, `expectation_sampled(observables, trajectories)`
averages per-trajectory expectations over pure-state backends and returns sample means
and `.std_errors` (`PreparedCircuit.expectation_sampled` and `expectation_sampled_many`
expose the same estimator across parameter bindings). For damped circuits from 10 qubits,
`BackendKind.pauli_path()` (and `BackendKind.auto()` when the L1 truncation bound holds)
evaluates noisy expectations directly in the Heisenberg picture without trajectories:

```python
sampled = (
    simulate(circuit)
    .seed(42)
    .noise(model)
    .expectation_sampled([[(0, "Z")]], trajectories=256)
)
mean, stderr = sampled.values[0], sampled.std_errors[0]
```

```admonish note title="Compare with a tolerance"
Analytic means are not bit-stable across separate invocations. Hash-ordered term
accumulation can move the last ulp, so compare against `1e-12` rather than
asserting exact equality.
```

## Gradients

The [variational tutorial](../tutorials/variational.md) uses these gradients to
optimize an Ising energy.

`expectation_gradient` computes `⟨H⟩` and its exact gradient over the bound parameters
by the adjoint method, at a cost independent of the parameter count. Mark parameters
with `param(slot)` while building; `build_parametric()` returns the circuit with the
`Parameters` the gradient takes.

```python
import numpy as np
from prism_q import CircuitBuilder, simulate

builder = CircuitBuilder(2)
builder.ry(0.3, 0).param(0)
builder.cx(0, 1)
builder.rz(0.7, 1).param(1)
circuit, params = builder.build_parametric()

hamiltonian = [(1.0, [(0, "Z")]), (0.5, [(0, "Z"), (1, "Z")])]
result = simulate(circuit).seed(42).expectation_gradient(hamiltonian, params)
energy, gradient = result.value, result.gradient
```

The result is an `ExpectationGradient` holding `value` and a `float64` `gradient` with
one entry per slot. It unpacks, indexes and slices as the pair `(value, gradient)`, and
pickles. A Hamiltonian term is `(coefficient, observable)`. Gates sharing a slot accumulate
their gradients. `param()` accepts only differentiable gates (`rx`, `ry`, `rz`, `rzz`, `p`,
`pauli_rotation`), and the circuit must be unitary.

### Multiple observables: VJP and Jacobian

When a loss depends on several observables $O_0, \dots, O_{m-1}$, `expectation_vjp`
computes all expectations and the vector-Jacobian product
$\sum_k c_k \, \partial\langle O_k \rangle / \partial\theta$ in one forward pass and one
backward sweep. `expectation_jacobian` computes all expectations and the full
`(m, num_slots)` Jacobian matrix from one shared forward pass. Both are available on
`simulate(circuit)` and on `PreparedCircuit` for noiseless unitary circuits, and their
results (`ExpectationVjp` and `ExpectationJacobian`) unpack as `(values, gradient)` and
`(values, jacobian)`:

```python
obs_z0 = PauliObservable([(1.0, "ZI")])
obs_zz = PauliObservable([(1.0, "ZZ")])
cotangents = [1.0, 0.5]

vjp_vals, vjp_grad = (
    simulate(circuit).seed(42).expectation_vjp([obs_z0, obs_zz], cotangents, params)
)
jac_vals, jac_mat = (
    simulate(circuit).seed(42).expectation_jacobian([obs_z0, obs_zz], params)
)
assert jac_mat.shape == (2, params.num_slots)
assert np.allclose(vjp_grad, cotangents[0] * jac_mat[0] + cotangents[1] * jac_mat[1])

prepared_grad = PreparedCircuit(circuit, params, BackendKind.statevector())
p_vals, p_grad = prepared_grad.expectation_vjp(
    [0.3, 0.7], [obs_z0, obs_zz], cotangents, seed=42
)
assert np.allclose(p_vals, vjp_vals) and np.allclose(p_grad, vjp_grad)
```

### Noisy gradients (`PauliDagAd` and parameter shift)

`expectation_gradient_shift(hamiltonian, params)` evaluates exact noisy gradients on
`BackendKind.density_matrix()` (or `BackendKind.pauli_path()`) using `1 + 2 * links`
forward evaluations.

For reverse-mode noisy gradients in a single DAG pass, compile the circuit, Hamiltonian,
parameters, and optional noise model with `PauliDagAd.compile(...)` and evaluate repeated
parameter vectors via `dag.evaluate(values)`, or call `run_noisy_expectation_gradient`
once at the circuit's current angles. `PauliDagOptions(max_terms=4096, prune_threshold=1e-12)`
controls truncation (`max_terms=0` compiles exact up to the internal term ceiling).
`PauliDagGradient` exposes `value`, `gradient`, `peak_terms`, `l1_discarded`,
`l2_discarded`, and `exact`:

```python
from prism_q import (
    NoiseModel,
    PauliDagAd,
    PauliDagOptions,
    run_noisy_expectation_gradient,
)

noise = NoiseModel.uniform_depolarizing(circuit, 0.01)
opts = PauliDagOptions(max_terms=0)
dag = PauliDagAd.compile(circuit, hamiltonian, params, noise=noise, options=opts)
grad = dag.evaluate([0.3, 0.7])
one_shot = run_noisy_expectation_gradient(circuit, hamiltonian, params, noise, opts)
assert grad.exact and abs(grad.value - one_shot.value) < 1e-12
```

### Compiled exact expectations (`compile_pauli_quotient`)

`PreparedCircuit.compile_pauli_quotient(hamiltonian, ordering="auto")` compiles a noiseless
expectation to a graph that answers any binding exactly, with gradients, often past the
statevector cap. It pays when one circuit and Hamiltonian are evaluated many times; pass
that count as `expected_evaluations` to search harder for a small graph. `report` gives the
width bounds, sizes and times. A circuit that spreads past a limit such as `max_terms`
raises `PrismError` with `kind == "resource_limit"`. See
[Pauli Quotient Propagation](../architecture/pauli-quotient.md) for where it helps.

```python
import numpy as np
from prism_q import CircuitBuilder, PauliObservable, PreparedCircuit

n = 40
builder = CircuitBuilder(n)
for q in range(n):
    builder.rx(0.0, q).param(0)
for q in range(n - 1):
    builder.rzz(0.0, q, q + 1).param(1)
for q in range(n):
    builder.rx(0.0, q).param(2)
template, slots = builder.build_parametric()

energy = PauliObservable([(1.0, [(q, "Z"), (q + 1, "Z")]) for q in range(n - 1)])
prepared = PreparedCircuit(template, slots)
compiled = prepared.compile_pauli_quotient(energy, expected_evaluations=1000)
value, gradient = compiled.eval_and_grad([0.4, 0.3, 0.7])
sweep = compiled.eval_many(np.linspace([0, 0, 0], [1, 1, 1], 50))
assert gradient.shape == (3,) and sweep.shape == (50,)
```
