# Circuit Feasibility Analysis

The circuit feasibility analyzer inspects a circuit and request before execution. It
reports whether the request can run under current limits, which route the planner
selects, how much memory the route and reference representations require, what structural
properties govern simulation cost, and which query or configuration changes can unblock a
failing run.

## Quick start

In Rust, call `prism_q::analyze` for a default `Query::Run` check, or call
`Simulate::analyze` on a configured request:

```rust
use prism_q::circuits::ghz_circuit;
use prism_q::{Limits, Query, analyze, simulate};

let ghz = ghz_circuit(1000);
let report = analyze(&ghz).unwrap();
assert_eq!(report.plan, simulate(&ghz).plan(Query::Run).unwrap());
println!("{report}");

let constrained = simulate(&ghz)
    .limits(Limits::new().max_probability_qubits(16))
    .analyze(Query::Marginals)
    .unwrap();
assert!(constrained.plan.would_fail.is_none());
```

In Python, use `prism_q.analyze` or `Simulation.analyze`:

```python
import prism_q as pq

ghz = pq.circuits.ghz(1000)
report = pq.analyze(ghz)
print(report)

ansatz = pq.circuits.hardware_efficient_ansatz(24, 3, 42)
constrained = (
    pq.simulate(ansatz)
    .limits(pq.Limits(max_statevector_qubits=16))
    .require_exact()
    .analyze(pq.Query.marginals())
)
print(constrained.feasibility.status)
print([rec.code for rec in constrained.recommendations])
```

## Planner parity

Analysis consumes the same planner, limits, and route validation used by execution. For
every valid request, `request.analyze(query)?.plan == request.plan(query)?`.

Malformed requests (such as a qubit index outside the circuit register in an observable or
zero trajectories) return an error, matching `plan()`. Valid requests whose selected route
hits a memory cap, hardware limit, exactness constraint, or backend incompatibility return
an `AnalysisReport` whose `plan.would_fail` names the failure and whose feasibility status
is `Infeasible`.

## Feasibility versus exactness

Feasibility and accuracy are tracked separately:

- `Feasible`: no static failure is predicted and known resource limits are satisfied. An
  approximate route (such as an MPS with a bounded bond dimension within memory limits)
  can still be `Feasible`.
- `ConditionallyFeasible`: no static failure is predicted, but runtime state growth
  (sparse support, tensor contraction intermediates, Pauli terms, or conditional
  fallbacks) can still hit limits during execution.
- `Infeasible`: the planner predicts failure, or an attached GPU device lacks required
  VRAM. An exact route (such as a wide explicit statevector) can be `Infeasible`.
- `Unknown`: critical resource bounds or device memory availability cannot be verified
  statically.

An `Unknown` memory estimate does not by itself imply infeasibility.

## Structural analysis and independence

`report.structure` scans the circuit once for gate counts, depth, gate histogram,
Clifford and T counts, real amplitude eligibility, diagonal fraction, product state
eligibility, dynamic operations, interaction distance, and nearest-neighbor layout.

Component counts distinguish two views:

- `interaction_component_sizes`: connected components of the static quantum gate graph.
- `independent_component_sizes`: components that remain safe to simulate independently
  after accounting for classical conditionals, shared measurement classical bits, save
  points, attached noise models, and supplied initial states.

When those views differ, `independence_blockers` records the coupling causes.

Structural heuristics never claim actual entanglement, sparse support, or Schmidt rank.
`log2_support_bound` and `exact_1d_mps_bond` come from `CircuitFingerprint` and return
`None` whenever a static bound is unavailable.

## Resource estimation and overflow safety

`report.resources` preserves `plan.peak_memory` unmodified as `planner_peak_memory`, adds
breakdowns for each backend (`state_storage`, `workspace`, `output_allocation`,
`sampling_buffers`, `host_memory`, `device_memory`, `per_rank_memory`, and
`communication_buffers`), and reports reference storage sizes for dense complex
statevector, real statevector, density matrix, stabilizer tableau, and product state.

Sizes exceeding `u128` stay symbolic as `ByteSize::PowerOfTwo` (for example, `2^1004 bytes`
for a 1,000-qubit statevector) instead of saturating. Buffer estimates exclude allocator
overhead, circuit IR storage, fusion temporaries, and OS or driver memory, and are never
presented as guaranteed process peak RSS.

## Lightweight versus detailed mode

Lightweight mode (the default) runs one planner pass and one linear structural scan
without probing every explicit backend. Pass `AnalysisOptions::detailed()` (or
`analyze_detailed` in Rust, `detailed=True` in Python) to evaluate every candidate
backend through the planner against the full request and query.

## Structured output and recommendations

`AnalysisReport` supports:

- Concise text via `Display` (`str(report)` in Python)
- Full text via `display_detailed()` (`report.format_detailed()` in Python)
- RFC-8259 JSON via `to_json()`
- Nested Python dictionaries via `to_dict()` and Jupyter HTML display via `_repr_html_()`

Every recommendation carries a stable reason code, numerical evidence from the circuit and
limits, a suggested action, and explicit tradeoffs whenever an alternative changes
execution semantics (such as replacing exact density matrix evolution with sampled
trajectories or relaxing `require_exact`).
