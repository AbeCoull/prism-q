# Architecture: Engine and Backend Graduation

PRISM-Q ships a single Rust library crate with a strict internal module DAG:

```text
error, limits, metadata, pauli, observable, parity, hash, linalg, platform, rng, env_knobs, threading
  -> gates
  -> circuit, circuits
  -> gpu, distributed, pulse
  -> backend
  -> engines
  -> sim
  -> qec
```

`scripts/arch_audit.py` enforces this layer direction, file and `mod.rs` size ratchets,
the `bench-internal` boundary, and `src/backend/` trait hygiene in `scripts/pre_pr.sh`
and CI.

## Default visibility

Every new simulation prototype starts as `pub(crate)`. Public visibility is earned at a
promotion step rather than granted during initial implementation. An internal prototype
can still run behind `BackendKind::Auto`, `BackendKind::DensityMatrix`, or an existing
entry point without adding public symbols, Python bindings, or semver surface.

## Promotion stages

### Stage 1: Internal engine (`pub(crate)`)

Appropriate for accelerated internal paths (such as `src/backend/ptm_density_matrix/`
behind `DensityMatrix`) and early research prototypes under `src/engines/`.

Requirements:

- Lives under `src/engines/` or as a `pub(crate)` module under `src/backend/`.
- Obeys the internal module DAG with no upward imports into `sim` or `qec`.
- Has unit and golden correctness tests against `StatevectorBackend` or
  `DensityMatrixBackend`.
- Keeps hot loops free of heap allocation and `dyn` dispatch, with `// SAFETY:` comments
  on every `unsafe` block.

### Stage 2: Specialized public engine (`prism_q::engines::*`)

Appropriate for standalone solvers and diagnostic oracles that callers invoke directly
outside `simulate()` (for example `CubicPhaseState`, `OrbitState`, `SuperSiteState`,
`SpectralDmState`, or `TrigonometricSurrogate`).

Requirements:

- All Stage 1 requirements.
- Exposed under the `engines` namespace (or `qec` for QEC oracles) rather than flattened
  into the crate root unless the engine is part of the core stable tier.
- Documented in `docs/guides/capabilities.md` (architecture support table) and
  `docs/architecture/backends.md` or `docs/architecture/api-surface.md`.
- Public API snapshot regenerated in `docs/architecture/public-api.txt`, with an explicit
  decision in `bindings/python/parity.toml` when the engine enters tracked parity scope.
- Experimental APIs that are still changing shape stay behind an opt-in Cargo feature
  such as `unstable-pulse`.

### Stage 3: Core backend (`Backend` trait and `BackendKind`)

Appropriate for a general state representation that participates in `simulate()` dispatch.

Requirements:

- All Stage 1 and Stage 2 requirements.
- Implements the sealed `Backend` trait and declares its flags in `BackendCapabilities`.
- Registered in `src/sim/registry.rs` with an explicit `auto_eligible` policy:
  - Approximate representations with truncation parameters chosen by the caller (`Mpo`,
    `Camps`, `TensorNetworkBp`), exact `4^n` mixtures (`DensityMatrix`), and backends
    requiring an explicit communicator (`DistributedStatevector`) are selected explicitly
    by design.
  - Earning an `Auto` route requires a selection rule guarded by a cost check, a matching
    `Simulate::plan` decision, route ledger tests, and a T2 benchmark A/B gate showing
    wins on target rows with controls within 5%.
- Covered by the shared backend correctness suites (`backend_matrix`,
  `measurement_matrix`, `backend_equivalence`) and `docs/guides/capabilities.md`.
- Bound in `bindings/python/` with parity tests green.

## Parallel branch integration

When several branches share a common base commit, merge them into a temporary combined
tree and build and test that combined tree before pushing. Pairwise `git merge-tree`
checks catch textual conflicts only and miss signature or trait skew across sibling
branches.
