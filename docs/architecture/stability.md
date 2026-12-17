# Architecture: API Tiers and Pre-1.0 Stability

PRISM-Q is currently in the `0.x` series. While below `1.0`, every minor version
(`0.x.0` to `0.(x+1).0`) is a compatibility boundary, and breaking changes are grouped
into intentional minor releases rather than scattered across patch updates.

## Four API tiers

Public items fall into four tiers so callers know what is frozen, what is specialized,
and what can move freely:

| Tier | Location | Stability expectation | Python parity |
| --- | --- | --- | --- |
| 1. Core stable surface | Crate root (`src/lib.rs`), `simulate`, `Circuit`, `CircuitBuilder`, `Gate`, `BackendKind`, `Limits`, `NoiseModel`, `CompiledSampler`, core `QecProgram` and decoders, result and metadata types | Breaking changes require a minor bump and release note; tracked in `public-api.txt` and `cargo-semver-checks` | Full parity required, explicit `rust_only` reason otherwise |
| 2. Specialized engines | `prism_q::engines::*` (and specialized QEC oracles under `prism_q::qec::*`) | Documented public API; grouped under its namespace rather than flattened into the crate root | Opt-in per engine; free helper functions outside core `Simulate` workflows stay out of mandatory parity |
| 3. Experimental | Modules behind a feature flag such as `unstable-pulse` (`prism_q::pulse`) | May change or be removed in any release without a semver promise | Optional experimental submodule |
| 4. Internal | `pub(crate)`, `#[doc(hidden)]`, and `bench-internal` (`crate::__bench`) | No stability guarantee; excluded from public API contracts | Never tracked |

## Implementation behavior outside the API contract

Even across compatible releases, the following implementation choices may change without
constituting a breaking API change (see also [Compatibility and Versioning](../guides/compatibility.md)):

- Which backend `BackendKind::Auto` or `BackendKind::AutoGpu` selects for a given circuit,
  provided exactness and numerical accuracy contracts hold.
- Routing crossover thresholds and fusion pass floors.
- Which specific bitstrings a fixed RNG seed draws across versions (within one version,
  seeded output stays deterministic under the threading rules).
- Internal benchmark harness hooks under `bench-internal`.

## Automated guardrails

`scripts/arch_audit.py` runs in `scripts/pre_pr.sh` and CI to keep structural drift from
accumulating between releases:

- **DAG enforcement**: no upward imports across the `src/` module layers.
- **File size ratchets**: new non-test files stay within 1,500 lines, and `mod.rs` files
  stay within 600 lines (existing files above the budget are tracked in
  `scripts/pre_pr_layout_baseline.txt` and may not grow).
- **Benchmark hook boundary**: new `bench-internal` hooks stay `pub(crate)` and re-export
  through `src/lib.rs::__bench`.
- **Backend hygiene**: every `pub mod` under `src/backend/` implements `Backend`.
