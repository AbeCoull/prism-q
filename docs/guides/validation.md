# Validation and Formal Verification

PRISM-Q establishes correctness evidence through two complementary pillars with zero
external simulator dependencies:

1. **Formal verification (Kani):** bounded model checking in Rust over `unsafe` pointer
   and index invariants, AVX2 and NEON SIMD equivalence against scalar code, discrete
   Clifford and Pauli algebra, resource limits, dispatch exactness contracts, and gate
   fusion or parameter replay preconditions.
2. **Differential, statistical, metamorphic, and dispatch validation:** a standalone
   validation framework in `validation/` and `scripts/validate.py` (using only Python
   stdlib, NumPy, and `prism_q`) plus an independent textbook oracle in
   `tests/common/textbook_oracle.rs`.

Published results from actual validation runs live on the
[Correctness and Verification](../correctness/index.md) page.

## Pillar 1: Formal Verification with Kani

All Kani proof harnesses compile under `--no-default-features` and are verified by
`scripts/kani.sh --check` so every `#[kani::proof]` in `src/` belongs to a CI leg in
`.github/workflows/ci.yml`.

Covered proof domains:

- **Unsafe indexing, layout, and SIMD equivalence:** bit insertion and subcube tiling,
  unitary and GPU index mirrors, packed shot storage, density matrix two-qubit block
  bijections and wide sweep contiguity, U(1) subspace combinadic ranking and pair tables,
  and AVX2 and NEON bit-exact equivalence for stabilizer `rowmul_words`, `xor_words`,
  compiled Pauli propagation, and predicated `hyper_tableau` kernels.
- **Discrete Clifford and Pauli algebra:** group orders, defining Clifford relations,
  symplectic commutation preservation, Pauli multiplication tables, and QWC grouping
  soundness.
- **Resource limits and dispatch contracts:** memory budget qubit floor bounds, shift
  overflow freedom, `Layers::finish` clamping invariants, `require_exact` enforcement,
  initial state exclusivity, and buffer estimation soundness.
- **Fusion and replay preconditions:** cancellation symmetry and dropped gate count
  invariants, single-qubit barrier preservation, RZZ rewrite length invariants, provenance
  step orientation, tracer rollback, and angle write bounds.

Local verification of CI wiring and native unit mirrors:

```bash
bash scripts/kani.sh --check
cargo nextest run --no-default-features --lib -E 'test(proof_) | test(dm_block_layout_and_wide_sweep_exhaustive_small)'
```

On Linux or WSL2 with Kani installed:

```bash
bash scripts/kani.sh --list
bash scripts/kani.sh
```

## Pillar 2: Empirical Validation Without External Simulators

The empirical suite validates PRISM-Q against deliberately simple, independent textbook
implementations that share no kernels, matrix builders, fusion passes, or dispatch code
with PRISM-Q:

- **Textbook dense statevector and density matrix oracles** in both Rust
  (`tests/common/textbook_oracle.rs`) and Python (`validation/oracles.py`).
- **Exact branch enumeration for dynamic circuits** covering mid-circuit measurements,
  resets, and classical conditions.
- **Analytical closed forms** (Bell, GHZ, W, QFT roundtrips, Grover, Bernstein-Vazirani,
  QPE) and exact logical error rate enumeration for repetition codes.
- **Central finite differences at multiple step sizes and parameter shift checks** for
  gradients.

### Running Validation Tiers

```bash
python scripts/validate.py --profile smoke
python scripts/validate.py --profile standard --seed 42 --report
python scripts/validate.py --profile extended --cases 10000 --shard 1/4
python scripts/validate.py --backend mps --seed 12345
python scripts/validate.py --replay validation_results/failures/failure_case.json
```

### Statistical and Approximate Verdict Policies

- **Exact backends:** compared using per-algorithm tolerances (`exact_dense`,
  `exact_stabilizer`, `exact_tensor`, `exact_mps`) rather than a single global epsilon.
- **Certified approximate backends** (such as truncated MPS with a certified Fubini-Study
  fidelity lower bound): fail if actual error violates the reported mathematical bound
  beyond numerical slack.
- **Heuristic approximate regimes** (such as loopy belief propagation or per-cut bounded
  tensor network contraction): verify physical validity (finiteness, normalization,
  non-negativity) and record empirical errors transparently without falsely classifying
  bounded heuristic approximation as a bug.
- **Statistical sampling checks:** apply Holm-Bonferroni family-wise error control over
  log-space exact binomial p-values plus a multinomial G-test that pools bins with small
  expected counts (`alpha = 1e-4` default, split equally between both families). Any shot
  on a zero-probability outcome fails deterministically. Underpowered tests report
  `INCONCLUSIVE` rather than passing or silently rerunning.

### Failure Artifacts and Circuit Minimization

Every failed validation case writes a reproducible JSON artifact under
`validation_results/failures/` containing the original case, a deterministically minimized
reproducer (preserving both the failure predicate and resolved backend route via delta
debugging on instruction ranges, noise stripping, gate width reduction, parameter
simplification, and unused qubit pruning), OpenQASM 3.0 export when representable, seeds,
numerical differences, environment metadata, and an exact `--replay` command.

## Future Formal Verification Track

Kani proves bounded discrete invariants and `unsafe` SIMD equivalence directly on the
production crate, but requires fixed unwind bounds. Proving unbounded properties
(`forall n`) such as arbitrary width Clifford tableau soundness or combinadic bijections
is a natural follow-up track using an extracted pure safe Rust discrete core verified via
Aeneas and Lean 4.
