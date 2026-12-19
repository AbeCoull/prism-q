# Correctness and Verification

This page publishes project validation evidence generated directly from the PRISM-Q
formal verification inventory and differential validation suite (without external
simulator dependencies). Numbers on this page come strictly from actual validation
artifacts; no third party certification is implied.

## Run Metadata

| Field | Value |
| --- | --- |
| PRISM-Q wheel version | `0.40.0` |
| Git commit | `e749c8b0c73c (dirty working tree)` |
| Validation date (UTC) | `2026-12-19T05:15:45Z` |
| Profile and shard | `standard` (`1/1`, seed `42`) |
| Host OS and CPU | `Windows-11-10.0.26300-SP0` / `Intel64 Family 6 Model 198 Stepping 2, GenuineIntel` (24 cores) |
| Runtime dependencies | Python `3.14.0`, NumPy `2.5.5` |
| Runtime GPU detected | `no` |

## Validation Summary

| Metric | Count |
| --- | ---: |
| Unique cases | 527 |
| Total comparisons | 527 |
| Passed | 524 |
| Failed | 0 |
| Skipped (unavailable hardware) | 3 |
| Unsupported (documented backend boundary) | 0 |
| Inconclusive (underpowered statistical test) | 0 |

## Numerical Error Distribution

| Exactness class | Median | P95 | P99 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Exact | `2.220e-16` | `1.415e-15` | `3.581e-15` | `5.016e-15` |
| Certified approximate | `5.000e-01` | `5.000e-01` | `5.000e-01` | `5.000e-01` |
| Heuristic approximate | `3.214e-16` | `6.573e-16` | `7.019e-16` | `7.130e-16` |
| Statistical (empirical TVD or LER diff) | `5.671e-03` | `1.503e-02` | `1.742e-02` | `1.801e-02` |

## Pillar 1: Formal Verification (Kani)

PRISM-Q maintains 113 `#[kani::proof]` harnesses
across 29 source files, checked by `scripts/kani.sh --check`
and executed on Linux x86_64 and ARM64 CI runners in `.github/workflows/ci.yml`.

| Module | Harnesses |
| --- | ---: |
| `backend/density_matrix` | 2 |
| `backend/mpo` | 1 |
| `backend/mps` | 1 |
| `backend/probability` | 2 |
| `backend/proofs.rs` | 12 |
| `backend/real_statevector` | 1 |
| `backend/stabilizer` | 14 |
| `backend/statevector` | 12 |
| `backend/word_ops_proofs.rs` | 8 |
| `circuit/fusion` | 3 |
| `circuit/qft_recognition.rs` | 1 |
| `circuit/replay` | 4 |
| `engines/clifford_register` | 3 |
| `engines/compiled` | 20 |
| `engines/cubic_phase` | 1 |
| `engines/hyper_tableau_proofs.rs` | 7 |
| `engines/spectral_dm` | 1 |
| `engines/subspace` | 4 |
| `gates/tile.rs` | 3 |
| `limits/limits_proofs.rs` | 4 |
| `observable.rs` | 3 |
| `qec/coherent_bmps` | 1 |
| `sim/plan` | 5 |

## Pillar 2: Backend and Reference Coverage Matrix

| Backend | Reference | Class | Cases | Passed | Failed | Skipped | Unsupported | Inconclusive | Max error | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `auto` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `6.661e-16` | PASS |
| `auto` | `dispatch_contract` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `3.565e-16` | PASS |
| `auto` | `dispatch_contract` | `statistical` | 1 | 1 | 0 | 0 | 0 | 0 | `1.450e-02` | PASS |
| `auto` | `graceful_rejection` | `exact` | 10 | 10 | 0 | 0 | 0 | 0 | `n/a` | PASS |
| `auto` | `metamorphic_invariant` | `exact` | 12 | 12 | 0 | 0 | 0 | 0 | `1.804e-16` | PASS |
| `auto` | `textbook_density_matrix` | `statistical` | 1 | 1 | 0 | 0 | 0 | 0 | `5.500e-03` | PASS |
| `auto` | `textbook_dynamic_branches` | `statistical` | 2 | 2 | 0 | 0 | 0 | 0 | `5.478e-03` | PASS |
| `auto` | `textbook_numpy` | `exact` | 52 | 52 | 0 | 0 | 0 | 0 | `3.355e-15` | PASS |
| `camps` | `textbook_numpy` | `exact` | 2 | 2 | 0 | 0 | 0 | 0 | `2.220e-16` | PASS |
| `density_matrix` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `7.020e-16` | PASS |
| `density_matrix` | `metamorphic_invariant` | `exact` | 1 | 1 | 0 | 0 | 0 | 0 | `0` | PASS |
| `density_matrix` | `textbook_density_matrix` | `exact` | 1 | 1 | 0 | 0 | 0 | 0 | `3.790e-16` | PASS |
| `density_matrix` | `textbook_numpy` | `exact` | 47 | 47 | 0 | 0 | 0 | 0 | `3.391e-15` | PASS |
| `density_matrix` | `textbook_numpy` | `statistical` | 3 | 3 | 0 | 0 | 0 | 0 | `1.112e-02` | PASS |
| `factored` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `8.882e-16` | PASS |
| `factored` | `textbook_numpy` | `exact` | 49 | 49 | 0 | 0 | 0 | 0 | `3.599e-15` | PASS |
| `factored` | `textbook_numpy` | `statistical` | 2 | 2 | 0 | 0 | 0 | 0 | `8.190e-03` | PASS |
| `factored_stabilizer` | `analytical` | `exact` | 3 | 3 | 0 | 0 | 0 | 0 | `0` | PASS |
| `factored_stabilizer` | `textbook_numpy` | `exact` | 4 | 4 | 0 | 0 | 0 | 0 | `5.551e-16` | PASS |
| `mpo` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `1.659e-16` | PASS |
| `mpo` | `textbook_numpy` | `exact` | 18 | 18 | 0 | 0 | 0 | 0 | `2.256e-15` | PASS |
| `mps` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `2.498e-16` | PASS |
| `mps` | `dispatch_contract` | `exact` | 1 | 1 | 0 | 0 | 0 | 0 | `n/a` | PASS |
| `mps` | `textbook_numpy` | `certified_approximate` | 1 | 1 | 0 | 0 | 0 | 0 | `5.000e-01` | PASS |
| `mps` | `textbook_numpy` | `exact` | 49 | 49 | 0 | 0 | 0 | 0 | `2.066e-15` | PASS |
| `mps` | `textbook_numpy` | `statistical` | 3 | 3 | 0 | 0 | 0 | 0 | `1.187e-02` | PASS |
| `product_state` | `textbook_numpy` | `exact` | 1 | 1 | 0 | 0 | 0 | 0 | `3.280e-16` | PASS |
| `sparse` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `8.882e-16` | PASS |
| `sparse` | `textbook_numpy` | `exact` | 47 | 47 | 0 | 0 | 0 | 0 | `3.360e-15` | PASS |
| `sparse` | `textbook_numpy` | `statistical` | 3 | 3 | 0 | 0 | 0 | 0 | `6.500e-03` | PASS |
| `stabilizer` | `analytical` | `exact` | 3 | 3 | 0 | 0 | 0 | 0 | `0` | PASS |
| `stabilizer` | `exact_qec_enumeration` | `statistical` | 1 | 1 | 0 | 0 | 0 | 0 | `4.324e-03` | PASS |
| `stabilizer` | `metamorphic_invariant` | `exact` | 1 | 1 | 0 | 0 | 0 | 0 | `0` | PASS |
| `stabilizer` | `textbook_numpy` | `exact` | 25 | 25 | 0 | 0 | 0 | 0 | `5.551e-16` | PASS |
| `stabilizer` | `textbook_numpy` | `statistical` | 1 | 1 | 0 | 0 | 0 | 0 | `1.187e-02` | PASS |
| `stabilizer_rank` | `textbook_numpy` | `exact` | 2 | 2 | 0 | 0 | 0 | 0 | `1.110e-16` | PASS |
| `statevector` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `6.661e-16` | PASS |
| `statevector` | `parity_reference` | `exact` | 6 | 5 | 0 | 1 | 0 | 0 | `0` | PASS |
| `statevector` | `textbook_density_matrix` | `exact` | 2 | 2 | 0 | 0 | 0 | 0 | `1.241e-16` | PASS |
| `statevector` | `textbook_finite_diff` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `3.997e-15` | PASS |
| `statevector` | `textbook_numpy` | `exact` | 57 | 57 | 0 | 0 | 0 | 0 | `3.355e-15` | PASS |
| `statevector_distributed` | `parity_reference` | `exact` | 1 | 0 | 0 | 1 | 0 | 0 | `n/a` | SKIPPED |
| `statevector_gpu` | `parity_reference` | `exact` | 1 | 0 | 0 | 1 | 0 | 0 | `n/a` | SKIPPED |
| `tensor_network` | `analytical` | `exact` | 6 | 6 | 0 | 0 | 0 | 0 | `6.661e-16` | PASS |
| `tensor_network` | `textbook_numpy` | `exact` | 48 | 48 | 0 | 0 | 0 | 0 | `5.016e-15` | PASS |
| `tensor_network` | `textbook_numpy` | `statistical` | 2 | 2 | 0 | 0 | 0 | 0 | `1.801e-02` | PASS |
| `tensor_network_bounded` | `textbook_numpy` | `heuristic_approximate` | 2 | 2 | 0 | 0 | 0 | 0 | `3.417e-16` | PASS |
| `tensor_network_bp` | `textbook_numpy` | `heuristic_approximate` | 2 | 2 | 0 | 0 | 0 | 0 | `7.130e-16` | PASS |

## Terminal Coverage

| Terminal | Cases | Passed | Failed | Skipped | Unsupported | Inconclusive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `counts` | 6 | 6 | 0 | 0 | 0 | 0 |
| `entropy` | 1 | 1 | 0 | 0 | 0 | 0 |
| `expectation` | 7 | 7 | 0 | 0 | 0 | 0 |
| `gradient` | 4 | 4 | 0 | 0 | 0 | 0 |
| `gradient_shift` | 3 | 3 | 0 | 0 | 0 | 0 |
| `marginals` | 39 | 39 | 0 | 0 | 0 | 0 |
| `observable` | 1 | 1 | 0 | 0 | 0 | 0 |
| `qec` | 1 | 1 | 0 | 0 | 0 | 0 |
| `rdm` | 2 | 2 | 0 | 0 | 0 | 0 |
| `run` | 411 | 408 | 0 | 3 | 0 | 0 |
| `shots` | 12 | 12 | 0 | 0 | 0 | 0 |
| `state_vector` | 39 | 39 | 0 | 0 | 0 | 0 |
| `variance` | 1 | 1 | 0 | 0 | 0 | 0 |

## Circuit Families and Gate Coverage

- Families covered (30): `automatic_dispatch`, `bell`, `bernstein_vazirani`, `brickwork`, `deutsch_jozsa`, `disconnected`, `ghz`, `grover`, `hamiltonian_evolution`, `hardware_and_opt_parity`, `hea`, `highly_entangled`, `invalid_inputs`, `metamorphic`, `numerical_edge_cases`, `product_state`, `qaoa`, `qft_inverse`, `qpe`, `quantum_volume`, `random_clifford`, `random_clifford_t`, `random_universal`, `repetition_code`, `sparse_support`, `special_operations`, `surface_code`, `vqe`, `w_state`, `weakly_entangled`
- Operations covered (38): `ccx`, `conditional`, `controlled_unitary`, `cp`, `crx`, `cry`, `crz`, `cx`, `cy`, `cz`, `detector`, `h`, `measure`, `measure_z`, `observable`, `p`, `pauli_rot`, `reset`, `rx`, `rxx`, `ry`, `ryy`, `rz`, `rzz`, `s`, `save`, `sdg`, `swap`, `sx`, `sxdg`, `t`, `tdg`, `u`, `unitary`, `x`, `x_error`, `y`, `z`

## Statistical Methodology

- Stochastic checks enforce Holm-Bonferroni family-wise error control at `alpha = 1.0e-04` (split evenly between per-outcome exact binomial tests and a pooled multinomial G-test).
- Exact binomial tail p-values are computed in log space alongside greedy multi-bin pooling for outcomes with low expected counts (`E < 5`).
- Any shot observed on a zero probability outcome (`p <= 1e-12`) fails deterministically.
- Tests with insufficient shot counts to meet the minimum detectable effect ceiling (`MDE <= 0.08` at 80% power) are reported as `INCONCLUSIVE` rather than passed or silently rerun.

## Known Limitations and Unverified Hardware

- `parity_gpu_vs_cpu_statevector` (`statevector_gpu`): backend `gpu` is incompatible: this build was built without GPU support; rebuild the bindings with the `gpu` feature
- `parity_neon_hardware` (`statevector`): Host architecture is AMD64, not aarch64/NEON
- `parity_mpi_multirank` (`statevector_distributed`): Multi-rank MPI check runs via `scripts/test-mpi.{ps1,sh}` in an MPI environment
- Kani proofs verify bounded discrete invariants and SIMD or index safety on Linux x86_64 and ARM64 CI; continuous floating-point transcendentals and SVD factorizations are validated empirically rather than via CBMC.
- Unbounded mathematical proofs over all qubit counts (`forall n`) remain a follow-up track (for example via Aeneas and Lean 4 on an extracted safe discrete core).

## Reproduction Commands

```bash
python scripts/validate.py --profile standard --seed 42
python scripts/validate.py --profile standard --seed 42 --report
cargo nextest run --features parallel --test integration -E 'test(/^textbook_oracle_validation::/)'
bash scripts/kani.sh --check
```
