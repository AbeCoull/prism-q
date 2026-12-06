# Benchmark Methodology

[Performance](../performance/index.md) holds the published timings, and
[Performance and SIMD](./performance.md) covers the mechanisms being measured.

## Measurement tiers

| Purpose | Tool | Output |
|---------|------|--------|
| Published wall timings per circuit family | `tools/bench_suite.rs` | Rewrites `docs/performance/suite.json` |
| Kernel and circuit family regression gate | Criterion targets under `benches/` and `scripts/bench_ab.sh` | Criterion estimates and an A/B report |
| Instruction counts on a shared CI runner | The `iai` target under callgrind | Counts per row compared against base |
| Cross-simulator matrix | `comparison/matrix.py` | Raw observations, CSV/JSON tables and `docs/performance/` |

## The published suite

`cargo run -p prism-q-tools --release --features parallel --bin bench_suite` builds four circuit
families from `prism_q::circuits`, times each size under `BackendKind::Auto`, and
rewrites `docs/performance/suite.json` with host, thread, compiler and version metadata.

| Family | Generator | Circuit | Sizes |
|--------|-----------|---------|-------|
| GHZ | `ghz_circuit(n)` | H on qubit 0, then a CX chain | 24, 28, 256, 1024, 4096 |
| QFT | `qft_circuit(n)` | Textbook QFT (`QftBlock` runs as FFT on CPU/GPU statevectors) | 16, 20, 24, 26, 28 |
| HEA | `hardware_efficient_ansatz(n, 5, seed)` | 5 layers of random Ry/Rz and linear CX chain | 16, 20, 24, 26, 28 |
| QV | `quantum_volume_circuit(n, n, seed)` | `n` layers of random paired SU(4) decomposed to CX and rotations | 16, 20, 24 |

Fixed parameters:

- Seeds: `0xDEAD_BEEF` for circuit generation, `42` for simulation.
- Precision and build: `Complex<f64>` throughout, `release` profile (`opt-level = 3`,
  fat LTO, `codegen-units = 1`, `panic = "abort"`) with `parallel` on all logical cores
  unless `RAYON_NUM_THREADS` caps the pool.
- Timed region: `simulate(&circuit).seed(42).run()` (fusion, gate execution, and
  probability extraction where supported; stabilizer rows time the tableau alone).
  Circuit construction stays outside the timer.
- Sampling: one untimed warmup, then up to 50 warm runs until a 2 s budget and at least
  5 runs complete (scaled down to 1 for slow rows). Median is reported; sizes past the
  memory cap are recorded under `skipped`.

## Criterion targets

| Target | Rows | Feature flags |
|--------|------|---------------|
| `bench_driver` | Single-qubit and two-qubit gate kernels, measurement and reset, end to end OpenQASM parse and simulate | `parallel` |
| `circuits` | Circuit families per backend (random, QFT, HEA, QAOA, Trotter, QV, W state, Clifford, depth/width sweeps), compiled samplers, prepared sweeps, marginals and RDMs | `parallel` (`bench-internal` for internal groups) |
| `bench_shots_perf` | Shot and count sampling, packed QEC runner | `parallel` |
| `qec_decoder`, `qec_t_strategies` | Union-Find decoding of detector batches; Clifford+T sampling strategies | `parallel` |
| `svd_bench` | MPS decomposition kernels | `parallel` |
| `bench_gpu` | Device sweeps, Pauli expectations, statevector readback | `parallel gpu` (skipped without a device) |
| `bench_distributed` | Rank exchanges and sampling over thread loopback | `parallel distributed bench-internal` |
| `iai` | Eight single-thread kernel rows counted in instructions under callgrind (Linux) | `parallel` |

Run `cargo bench --bench <target> -- --list` to inspect row names; `benches/README.md`
lists groups, unresolvable rows and the `iai` gate. Key lookups:

- Gate and fusion passes: `bench_driver` (`single_qubit_gates`, `two_qubit_gates`,
  `controlled_gates`) and `circuits` (`density_matrix/fused_layers` vs `unitary_layers`;
  disable passes with `PRISM_NO_REORDER` or `PRISM_NO_QFT_BLOCK`).
- Circuit families and scaling: `statevector/{random_d10,qft_textbook,qv,scalability_d5,depth_sweep_12q}`,
  `stabilizer/scaling`, `mps/random_d10`, `sparse/random_d10`, `tn/scalar_hea_l2`.
- Thread scaling: rerun any row under `RAYON_NUM_THREADS=1,2,4,...`.
- GPU and distributed: `bench_gpu` (or `tools/bench_gpu_vs_cpu.rs` with fusion off),
  `bench_distributed`, and `scripts/test-mpi.sh --timed`.

## Reading a number

Criterion averages `PRISM_BENCH_SAMPLES` samples (default 30; `bench-fast` drops to 10
for CI triage). `PRISM_BENCH_PLOTS` enables HTML plots (off by default).

Two standalone `cargo bench` runs are not a comparison: identical code moved up to 10%
between runs on the reference host from rebuilds, code layout and host load. Use
`scripts/bench_ab.sh`, which builds the base and working tree side by side, runs them
back to back, and checks each row against a same build control pair:

```bash
./scripts/bench_ab.sh --filter '^statevector/qft_textbook/' --ref main
```

PRs touching hot paths must clear `REGRESSION_THRESHOLD` (default 5%). Run one benchmark
process at a time on an idle host.

## Comparative benchmark matrix

`comparison/matrix.py` compares PRISM-Q against peer simulators under uniform controls:
one canonical gate list (or `.stim` / DEM program) replayed through each native API,
release builds with recorded compiler and package versions, matched thread budgets
(with P-core affinity pinning when threads are at or below the host P-core count),
matching outputs and explicit precision labels (`Complex<f64>` vs fp32 peers), and OS
peak working set.

### Workload coverage

| Category | Families | Typical sizes | Peers |
|----------|----------|---------------|-------|
| Dense fp64 and fp32 | `rcs`, `qft`, `qv`, `hea`, `qaoa`, `tfim`, `adder` | 16 to 28 qubits | Aer (fp64/fp32), QuEST, Spinoza, qip, qsim |
| GPU statevector | `rcs`, `qft`, `qv`, `hea`, `qaoa`, `tfim` | 20 to 28 qubits | `prismq:gpu`, QuEST GPU, CPU reference |
| Stabilizer and high-shot | `clifford`, `ghz`, `bv` | 100 to 10,000 qubits; up to 10M shots (`stats`) | Stim (1t), Aer stabilizer |
| MPS and tensor network | `lowent`, `wstate`, `disjoint`, `rcs`/`tfim` expval | 40 to 1,000 qubits; bond cap 64 and 256 | Aer MPS, Aer automatic, quimb TN, quimb MPS |
| Shot sampling and dynamic | `sampling`, `midcircuit`, `midcircuit_clifford` | 12 to 24 qubits; 1 to 1M shots | Aer, Aer fp32, qsim, Stim, Aer stabilizer |
| Python API | `rcs`, `sampling`, `clifford`, `lowent` | Representative sizes | `prismq-py` wheel against native Rust and Python peers |
| QEC sampling and decoding | `qec_surface`, `qec_rep`, `decode_surface`, `decode_rep` | Distance 5 to 25; 10k to 1M shots | Stim, PyMatching (1t) vs PRISM-Q MWPM and Union-Find |
| Noisy simulation | `noisy_rcs`, `noisy_hea`, `noisy_tfim` | 8 to 14q (DM), 10 to 40q (MPO/trajectories) | Aer DM/SV/MPS, QuEST DM GPU |
| Variational | `var_hea` (`grad`, `sweep`) | 12 to 24 qubits; TFIM and Heisenberg | Aer (`parameter_binds`), `prismq-py` (PennyLane Lightning omitted on Windows: wheel has no OpenMP or AVX2) |
| Near-Clifford and sparse | `clifford_t`, `sparse_ghz_t`, `sparse_walk` | 20 to 48q (Clifford+T), 20 to 100q (sparse) | Aer extended stabilizer, Aer SV/MPS/automatic |

Scaling ladders climb each method toward the host ceiling: dense statevectors to 28
qubits (CPU and GPU), stabilizer to 10,000, MPS to 3,000, tensor networks to 1,024, and
factored circuits to 10,000. Dense ladders force PRISM-Q's statevector with
`PRISM_MAX_SV_QUBITS` matched to the harness 80% RAM cap so every rung stays exact. Each
simulator stops when a rung times out, is refused for memory, or exceeds its cold call
budget (`ceiling_s`), marking wider rungs skipped.

### Protocol and validation

- **Process isolation and timing**: one process per measurement, one cold call, then up
  to 5 warm calls (3 on ladders); the median warm call is reported. Simulator order is
  shuffled per row (seed 42). Format conversion stays outside the timer.
- **QFT recognition**: shared QFT lists use the textbook gate expansion. PRISM-Q folds
  that sequence back into its block FFT as it does for user QFT circuits; a
  `PRISM_NO_QFT_BLOCK=1` control row times gate by gate replay beside it.
- **Validation**: dense outputs check total variation distance against Aer fp64
  (cross-checked with QuEST where both ran) within 1e-8 (1e-5 for fp32). Sampled and
  `stats` rows check bit marginals and adjacent parities by Bonferroni-corrected exact
  binomial tests (alpha 1e-3) against a light cone reference (or another simulator where
  the cone is too wide); rows under 100 shots check deterministic bits only. Expectation
  values, adjoint gradients and parameter sweeps check elementwise error within 1e-8
  against an exact NumPy reference (up to 12 qubits) or cross-check across peers. QEC
  sampling compares logical error and detector trigger rates statistically; QEC decoding
  checks MWPM exact agreement and Union-Find threshold bounds.
- **Not measured**: Linux-only GPU peers (`cuStateVec`, Aer GPU, `qsim` GPU,
  `lightning.gpu`, CUDA-Q), ISA toggles (PRISM-Q has no scalar force flag), sampling or
  mid-circuit on QuEST, Spinoza and qip (dense noiseless adapters only), and Aer
  fp32 on CP with fusion or RZZ (crashes with an access violation). Spinoza decomposes
  RZZ into phase and controlled-phase gates.

## Profiling

```bash
./scripts/flamegraph.sh "qft_textbook/16"     # unix (needs `cargo install flamegraph`)
.\scripts\flamegraph.ps1 "qft_textbook/16"    # windows
```

The `bench` profile keeps symbols and line tables while matching release optimizations.
