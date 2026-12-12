# Cross-simulator comparison

Reproducible cross-simulator benchmarks behind the
[Performance](https://abecoull.github.io/prism-q/performance/index.html) page.
See [Benchmark Methodology](../docs/guides/benchmarking.md) for workload scope,
controls, scaling ladder rules, validation tolerances, and unmeasured peers.

## Setup

```bash
# Primary Python environment (Aer, qsim, Stim, quimb, ruff)
python -m venv comparison/.venv
comparison/.venv/Scripts/pip install -r comparison/requirements.txt    # bin/pip on unix
# Rebuild Stim with AVX2 (needs C++20; on Windows, VS Build Tools 2022 C++ workload)
comparison/.venv/Scripts/python comparison/build_stim.py

# Rust peers (Spinoza needs nightly; run inside comparison/peers for its toolchain/config)
rustup toolchain install nightly
(cd comparison/peers && cargo build --release)

# QuEST CPU comparator (CMake 3.21+, C++17 with OpenMP; fetches QuEST v4.3.0)
cmake -S comparison/quest -B comparison/quest/build -G "Visual Studio 17 2022" -A x64
cmake --build comparison/quest/build --config Release

# QuEST CUDA comparator (needs CUDA toolkit)
cmake -S comparison/quest -B comparison/quest/build-gpu -G "Visual Studio 17 2022" -A x64 \
    -DQUEST_RUNNER_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build comparison/quest/build-gpu --config Release

# Optional Python 3.12 environment for Windows peers without 3.14 wheels
# (PyMatching, PennyLane Lightning)
py -3.12 -m venv comparison/.venv-py312
comparison/.venv-py312/Scripts/pip install -r comparison/requirements-py312.txt

# PRISM-Q Python wheel inside the comparison venv (for `pybind`, `grad`, `sweep`)
(cd bindings/python && maturin develop --profile python-release)
```

`matrix.py run` builds `compare_runner` automatically, plus a `target/gpu/` copy with
the `gpu` feature when the profile includes `prismq:gpu` or `prismq:dm-gpu`; pass
`--no-build` if current. Before measuring, `run` executes `matrix.py smoke` to verify
every named peer is installed and agrees with PRISM-Q on tiny circuits and every
declared gate. Pass `--skip-peer NAME` (repeatable) to omit an unavailable peer.

## Running the matrix

```bash
comparison/.venv/Scripts/python comparison/matrix.py list --profile reference
comparison/.venv/Scripts/python comparison/matrix.py smoke --profile reference
comparison/.venv/Scripts/python comparison/matrix.py run --profile smoke --out comparison/results/my-smoke
comparison/.venv/Scripts/python comparison/matrix.py run --profile reference --out comparison/results/my-run
comparison/.venv/Scripts/python comparison/matrix.py report comparison/results/my-run --docs docs/performance
```

| Profile | Contents | Wall time |
| --- | --- | --- |
| `smoke` | Every family, zoo, GPU, mid-circuit, Python, QEC, noisy, variational, Clifford+T, sparse and short ladders | ~10 min |
| `gpu` | GPU fp64 statevector (`prismq:gpu`, `quest-gpu`), CPU reference, dense scaling ladders | ~1 h |
| `qec` | QEC detector sampling vs Stim (`qec_sample`) and syndrome decoding vs PyMatching (`qec_decode`) | ~30 min |
| `noisy` | Exact density matrix CPU/GPU (`dm`), noisy trajectories (`noisy`), noisy MPO expectations (`mpo`) | ~45 min |
| `variational` | Adjoint gradients (`grad`) and 20-point energy sweeps (`sweep`) vs PennyLane Lightning and Aer | ~30 min |
| `clifford_t` | Near-Clifford brickwork with T/Tdg gates vs Aer extended stabilizer | ~30 min |
| `sparse` | Non-local sparse statevector circuits vs Aer statevector, MPS and automatic | ~15 min |
| `reference` | Full published run combining all sections and scaling ladders (sized for 24 threads, 32 GB) | ~4 h (detached) |
| `full` | Adds every peer at every dense size, QV 26q, and extra thread counts | longer |

Useful flags for partial reruns (run long profiles detached on an idle host):

- `--groups headline,dispatch`, `--match qft`, `--simulators prismq,qsim`: filter cells.
- `--append`: add to an existing results directory instead of clearing it first.
- `--replace`: with `--append`, move remeasured records to `superseded.jsonl` after writing replacements.
- `--drop-other-simulators`: with `--replace`, also retire records for simulators no longer in the profile.
- `--retire TEXT`: move records whose workload id contains `TEXT` to `superseded.jsonl`.
- `--affinity auto|p-cores|none`: pin runs at or below the P-core count to P-cores (`auto` by default).
- `--strict`: refuse to measure on a dirty git tree, busy host, power plan other than High performance, or scalar Stim build.
- `--force-lock`: take the measurement lock from a live holder if another benchmark marker is present.

Format, lint, and test the harness:

```bash
comparison/.venv/Scripts/ruff format --config comparison/ruff.toml comparison
comparison/.venv/Scripts/ruff check --config comparison/ruff.toml comparison
comparison/.venv/Scripts/python -m unittest discover -s comparison/tests
```

## Layout

| File | Role |
| --- | --- |
| `harness/workloads.py` | Canonical workload generators, gate list parser, QEC/variational sidecars |
| `harness/profiles.py` | Matrix definitions: cells, simulators, thread counts, repetition policy |
| `harness/runners.py` | Simulator registry, applicability checks, process runner, peak memory, failure classification |
| `harness/worker.py` | Python adapters (Aer, qsim, Stim, quimb, `prismq-py`, PyMatching, PennyLane Lightning) |
| `harness/reference.py` | Exact light cone and branching NumPy reference for measurement statistics |
| `harness/validate.py` | TVD, exact binomial tests, expectation/gradient tolerances, QEC rate and decoder checks |
| `harness/stats.py` | Medians, IQR, seeded bootstrap intervals for medians and ratios |
| `harness/aggregate.py`, `pages.py` | CSV/JSON reduction and static HTML + `data.js` generation |

## Results directory

| File | Contents |
| --- | --- |
| `manifest.json` | Run metadata, host/toolchain/package provenance, timed region statements, binary hashes, supplementary runs |
| `observations.jsonl` | One record per `(group, workload, simulator, threads)`: status, phases, warm samples, stats, RSS, backend/route, validation, ladder ceiling |
| `superseded.jsonl` | Records replaced or retired by supplementary runs |
| `outputs/` | Gzipped reference outputs kept for partial reruns (dense vectors, counts, expectations, QEC/variational results); gitignored |
| `fusion.json` | PRISM-Q fused instruction counts from `matrix.py fusion-counts` |
| `samples.csv`, `summary.csv`, `derived.json` | Reduced sample, observation, ratio, dispatch, scaling and seed tables |
| `circuits.jsonl.gz` | Gate list recipes (or raw text) and SHA-256 digests |

## Environment variables

| Variable | Default |
| --- | --- |
| `PRISMQ_CMP_RUNNER` | `target/release/compare_runner` |
| `PRISMQ_CMP_RUNNER_GPU` | `target/gpu/release/compare_runner` (`parallel gpu`) |
| `PRISMQ_CMP_PEERS` | `comparison/peers/target/release/peers` |
| `PRISMQ_CMP_QUEST` | `comparison/quest/build/[Release/]quest_runner` |
| `PRISMQ_CMP_QUEST_GPU` | `comparison/quest/build-gpu/[Release/]quest_runner` |
| `PRISMQ_CMP_PYTHON` | Interpreter running `matrix.py` |
| `PRISMQ_CMP_PYTHON_PY312` | `comparison/.venv-py312/[Scripts|bin]/python` (falls back to `PRISMQ_CMP_PYTHON`) |
| `PRISMQ_CMP_AFFINITY` | Set automatically by `--affinity` |

Overrides let a worktree reuse comparator builds from another checkout.
