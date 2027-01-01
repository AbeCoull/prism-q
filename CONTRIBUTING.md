# Contributing to PRISM-Q

## Build

```bash
cargo build                           # default: Rayon parallelism plus faer SVD
cargo build --no-default-features     # single-threaded core
cargo build --features "parallel gpu" # add the optional CUDA backends
cargo build --all-features            # everything; needs MPI and libclang, see below
```

The `gpu` feature builds without a CUDA toolkit. Running it needs a CUDA device, an
NVIDIA driver for CUDA 12.0 or newer, and NVRTC from a CUDA 12 toolkit, all loaded at run
time. NVRTC compiles the kernels to SASS for the device's compute capability, or to PTX
when the NVRTC predates the device.

`rust-toolchain.toml` pins the development toolchain to an exact stable release, which
rustup installs on the first `cargo` call in the checkout. CI uses the same release
except in the MSRV job and the nightly jobs (Miri, ThreadSanitizer, fuzzing, public
API), so lints and codegen move only with the pin. Bump it in its own change: update the
channel and the `dtolnay/rust-toolchain@<version>` steps in `.github/workflows/`, then
fix the new lints. The supported floor is a separate number, in
[Compatibility](docs/guides/compatibility.md).

### From source

```bash
git clone https://github.com/AbeCoull/prism-q.git
cd prism-q
cargo build --release --features parallel
```

To pin a downstream crate to a specific revision:

```bash
cargo add prism-q --git https://github.com/AbeCoull/prism-q --features parallel
```

## Test and lint

```bash
cargo nextest run --features "parallel gpu distributed"
cargo test --doc --features "parallel gpu distributed"
cargo fmt --check
cargo clippy --all-targets --features "parallel gpu distributed" -- -D warnings -D clippy::undocumented_unsafe_blocks
cargo doc --no-deps --features "parallel gpu distributed"
```

These run on any host, since the `gpu` and `distributed` features build without a CUDA
toolkit or MPI.

Before opening a pull request, run `scripts/pre_pr.sh`. It runs the gate at `parallel`,
then whichever CI checks the branch's diff against `origin/main` reaches: the doc build,
the public API snapshot, semver, the Python parity manifest, `--no-default-features` and
cross-target clippy. `--plan` lists what it would run and why.
It runs each test binary in one process, several times faster on Windows than nextest's
process per test. `--isolated` uses nextest, as CI does; try it when a test fails only
in the shared process.

`--all-features` adds `distributed-mpi`, which needs a system MPI installation and
libclang for its bindgen step. Run it when a change touches the MPI surface or the
`Cargo.toml` feature wiring. On Windows, first dot-source `scripts/mpi-env.ps1`
(`. scripts\mpi-env.ps1`) to load MSVC, MS-MPI, and libclang into the session:

```bash
cargo nextest run --all-features
cargo clippy --all-targets --all-features -- -D warnings -D clippy::undocumented_unsafe_blocks
```

Use `cargo test` with the same features when `cargo-nextest` is not installed. Keep
doctests on `cargo test --doc` until nextest doctest support is no longer experimental.

Integration tests are modules of one binary, `tests/integration/main.rs`: add a file
there, declare it with `mod`, and select it with a filter such as
`cargo nextest run --features parallel --test integration -E 'test(/^backend_matrix::/)'`.
Without `--test` or `--lib` the filter still builds every test binary. A file that sets
an environment variable, builds the global Rayon pool, or calls `set_default_limits`
stays its own `tests/<name>.rs` binary, since `cargo test` and `scripts/pre_pr.sh` run a
binary's tests in one process.

To rerun a few tests after an edit, add `--cargo-profile quick`, which skips optimizing the
crate: `cargo nextest run --cargo-profile quick --features parallel --lib -E 'test(fusion)'`.
It builds several times faster and runs slower, so keep it off the full suite.
Unoptimized frames are larger, so set `RUST_MIN_STACK=8388608` if a test aborts with a
stack overflow there.

The GPU golden tests (`--test golden_gpu --test golden_gpu_density_matrix` under
`--features "parallel gpu"`) fail without a CUDA device. On a host without a card, set
`PRISM_ALLOW_NO_GPU=1` to let them skip; a green run there means untested, and no CI job
opens a device. Before merging a change to `src/gpu/`, the gate set, the fusion
pipeline, or a kernel table shape, run `scripts/test-gpu.ps1` on a host with a card.

## Coverage

```bash
# requires: rustup component add llvm-tools-preview && cargo install cargo-llvm-cov
cargo llvm-cov nextest --features parallel                 # terminal summary, as CI measures it
cargo llvm-cov nextest --features parallel --html --open   # browseable HTML report
```

CI measures coverage at `--features parallel`. `--all-features` adds the MPI transport,
with the MPI and libclang requirements above.

## Fuzzing

`fuzz/` holds `cargo fuzz` targets for the OpenQASM front end, which must never panic
(`qasm_parse` on raw bytes, `qasm_tokens` on programs assembled from QASM fragments),
for fusion (`fusion`, a fused statevector run checked against a plain apply loop to
1e-10 per amplitude), and for the `simulate` entry point (`simulate`, a circuit with
measurements, resets, conditionals and save points run at two widths, where `plan` must
predict a failure exactly when `run` returns one and certain outcomes must match a
reference). The crate is its own workspace and needs nightly:

```bash
# requires: cargo install cargo-fuzz
cd fuzz
mkdir -p corpus/qasm_parse
cargo +nightly fuzz run qasm_parse corpus/qasm_parse seeds/qasm_parse -- -dict=qasm.dict
```

On Windows MSVC the AddressSanitizer runtime (`clang_rt.asan_dynamic-x86_64.dll`, in the
MSVC `bin\Hostx64\x64` directory) must be on `PATH`.
`tests/integration/fuzz_replay.rs` replays `fuzz/seeds/` and a seeded sweep through the
same checks on stable on every push. The `Fuzz` workflow runs each target when dispatched
by hand and uploads any crash input.

A crash input becomes a permanent case by copying the minimized file into
`fuzz/seeds/<target>/`. An input that fails for a defect not yet fixed goes in
`fuzz/seeds/simulate_known_defects/` with its shape added to `inside_known_defect` in the
replay test, which fails once the defect stops reproducing.

## Documentation site

`docs/` publishes as an mdBook site to GitHub Pages through `.github/workflows/docs.yml`.
To preview:

```bash
cargo install mdbook   # once
mdbook serve docs      # serves at http://localhost:3000
```

`docs/SUMMARY.md` lists the pages, and rendered output lands in `docs/book/`
(gitignored). The workflow generates `sitemap.xml` from the built HTML. Publishing needs
the repository's Pages source set to "GitHub Actions" once, under Settings > Pages.

## Benchmarks

```bash
cargo bench --bench circuits --features parallel        # circuit macrobenchmarks
cargo bench --bench bench_driver --features parallel    # gate microbenchmarks
```

Always use `--features parallel`: baselines were taken with Rayon enabled. Run one
`cargo bench` process at a time, because competing Rayon pools add noise.

### Profiling

```bash
./scripts/flamegraph.sh "qft_textbook/16"     # unix, needs `cargo install flamegraph`
.\scripts\flamegraph.ps1 "qft_textbook/16"    # windows
```

The script header lists the platform profiler it needs and where the SVG lands.

### Regression checks

Numbers held to the 5% gate come from the adjacent-binary A/B, which builds both bench
binaries, checks the working tree did not change between the builds, runs them back to
back, and reports each row against its own same-code control:

```bash
./scripts/bench_ab.sh --filter '^factored/noise_kraus/' --ref main
```

Two `cargo bench` runs minutes apart are not an A/B on a development host: the rebuild
lands between them, and a byte-identical control group has read as much as +98%. Report
every change with its control column, and say when a delta sits inside the noise floor.
`benches/README.md` has the method, the paired scripts (`bench_ab.sh`,
`bench_interleave.sh`), and the rows the A/B cannot resolve. The CI
gate runs the same A/B through `scripts/bench_ci.sh`.

## PR guidelines

- Comment on the linked issue or open a
  [discussion](https://github.com/AbeCoull/prism-q/discussions) before starting
  non-trivial changes so scope and design are aligned up front.
- AI-assisted pull requests are welcome when the author has run the required checks
  locally and can answer questions about the diff. Unverified changes, or edits to hot
  paths without benchmark numbers, may be closed without review.
- Include before/after benchmark numbers for performance-sensitive changes.
- Tests, clippy, fmt and the doc build all pass.
- Fixed seeds: `42` for tests, `0xDEAD_BEEF` for benchmark circuits.
- The pull request template at `.github/PULL_REQUEST_TEMPLATE.md` captures the required
  checklist.

## Releases

`.github/workflows/release.yml` runs on manual dispatch. It reads the conventional
commits since the last tag, resolves a bump level, and hands that level to
`cargo release --no-confirm --execute`, which publishes to crates.io.

The release first builds and tests the wheel for every platform, and publishes only if all
of them pass and the `CI` workflow is green on the commit. If a hosted runner fails, rerun
the failed jobs from the same run. A dry run skips both checks.

The level comes from `scripts/release_bump_level.sh` in two stages:

| Commits since the last tag | Conventional level | Level used while the crate is 0.x |
| --- | --- | --- |
| `type!:` subject, or a `BREAKING CHANGE:` body | major | **minor** |
| `feat:` | minor | minor |
| `fix:` or `perf:` | patch | patch |
| anything else | none | none |

The third column is what ships below 1.0. Cargo reads `0.27.0` as `^0.27.0`, so under
0.x the minor position is already the compatibility boundary: `0.27` to `0.28` signals
a break to every downstream caret requirement. `cargo release major` on 0.x would
resolve to 1.0.0, which crates.io allows yanking but never unpublishing, and which
claims an API stability the crate has not reached. The clamp reads the major version
from `Cargo.toml`, so the workflow never reaches 1.0.0 on its own: set that version in
`Cargo.toml` by hand and release from there, and the major path returns with no edit to
the script.

`scripts/release_bump_level_test.sh` checks the mapping against synthetic commit lists,
asserting the level and the resulting version (a `feat!:` commit on 0.27.0 resolves to
`minor` and publishes 0.28.0). The `release-bump-level` CI job runs it on every pull
request, and the release workflow runs it again before reading the commit range.

A squash merge takes its subject from the pull request title, so the title is what the
release reads. A pull request that adds an entry under "Changed results" or "Seeded
output" in [Compatibility](docs/guides/compatibility.md) needs a `!` before the colon of
its title. `scripts/compat_breaking_title.sh` enforces this in the `PR title` workflow,
which reruns when the title is edited.

The wheel follows in the same run: the workflow writes the new version into
`bindings/python/Cargo.toml` and tags it `py-v<version>`, so the two never drift. What a
version promises, which feature flags are part of the surface, and the MSRV pin are in
[Compatibility](docs/guides/compatibility.md).

## CI

PRs run formatting, clippy, nextest, doctests, doc build, coverage, the release
bump-level check, aarch64 cross-compile, and `cargo-deny` (security advisories and
license audit). The macOS ARM64 tests run on pushes to `main` instead, because hosted
macOS runners are often unavailable. To run them on a branch first, dispatch the `CI`
workflow on it. `CI result` fails when a job never gets a runner; rerun that job to clear
it. The GPU job compiles the `gpu` feature without a CUDA toolkit and runs the kernel name
registry test, which needs no device. The device suites run only through
`scripts/test-gpu.ps1` on a host with a card.

## Hot-path rules

- No heap allocation in gate-application inner loops.
- Enum dispatch only in gate kernels. No trait objects.
- `// SAFETY:` comment on all `unsafe` blocks (see Comments and documentation).

## Comments and documentation

The rules below settle whether to write a comment. The file being edited settles how:
match its comment density and voice.

### Inline comments

- Avoid inline comments. Code should carry its meaning through naming and structure.
  Two exceptions: `// SAFETY:` comments (required, see below) and non-obvious
  algorithmic reasoning that naming cannot express. When in doubt, leave the comment
  out.
- No comment that restates the line it sits above.
- No TODO, FIXME, HACK, or XXX markers, and no tracker IDs. A finished change contains
  no stubs. Record deferred work in an issue or in the PR description, not in the code.

### Docstrings

- A docstring must add a fact the name, signature, and types do not already carry: a
  unit, an ordering or packing convention, a default, an invariant, a
  cross-reference, a contract. If no such fact exists, write no docstring.
- One line is the norm. More than three lines is reserved for real contract or
  algorithm prose (a trait's call-order contract, a backend's applicability). Do not
  pad, and do not document to hit coverage.
- Trivial self-describing items (`into_x`, `len`, `is_empty`, obvious constructors,
  fields whose name says everything) get nothing.
- A `pub` item that is not meant as public API gets demoted to `pub(crate)` instead of
  documented. Reduce visibility before writing docs nobody should read.
- Document private items only when they are complex.
- No `///` on `#[test]` functions. The test name or a plain comment carries any
  explanation.

### Docstring format

- First line: one sentence ending in a period. Noun phrase for types, traits, and
  modules ("Top-level error type for PRISM-Q operations."). Imperative for functions
  ("Append a gate operation.").
- Wrap prose at roughly 90 columns, matching the surrounding file.
- Use intra-doc links for crate items and drop generic arguments from the link target:
  link `DistributedContext` behind its `Arc`, not `Arc<DistributedContext>` as a whole.
  Items from dependency crates stay plain code spans.
- `# Panics`: when a family of methods shares one panic condition (builder methods
  asserting index bounds), state it once at the type level. A per-method `# Panics`
  is for a condition that is unique to the method and not obvious from it.
- `# Errors`: only when the failure conditions are not evident from the error
  variants returned.
- `# Safety` on every fully `pub` unsafe fn (clippy `missing_safety_doc` under
  `-D warnings` enforces this), and on any unsafe fn called from outside its defining
  module whose preconditions the caller must uphold: pointer validity, aliasing, index
  disjointness. A kernel whose only precondition is a CPU feature check needs no
  `# Safety` section; the call-site `// SAFETY:` comment carries it.
- `# Examples` with a runnable doctest on top-level entry points only (`run_qasm`,
  `simulate`, `CircuitBuilder`, `run_qec_program` and peers). Keep runnable doctests
  out of feature-gated modules: doctests link, so a doctest behind `gpu` needs a CUDA
  host, and CI runs doctests with `parallel` and with `--no-default-features` only.
  Use `no_run` or plain text blocks there.
- Panic policy: invalid user input (QASM text, incompatible backend) returns
  `PrismError`. API misuse (out-of-range indices, wrong-variant accessors) panics and
  is documented under `# Panics`. Do not wrap infallible paths in `Result`.

### Module docs

- Every file whose items are publicly reachable opens with a `//!` block of one to
  three lines saying what the module holds. No implementation narration in module
  headers.
- Backend modules follow the standard template after the summary paragraph:
  `# Memory layout`, `# Gate support`, `# When to prefer this backend`,
  `# When NOT to use this backend`. Each section can be a sentence or a short list.

### SAFETY comments

- Every `unsafe` block carries `// SAFETY:` stating the invariant that makes it sound.
  clippy `undocumented_unsafe_blocks` under `-D warnings` enforces presence; review
  enforces substance.
- New unsafe code outside the established kernel patterns (SIMD dispatch, `SendPtr`
  parallelism, GPU launches) also states why the safe alternative is insufficient,
  with a measured number when the justification is performance.
- Inside an `unsafe fn`, a block that merely discharges the function's own contract
  uses exactly: `// SAFETY: same contract as the enclosing unsafe fn.` Do not restate
  the contract and do not coin variants.
- Recurring facts use the canonical stem verbatim, extended with the site-specific
  clause where applicable: `// SAFETY: NEON is baseline on aarch64`;
  `// SAFETY: AVX2 detected` when the runtime dispatch happened upstream;
  `// SAFETY: AVX2 checked above` (naming exactly what the guard checks) when the
  feature check is visible in the same function.
- Do not normalize existing phrasings in unrelated diffs. Align a line only when the
  change already touches it.

## Adding a backend

1. Create `src/backend/<name>.rs` (or a directory module) and implement the `Backend`
   trait, plus the `backend::sealed::Sealed` marker that keeps it crate-only.
2. Add `pub mod <name>;` to `src/backend/mod.rs`.
3. Write unit tests (single-qubit, two-qubit, measurement at minimum) and golden tests
   against the statevector backend.
4. Add benchmark entries under `benches/circuits/`.
5. Update `docs/architecture/engine.md` with the backend's position in the dispatch tree,
   and `docs/architecture/backends.md` with its description.

## Community and ideas

Open an [issue](https://github.com/AbeCoull/prism-q/issues) for bugs or start a thread in
[discussions](https://github.com/AbeCoull/prism-q/discussions) for questions, benchmarks,
and feature ideas. Ideas and workflow requests are welcome even without an implementation
plan or pull request. If PRISM-Q is useful for your work, starring the repository or
sharing what you are simulating in discussions helps others find it.
