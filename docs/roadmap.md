# Roadmap

Open work on PRISM-Q, grouped by theme in rough priority order, with what each item
waits on. These are intentions, not commitments, and carry no dates. A shipped item
leaves the page for the
[changelog](https://github.com/AbeCoull/prism-q/blob/main/CHANGELOG.md).

1.0 has no date. Until then, [Compatibility and Versioning](./guides/compatibility.md)
says what each release promises.

| Status | Meaning |
| --- | --- |
| Planned | Open, with nothing outside the project in the way |
| Needs hardware | Waits on a machine the project has no access to; see [Hardware that would help](#hardware-that-would-help) |
| Needs a use case | Waits on a circuit or caller that needs it. A [discussion](https://github.com/AbeCoull/prism-q/discussions) describing one moves it up |
| Research | The approach is not settled |

## QEC and noise

| Item | Status |
| --- | --- |
| Error mitigation primitives on the expectation-value API | Needs a use case |

## Large structured circuits

| Item | Status |
| --- | --- |
| A dense or MPS engine for each slice of a sliced tensor network contraction, for circuits whose peak passes the tensor network cap. A Clifford engine per slice is ruled out, since a sliced bond keeps every non-Clifford gate | Research |
| Automatic dispatch and Schmidt probes into the MPO mixed-state backend for noisy circuits past the density matrix cap | Research |

## Input and interop

| Item | Status |
| --- | --- |
| Conversion from Python circuit frameworks, behind an optional dependency | Planned |
| Checkpoint and resume across processes, which needs a versioned serialized state format first. Persistent `Session` and `SessionCheckpoint` (`checkpoint`, `restore`, `fork`, `from_checkpoint`) already ship within one process (see [Persistent Sessions and Checkpointing](./guides/sessions.md)) | Research |
| OpenPulse text import for pulse-level gate compilation. Closed-system unitary compilation, leakage rates, T1/T2 Lindblad channels, Pauli twirl rates and Python bindings (`prism_q.pulse`) ship behind the `unstable-pulse` feature (see [Noise Models](./guides/noise.md#gates-compiled-from-pulses)) | Needs a use case |

## GPU on one device

| Item | Status |
| --- | --- |
| CUDA graph capture for repeated fused streams below 18 qubits | Research |

## CPU reach

| Item | Status |
| --- | --- |
| AVX-512 kernel tuning on real hardware. The kernels are enabled automatically at runtime when `avx512f` and `avx512vpopcntdq` are detected (`PRISM_AVX512=0` disables them), verified under emulation, and not yet timed on AVX-512 silicon | Needs hardware |
| Tile sizes and the NEON two-qubit kernel measured on ARM64 and Apple silicon; both were tuned on x86-64 | Needs hardware |
| Cache-tile and thread floors measured on many-core AMD Zen hosts, and NUMA placement for 28 qubits and up on multi-socket machines | Needs hardware |

## Beyond one device

| Item | Status |
| --- | --- |
| ROCm ports of the CUDA statevector and stabilizer kernels | Needs hardware |
| Multi-GPU statevector sharded across peer-connected devices on one host. The design is written; the build waits on a host with peer access | Needs hardware |
| Multi-node GPU execution, after multi-GPU on one host | Research |
| Distributed runs validated across hosts; every test so far runs its ranks on one machine | Needs hardware |
| An out-of-core statevector that streams tiles past host memory | Needs a use case |

## Hardware that would help

The thresholds and tile sizes in the source were tuned on an Intel i7-6700K with a GTX
1080 Ti and have not been derived again on the current development host, an Intel Core
Ultra 7 270K Plus with a 16 GiB RTX 5070 Ti, which
[Performance](./performance/index.md) describes. The Needs hardware items wait on one of
these:

- an x86-64 CPU with AVX-512
- an Apple silicon Mac or another ARM64 machine
- a many-core AMD Zen host, or a multi-socket server
- an AMD GPU
- two or more NVIDIA GPUs with peer access
- two or more hosts joined by an MPI fabric

If you have one, say so in
[Discussions](https://github.com/AbeCoull/prism-q/discussions).
`scripts/tile_sweep.sh` runs the cache-tile sweep the CPU items need from one bench
binary.

## v1.0 Exit Criteria

1.0 has no calendar target. Releasing it requires meeting these technical gates rather
than a fixed date:

- [ ] **Frozen Tier 1 API surface**: the crate root and core Python package pass
  `cargo-semver-checks`, `public-api.txt`, and `parity.toml` with no planned breaking
  renames or signature changes ([API Tiers and Pre-1.0 Stability](./architecture/stability.md)).
- [ ] **Complete guides and runnable examples**: every Tier 1 backend, engine entry
  point, and workflow has user documentation and Rust and Python examples tested in CI.
- [ ] **Verification coverage**: Kani proofs, differential backend equivalence suites,
  and deterministic seeding contracts pass across all supported CPU and CUDA backends.
- [ ] **Hardware tuning or explicit bounds**: cache tiles, thread floors, and
  SIMD tiers are calibrated on target hardware (AVX-512, ARM64/Apple silicon, AMD Zen)
  or scoped explicitly in [Capability and Support Matrix](./guides/capabilities.md).
- [ ] **Archival release and 1.x policy**: `CITATION.cff` is backed by a published
  Zenodo archival release record, and [Compatibility and Versioning](./guides/compatibility.md)
  covers the 1.x deprecation and MSRV policy.

## Not planned

- A command-line tool. PRISM-Q is a Rust library and a Python package.
- Single-precision statevector amplitudes. Complex backends compute in `f64` complex (`RealStatevector` and `Mpo` compute in real `f64`, and layered BP+OSD runs `f32` message passing).
- A C ABI, WASM bindings or QIR, until someone needs one. A discussion with the use case
  reopens it.
