# Error Model and Public API

## Error model

Fallible public APIs return `Result<T, PrismError>`. Error variants:

| Variant | Category | Description |
|---------|----------|-------------|
| `Parse` | Parsing | OpenQASM parse error with line number |
| `UnsupportedConstruct` | Parsing | Valid OpenQASM not supported by PRISM-Q |
| `UndefinedRegister` | Parsing | Reference to undeclared register |
| `InvalidQubit` | Validation | Qubit index exceeds register size |
| `InvalidClassicalBit` | Validation | Classical bit index exceeds register |
| `GateArity` | Validation | Wrong number of qubits for gate |
| `InvalidParameter` | Validation | Invalid gate parameter (NaN, etc.) |
| `ExportUnsupported` | Export | Instruction with no OpenQASM 3.0 spelling |
| `BackendUnsupported` | Runtime | Backend can't perform requested operation |
| `IncompatibleBackend` | Runtime | Backend incompatible with circuit |
| `StepLimit` | Runtime | A dynamic program shot ran more blocks than its step bound; names the loop |
| `ResourceLimit` | Runtime | An allocation over a memory cap; the boxed `ResourceLimit` carries the operation, the `ResourceKind` unit, `required` and `limit`, and the environment variable that overrides the cap |

```admonish note
Invalid input data (QASM text, incompatible backend) returns `PrismError`. API misuse
(out-of-range indices, wrong-variant accessors) panics, and each such method documents
the condition under `# Panics`. `debug_assert!` is used for internal invariants only.
```

## Public API surface

Top-level re-exports from `src/lib.rs` form the Tier 1 core surface. Specialized
research engines live under `prism_q::engines` (Tier 2), and experimental modules
behind a feature flag such as `prism_q::pulse` form Tier 3 (see
[Stability Contract](./stability.md)). The full generated documentation is on
[docs.rs](https://docs.rs/prism-q).

| Area | Items |
| --- | --- |
| Simulation | `simulate`, `Simulate`, `Unseeded`, `Seeded`, `run_on`, `run_on_state`, `run_qasm`, `run_qasm_dynamic`, `PauliObservable`, `ObservableExpectation`, `ObservableVariance`, `ExpectationResult`, `OverlapResult`, `bitstring` |
| Route inspection | `Query`, `Plan`, `PlanFallback`, `PlannedExactness`, `RejectReason`, `RouteRule`, `MemoryEstimate`, `MemoryEstimateKind` |
| Limits | `Limits`, `LimitKnob`, `LimitSource`, `default_limits`, `set_default_limits` |
| Dynamic programs | `DynamicProgram`, `DynamicProgramBuilder`, `simulate_program`, `SimulateProgram` |
| Gradients | `ExpectationGradient`, `ExpectationJacobian`, `ExpectationVjp`, returned by `Simulate::expectation_gradient`, `Simulate::expectation_gradient_shift` and `PreparedCircuit`; noisy DAG AD via `PauliDagAd`, `PauliDagGradient`, `PauliDagOptions`, `run_noisy_expectation_gradient` |
| Parameters | `Parameters`, `ParamLink`, `PreparedCircuit` |
| Compiled sampling | `compile_measurements`, `compile_forward`, `compile_detector_sampler`, `compile_noisy`, `run_shots_compiled`, `run_shots_noisy`, `density_matrix_expectation_values`, `CompiledSampler`, `CompiledDetectorSampler`, `DetectorSampleBatch`; with `gpu`: `run_shots_compiled_with_gpu`, `DevicePackedShots` |
| Accumulators | `ShotAccumulator`, `HistogramAccumulator`, `MarginalsAccumulator`, `PauliExpectationAccumulator`, `CorrelatorAccumulator`, `NullAccumulator`, `PackedShots`, `ShotLayout`, `ParityStats` |
| Noise | `NoiseModel`, `NoiseBuilder`, `NoiseChannel`, `NoiseEvent`, `GateFilter`, `ReadoutError`, `DriftDistribution`, `NoisyCompiledSampler`, `DeviceCalibration`, `QubitCalibration`, `GateCalibration`, `GateTimes` |
| Native QEC | `parse_qec_program`, `parse_stim_circuit`, `run_qec_program`, `run_qec_program_reference`, `run_qec_program_with_strategy`, `QecProgram`, `QecOp`, `QecOptions`, `QecSampleResult`, `QecBasis`, `QecPauli`, `QecRecordRef`, `QecNoise`, `QecCorrelatedBranch`, `QecCircuitNoise`, `QecDetectorReference`, `QecCompiledSampler`, `QecObservableEstimate`, `QecTStrategy` (row compiler helpers and coherent/Majorana surface oracles live under `prism_q::qec`) |
| QEC decoding | `DetectorErrorModel`, `ErrorMechanism`, `HeraldedDem`, `EffectiveDistance`, `LeadingAsymptote`, `UnionFindDecoder`, `MatchingDecoder`, `BpOsdDecoder`, `BpOsdOptions`, `BpMethod`, `OsdMethod`, `TesseractDecoder`, `TesseractOptions`, `TesseractFallback`, `TesseractDecodeReport`, `SplittingOptions`, `SplittingEstimate`, `SplittingLevel` |
| Clifford+T and Pauli core | `run_stabilizer_rank`, `stabilizer_overlap_sq`, `stabilizer_inner_product`, `StabRankResult`, `run_spp`, `run_spd`, `run_spd_with`, `PauliAxis`, `PauliTerm`, `SppResult`, `SppObservableResult`, `SpdResult`, `SpdObservableResult`, `SpdTruncation` |
| Specialized engines (`prism_q::engines`) | `spectral_dm` (`SpectralDmState`, `SpectralDmOptions`, `SpectralDmReport`, `SpectralDmGradient`, `run_spectral_dm_gradient`), `surrogate` (`TrigonometricSurrogate`, `SurrogateOptions`, `SurrogateReport`), `amplitude` (`AmplitudeEvaluator`), `homological` (`ErrorChainComplex`, `noisy_marginals_analytical`), `orbit` (`OrbitState`, `OrbitOptions`, `OrbitReport`, `OrbitSymmetryKind`, `simulate_orbit`), `cubic_phase` (`CubicPhaseState`, `CubicPhaseOptions`, `HypergraphC3`), `cyclotomic` (`CyclotomicOptions`, `check_clifford_t_equivalence`, `check_clifford_t_zero_support`, `CyclotomicGpuOracle`), `chronos` (`CompiledChronos`, `ChronosOptions`, `ChronosRoute`, `ChronosReport`, `ChronosCorrelations`, `QaoaCircuit`), `supersite` (`SuperSiteState`, `SuperSiteOptions`, `SuperSiteReport`), `unified_pauli` (MITM, light-cone, and GPU Pauli-path entry points; `quotient` with `CompiledPauliQuotient`, `PauliQuotientOptions`, `PauliQuotientReport`, `run_pauli_quotient`) |
| Graph optimization | `prism_q::graphs::Graph`; `prism_q::optimization` (`MaxCut`, `MaxCutSolver`, `MaxCutOptions`, `MaxCutSolution`, `ClassicalStart`, `CutAssignment`, `CutBound`, `SpectralCertificate`, `SearchSchedule`, `SearchResult`, `improve_cuts`, `spectral_starts`, `verify_cut`); see [Causal Cones and MaxCut](./maxcut.md) |
| Circuits and gates | `Circuit`, `CircuitBuilder`, `TrotterOrder`, `Instruction`, `ClassicalCondition`, `SaveSpec`, `SaveRecord`, `SavedValue`, `SvgOptions`, `TextOptions`, `ZxTeleportOptions`, `ZxTeleportReport`, `DaoeOptions`, `DaoeAutocorrelatorReport`, `Gate`, `GeneratorKind`, `McuData`, `UnitaryData` |
| Results and provenance | `BackendKind`, `RunOutcome`, `CountsResult`, `MarginalsResult`, `ShotsResult`, `ReducedDensityMatrix`, `EntropyResult`, `Probabilities`, `FactoredBlock`, `RunMetadata`, `BondReport`, `Engine`, `Exactness`, `Placement`, `ResolvedBackend` |
| Errors | `PrismError`, `ResourceLimit`, `ResourceKind`, `Result` |
| Backends | `StatevectorBackend`, `RealStatevectorBackend`, `StabilizerBackend`, `SparseBackend`, `MpsBackend`, `MpoBackend`, `CampsBackend`, `ProductStateBackend`, `TensorNetworkBackend`, `TensorNetworkBpBackend`, `FactoredBackend`, `FactoredStabilizerBackend`, `DensityMatrixBackend`; with `distributed`: `DistributedStatevectorBackend`, `DistributedContext`, `RankComm`, `SerialComm`; with `distributed-mpi`: `MpiComm` |
| Pulse compilation | with `unstable-pulse`: `prism_q::pulse` (`Transmon`, `Device`, `Envelope`, `Schedule`, `CompiledGate`, `compile`, `evolve`, `MAX_DIMENSION`; Python `prism_q.pulse`) |
| Threading | with `parallel`: `ThreadPool`, a Rayon pool the caller supplies, which simulation runs inside instead of sizing the process-wide one; see [Threading, SIMD, and Memory Layout](./threading-simd.md) |

Not re-exported at the root but part of the documented surface: the `Backend` trait and
`BasisSamples` at `prism_q::backend`, `run_batch` at `prism_q::sim`, `parse_dynamic` and
the IR types under `prism_q::circuit::openqasm` and `prism_q::circuit::dynamic`, the
specialized engines under `prism_q::engines`, the coherent and Majorana QEC oracles and
row compiler under `prism_q::qec`, and the accumulator chunk size helpers
(`default_chunk_size`, `optimal_chunk_size`) at `prism_q::sim::compiled`. `Backend` is
sealed: only the crate implements it, so a new method is additive. Items behind the
`bench-internal` feature (`prism_q::__bench`) are benchmark tooling, not public API.

The complete item list is checked in as [`public-api.txt`](public-api.txt), generated by
`cargo public-api` with `--features "parallel gpu distributed"`. CI regenerates it and
fails on a difference, so every surface change shows in review as a diff to that file.

### Save points

`Circuit::add_save` appends an `Instruction::Save` recording a `SaveSpec`, and
`Simulate::run` returns one `SaveRecord` per point in `RunOutcome::saves`, carrying a
`SavedValue`. See [Circuit IR](./ir.md) for what a save does to fusion and which routes
decline one.

### Batches

`prism_q::sim::run_batch` runs a list of circuits, holding one backend across those of
the same width that draw no randomness. Results match running each circuit alone with
the same seed. Under `parallel`, batches of circuits up to 16 qubits split across cores,
one circuit per core with each run single threaded. Wider batches run one circuit at a
time on the kernels' own threads.

### State diagnostics

- `Simulate::reduced_density_matrix` returns a `ReducedDensityMatrix` (row major, side
  `2^k`, `qubits[0]` the lowest bit of the row index) with `purity` for `Tr(rho^2)`.
- `Simulate::entanglement_entropy` returns an `EntropyResult`: the von Neumann entropy in
  nats and the descending Schmidt spectrum, `None` where the backend holds the entropy
  without the spectrum.
- `Simulate::overlap` takes a second seeded builder over a circuit of the same width and
  returns an `OverlapResult`: the squared inner product and the provenance of both runs.

All three require a unitary circuit, and under `BackendKind::Auto` a route that cannot
answer falls back to the statevector. [Backends](./backends.md#state-diagnostics)
tabulates which backends answer each.

### Prepared circuits

`PreparedCircuit` answers the `Simulate` terminals on a bound circuit, each with a
`_many` form over a list of bindings.
[Parameters, Binding and Gradients](./parameters.md#plan-capture-and-replay) lists the
terminals and how the batches split.

## Growth of the public enums

Public enums are `#[non_exhaustive]` unless named below. A new gate, backend, engine
label, error variant, noise channel, truncation policy, dialect, result request or
result value is an additive release, so a `match` from outside the crate keeps a
wildcard arm. `RunMetadata` is `#[non_exhaustive]` too: a new field is additive, and
outside code reads it rather than building it.

`Instruction` stays exhaustive. It is the circuit IR, and a new instruction kind changes
what every consumer handles, so adding one is a breaking change.

Enums mirroring a closed mathematical set stay exhaustive as well, since a wildcard arm
the caller can never reach buys nothing: `PauliAxis` and `QecBasis` are X, Y and Z,
`GeneratorKind` and `DiagEntry` are gate-algebra shapes, and `QftTextbookStep` is a fixed
decomposition.
