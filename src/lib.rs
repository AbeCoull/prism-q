//! PRISM-Q, a fast Rust quantum circuit simulator.
//!
//! OpenQASM 3.0 input, multiple CPU backends selected at dispatch, AVX2 SIMD kernels, an
//! optional CUDA path, an optional MPI path, QEC tooling, and Python bindings.
//!
//! # Quick start
//!
//! ```
//! use prism_q::run_qasm;
//!
//! let qasm = r#"
//!     OPENQASM 3.0;
//!     include "stdgates.inc";
//!     qubit[2] q;
//!     bit[2] c;
//!     h q[0];
//!     cx q[0], q[1];
//! "#;
//!
//! let result = run_qasm(qasm, 42).expect("parse/sim failed");
//! let probs = result.probabilities.expect("no probabilities").to_vec();
//! // Bell state: ~50% |00>, ~50% |11>
//! assert!((probs[0] - 0.5).abs() < 1e-10);
//! assert!((probs[3] - 0.5).abs() < 1e-10);
//! ```
//!
//! # Input model
//!
//! [`run_qasm`] takes OpenQASM 3.0 source; [`circuit::openqasm`] lists the supported
//! subset.
//!
//! # Backends
//!
//! - [`StatevectorBackend`]: full state-vector simulation
//! - [`RealStatevectorBackend`]: real `f64` statevector simulation at half memory footprint
//! - [`StabilizerBackend`]: Clifford-only O(n^2) simulation
//! - [`SparseBackend`]: sparse state-vector O(k) simulation
//! - [`MpsBackend`]: Matrix Product State O(n * chi^2) simulation
//! - [`CampsBackend`]: Clifford-Augmented MPS with OFD and 20-coset disentangling
//! - [`ProductStateBackend`]: per-qubit O(n) simulation for non-entangling circuits
//! - [`TensorNetworkBackend`]: deferred contraction for low-treewidth circuits
//! - [`TensorNetworkBpBackend`]: graph-native tensor-network belief propagation for sparse and heavy-hex graphs
//! - [`FactoredBackend`]: dynamic split-state simulation for sparse-entanglement circuits
//! - [`FactoredStabilizerBackend`]: per-group tableaux for large sparse-entanglement Clifford circuits
//! - [`DensityMatrixBackend`]: 4^n density matrix for exact channel semantics
//! - [`MpoBackend`]: Matrix Product Operator mixed-state simulation with DAOE truncation
//! - `DistributedStatevectorBackend`: statevector sharded across ranks (`distributed` feature)
//!
//! # Native QEC
//!
//! Measurement-record QEC programs use [`QecProgram`] or [`parse_qec_program`].
//! [`run_qec_program`] executes supported Clifford QEC programs through packed
//! compiled sampling with Pauli-noise annotations. [`run_qec_program_reference`]
//! runs small correctness checks through the reference path.

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod backend;
pub mod circuit;
pub mod circuits;
#[cfg(feature = "distributed")]
pub mod distributed;
pub mod engines;
mod env_knobs;
pub mod error;
pub mod gates;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod graphs;
mod hash;
mod limits;
mod linalg;
mod metadata;
mod observable;
pub mod optimization;
mod parity;
mod pauli;
mod platform;
#[cfg(feature = "unstable-pulse")]
pub mod pulse;
pub mod qec;
mod rng;
pub mod sim;
#[cfg(test)]
mod test_support;
#[cfg(feature = "parallel")]
pub mod threading;

pub use backend::camps::CampsBackend;
pub use backend::density_matrix::DensityMatrixBackend;
#[cfg(feature = "distributed")]
pub use backend::distributed_statevector::DistributedStatevectorBackend;
pub use backend::factored::FactoredBackend;
pub use backend::factored_stabilizer::FactoredStabilizerBackend;
pub use backend::mpo::{DaoeAutocorrelatorReport, DaoeOptions, MpoBackend};
pub use backend::mps::MpsBackend;
pub use backend::product::ProductStateBackend;
pub use backend::real_statevector::RealStatevectorBackend;
pub use backend::sparse::SparseBackend;
pub use backend::stabilizer::StabilizerBackend;
pub use backend::statevector::StatevectorBackend;
pub use backend::tensornetwork::TensorNetworkBackend;
pub use backend::tn_bp::TensorNetworkBpBackend;
pub use circuit::builder::CircuitBuilder;
pub use circuit::dynamic::{DynamicProgram, DynamicProgramBuilder};
pub use circuit::{
    Circuit, ClassicalCondition, Instruction, ParamLink, Parameters, SaveRecord, SaveSpec,
    SavedValue, SvgOptions, TextOptions, TrotterOrder, ZxTeleportOptions, ZxTeleportReport,
};
#[cfg(feature = "distributed-mpi")]
pub use distributed::MpiComm;
#[cfg(feature = "distributed")]
pub use distributed::{DistributedContext, RankComm, SerialComm};
pub use engines::unified_pauli::{
    PauliAxis, PauliTerm, SpdObservableResult, SpdResult, SpdTruncation, SppObservableResult,
    SppResult, run_spd, run_spd_with, run_spp,
};
pub use error::{PrismError, ResourceKind, ResourceLimit, Result};
pub use gates::{Gate, GeneratorKind, McuData, UnitaryData};
pub use limits::{LimitKnob, LimitSource, Limits, default_limits, set_default_limits};
pub use qec::{
    BpMethod, BpOsdDecoder, BpOsdOptions, DetectorErrorModel, EffectiveDistance, ErrorMechanism,
    HeraldedDem, LeadingAsymptote, MatchingDecoder, OsdMethod, QecBasis, QecCircuitNoise,
    QecCompiledSampler, QecCorrelatedBranch, QecDetectorReference, QecNoise, QecObservableEstimate,
    QecOp, QecOptions, QecPauli, QecProgram, QecRecordRef, QecSampleResult, QecTStrategy,
    SplittingEstimate, SplittingLevel, SplittingOptions, TesseractDecodeReport, TesseractDecoder,
    TesseractFallback, TesseractOptions, UnionFindDecoder, parse_qec_program, parse_stim_circuit,
    run_qec_program, run_qec_program_reference, run_qec_program_with_strategy,
};
pub use sim::calibration::{DeviceCalibration, GateCalibration, GateTimes, QubitCalibration};
pub use sim::compiled::{
    CompiledDetectorSampler, CompiledSampler, CorrelatorAccumulator, DetectorSampleBatch,
    HistogramAccumulator, MarginalsAccumulator, NullAccumulator, PackedShots, ParityStats,
    PauliExpectationAccumulator, ShotAccumulator, ShotLayout, compile_detector_sampler,
    compile_forward, compile_measurements, run_shots_compiled,
};
#[cfg(feature = "gpu")]
pub use sim::compiled::{DevicePackedShots, run_shots_compiled_with_gpu};
pub use sim::gradient::{
    ExpectationGradient, ExpectationJacobian, ExpectationVjp, PauliDagAd, PauliDagGradient,
    PauliDagOptions, PreparedAdjoint, run_noisy_expectation_gradient,
};
pub use sim::noise::{
    DriftDistribution, GateFilter, NoiseBuilder, NoiseChannel, NoiseEvent, NoiseModel,
    NoisyCompiledSampler, ReadoutError, compile_noisy, density_matrix_expectation_values,
    run_shots_noisy,
};
pub use sim::prepared::PreparedCircuit;
pub use sim::shadow::{ClassicalShadow, RobustShadowCalibration, ShadowEnsemble, ShadowEstimate};
pub use sim::stabilizer_rank::{
    StabRankResult, run_stabilizer_rank, stabilizer_inner_product, stabilizer_overlap_sq,
};
pub use sim::{
    AnalysisMode, AnalysisOptions, AnalysisReport, BackendCandidate, BackendKind,
    BackendResourceEstimate, BondReport, ByteSize, CircuitStructure, CountsResult,
    DetailedAnalysisDisplay, Engine, EntropyResult, Exactness, ExpectationResult, FactoredBlock,
    Feasibility, FeasibilityAssessment, FeasibilityReason, FeasibilityReasonCode,
    HardwareRequirement, IndependenceBlocker, LimitsSummary, MarginalsResult, MemoryEstimate,
    MemoryEstimateKind, ObservableExpectation, ObservableVariance, OverlapResult, PauliObservable,
    Placement, Plan, PlanFallback, PlannedExactness, Probabilities, Query, QueryKind, QuerySummary,
    Recommendation, RecommendationCode, ReducedDensityMatrix, ReferenceMemoryEstimates,
    RejectReason, ResolvedBackend, ResolvedCap, ResourceReport, RouteRule, RunMetadata, RunOutcome,
    Seeded, Session, SessionCheckpoint, ShotsResult, Simulate, SimulateProgram,
    SizedMemoryEstimate, Unseeded, analyze, analyze_detailed, bitstring, run_on, run_on_state,
    run_qasm, run_qasm_dynamic, simulate, simulate_program,
};
#[cfg(feature = "parallel")]
pub use threading::ThreadPool;

// Internal benchmark and diagnostic hooks exposed only under `bench-internal`.
// Kept out of rustdoc and excluded from public API stability guarantees.
#[cfg(feature = "bench-internal")]
#[doc(hidden)]
pub mod __bench {
    use crate::backend::Backend;
    use crate::circuit::Circuit;
    use crate::circuit::noise::{NoiseChannel, NoiseModel};
    use crate::error::Result;
    use crate::pauli::PauliTerm;
    use crate::qec::{QecProgram, QecSampleResult};
    use crate::sim::compiled::PackedShots;

    pub use crate::backend::statevector::sweeps::{
        SweepCount, SweepKind, SweepProfile, scheduled_sweep_count, sweep_lower_bound,
        sweep_profile_for,
    };

    pub fn sweep_profile_unstaged(circuit: &Circuit, threads: usize) -> SweepProfile {
        crate::backend::statevector::sweeps::sweep_profile_unstaged(circuit, threads)
    }

    pub fn stage_planning_time(circuit: &Circuit, reps: usize) -> std::time::Duration {
        crate::backend::statevector::sweeps::stage_planning_time(circuit, reps)
    }

    pub fn scalar_expectation(circuit: &Circuit, pauli_terms: &[PauliTerm]) -> Result<f64> {
        crate::backend::tensornetwork::expectation::scalar_expectation(circuit, pauli_terms)
    }

    pub fn scalar_expectation_capped(
        circuit: &Circuit,
        pauli_terms: &[PauliTerm],
        peak_cap: usize,
        slice_budget: usize,
        tolerance: Option<f64>,
    ) -> Result<f64> {
        crate::backend::tensornetwork::expectation::scalar_expectation_capped(
            circuit,
            pauli_terms,
            peak_cap,
            slice_budget,
            tolerance,
        )
    }

    #[cfg(feature = "distributed")]
    pub mod loopback {
        pub use crate::distributed::loopback::*;
    }

    pub fn bench_variant(letter: char) -> bool {
        crate::env_knobs::bench_variant(letter)
    }

    pub fn bench_variant_b() -> bool {
        crate::env_knobs::bench_variant_b()
    }

    #[cfg(feature = "gpu")]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct GpuPassCensus {
        pub launches: u64,
        /// Sweeps over the state; a finalize over block partials is a launch with none.
        pub passes: u64,
        /// Readbacks to the host, each of which waits for every queued kernel to finish.
        pub drains: u64,
        /// Uploads from the host, which return without waiting for the stream.
        pub uploads: u64,
        /// Launches of the dense 4x4 kernel, a subset of `launches`.
        pub dense_2q: u64,
        /// Launches of the mixed shared-memory tile kernel, a subset of `launches`.
        pub tiles: u64,
    }

    #[cfg(feature = "gpu")]
    impl std::ops::Sub for GpuPassCensus {
        type Output = Self;

        fn sub(self, earlier: Self) -> Self {
            Self {
                launches: self.launches - earlier.launches,
                passes: self.passes - earlier.passes,
                drains: self.drains - earlier.drains,
                uploads: self.uploads - earlier.uploads,
                dense_2q: self.dense_2q - earlier.dense_2q,
                tiles: self.tiles - earlier.tiles,
            }
        }
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_pass_census(ctx: &crate::gpu::GpuContext) -> GpuPassCensus {
        ctx.pass_census()
    }

    pub mod cut_selection {
        pub use crate::qec::cut_selection::*;
    }

    pub use crate::qec::runner::QecProfiledCounts;

    pub struct QecProfiledSampler(crate::qec::runner::QecProfiledSampler);

    pub fn compile_qec_profiled_sampler(program: &QecProgram) -> Result<QecProfiledSampler> {
        crate::qec::runner::compile_qec_profiled_sampler(program).map(QecProfiledSampler)
    }

    impl QecProfiledSampler {
        pub fn num_measurements(&self) -> usize {
            self.0.num_measurements()
        }

        pub fn num_detectors(&self) -> usize {
            self.0.num_detectors()
        }

        pub fn num_observables(&self) -> usize {
            self.0.num_observables()
        }

        pub fn num_postselections(&self) -> usize {
            self.0.num_postselections()
        }

        pub fn has_noise(&self) -> bool {
            self.0.has_noise()
        }

        pub fn sample_noiseless_measurements_packed(
            &mut self,
            num_shots: usize,
        ) -> Result<PackedShots> {
            self.0.sample_noiseless_measurements_packed(num_shots)
        }

        pub fn apply_noise_to_measurements(
            &mut self,
            measurements: PackedShots,
        ) -> Result<PackedShots> {
            self.0.apply_noise_to_measurements(measurements)
        }

        pub fn sample_measurements_packed(&mut self, num_shots: usize) -> Result<PackedShots> {
            self.0.sample_measurements_packed(num_shots)
        }

        pub fn detector_records(&self, measurements: &PackedShots) -> Result<PackedShots> {
            self.0.detector_records(measurements)
        }

        pub fn observable_records(&self, measurements: &PackedShots) -> Result<PackedShots> {
            self.0.observable_records(measurements)
        }

        pub fn postselection_and_logical_counts(
            &self,
            measurements: &PackedShots,
            observables: &PackedShots,
        ) -> Result<QecProfiledCounts> {
            self.0
                .postselection_and_logical_counts(measurements, observables)
        }

        pub fn result_from_measurements(
            &self,
            measurements: PackedShots,
        ) -> Result<QecSampleResult> {
            self.0.result_from_measurements(measurements)
        }
    }

    /// Register counts of one terminal Clifford+T circuit, read off the tableau without
    /// amplitudes.
    #[derive(Debug, Clone, PartialEq)]
    pub struct CliffordRegisterCensus {
        /// T and Tdg gates after lowering.
        pub t_count: usize,
        /// Register qubits once every T gate is admitted, uncapped.
        pub width: usize,
        /// Amplitudes the rotations sweep: `2^w` per T gate, `w` the width after it, saturating.
        pub rotation_work: u64,
        /// Full-width passes of the readout reduction, the table fold included; `None` past
        /// the width cap.
        pub reduction_passes: Option<usize>,
        /// Independent measured rows left on the register, the index bits of the outcome
        /// table; `None` past the width cap.
        pub register_rows: Option<usize>,
        /// The register split into parts; `None` past 64 anchors.
        pub split: Option<RegisterSplit>,
    }

    /// The register of one circuit split into parts in the product gauge.
    #[derive(Debug, Clone, PartialEq)]
    pub struct RegisterSplit {
        /// Linked sets of register qubits, widest first, from the pairwise merge run to a
        /// fixed point.
        pub parts: Vec<RegisterPart>,
        /// Pairs of register rows compared while merging parts whose rows anticommute.
        pub row_pair_checks: u64,
        /// Part widths, widest first, of the canonical merge.
        pub canonical_widths: Vec<usize>,
        /// Whether the canonical merge yields the same parts as the fixed point.
        pub canonical_agrees: bool,
        /// The cut the sampler would take of the widest canonical part; `None` when one unit.
        pub cut: Option<RegisterCut>,
    }

    /// One linked set of register qubits in the product gauge.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct RegisterPart {
        pub width: usize,
        /// T gates applied as a rotation over qubits already in the part.
        pub excess: usize,
        /// Rank of the register rows cut down to the part, the index bits of its table.
        pub rows: usize,
    }

    impl RegisterPart {
        /// Amplitude updates of the part's dense readout: about `3 (k + 1)` passes over its
        /// `2^k` amplitudes.
        pub fn readout_work(&self) -> f64 {
            3.0 * (self.width + 1) as f64 * 2f64.powi(self.width as i32)
        }
    }

    /// A part cut in two, each side held densely and anticommuting cross-cut pairs paid per shot.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct RegisterCut {
        /// Side widths, wider first.
        pub sides: (usize, usize),
        /// Row pairs whose pieces anticommute across the cut, `E`.
        pub pairs: usize,
        /// Amplitude updates at 1024 shots.
        pub work: f64,
    }

    pub fn clifford_register_census(circuit: &Circuit) -> Result<CliffordRegisterCensus> {
        crate::engines::stabilizer_rank::clifford_register_census(circuit)
    }

    pub fn apply_noise_sites(
        backend: &mut dyn Backend,
        sites: &[(usize, NoiseChannel)],
        seed: u64,
        host_decided: bool,
    ) -> Result<()> {
        crate::engines::trajectory::apply_noise_sites(backend, sites, seed, host_decided)
    }

    pub fn run_noisy_shot(
        backend: &mut dyn Backend,
        circuit: &Circuit,
        noise: &NoiseModel,
        seed: u64,
        defer: bool,
    ) -> Result<Vec<bool>> {
        crate::engines::trajectory::run_noisy_shot(backend, circuit, noise, seed, defer)
    }
}

// Runs the Rust code blocks of the README, the user guides and the tutorials under
// `cargo test --doc`. Their Python blocks are executed by the bindings' test suite instead. mdbook-admonish blocks
// carry `title="..."`, which rustdoc reads as a malformed attribute on a block it never runs.
#[cfg(doctest)]
#[allow(rustdoc::invalid_codeblock_attributes)]
mod guide_examples {
    #[doc = include_str!("../README.md")]
    struct Readme;
    #[doc = include_str!("../docs/guides/braket.md")]
    struct Braket;
    #[doc = include_str!("../docs/guides/capabilities.md")]
    struct Capabilities;
    #[doc = include_str!("../docs/guides/circuit-analysis.md")]
    struct CircuitAnalysis;
    #[doc = include_str!("../docs/guides/clifford-t.md")]
    struct CliffordT;
    #[doc = include_str!("../docs/guides/drawing.md")]
    struct Drawing;
    #[doc = include_str!("../docs/guides/gpu.md")]
    struct Gpu;
    #[doc = include_str!("../docs/guides/hamiltonians.md")]
    struct Hamiltonians;
    #[doc = include_str!("../docs/guides/noise.md")]
    struct Noise;
    #[doc = include_str!("../docs/guides/openqasm.md")]
    struct OpenQasm;
    #[doc = include_str!("../docs/guides/performance.md")]
    struct Performance;
    #[doc = include_str!("../docs/guides/qec.md")]
    struct Qec;
    #[doc = include_str!("../docs/tutorials/dynamic-circuits.md")]
    struct TutorialDynamicCircuits;
    #[doc = include_str!("../docs/tutorials/large-circuits.md")]
    struct TutorialLargeCircuits;
    #[doc = include_str!("../docs/tutorials/noisy-simulation.md")]
    struct TutorialNoisySimulation;
    #[doc = include_str!("../docs/tutorials/qec-memory.md")]
    struct TutorialQecMemory;
    #[doc = include_str!("../docs/tutorials/simulate-and-sample.md")]
    struct TutorialSimulateAndSample;
    #[doc = include_str!("../docs/tutorials/variational.md")]
    struct TutorialVariational;
}
