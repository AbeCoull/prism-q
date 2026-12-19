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
mod hash;
mod limits;
mod linalg;
mod metadata;
mod observable;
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
    pub use crate::backend::statevector::sweeps::{
        SweepCount, SweepKind, SweepProfile, scheduled_sweep_count, stage_planning_time,
        sweep_lower_bound, sweep_profile_for, sweep_profile_unstaged,
    };
    pub use crate::backend::tensornetwork::expectation::{
        scalar_expectation, scalar_expectation_capped,
    };
    #[cfg(feature = "distributed")]
    pub mod loopback {
        pub use crate::distributed::loopback::*;
    }
    pub use crate::env_knobs::{bench_variant, bench_variant_b};
    pub mod cut_selection {
        pub use crate::qec::cut_selection::*;
    }
    pub use crate::qec::runner::{
        QecProfiledCounts, QecProfiledSampler, compile_qec_profiled_sampler,
    };
    pub use crate::sim::stabilizer_rank::{
        CliffordRegisterCensus, RegisterCut, RegisterPart, RegisterSplit, clifford_register_census,
    };
    pub use crate::sim::trajectory::{apply_noise_sites, run_noisy_shot};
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
