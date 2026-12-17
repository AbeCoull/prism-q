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
pub(crate) mod engines;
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
pub use backend::real_statevector::{RealStatevectorBackend, circuit_is_real, gate_is_real};
pub use backend::sparse::SparseBackend;
pub use backend::stabilizer::StabilizerBackend;
pub use backend::statevector::StatevectorBackend;
pub use backend::tensornetwork::TensorNetworkBackend;
pub use backend::tn_bp::TensorNetworkBpBackend;
pub use circuit::builder::CircuitBuilder;
pub use circuit::dynamic::{DynamicProgram, DynamicProgramBuilder};
pub use circuit::{
    Circuit, ClassicalCondition, Instruction, ParamLink, Parameters, PreparedCircuit, SaveRecord,
    SaveSpec, SavedValue, SvgOptions, TextOptions, TrotterOrder, ZxTeleportOptions,
    ZxTeleportReport,
};
#[cfg(feature = "distributed-mpi")]
pub use distributed::MpiComm;
#[cfg(feature = "distributed")]
pub use distributed::{DistributedContext, RankComm, SerialComm};
pub use error::{PrismError, ResourceKind, ResourceLimit, Result};
pub use gates::{Gate, GeneratorKind, McuData, UnitaryData};
pub use limits::{LimitKnob, LimitSource, Limits, default_limits, set_default_limits};
pub use qec::{
    BpMethod, BpOsdDecoder, BpOsdOptions, CoherentBmpsOptions, CoherentLogicalChannel,
    CoherentMultiRoundReport, CoherentSurfaceCode, CoherentSurfaceNoise, CoherentSurfaceSimulator,
    CoherentSyndromeSamples, DetectorErrorModel, EffectiveDistance, ErrorMechanism, HeraldedDem,
    LeadingAsymptote, MAX_COHERENT_SURFACE_DISTANCE, MAX_MAJORANA_SURFACE_DISTANCE,
    MajoranaSplittingEstimate, MajoranaSplittingOptions, MajoranaSurfaceOracle, MatchingDecoder,
    OsdMethod, QecBasis, QecCircuitNoise, QecCompiledRows, QecCompiledSampler, QecCorrelatedBranch,
    QecDetectorReference, QecMeasurementRow, QecNoise, QecObservableEstimate, QecObservableReroute,
    QecOp, QecOptions, QecPauli, QecProgram, QecRecordRef, QecSampleResult, QecTStrategy,
    SplittingEstimate, SplittingLevel, SplittingOptions, TesseractDecodeReport, TesseractDecoder,
    TesseractFallback, TesseractOptions, UnionFindDecoder, compile_qec_program_rows,
    parse_qec_program, parse_stim_circuit, run_qec_program, run_qec_program_reference,
    run_qec_program_spd_rerouted, run_qec_program_with_strategy,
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
pub use sim::cubic_phase::{CubicPhaseOptions, CubicPhaseState, HypergraphC3};
pub use sim::cyclotomic::{
    CyclotomicEquivalenceReport, CyclotomicOptions, CyclotomicSupportReport,
    check_clifford_t_equivalence, check_clifford_t_zero_support,
};
#[cfg(feature = "gpu")]
pub use sim::cyclotomic::{
    CyclotomicGpuOracle, check_clifford_t_equivalence_with_gpu,
    check_clifford_t_zero_support_with_gpu,
};
pub use sim::gradient::{
    ExpectationGradient, ExpectationJacobian, ExpectationVjp, PauliDagAd, PauliDagGradient,
    PauliDagOptions, PreparedAdjoint, run_noisy_expectation_gradient,
};
pub use sim::homological::{ErrorChainComplex, noisy_marginals_analytical};
pub use sim::noise::{
    DriftDistribution, GateFilter, NoiseBuilder, NoiseChannel, NoiseEvent, NoiseModel,
    NoisyCompiledSampler, ReadoutError, compile_noisy, density_matrix_expectation_values,
    run_shots_noisy,
};
pub use sim::orbit::{OrbitOptions, OrbitReport, OrbitState, OrbitSymmetryKind, simulate_orbit};
pub use sim::shadow::{ClassicalShadow, RobustShadowCalibration, ShadowEnsemble, ShadowEstimate};
#[cfg(feature = "gpu")]
pub use sim::spectral_dm::run_spectral_dm_gradient_with_gpu;
pub use sim::spectral_dm::{
    SpectralDmGradient, SpectralDmOptions, SpectralDmReport, SpectralDmState,
    run_spectral_dm_gradient,
};
pub use sim::stabilizer_rank::{
    StabRankResult, run_stabilizer_rank, run_stabilizer_rank_approx, stabilizer_inner_product,
    stabilizer_overlap_sq,
};
pub use sim::supersite::{SuperSiteOptions, SuperSiteReport, SuperSiteState};
pub use sim::surrogate::{SurrogateOptions, SurrogateReport, TrigonometricSurrogate};
#[cfg(feature = "gpu")]
pub use sim::unified_pauli::{
    GPU_PAULI_PATH_MAX_QUBITS, run_pauli_path_observable_budgeted_gpu,
    run_pauli_path_observable_gpu, run_spd_observable_budgeted_gpu,
};
pub use sim::unified_pauli::{
    MitmOptions, MitmResult, MitmScheduleMode, PauliAxis, PauliTerm, SpdObservableResult,
    SpdResult, SpdTruncation, SppObservableResult, SppResult, inverse_light_cone,
    run_mitm_hamiltonian_parallel, run_mitm_observable, run_mitm_weighted_observable, run_spd,
    run_spd_observable, run_spd_observable_budgeted, run_spd_observable_light_cone, run_spd_with,
    run_spp, run_spp_observable,
};
pub use sim::{
    BackendKind, BondReport, CountsResult, Engine, EntropyResult, Exactness, ExpectationResult,
    FactoredBlock, MarginalsResult, MemoryEstimate, MemoryEstimateKind, ObservableExpectation,
    ObservableVariance, OverlapResult, PauliObservable, Placement, Plan, PlanFallback,
    PlannedExactness, Probabilities, Query, ReducedDensityMatrix, RejectReason, ResolvedBackend,
    RouteRule, RunMetadata, RunOutcome, Seeded, ShotsResult, Simulate, SimulateProgram, Unseeded,
    bitstring, run_on, run_on_state, run_qasm, run_qasm_dynamic, simulate, simulate_program,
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
    pub use crate::env_knobs::{bench_variant, bench_variant_b};
    pub use crate::qec::{QecProfiledCounts, QecProfiledSampler, compile_qec_profiled_sampler};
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
