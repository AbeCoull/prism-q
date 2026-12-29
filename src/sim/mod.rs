//! Simulation orchestration: routes a circuit to a backend and answers the
//! terminal queries. Entry points: [`simulate`], [`run_qasm`], [`run_on`].

mod analyze;
mod batch;
pub mod braket;
mod branching;
/// Device calibration tables and presets.
pub mod calibration {
    pub use crate::engines::calibration::*;
}
pub(crate) use crate::engines::clifford_register;
/// Compiled measurement and detector samplers.
pub mod compiled {
    pub use crate::engines::compiled::*;
}
mod decomposed;
mod diagnostic;
mod dispatch;
mod dynamic;
mod expectation;
mod fermionic;
mod fingerprint;
pub mod gradient;
mod initial_state;
pub(crate) use crate::metadata;
pub mod noise;
pub(crate) mod observable;
mod plan;
pub(crate) mod prepared;
mod prepass_route;
pub(crate) use crate::backend::probability;
mod registry;
mod request_route;
pub(crate) mod route;
mod run;
pub(crate) use run::run_with;
use run::*;
pub(crate) mod thresholds;
pub use analyze::{
    AnalysisMode, AnalysisOptions, AnalysisReport, BackendCandidate, BackendResourceEstimate,
    ByteSize, CircuitStructure, DetailedAnalysisDisplay, Feasibility, FeasibilityAssessment,
    FeasibilityReason, FeasibilityReasonCode, HardwareRequirement, IndependenceBlocker,
    LimitsSummary, QueryKind, QuerySummary, Recommendation, RecommendationCode,
    ReferenceMemoryEstimates, ResolvedCap, ResourceReport, SizedMemoryEstimate, analyze,
    analyze_detailed,
};
pub use plan::{
    MemoryEstimate, MemoryEstimateKind, Plan, PlanFallback, PlannedExactness, Query, RejectReason,
    RouteRule,
};
use prepass_route::*;
use request_route::*;
use route::*;
pub mod session;
pub mod shadow;
mod shot_routes;
pub(crate) use crate::engines::shots;
mod simulate;
mod specialized;
pub mod stabilizer_rank;
mod terminal_sampling;
pub(crate) use crate::engines::trajectory;
pub(crate) use crate::engines::unified_pauli;

#[cfg(test)]
pub(crate) use batch::prepared_route;
pub use batch::run_batch;
#[cfg(feature = "parallel")]
pub(crate) use batch::runs_split_across_workers;
use batch::*;
pub(crate) use batch::{PreparedRoute, PreparedTerminalShots, prepared_route_with_params};
pub use braket::ResultValue;
use decomposed::{PreparedBlocks, run_decomposed, run_decomposed_prefused, should_decompose};
use diagnostic::*;
pub use dispatch::BackendKind;
pub(crate) use dispatch::auto_spd_work_budget;
use dispatch::{
    BackendPlan, ExecutionPlan, Family, accel_for, auto_selects_cpu_statevector, build_statevector,
    has_temporal_clifford_opportunity, initial_state_plan, mps_apply_cost, plan_for_family,
    plan_temporal_clifford, resolve, resolve_backend, resolve_held, resolve_with_probe,
    run_temporal_clifford, statevector_work, validate_explicit_backend, validate_kind_parameters,
};
pub use dynamic::{SimulateProgram, simulate_program};
#[cfg(test)]
pub(crate) use expectation::expectations_to_marginals;
#[cfg(all(test, feature = "gpu"))]
pub(crate) use expectation::grouped::host_group_moments;
use expectation::*;
pub use expectation::{run_expectation_values, run_observable_expectation};
use initial_state::*;
pub use metadata::{
    BondReport, Engine, Exactness, ExpectationResult, Placement, ResolvedBackend, RunMetadata,
};
pub use observable::{ObservableExpectation, PauliObservable};
pub(crate) use observable::{
    i_pow, pauli_expectation_from_masks, pauli_expectations_from_masks, pauli_masks,
    validate_observables, validate_weighted_observable,
};
pub use probability::{FactoredBlock, Probabilities, ProbabilitiesIter};
pub use session::{Session, SessionCheckpoint};
pub(crate) use shot_routes::per_shot::run_shots_with_noise;
pub(crate) use shot_routes::supports_compiled_measurement_sampling;
pub(crate) use shot_routes::terminal::{run_counts_with, run_shots_with};
use shot_routes::*;
pub use shots::{ShotsResult, bitstring};
pub use simulate::{Seeded, Simulate, Unseeded, simulate};
#[cfg(feature = "parallel")]
use thresholds::RUN_SPLIT_QUBITS;
use thresholds::{
    MAX_AUTO_MID_CIRCUIT_BRANCH_T, MAX_PAIR_MASKS_PER_GROUP, MIN_AUTO_CLIFFORD_REGISTER_QUBITS,
    MIN_BLOCK_FOR_FACTORED_STAB, MIN_DECOMPOSITION_QUBITS, MIN_FACTORED_STABILIZER_QUBITS,
    MIN_QUBITS_FOR_SPD_AUTO,
};

use std::collections::HashMap;

use num_complex::Complex64;

use crate::backend::Backend;
use crate::backend::backend_metadata;
use crate::backend::statevector::StatevectorBackend;
pub(crate) use crate::backend::{expand_for_backend, fuse_for_backend};
use crate::circuit::decline_saves;
use crate::circuit::parity_ancilla::rewrite_parity_ancillas;
use crate::circuit::{Circuit, Instruction, SaveRecord, SaveSpec, SavedValue};
use crate::error::{PrismError, Result};
use crate::limits::{Limits, ResolvedLimits};
use crate::sim::noise::NoiseModel;
use shots::{
    counts_from_basis_samples, packed_shots_to_classical_bits, record_counts_to_classical_bits,
    sample_shots, shots_from_basis_samples,
};
use terminal_sampling::{
    sample_counts_from_probs, sample_counts_from_real_state, sample_counts_from_state,
    sample_counts_from_walk, sample_shots_from_probs, sample_shots_from_real_state,
    sample_shots_from_state, sample_shots_from_walk,
};
use unified_pauli::{PauliTerm, SpdTruncation};

#[derive(Debug, Clone, Copy)]
pub(crate) struct SimOptions {
    pub(crate) probabilities: bool,
}

impl Default for SimOptions {
    fn default() -> Self {
        Self {
            probabilities: true,
        }
    }
}

impl SimOptions {
    pub(crate) fn classical_only() -> Self {
        Self {
            probabilities: false,
        }
    }
}

/// Result of a generic simulation run.
#[derive(Debug, Clone)]
pub struct RunOutcome {
    /// Classical measurement outcomes, indexed by classical bit number.
    /// `true` = measured |1⟩.
    pub classical_bits: Vec<bool>,
    /// Probability of each computational basis state (length 2^n).
    ///
    /// `None` means the selected backend cannot expose a dense probability
    /// distribution for this circuit. Other probability extraction failures
    /// are returned as errors by the query that produced this result.
    pub probabilities: Option<Probabilities>,
    /// Which engine ran, whether the answer is exact, and where the state lived.
    pub metadata: RunMetadata,
    /// What each [`Instruction::Save`] point recorded, in the order the points
    /// were reached. Empty unless the circuit carries save points.
    pub saves: Vec<SaveRecord>,
}

/// Frequency histogram returned by query-aware count sampling.
#[derive(Debug, Clone)]
pub struct CountsResult {
    /// Histogram keyed by packed classical bits; same key layout as
    /// [`ShotsResult::counts`], formattable with [`bitstring`].
    pub counts: HashMap<Vec<u64>, u64>,
    pub num_classical_bits: usize,
    pub metadata: RunMetadata,
}

impl CountsResult {
    pub fn into_counts(self) -> HashMap<Vec<u64>, u64> {
        self.counts
    }
}

/// Per-qubit marginal probabilities returned by query-aware marginal sampling.
#[derive(Debug, Clone)]
pub struct MarginalsResult {
    /// `(P(0), P(1))` per qubit, indexed by qubit number.
    pub marginals: Vec<(f64, f64)>,
    pub metadata: RunMetadata,
}

impl MarginalsResult {
    pub fn into_vec(self) -> Vec<(f64, f64)> {
        self.marginals
    }
}

/// Reduced density matrix of a qubit subset, returned by
/// [`Simulate::reduced_density_matrix`].
#[derive(Debug, Clone)]
pub struct ReducedDensityMatrix {
    /// The subsystem as it was requested, which fixes the index order below.
    pub qubits: Vec<usize>,
    /// Row major with side `2^k` over `k = qubits.len()`: `data[t * 2^k + t']`
    /// is `<t|rho|t'>`, where bit `i` of `t` is the state of `qubits[i]`, so
    /// `qubits[0]` is the lowest bit as `q[0]` is in a basis index. Trace one,
    /// Hermitian to rounding.
    pub data: Vec<Complex64>,
    pub metadata: RunMetadata,
}

impl ReducedDensityMatrix {
    /// `Tr(rho^2)`: 1 for a pure marginal, `2^-k` for the maximally mixed one.
    pub fn purity(&self) -> f64 {
        self.data.iter().map(|entry| entry.norm_sqr()).sum()
    }
}

/// Operator variance of a weighted Pauli observable, returned by
/// [`Simulate::observable_variance`].
#[derive(Debug, Clone)]
pub struct ObservableVariance {
    /// `<H^2> - <H>^2` on the output state.
    pub variance: f64,
    /// `<H>` on the same state, evaluated on the way to the variance.
    pub mean: f64,
    pub metadata: RunMetadata,
}

/// Entanglement entropy of a subsystem, returned by
/// [`Simulate::entanglement_entropy`].
#[derive(Debug, Clone)]
pub struct EntropyResult {
    /// The subsystem as it was requested, the side of the cut the entropy is
    /// read on.
    pub subsystem: Vec<usize>,
    /// Von Neumann entropy of the subsystem in nats: a Bell pair reads `ln 2`.
    pub entropy: f64,
    /// Schmidt values across the cut, descending, with squares summing to 1.
    /// `None` where the backend holds the entropy without the spectrum that
    /// stands behind it, as a stabilizer cut past the export cap does: its
    /// `2^r` equal values do not fit. A factored cut past that cap does the
    /// same, holding each block's spectrum but not their product.
    pub schmidt_values: Option<Vec<f64>>,
    pub metadata: RunMetadata,
}

/// Overlap between the output states of two runs, returned by
/// [`Simulate::overlap`].
#[derive(Debug, Clone)]
pub struct OverlapResult {
    /// `|<a|b>|^2` over the two normalized states: 1 for the same state up to
    /// phase, 0 for orthogonal ones. The amplitude itself is not reported,
    /// since a tableau keeps no global phase and every MPS truncation moves
    /// one.
    pub fidelity: f64,
    /// Provenance of the run the terminal was called on, the left of the
    /// inner product.
    pub left: RunMetadata,
    /// Provenance of the run passed as the argument.
    pub right: RunMetadata,
}

/// A caller-supplied start: a `2^n` amplitude vector, or a `4^n` mixture in
/// the density-matrix layout.
#[derive(Debug, Clone, Copy)]
pub(crate) enum StartState<'c> {
    Amplitudes(&'c [Complex64]),
    DensityMatrix(&'c [Complex64]),
}

impl StartState<'_> {
    /// Load the start into `backend`, whose register width the buffer sets.
    fn load(self, backend: &mut dyn Backend, num_classical_bits: usize) -> Result<()> {
        match self {
            Self::Amplitudes(amplitudes) => {
                backend.init_from_amplitudes(amplitudes.to_vec(), num_classical_bits)
            }
            Self::DensityMatrix(rho) => {
                backend.init_from_density_matrix(rho.to_vec(), num_classical_bits)
            }
        }
    }
}

/// Execute a circuit on a pre-constructed backend. For automatic dispatch,
/// use [`simulate`].
pub fn run_on(backend: &mut dyn Backend, circuit: &Circuit) -> Result<RunOutcome> {
    execute(backend, circuit, &SimOptions::default())
}

/// Execute a circuit on a pre-constructed backend from a start state other than
/// |0...0⟩, the [`run_on`] sibling for a caller holding its own amplitudes.
///
/// The backend must accept one; see [`Backend::init_from_amplitudes`] for the
/// validation applied to `initial_state` and for which backends decline it.
pub fn run_on_state(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    initial_state: &[Complex64],
) -> Result<RunOutcome> {
    check_initial_state_len(StartState::Amplitudes(initial_state), circuit.num_qubits)?;
    backend.init_from_amplitudes(initial_state.to_vec(), circuit.num_classical_bits)?;
    let saves = apply_fused_circuit(backend, circuit)?;
    Ok(RunOutcome {
        classical_bits: backend.classical_results().to_vec(),
        probabilities: try_backend_probabilities(backend)?,
        metadata: backend_metadata(backend),
        saves,
    })
}

/// Parse an OpenQASM string and execute with automatic backend selection.
pub fn run_qasm(qasm: &str, seed: u64) -> Result<RunOutcome> {
    let circuit = crate::circuit::openqasm::parse(qasm)?;
    simulate(&circuit).seed(seed).run()
}

/// Parse a dynamic OpenQASM 3.0 program and run `shots` shots with automatic
/// backend selection.
///
/// # Examples
/// ```
/// let qasm = r#"
///     OPENQASM 3.0;
///     include "stdgates.inc";
///     qubit[1] q;
///     bit[1] c;
///     c[0] = 0;
///     while (c[0] == 0) {
///         h q[0];
///         c[0] = measure q[0];
///     }
/// "#;
/// let result = prism_q::run_qasm_dynamic(qasm, 8, 42).expect("run");
/// assert!(result.shots.iter().all(|bits| bits[0]));
/// ```
pub fn run_qasm_dynamic(source: &str, shots: usize, seed: u64) -> Result<ShotsResult> {
    let program = crate::circuit::openqasm::parse_dynamic(source)?;
    simulate_program(&program).seed(seed).shots(shots)
}

pub(super) use crate::circuit::has_nonunitary_or_classical_ops;

pub(crate) use crate::rng::{mix_seed, splitmix64};

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "gpu"))]
mod gpu_stub_tests;

#[cfg(test)]
mod terminal_candidate_matrix_tests;

#[cfg(test)]
mod diagnostic_terminal_tests;

#[cfg(test)]
mod route_ledger_tests;
