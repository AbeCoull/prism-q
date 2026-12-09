use super::*;
pub(super) use crate::backend::mps::MpsBackend;
pub(super) use crate::backend::product::ProductStateBackend;
pub(super) use crate::backend::sparse::SparseBackend;
pub(super) use crate::backend::stabilizer::StabilizerBackend;
pub(super) use crate::backend::tensornetwork::TensorNetworkBackend;
pub(super) use crate::circuit::{ClassicalCondition, smallvec};
pub(super) use crate::gates::Gate;
pub(super) use crate::sim::unified_pauli::SpdTruncation;

fn run(circuit: &Circuit, seed: u64) -> Result<RunOutcome> {
    run_with(
        BackendKind::Auto,
        circuit,
        seed,
        &ResolvedLimits::process_default(),
    )
}

fn run_shots(circuit: &Circuit, num_shots: usize, seed: u64) -> Result<ShotsResult> {
    run_shots_with(
        BackendKind::Auto,
        circuit,
        num_shots,
        seed,
        &ResolvedLimits::process_default(),
    )
}

/// Build and run the backend for a terminal-measurement circuit when routing
/// lands on a single backend that samples from its own representation.
///
/// Returns `None` when the route is not a direct single backend, or when that
/// backend has no native sampler, leaving the dense probability path untouched.
/// The capability is probed before `init`, so a backend without one costs an
/// allocation and nothing else.
///
/// The product state is the one route taken past subsystem decomposition: it
/// already stores one factor per qubit, so splitting the circuit into
/// independent blocks pays a backend, a partition, and a merge per block to
/// rebuild what one native draw reads straight off the state, and above 64
/// qubits the merged block distribution does not exist at all. Every other
/// backend keeps the block split.
fn try_native_terminal_backend(
    kind: &BackendKind,
    stripped: &Circuit,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Option<Box<dyn Backend>>> {
    let Some(plan) = decide_native(kind, stripped, true, limits)? else {
        return Ok(None);
    };
    let mut backend = plan.build(seed, limits);
    execute(&mut *backend, stripped, &SimOptions::classical_only())?;
    Ok(Some(backend))
}

fn run_counts(circuit: &Circuit, num_shots: usize, seed: u64) -> Result<HashMap<Vec<u64>, u64>> {
    run_counts_with(
        BackendKind::Auto,
        circuit,
        num_shots,
        seed,
        &ResolvedLimits::process_default(),
    )
    .map(|(counts, _)| counts)
}

fn run_marginals(circuit: &Circuit, seed: u64) -> Result<Vec<(f64, f64)>> {
    run_marginals_result_with(
        BackendKind::Auto,
        circuit,
        seed,
        &ResolvedLimits::process_default(),
    )
    .map(MarginalsResult::into_vec)
}

fn run_marginals_with(
    kind: BackendKind,
    circuit: &Circuit,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Vec<(f64, f64)>> {
    run_marginals_result_with(kind, circuit, seed, limits).map(MarginalsResult::into_vec)
}

fn run_marginals_result_with(
    kind: BackendKind,
    circuit: &Circuit,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<MarginalsResult> {
    let route = decide_marginals(&kind, circuit, limits)?;
    execute_marginals(route, &kind, circuit, seed, limits, false)
}

fn make_clifford_circuit() -> Circuit {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::S, &[0]);
    c
}

mod noise_validation;
mod routing;
mod shots_export;

fn make_product_circuit() -> Circuit {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Rx(1.0), &[1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Y, &[3]);
    c
}

fn make_general_circuit() -> Circuit {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c
}

#[derive(Debug, Clone, Copy)]
enum ProbabilityFailure {
    Unsupported,
    Invalid,
}

struct ProbabilityFailureBackend {
    failure: ProbabilityFailure,
    classical_bits: Vec<bool>,
    num_qubits: usize,
}

impl ProbabilityFailureBackend {
    fn new(failure: ProbabilityFailure) -> Self {
        Self {
            failure,
            classical_bits: Vec::new(),
            num_qubits: 0,
        }
    }
}

impl crate::backend::sealed::Sealed for ProbabilityFailureBackend {
    fn limits(&self) -> ResolvedLimits {
        ResolvedLimits::process_default()
    }
}

impl Backend for ProbabilityFailureBackend {
    fn name(&self) -> &'static str {
        "probability_failure"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.num_qubits = num_qubits;
        self.classical_bits = vec![false; num_classical_bits];
        Ok(())
    }

    fn apply(&mut self, _instruction: &Instruction) -> Result<()> {
        Ok(())
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        match self.failure {
            ProbabilityFailure::Unsupported => Err(PrismError::BackendUnsupported {
                backend: self.name().to_string(),
                operation: "probabilities".to_string(),
            }),
            ProbabilityFailure::Invalid => Err(PrismError::InvalidParameter {
                message: "probability extraction failed".to_string(),
            }),
        }
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }
}

fn pauli_marginal_errors(circuit: &Circuit) -> Vec<PrismError> {
    [
        BackendKind::StochasticPauli { num_samples: 100 },
        BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        },
    ]
    .into_iter()
    .map(|backend| {
        simulate(circuit)
            .backend(backend)
            .seed(42)
            .marginals()
            .unwrap_err()
    })
    .collect()
}
