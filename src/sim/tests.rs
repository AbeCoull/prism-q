use super::dispatch::min_clifford_prefix_gates;
use super::*;
use crate::backend::mps::MpsBackend;
use crate::backend::product::ProductStateBackend;
use crate::backend::sparse::SparseBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::tensornetwork::TensorNetworkBackend;
use crate::circuit::{ClassicalCondition, smallvec};
use crate::gates::Gate;
use crate::sim::unified_pauli::SpdTruncation;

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

// The probability-route planner is the single source of the auto routing
// precedence; every entry point (run, shots, counts via the terminal
// candidate) consults it. Pin the route for representative circuits so a
// precedence change is a deliberate edit here, not silent drift.
#[test]
fn probability_route_precedence_is_pinned() {
    let ghz = make_clifford_circuit();
    assert!(matches!(
        plan_probability_route(&BackendKind::Auto, &ghz, &ResolvedLimits::process_default()),
        ProbabilityRoute::Direct { .. }
    ));

    let mut clifford_t = Circuit::new(16, 0);
    clifford_t.add_gate(Gate::H, &[0]);
    for i in 0..15 {
        clifford_t.add_gate(Gate::Cx, &[i, i + 1]);
    }
    clifford_t.add_gate(Gate::T, &[1]);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &clifford_t,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Direct { .. }
    ));

    let mut general = Circuit::new(4, 0);
    general.add_gate(Gate::H, &[0]);
    general.add_gate(Gate::Rx(0.3), &[1]);
    general.add_gate(Gate::Cx, &[0, 1]);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &general,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Direct { .. }
    ));

    let candidate_is_direct = |c: &Circuit| {
        matches!(
            plan_probability_route(&BackendKind::Auto, c, &ResolvedLimits::process_default()),
            ProbabilityRoute::Direct { .. }
        )
    };
    for circuit in [&ghz, &clifford_t, &general] {
        if auto_terminal_statevector_candidate(circuit, &ResolvedLimits::process_default()) {
            assert!(candidate_is_direct(circuit));
        }
    }
}

#[test]
fn factored_stabilizer_route_starts_at_16_qubits_with_pair_blocks() {
    let at_floor = crate::circuits::local_clifford_blocks(8, 2, 20, 42);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &at_floor,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::FactoredStabilizer
    ));
    let below_floor = crate::circuits::local_clifford_blocks(7, 2, 20, 42);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &below_floor,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
    let mut singles = Circuit::new(16, 0);
    for q in 0..16 {
        singles.add_gate(Gate::H, &[q]);
    }
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &singles,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
}

#[test]
fn explicit_factored_stabilizer_runs_decomposable_circuits_whole() {
    let limits = ResolvedLimits::process_default();
    for circuit in [
        crate::circuits::local_clifford_blocks(4, 2, 20, 42),
        crate::circuits::local_clifford_blocks(8, 2, 20, 42),
    ] {
        let n = circuit.num_qubits;
        assert!(matches!(
            plan_probability_route(&BackendKind::FactoredStabilizer, &circuit, &limits),
            ProbabilityRoute::FactoredStabilizer
        ));
        assert!(
            matches!(
                plan_probability_route(&BackendKind::Stabilizer, &circuit, &limits),
                ProbabilityRoute::Decomposed(_)
            ),
            "{n}q: an explicit tableau keeps the block split"
        );
        let outcome = run_with(BackendKind::FactoredStabilizer, &circuit, 42, &limits).unwrap();
        assert_eq!(
            outcome.metadata.backend,
            ResolvedBackend::FactoredStabilizer
        );
        assert_eq!(outcome.metadata.reason, RouteRule::ExplicitBackend);
        let mut statevector = StatevectorBackend::new(42);
        let reference = crate::sim::run_on(&mut statevector, &circuit).unwrap();
        let got = outcome.probabilities.unwrap().to_vec();
        let want = reference.probabilities.unwrap().to_vec();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-12, "{n}q: {a} against {b}");
        }
    }
}

// The decomposition bypass in `try_native_terminal_backend` is scoped to
// the product state. Pin both halves: a product circuit reaches the native
// sampler even though its route is decomposed, and a decomposable circuit
// on any other backend keeps the block split it had before.
#[test]
fn only_the_product_state_takes_the_native_sampler_past_decomposition() {
    let mut product = Circuit::new(12, 0);
    for q in 0..12 {
        product.add_gate(Gate::Ry(0.3 + 0.1 * q as f64), &[q]);
    }
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &product,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
    for kind in [BackendKind::Auto, BackendKind::ProductState] {
        let backend =
            try_native_terminal_backend(&kind, &product, 42, &ResolvedLimits::process_default())
                .unwrap();
        assert_eq!(
            backend.map(|b| b.name()),
            Some("productstate"),
            "{kind:?} did not reach the product sampler"
        );
    }

    let mut blocks = Circuit::new(10, 0);
    for pair in 0..5 {
        blocks.add_gate(Gate::Ry(0.2 + 0.1 * pair as f64), &[2 * pair]);
        blocks.add_gate(Gate::Cx, &[2 * pair, 2 * pair + 1]);
    }
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Sparse,
            &blocks,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
    for kind in [
        BackendKind::Sparse,
        BackendKind::Factored,
        BackendKind::Mps { max_bond_dim: 32 },
    ] {
        assert!(
            try_native_terminal_backend(&kind, &blocks, 42, &ResolvedLimits::process_default())
                .unwrap()
                .is_none(),
            "{kind:?} left the decomposed route"
        );
    }
}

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

#[test]
fn test_circuit_is_clifford_only() {
    assert!(make_clifford_circuit().is_clifford_only());
    assert!(!make_general_circuit().is_clifford_only());
    assert!(!make_product_circuit().is_clifford_only());
}

#[test]
fn test_circuit_has_entangling_gates() {
    assert!(make_clifford_circuit().has_entangling_gates());
    assert!(make_general_circuit().has_entangling_gates());
    assert!(!make_product_circuit().has_entangling_gates());
}

#[test]
fn test_auto_selects_product() {
    let circuit = make_product_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "productstate");
}

#[test]
fn test_auto_selects_stabilizer() {
    let circuit = make_clifford_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "stabilizer");
}

#[test]
fn test_auto_selects_statevector() {
    let circuit = make_general_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "statevector");
}

#[test]
fn test_run_with_auto_matches_explicit() {
    let circuit = make_general_circuit();
    let auto_result = run_with(
        BackendKind::Auto,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, b) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_run_with_explicit_backends() {
    let circuit = make_clifford_circuit();
    let limits = ResolvedLimits::process_default();
    let sv = run_with(BackendKind::Statevector, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    for kind in [
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
    ] {
        let got = run_with(kind, &circuit, 42, &limits)
            .unwrap()
            .probabilities
            .unwrap()
            .to_vec();
        crate::test_support::assert_probs_close(&got, &sv, 1e-10);
    }
}

#[test]
fn test_run_auto_clifford_probs_match_statevector() {
    let circuit = make_clifford_circuit();
    let auto_result = run(&circuit, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &circuit).unwrap();
    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, b) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_run_qasm() {
    let qasm = "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];";
    let result = run_qasm(qasm, 42).unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    assert!((probs[0] - 0.5).abs() < 1e-10);
    assert!((probs[3] - 0.5).abs() < 1e-10);
}

#[test]
fn test_empty_circuit_is_clifford_and_no_entangling() {
    let c = Circuit::new(2, 0);
    assert!(c.is_clifford_only());
    assert!(!c.has_entangling_gates());
}

#[test]
fn test_validate_stabilizer_rejects_non_clifford() {
    let circuit = make_general_circuit(); // has T gate
    let result = run_with(
        BackendKind::Stabilizer,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_product_rejects_entangling() {
    let circuit = make_clifford_circuit(); // has CX
    let result = run_with(
        BackendKind::ProductState,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_passes_for_compatible() {
    let clifford = make_clifford_circuit();
    assert!(
        run_with(
            BackendKind::Stabilizer,
            &clifford,
            42,
            &ResolvedLimits::process_default()
        )
        .is_ok()
    );

    let product = make_product_circuit();
    assert!(
        run_with(
            BackendKind::ProductState,
            &product,
            42,
            &ResolvedLimits::process_default()
        )
        .is_ok()
    );
}

#[test]
fn test_auto_moderate_qubit_count_uses_statevector() {
    let mut circuit = Circuit::new(20, 0);
    for q in 0..10 {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "statevector");
}

#[test]
fn test_auto_selects_factored_with_partial_independence() {
    let mut circuit = Circuit::new(10, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        true,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "factored");
}

#[test]
fn test_auto_ignores_partial_independence_when_no_entangling() {
    let circuit = make_product_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        true,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "productstate");
}

#[test]
fn test_classical_only_skips_probabilities() {
    let qasm =
        "OPENQASM 3.0;\nqubit[2] q;\nbit[1] c;\nh q[0];\ncx q[0], q[1];\nc[0] = measure q[0];";
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with_internal(
        BackendKind::Statevector,
        &circuit,
        42,
        SimOptions::classical_only(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!(result.probabilities.is_none());
    assert_eq!(result.classical_bits.len(), 1);
}

#[test]
fn test_default_options_include_probabilities() {
    let circuit = make_general_circuit();
    let result = run_with_internal(
        BackendKind::Statevector,
        &circuit,
        42,
        SimOptions::default(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!(result.probabilities.is_some());
}

#[test]
fn test_run_on_always_computes_probabilities() {
    let circuit = make_clifford_circuit();
    let mut backend = StatevectorBackend::new(42);
    let result = run_on(&mut backend, &circuit).unwrap();
    assert!(result.probabilities.is_some());
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-10);
}

#[test]
fn test_temporal_clifford_matches_statevector() {
    let mut c = Circuit::new(10, 0);

    // Clifford prefix: 22 gates (above min_clifford_prefix_gates(10)=20)
    for i in 0..10 {
        c.add_gate(Gate::H, &[i]);
    }
    for i in 0..9 {
        c.add_gate(Gate::Cx, &[i, i + 1]);
    }
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Sdg, &[3]);
    c.add_gate(Gate::SX, &[7]);

    // Non-Clifford tail
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Rx(0.7), &[1]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Rz(1.2), &[2]);

    let (prefix, _tail) = c.clifford_prefix_split().unwrap();
    assert!(prefix.gate_count() >= min_clifford_prefix_gates(c.num_qubits));

    let auto_result = run(&c, 42).unwrap();

    // Pure statevector reference (no temporal decomposition)
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &c).unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    assert_eq!(auto_probs.len(), sv_probs.len());
    for (a, s) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!(
            (a - s).abs() < 1e-10,
            "temporal decomp mismatch: auto={a}, sv={s}"
        );
    }
}

#[test]
fn test_temporal_clifford_complex_circuit_matches_sv() {
    // 3q circuit: prefix too short for temporal (min_clifford_prefix_gates(3)=16)
    // but auto must still match statevector.
    let mut c = Circuit::new(3, 0);

    // Clifford prefix with i-phase generators
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Y, &[1]);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::SXdg, &[2]);
    c.add_gate(Gate::Cz, &[1, 2]);
    c.add_gate(Gate::Swap, &[0, 2]);
    c.add_gate(Gate::S, &[1]);

    // Non-Clifford tail
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Ry(0.3), &[1]);
    c.add_gate(Gate::Cx, &[1, 2]);

    let auto_result = run(&c, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &c).unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, s) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!(
            (a - s).abs() < 1e-10,
            "complex temporal mismatch: auto={a}, sv={s}"
        );
    }
}

#[test]
fn test_temporal_clifford_skipped_when_prefix_too_short() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[0]); // 2 Clifford gates < min_clifford_prefix_gates(2)=16

    let auto_result = run(&c, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &c).unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, s) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!((a - s).abs() < 1e-10);
    }
}

#[test]
fn test_decomposed_random_blocks_matches_monolithic() {
    let circuit = crate::circuits::independent_random_blocks(10, 2, 5, 0xDEAD_BEEF);
    let decomposed = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let mut sv = StatevectorBackend::new(42);
    let monolithic = run_on(&mut sv, &circuit).unwrap();
    let d_probs = decomposed.probabilities.unwrap().to_vec();
    let m_probs = monolithic.probabilities.unwrap().to_vec();
    assert_eq!(d_probs.len(), m_probs.len());
    for (d, m) in d_probs.iter().zip(m_probs.iter()) {
        assert!(
            (d - m).abs() < 1e-10,
            "mismatch: decomposed={d}, monolithic={m}"
        );
    }
}

#[test]
fn test_per_block_clifford_dispatch() {
    let mut c = Circuit::new(6, 0);

    // Block A (Clifford): GHZ state on qubits 0,1,2
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::S, &[0]);

    // Block B (non-Clifford): qubits 3,4,5
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::T, &[3]);
    c.add_gate(Gate::Cx, &[3, 4]);
    c.add_gate(Gate::Rx(0.7), &[5]);
    c.add_gate(Gate::Cx, &[4, 5]);

    let components = c.independent_subsystems();
    assert_eq!(components.len(), 2);

    let parts = c.partition_subcircuits(&components);
    let sub_a = &parts[0].0;
    assert!(sub_a.is_clifford_only());
    let backend_a = resolve_backend(
        &BackendKind::Auto,
        sub_a,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend_a.name(), "stabilizer");

    let sub_b = &parts[1].0;
    assert!(!sub_b.is_clifford_only());
    let backend_b = resolve_backend(
        &BackendKind::Auto,
        sub_b,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(43, &ResolvedLimits::process_default());
    assert_eq!(backend_b.name(), "statevector");

    // End-to-end: auto (decomposed) must match monolithic statevector
    let auto_result = run(&c, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let mono_result = run_on(&mut sv, &c).unwrap();
    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let mono_probs = mono_result.probabilities.unwrap().to_vec();
    assert_eq!(auto_probs.len(), mono_probs.len());
    for (a, m) in auto_probs.iter().zip(mono_probs.iter()) {
        assert!((a - m).abs() < 1e-10, "prob mismatch: auto={a}, mono={m}");
    }
}

#[test]
fn test_decomposed_bell_pairs_matches_monolithic() {
    let circuit = crate::circuits::independent_bell_pairs(10);
    let decomposed = run(&circuit, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let monolithic = run_on(&mut sv, &circuit).unwrap();
    let d_probs = decomposed.probabilities.unwrap().to_vec();
    let m_probs = monolithic.probabilities.unwrap().to_vec();
    assert_eq!(d_probs.len(), m_probs.len());
    for (d, m) in d_probs.iter().zip(m_probs.iter()) {
        assert!(
            (d - m).abs() < 1e-10,
            "mismatch: decomposed={d}, monolithic={m}"
        );
    }
}

fn conditional_x(condition: ClassicalCondition, target: usize) -> Instruction {
    Instruction::Conditional {
        condition,
        gate: Gate::X,
        targets: smallvec![target],
    }
}

// Runs `build` at 7 qubits, under the decomposition floor, and at `wide`, where the
// idle qubits split the circuit into blocks. Both must give `expected`.
fn assert_decomposed_bits(
    wide: usize,
    bits: usize,
    build: impl Fn(&mut Circuit),
    expected: &[bool],
) -> RunOutcome {
    let run_at = |n: usize| {
        let mut c = Circuit::new(n, bits);
        build(&mut c);
        simulate(&c).seed(42).run().unwrap()
    };
    let whole = run_at(7);
    assert_ne!(whole.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(whole.classical_bits, expected, "7 qubits");
    let split = run_at(wide);
    assert_eq!(split.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(split.classical_bits, expected, "{wide} qubits");
    split
}

#[test]
fn decomposed_register_condition_reads_a_partly_measured_register() {
    let split = assert_decomposed_bits(
        8,
        2,
        |c| {
            c.add_gate(Gate::X, &[0]);
            c.add_measure(0, 0);
            c.instructions.push(conditional_x(
                ClassicalCondition::RegisterEquals {
                    offset: 0,
                    size: 2,
                    value: 1,
                },
                1,
            ));
        },
        &[true, false],
    );
    assert!((split.probabilities.unwrap().get(0b11) - 1.0).abs() < 1e-12);
}

#[test]
fn decomposed_register_condition_reads_a_register_measured_out_of_order() {
    assert_decomposed_bits(
        8,
        3,
        |c| {
            c.add_gate(Gate::X, &[1]);
            c.add_measure(1, 1);
            c.add_measure(0, 0);
            c.instructions.push(conditional_x(
                ClassicalCondition::RegisterEquals {
                    offset: 0,
                    size: 2,
                    value: 2,
                },
                2,
            ));
            c.add_measure(2, 2);
        },
        &[false, true, true],
    );
}

// An empty register reads as 0 whatever its offset, so the guard is constant.
#[test]
fn decomposed_zero_size_register_condition_is_constant() {
    let build = |equals: bool| {
        move |c: &mut Circuit| {
            let (offset, size, value) = (2, 0, 0);
            c.add_gate(Gate::H, &[0]);
            c.add_gate(Gate::Cx, &[0, 1]);
            c.add_gate(Gate::X, &[2]);
            c.add_measure(2, 0);
            c.instructions.push(conditional_x(
                if equals {
                    ClassicalCondition::RegisterEquals {
                        offset,
                        size,
                        value,
                    }
                } else {
                    ClassicalCondition::RegisterNotEquals {
                        offset,
                        size,
                        value,
                    }
                },
                3,
            ));
            c.add_measure(3, 1);
        }
    };
    assert_decomposed_bits(12, 3, build(true), &[true, true, false]);
    assert_decomposed_bits(12, 3, build(false), &[true, false, false]);
}

#[test]
fn decomposed_guards_read_bits_no_measurement_writes() {
    assert_decomposed_bits(
        8,
        5,
        |c| {
            c.instructions
                .push(conditional_x(ClassicalCondition::BitIsZero(1), 1));
            c.instructions
                .push(conditional_x(ClassicalCondition::BitIsOne(0), 2));
            c.instructions.push(conditional_x(
                ClassicalCondition::Parity {
                    bits: Box::new([0, 1]),
                    expected: false,
                },
                3,
            ));
            c.add_measure(1, 2);
            c.add_measure(2, 3);
            c.add_measure(3, 4);
        },
        &[false, false, true, false, true],
    );
}

#[test]
fn decomposed_reused_bit_keeps_the_later_measurement() {
    assert_decomposed_bits(
        10,
        1,
        |c| {
            c.add_gate(Gate::X, &[0]);
            c.add_measure(c.num_qubits - 1, 0);
            c.add_measure(0, 0);
        },
        &[true],
    );
}

#[test]
fn decomposed_reused_bit_keeps_the_later_measurement_on_every_shot() {
    let mut c = Circuit::new(10, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(9, 0);
    c.add_measure(0, 0);
    c.add_gate(Gate::X, &[3]);
    let result = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .shots(8)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(result.shots, vec![vec![true]; 8]);
}

#[test]
fn decomposed_guard_reads_the_writer_that_precedes_it() {
    assert_decomposed_bits(
        10,
        2,
        |c| {
            c.add_gate(Gate::X, &[0]);
            c.add_measure(0, 0);
            c.instructions
                .push(conditional_x(ClassicalCondition::BitIsOne(0), 4));
            c.add_measure(2, 0);
            c.add_measure(4, 1);
        },
        &[false, true],
    );
}

// One classical bit written from both halves keeps the circuit whole, and the
// halves still count as partial independence for the backend choice.
#[test]
fn blocks_sharing_a_classical_bit_still_route_to_factored() {
    let mut c = Circuit::new(10, 1);
    for base in [0, 5] {
        for q in base..base + 4 {
            c.add_gate(Gate::Rx(0.3), &[q]);
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c.add_measure(5, 0);
    c.add_measure(0, 0);
    let (decompose, partial) = analyze_independence(&c);
    assert!(decompose.is_none());
    assert!(partial);
    let outcome = simulate(&c).seed(42).run().unwrap();
    assert_eq!(outcome.metadata.backend, ResolvedBackend::Factored);
}

// The QFT of the uniform superposition is |000>, so only the X on q0 shows.
#[test]
fn decomposed_qft_block_off_qubit_zero_acts_on_its_own_qubits() {
    let probs_at = |n: usize| {
        let mut c = Circuit::new(n, 0);
        c.add_gate(Gate::X, &[0]);
        for q in 3..6 {
            c.add_gate(Gate::H, &[q]);
        }
        c.add_gate(
            Gate::QftBlock {
                start: 3,
                num: 3,
                inverse: false,
                swaps: true,
                big_endian: false,
            },
            &[3, 4, 5],
        );
        let outcome = simulate(&c).seed(42).run().unwrap();
        assert_eq!(
            outcome.metadata.backend == ResolvedBackend::Decomposed,
            n >= MIN_DECOMPOSITION_QUBITS
        );
        outcome.probabilities.unwrap().to_vec()
    };
    for n in [7, 12] {
        let probs = probs_at(n);
        for (index, &p) in probs.iter().enumerate() {
            let want = if index == 1 { 1.0 } else { 0.0 };
            assert!((p - want).abs() < 1e-10, "{n} qubits, index {index}: {p}");
        }
    }
}

#[test]
fn test_measurement_normalization_statevector() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-10,
        "statevector post-measurement probs sum to {sum}, expected 1.0"
    );
}

#[test]
fn test_measurement_normalization_mps() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Mps { max_bond_dim: 64 },
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-10,
        "MPS post-measurement probs sum to {sum}, expected 1.0"
    );
}

#[test]
fn test_measurement_normalization_sparse() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Sparse,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-10,
        "sparse post-measurement probs sum to {sum}, expected 1.0"
    );
}

#[test]
fn test_conditional_gate_execution() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[1] c;
        x q[0];
        c[0] = measure q[0];
        if (c[0]) x q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    // q[0] measured as 1, so if-gate fires, q[1] flipped to |1⟩
    // Final state: |11⟩ = index 3
    let probs = result.probabilities.unwrap().to_vec();
    assert!(
        probs[3] > 0.99,
        "conditional gate should flip q[1]: probs={probs:?}"
    );
    assert!(result.classical_bits[0]);
}

fn make_bell_with_measure() -> Circuit {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    crate::circuit::openqasm::parse(qasm).unwrap()
}

#[test]
fn test_shots_deterministic() {
    let circuit = make_bell_with_measure();
    let a = run_shots(&circuit, 10, 42).unwrap();
    let b = run_shots(&circuit, 10, 42).unwrap();
    assert_eq!(a.shots, b.shots);
}

#[test]
fn test_shots_distribution_convergence() {
    let circuit = make_bell_with_measure();
    let result = run_shots(&circuit, 10000, 42).unwrap();
    let counts = result.counts();
    let n_00 = counts.get(&vec![0u64]).copied().unwrap_or(0);
    let n_11 = counts.get(&vec![3u64]).copied().unwrap_or(0);
    let n_01 = counts.get(&vec![2u64]).copied().unwrap_or(0);
    let n_10 = counts.get(&vec![1u64]).copied().unwrap_or(0);
    assert!(
        (4500..=5500).contains(&n_00),
        "|00> count {n_00} outside [4500, 5500]"
    );
    assert!(
        (4500..=5500).contains(&n_11),
        "|11> count {n_11} outside [4500, 5500]"
    );
    assert_eq!(n_01, 0, "|01> should never appear in Bell state");
    assert_eq!(n_10, 0, "|10> should never appear in Bell state");
}

#[test]
fn test_shots_single_valid_outcome() {
    let circuit = make_bell_with_measure();
    let shots_result = run_shots(&circuit, 1, 42).unwrap();
    let shot = &shots_result.shots[0];
    assert_eq!(shot[0], shot[1], "Bell state: both bits must agree");
}

#[test]
fn test_shots_all_zero() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[3] q;
        bit[3] c;
        c[0] = measure q[0];
        c[1] = measure q[1];
        c[2] = measure q[2];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_shots(&circuit, 100, 42).unwrap();
    for (i, shot) in result.shots.iter().enumerate() {
        assert!(
            shot.iter().all(|&b| !b),
            "shot {i} should be all-zero: {shot:?}"
        );
    }
}

#[test]
fn test_shots_mid_circuit_measurement() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        x q[0];
        c[0] = measure q[0];
        if (c[0]) x q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_shots(&circuit, 100, 42).unwrap();
    for (i, shot) in result.shots.iter().enumerate() {
        assert!(shot[0], "shot {i}: q[0] should always be 1");
        assert!(shot[1], "shot {i}: q[1] should always be 1 (conditional)");
    }
}

#[test]
fn test_shots_counts_sum() {
    let circuit = make_bell_with_measure();
    let result = run_shots(&circuit, 500, 42).unwrap();
    let counts = result.counts();
    let total: u64 = counts.values().sum();
    assert_eq!(total, 500);
}

#[test]
fn test_run_counts_factored_stabilizer() {
    let circuit = make_bell_with_measure();
    let counts = run_counts_with(
        BackendKind::FactoredStabilizer,
        &circuit,
        128,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let total: u64 = counts.values().sum();
    let bell_total = counts.get(&vec![0u64]).copied().unwrap_or(0)
        + counts.get(&vec![3u64]).copied().unwrap_or(0);

    assert_eq!(total, 128);
    assert_eq!(bell_total, 128);
}

#[test]
fn test_compiled_counts_follow_the_measurement_map() {
    let mut circuit = Circuit::new(3, 4);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_measure(0, 3);
    circuit.add_measure(1, 0);
    circuit.add_measure(2, 1);
    let allowed = [vec![0b1000u64], vec![0b1010u64]];

    for kind in [BackendKind::Auto, BackendKind::Stabilizer] {
        let (counts, _) = run_counts_with(
            kind.clone(),
            &circuit,
            256,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        assert_eq!(counts.values().sum::<u64>(), 256);
        for key in counts.keys() {
            assert!(allowed.contains(key), "{kind:?}: unexpected key {key:?}");
        }
        let shot_counts = run_shots_with(
            kind.clone(),
            &circuit,
            256,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap()
        .counts();
        let mut got: Vec<_> = counts.keys().collect();
        let mut want: Vec<_> = shot_counts.keys().collect();
        got.sort();
        want.sort();
        assert_eq!(got, want, "{kind:?}: counts and shots disagree on outcomes");
    }

    let mut overwrite = Circuit::new(2, 1);
    overwrite.add_gate(Gate::X, &[1]);
    overwrite.add_measure(0, 0);
    overwrite.add_measure(1, 0);
    let (counts, _) = run_counts_with(
        BackendKind::Stabilizer,
        &overwrite,
        64,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(
        counts.get(&vec![1u64]),
        Some(&64),
        "last write wins: {counts:?}"
    );
}

fn assert_unit_norm(state: &[num_complex::Complex64], label: &str) {
    let norm: f64 = state.iter().map(|a| a.norm_sqr()).sum();
    assert!(
        (norm - 1.0).abs() < 1e-10,
        "{label}: norm = {norm}, expected 1.0"
    );
}

#[test]
fn test_export_norm_statevector_bell() {
    let circuit = make_clifford_circuit();
    let mut backend = StatevectorBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "statevector/bell");
}

#[test]
fn test_export_norm_statevector_parametric() {
    let circuit = crate::circuits::hardware_efficient_ansatz(6, 3, 42);
    let mut backend = StatevectorBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "statevector/hea_6q");
}

#[test]
fn test_export_norm_stabilizer() {
    let circuit = make_clifford_circuit();
    let mut backend = StabilizerBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "stabilizer");
}

#[test]
fn test_export_norm_sparse() {
    let circuit = make_general_circuit();
    let mut backend = SparseBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "sparse");
}

#[test]
fn test_export_norm_mps() {
    let circuit = make_general_circuit();
    let mut backend = MpsBackend::new(64, 42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "mps");
}

#[test]
fn test_export_norm_product_state() {
    let circuit = make_product_circuit();
    let mut backend = ProductStateBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "productstate");
}

#[test]
fn test_export_norm_tensor_network() {
    let circuit = make_general_circuit();
    let mut backend = TensorNetworkBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "tensornetwork");
}

#[test]
fn test_export_norm_after_measurement() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[3] q;
        bit[1] c;
        h q[0];
        cx q[0], q[1];
        h q[2];
        c[0] = measure q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    for backend_kind in [
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
    ] {
        let label = format!("{backend_kind:?}/post-measure");
        let mut backend = resolve_backend(
            &backend_kind,
            &circuit,
            false,
            &ResolvedLimits::process_default(),
        )
        .build(42, &ResolvedLimits::process_default());
        run_on(backend.as_mut(), &circuit).unwrap();
        let state = backend.export_statevector().unwrap();
        assert_unit_norm(&state, &label);
    }
}

#[test]
fn test_export_norm_qft() {
    let circuit = crate::circuits::qft_circuit(8);
    for (kind, label) in [
        (BackendKind::Statevector, "statevector/qft8"),
        (BackendKind::Sparse, "sparse/qft8"),
        (BackendKind::Mps { max_bond_dim: 128 }, "mps/qft8"),
        (BackendKind::TensorNetwork, "tn/qft8"),
    ] {
        let mut backend =
            resolve_backend(&kind, &circuit, false, &ResolvedLimits::process_default())
                .build(42, &ResolvedLimits::process_default());
        run_on(backend.as_mut(), &circuit).unwrap();
        let state = backend.export_statevector().unwrap();
        assert_unit_norm(&state, label);
    }
}

// `make_general_circuit` entangles `{0, 1}` and leaves qubit 2 alone, so the
// export runs with two live sub-states rather than one.
#[test]
fn test_export_factored_tensors_multiple_blocks() {
    let circuit = make_general_circuit();
    let mut backend = crate::backend::factored::FactoredBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    let state = backend.export_statevector().unwrap();
    assert_unit_norm(&state, "factored multi-block export");

    let mut sv = StatevectorBackend::new(42);
    run_on(&mut sv, &circuit).unwrap();
    let expected = sv.export_statevector().unwrap();
    assert_eq!(state.len(), expected.len());
    for (i, (a, e)) in state.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).norm() < 1e-12,
            "factored export[{i}]: expected {e}, got {a}"
        );
    }
}

#[test]
fn test_shots_random_convergence() {
    let circuit = make_bell_with_measure();
    let result = run_shots(&circuit, 10000, rand::random()).unwrap();
    let counts = result.counts();
    let n_00 = counts.get(&vec![0u64]).copied().unwrap_or(0);
    let n_11 = counts.get(&vec![3u64]).copied().unwrap_or(0);
    let n_01 = counts.get(&vec![2u64]).copied().unwrap_or(0);
    let n_10 = counts.get(&vec![1u64]).copied().unwrap_or(0);
    // p=0.5, n=10000 → σ=50. Bounds at ±10σ: failure prob < 10^-23.
    assert!(
        (4500..=5500).contains(&n_00),
        "|00> count {n_00} outside [4500, 5500]"
    );
    assert!(
        (4500..=5500).contains(&n_11),
        "|11> count {n_11} outside [4500, 5500]"
    );
    assert_eq!(n_01, 0, "|01> should never appear in Bell state");
    assert_eq!(n_10, 0, "|10> should never appear in Bell state");
}

#[test]
fn test_has_terminal_measurements_only() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    assert!(c.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(circuit.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[1] c;
        c[0] = measure q[0];
        h q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        x q[0];
        c[0] = measure q[0];
        if (c[0]) x q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[1] q;
        bit[1] c;
        h q[0];
        c[0] = measure q[0];
        x q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());
}

#[test]
fn compiled_sampling_support_matches_the_separate_checks() {
    use crate::circuit::{ClassicalCondition, GuardedRegion, Instruction};
    let gate = |gate: Gate, q: usize| Instruction::Gate {
        gate,
        targets: smallvec![q],
    };
    let measure = |q: usize| Instruction::Measure {
        qubit: q,
        classical_bit: q,
    };
    let region = Instruction::Region(Box::new(GuardedRegion::new(
        ClassicalCondition::BitIsOne(0),
        vec![gate(Gate::H, 1)],
    )));
    let conditional = Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    };
    let cases = [
        vec![gate(Gate::H, 0), measure(0), measure(1)],
        vec![gate(Gate::H, 0)],
        vec![],
        vec![gate(Gate::T, 0), measure(0)],
        vec![measure(0), gate(Gate::H, 1), measure(1)],
        vec![
            Instruction::Reset { qubit: 1 },
            gate(Gate::H, 0),
            measure(0),
        ],
        vec![gate(Gate::H, 0), measure(0), conditional],
        vec![gate(Gate::H, 0), measure(0), region],
        vec![
            gate(Gate::H, 0),
            Instruction::Barrier {
                qubits: smallvec![0, 1],
            },
            measure(0),
            measure(1),
        ],
    ];
    for (i, instructions) in cases.into_iter().enumerate() {
        let mut c = Circuit::new(2, 2);
        c.instructions = instructions;
        let separate = c.is_clifford_only()
            && !c.has_resets()
            && c.has_terminal_measurements_only()
            && c.instructions
                .iter()
                .any(|inst| matches!(inst, Instruction::Measure { .. }));
        assert_eq!(
            supports_compiled_measurement_sampling(&c),
            separate,
            "case {i}"
        );
    }
}

#[test]
fn reset_keeps_terminal_sampling_only_on_uncoupled_qubits() {
    let mut leading = Circuit::new(70, 2);
    for q in 0..70 {
        leading.add_reset(q);
    }
    leading.add_gate(Gate::H, &[69]);
    leading.add_reset(69);
    leading.add_gate(Gate::H, &[0]);
    leading.add_gate(Gate::Cx, &[0, 68]);
    leading.add_reset(1);
    leading.add_measure(0, 0);
    leading.add_measure(68, 1);
    assert!(leading.has_terminal_measurements_only());
    assert!(leading.has_terminal_measurements_under_reset_channel());

    let mut coupled = Circuit::new(70, 2);
    coupled.add_gate(Gate::H, &[0]);
    coupled.add_gate(Gate::Cx, &[0, 68]);
    coupled.add_reset(68);
    coupled.add_measure(0, 0);
    coupled.add_measure(68, 1);
    assert!(!coupled.has_terminal_measurements_only());
    assert!(coupled.has_terminal_measurements_under_reset_channel());

    let mut late = coupled.clone();
    late.instructions.remove(2);
    late.instructions.insert(0, Instruction::Reset { qubit: 5 });
    late.instructions.insert(3, Instruction::Reset { qubit: 0 });
    assert!(!late.has_terminal_measurements_only());
}

#[test]
fn coupled_reset_shots_replay_per_shot_off_the_mixture() {
    let mut local = Circuit::new(3, 2);
    local.add_reset(0);
    local.add_reset(1);
    local.add_gate(Gate::H, &[2]);
    local.add_reset(2);
    local.add_gate(Gate::H, &[0]);
    local.add_gate(Gate::Cx, &[0, 1]);
    local.add_measure(0, 0);
    local.add_measure(1, 1);

    let mut coupled = Circuit::new(3, 2);
    coupled.add_gate(Gate::H, &[0]);
    coupled.add_gate(Gate::Cx, &[0, 1]);
    coupled.add_reset(0);
    coupled.add_gate(Gate::Cx, &[1, 0]);
    coupled.add_measure(0, 0);
    coupled.add_measure(1, 1);

    let terminal = |kind: &BackendKind, circuit: &Circuit| {
        !matches!(
            prepare_shot_source(kind, circuit, 64, 42, &ResolvedLimits::process_default()).unwrap(),
            ShotSource::PerShot
        )
    };
    for kind in [
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 16 },
        BackendKind::Sparse,
        BackendKind::Factored,
        BackendKind::TensorNetwork,
    ] {
        assert!(terminal(&kind, &local), "{kind:?}: local resets");
        assert!(!terminal(&kind, &coupled), "{kind:?}: coupled reset");
    }
    assert!(matches!(
        prepare_shot_source(
            &BackendKind::Statevector,
            &local,
            64,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap(),
        ShotSource::TerminalStatevector { .. }
    ));
    assert!(terminal(&BackendKind::DensityMatrix, &coupled));
}

#[test]
fn test_measurement_map() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[3] q;
        bit[3] c;
        c[2] = measure q[0];
        c[0] = measure q[2];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let map = circuit.measurement_map();
    assert_eq!(map, vec![(0, 2), (2, 0), (1, 1)]);
}

#[test]
fn test_fast_path_deterministic_x() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[1] q;
        bit[1] c;
        x q[0];
        c[0] = measure q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(circuit.has_terminal_measurements_only());
    let result = run_shots(&circuit, 100, 42).unwrap();
    for (i, shot) in result.shots.iter().enumerate() {
        assert!(shot[0], "shot {i}: X|0> should always measure 1");
    }
}

#[test]
fn test_fast_path_preserves_classical_bit_index() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[1] q;
        bit[3] c;
        x q[0];
        c[2] = measure q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_shots(&circuit, 16, 42).unwrap();
    assert_eq!(result.num_classical_bits, 3);
    for shot in &result.shots {
        assert_eq!(shot, &vec![false, false, true]);
    }
}

#[test]
fn test_terminal_statevector_sampling_matches_probability_path() {
    let mut c = Circuit::new(5, 5);
    for q in 0..5 {
        c.add_gate(Gate::Ry(0.17 + q as f64 * 0.11), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Rz(0.41), &[3]);
    c.add_gate(Gate::Rx(0.23), &[4]);
    c.add_measure(3, 1);
    c.add_measure(0, 4);

    let stripped = c.without_measurements();
    let reference = run_with_internal(
        BackendKind::Statevector,
        &stripped,
        42,
        SimOptions::default(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = reference.probabilities.unwrap();
    let expected = shots::sample_shots(&probs, &c.measurement_map(), c.num_classical_bits, 256, 42);

    let actual = run_shots_with(
        BackendKind::Statevector,
        &c,
        256,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(actual.shots, expected);
}

#[test]
fn test_terminal_statevector_counts_match_probability_path_all_measured() {
    let mut c = Circuit::new(4, 4);
    c.add_gate(Gate::Ry(0.31), &[0]);
    c.add_gate(Gate::Ry(0.47), &[1]);
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::Rx(0.19), &[3]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_measure(2, 2);
    c.add_measure(3, 3);

    let stripped = c.without_measurements();
    let reference = run_with_internal(
        BackendKind::Statevector,
        &stripped,
        7,
        SimOptions::default(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = reference.probabilities.unwrap();
    let expected_shots =
        shots::sample_shots(&probs, &c.measurement_map(), c.num_classical_bits, 512, 7);
    let expected = ShotsResult::from_shots(expected_shots, c.num_classical_bits).counts();

    let actual = run_counts_with(
        BackendKind::Statevector,
        &c,
        512,
        7,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(actual, expected);
}

#[test]
fn test_terminal_statevector_duplicate_classical_bit_uses_last_measurement() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_measure(1, 0);

    let shots = run_shots_with(
        BackendKind::Statevector,
        &c,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    for shot in &shots.shots {
        assert_eq!(shot, &vec![false]);
    }

    let counts = run_counts_with(
        BackendKind::Statevector,
        &c,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(counts.get(&vec![0]), Some(&16));
}

#[test]
fn test_terminal_statevector_counts_wide_classical_register() {
    let mut c = Circuit::new(2, 72);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 70);

    let counts = run_counts_with(
        BackendKind::Statevector,
        &c,
        10,
        11,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let mut expected = vec![0u64; 2];
    expected[1] = 1u64 << 6;
    assert_eq!(counts.get(&expected), Some(&10));
}

#[test]
fn test_terminal_statevector_subset_counts_sum_to_shots() {
    let mut c = Circuit::new(5, 5);
    for q in 0..5 {
        c.add_gate(Gate::Ry(0.21 + q as f64 * 0.07), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[3, 4]);
    c.add_measure(1, 4);
    c.add_measure(4, 0);

    let counts = run_counts_with(
        BackendKind::Statevector,
        &c,
        1024,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(counts.values().sum::<u64>(), 1024);
    assert!(counts.keys().all(|key| key[0] & !0b1_0001 == 0));
}

#[test]
fn test_fast_path_no_measurements() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    let result = run_shots(&c, 50, 42).unwrap();
    for shot in &result.shots {
        assert_eq!(shot.len(), 2);
        assert!(!shot[0] && !shot[1], "no measurements → all-false");
    }
}

#[test]
fn test_branched_shots_keep_the_measured_correlation() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        x q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());

    let result = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        200,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!(result.shots.iter().all(|shot| shot[0] != shot[1]));
    assert!(result.shots.iter().any(|shot| shot[0]));
    assert!(result.shots.iter().any(|shot| !shot[0]));
}

// The fixture takes the temporal-prefix shot branch with a decomposition, and
// each of its blocks routes through its own Clifford prefix. Every shot carries
// the bits and metadata of a separate run on its seed.
#[test]
fn temporal_prefix_block_shots_match_seeded_runs() {
    let kind = BackendKind::Auto;
    for block_size in [6usize, 8] {
        let circuit = crate::circuits::clifford_prefix_measured_blocks(2, block_size, 4, 7);
        assert!(has_temporal_clifford_opportunity(
            &kind,
            &circuit,
            &ResolvedLimits::process_default()
        ));
        let (Some((components, _)), _) = analyze_independence(&circuit) else {
            panic!("{block_size}: the blocks must decompose");
        };
        for (sub, _, _) in circuit.partition_subcircuits(&components) {
            assert!(matches!(
                plan_probability_route(&kind, &sub, &ResolvedLimits::process_default()),
                ProbabilityRoute::TemporalClifford { .. }
            ));
        }

        let shots = 40;
        let result = run_shots_with(
            kind.clone(),
            &circuit,
            shots,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        let mut metadata = None;
        for i in 0..shots {
            let single = run_with_internal(
                kind.clone(),
                &circuit,
                mix_seed(42, i),
                SimOptions::classical_only(),
                &ResolvedLimits::process_default(),
            )
            .unwrap();
            assert_eq!(result.shots[i], single.classical_bits, "shot {i}");
            metadata
                .get_or_insert_with(|| single.metadata.clone())
                .weaken_with(&single.metadata);
        }
        let mut expected = metadata.unwrap();
        expected.shots = Some(shots);
        expected.reason = RouteRule::PerShot;
        assert_eq!(
            simulate(&circuit).plan(Query::Shots(shots)).unwrap().rule,
            result.metadata.reason
        );
        assert_eq!(format!("{:?}", result.metadata), format!("{expected:?}"));
    }
}

// Noiseless mid-circuit shots on the statevector branch on outcomes. At 12
// qubits the two sides of a split run on separate workers and at 16 the walk
// stays serial; the suffix carries a condition and a reset. Auto and the
// explicit kind take the same walk, and the mid-circuit bit follows the
// prefix's Born probability.
#[test]
fn branched_shots_match_across_auto_and_the_explicit_statevector() {
    for (n, shots) in [(12usize, 2_000usize), (16, 64)] {
        let mut prefix = Circuit::new(n, n + 1);
        for layer in 0..2 {
            for q in 0..n {
                prefix.add_gate(Gate::Ry(0.31 + 0.07 * (q + layer) as f64), &[q]);
                prefix.add_gate(Gate::Rz(0.53 + 0.05 * q as f64), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                prefix.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        let p_mid = {
            let mut sv = StatevectorBackend::new(0);
            sv.init(n, 0).unwrap();
            sv.apply_instructions(&prefix.instructions).unwrap();
            sv.qubit_probability(0).unwrap()
        };

        let mut circuit = prefix;
        circuit.add_measure(0, n);
        circuit.instructions.push(Instruction::Conditional {
            condition: crate::circuit::ClassicalCondition::BitIsOne(n),
            gate: Gate::X,
            targets: smallvec![1],
        });
        circuit.add_reset(2);
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.29 + 0.13 * q as f64), &[q]);
        }
        for q in 0..n {
            circuit.add_measure(q, q);
        }

        let auto = run_shots_with(
            BackendKind::Auto,
            &circuit,
            shots,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        let explicit = run_shots_with(
            BackendKind::Statevector,
            &circuit,
            shots,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        assert_eq!(auto.metadata.backend, ResolvedBackend::Statevector);
        assert_eq!(auto.shots, explicit.shots, "{n}q");
        if shots >= 1_000 {
            let mid = auto.shots.iter().filter(|shot| shot[n]).count() as f64 / shots as f64;
            let sigma = (p_mid * (1.0 - p_mid) / shots as f64).sqrt();
            assert!(
                (mid - p_mid).abs() < 5.0 * sigma,
                "{n}q: {mid} against {p_mid}"
            );
        }
    }
}

// With shot `i` on `seed + i`, shot `i + 1` of a run seeded 42 was shot `i` of a
// run seeded 43, so averaging over consecutive seeds pooled near-copies.
#[test]
fn adjacent_run_seeds_draw_unrelated_shots() {
    let num_shots = 1000;
    let seeds: std::collections::HashSet<u64> = (0..num_shots)
        .flat_map(|i| [mix_seed(42, i), mix_seed(43, i)])
        .collect();
    assert_eq!(seeds.len(), 2 * num_shots, "shot seeds collide across runs");

    let n = 8;
    let mut circuit = Circuit::new(n, n + 1);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_measure(0, n);
    circuit.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(n),
        gate: Gate::X,
        targets: smallvec![1],
    });
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    assert!(!circuit.has_terminal_measurements_only());

    let shots = 200;
    let a = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        shots,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let b = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        shots,
        43,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    for shift in 1..=4 {
        let aligned = (0..shots - shift)
            .filter(|&i| a.shots[i + shift] == b.shots[i] || a.shots[i] == b.shots[i + shift])
            .count();
        assert!(
            aligned < shots / 10,
            "runs seeded 42 and 43 agree at {aligned} positions under shift {shift}"
        );
    }
}

#[test]
fn test_shots_decomposed_cached() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[8] q;
        bit[8] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        x q[1];
        c[1] = measure q[1];
        h q[4];
        cx q[4], q[5];
        c[4] = measure q[4];
        x q[5];
        c[5] = measure q[5];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());
    let comps = circuit.independent_subsystems();
    assert!(comps.len() > 1, "circuit should decompose");

    let result = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        10,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 10);
    for shot in &result.shots {
        assert_eq!(shot.len(), 8);
    }
}

#[test]
fn test_shots_temporal_clifford_fallback() {
    let mut c = Circuit::new(4, 4);
    for i in 0..4 {
        c.add_gate(Gate::H, &[i]);
    }
    for i in 0..3 {
        c.add_gate(Gate::Cx, &[i, i + 1]);
    }
    c.add_gate(Gate::T, &[0]);
    c.add_measure(0, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_measure(1, 1);

    let result = run_shots_with(
        BackendKind::Auto,
        &c,
        10,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 10);
    for shot in &result.shots {
        assert_eq!(shot.len(), 4);
    }
}

fn wide_terminal_block_circuit(n: usize, strided: bool) -> Circuit {
    let mut circuit = crate::circuits::disjoint_block_layers_circuit(n, 10, 3, 42);
    if strided {
        for inst in &mut circuit.instructions {
            if let Instruction::Gate { targets, .. } = inst {
                for target in targets {
                    *target = *target / 10 + (*target % 10) * (n / 10);
                }
            }
        }
    }
    circuit.num_classical_bits = n + 3;
    for q in (0..n).rev() {
        circuit.add_measure(q, n - q);
    }
    circuit.add_measure(0, n);
    circuit
}

#[test]
fn wide_terminal_blocks_preserve_replayed_shots_and_counts() {
    let limits = ResolvedLimits::process_default();
    for n in [70, 100, 200] {
        for strided in [false, true] {
            let circuit = wide_terminal_block_circuit(n, strided);
            for seed in [42, 43] {
                let expected: Vec<Vec<bool>> = (0..32)
                    .map(|shot| {
                        run_with_internal(
                            BackendKind::Auto,
                            &circuit,
                            mix_seed(seed, shot),
                            SimOptions::classical_only(),
                            &limits,
                        )
                        .unwrap()
                        .classical_bits
                    })
                    .collect();
                let actual =
                    run_shots_with(BackendKind::Auto, &circuit, 32, seed, &limits).unwrap();
                assert_eq!(actual.shots, expected, "{n}q, strided={strided}");
                assert_eq!(actual.metadata.backend, ResolvedBackend::Decomposed);
                assert_eq!(actual.metadata.reason, RouteRule::PerShot);
                assert_eq!(actual.metadata.blocks.len(), n / 10);
                let (counts, metadata) =
                    run_counts_with(BackendKind::Auto, &circuit, 32, seed, &limits).unwrap();
                assert_eq!(counts, actual.counts());
                assert_eq!(metadata.backend, actual.metadata.backend);
                assert!(actual.shots.iter().all(|shot| !shot[0] && !shot[n + 1]));
            }
        }
    }
}

#[test]
fn wide_terminal_blocks_accept_empty_and_single_shots() {
    let circuit = wide_terminal_block_circuit(70, true);
    let limits = ResolvedLimits::process_default();
    for count in [0, 1] {
        let shots = run_shots_with(BackendKind::Auto, &circuit, count, 42, &limits).unwrap();
        assert_eq!(shots.shots.len(), count);
        let (counts, _) = run_counts_with(BackendKind::Auto, &circuit, count, 42, &limits).unwrap();
        assert_eq!(counts.values().sum::<u64>(), count as u64);
    }
}

#[test]
fn wide_terminal_blocks_allow_unmeasured_components() {
    let mut circuit = wide_terminal_block_circuit(70, false);
    circuit
        .instructions
        .retain(|inst| !matches!(inst, Instruction::Measure { qubit, .. } if *qubit >= 60));
    let limits = ResolvedLimits::process_default();
    let actual = run_shots_with(BackendKind::Auto, &circuit, 16, 42, &limits).unwrap();
    for (shot, bits) in actual.shots.iter().enumerate() {
        let expected = run_with_internal(
            BackendKind::Auto,
            &circuit,
            mix_seed(42, shot),
            SimOptions::classical_only(),
            &limits,
        )
        .unwrap();
        assert_eq!(*bits, expected.classical_bits);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn wide_terminal_blocks_preserve_replay_above_the_parallel_floor() {
    crate::ThreadPool::with_threads(1).unwrap().install(|| {
        let mut circuit = crate::circuits::disjoint_block_layers_circuit(80, 16, 3, 42);
        circuit.num_classical_bits = 80;
        for q in (0..80).rev() {
            circuit.add_measure(q, q);
        }
        let limits = ResolvedLimits::process_default();
        let actual = run_shots_with(BackendKind::Auto, &circuit, 4, 42, &limits).unwrap();
        for (shot, bits) in actual.shots.iter().enumerate() {
            let expected = run_with_internal(
                BackendKind::Auto,
                &circuit,
                mix_seed(42, shot),
                SimOptions::classical_only(),
                &limits,
            )
            .unwrap();
            assert_eq!(*bits, expected.classical_bits);
        }
    });
}

#[cfg(feature = "parallel")]
#[test]
fn wide_terminal_blocks_preserve_shots_across_thread_counts() {
    let circuit = wide_terminal_block_circuit(100, true);
    let run = |threads| {
        crate::ThreadPool::with_threads(threads)
            .unwrap()
            .install(|| {
                run_shots_with(
                    BackendKind::Auto,
                    &circuit,
                    257,
                    42,
                    &ResolvedLimits::process_default(),
                )
                .unwrap()
            })
    };
    assert_eq!(run(1).shots, run(4).shots);
}

#[test]
fn test_stabilizer_rank_dispatch() {
    let circuit = make_general_circuit();
    let result = run_with(
        BackendKind::StabilizerRank,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    assert_eq!(probs.len(), 8);
    let total: f64 = probs.iter().sum();
    assert!((total - 1.0).abs() < 1e-10);

    let sv_result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (i, (sr, sv)) in probs.iter().zip(sv_probs.iter()).enumerate() {
        assert!(
            (sr - sv).abs() < 1e-10,
            "prob[{i}]: stab_rank={sr}, statevector={sv}"
        );
    }
}

// The grid spellings of T count as T and the rank engine answers them the way
// it answers `T`; an angle off the grid is not Clifford+T at all.
#[test]
fn rz_quarter_pi_spelling_routes_like_t() {
    use std::f64::consts::FRAC_PI_4;
    let mut named = Circuit::new(16, 0);
    named.add_gate(Gate::H, &[0]);
    for i in 0..15 {
        named.add_gate(Gate::Cx, &[i, i + 1]);
    }
    let spell = |gate: Gate| {
        let mut c = named.clone();
        c.add_gate(gate, &[1]);
        c
    };
    let reference = run_with(
        BackendKind::Statevector,
        &spell(Gate::T),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_probs = reference.probabilities.unwrap().to_vec();

    for circuit in [
        spell(Gate::T),
        spell(Gate::Rz(FRAC_PI_4)),
        spell(Gate::P(FRAC_PI_4)),
        spell(Gate::Rz(FRAC_PI_4 + std::f64::consts::TAU)),
    ] {
        assert!(circuit.is_clifford_plus_t());
        assert!(circuit.has_t_gates());
        assert_eq!(circuit.t_count(), 1);
        let rank = run_with(
            BackendKind::StabilizerRank,
            &circuit,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        assert_eq!(rank.metadata.backend, ResolvedBackend::StabilizerRank);
        let probs = rank.probabilities.unwrap().to_vec();
        for (i, (a, s)) in probs.iter().zip(&sv_probs).enumerate() {
            assert!(
                (a - s).abs() < 1e-10,
                "prob[{i}]: stab_rank={a}, statevector={s}"
            );
        }
    }

    let off_grid = spell(Gate::Rz(0.3));
    assert!(!off_grid.is_clifford_plus_t());
    assert!(!off_grid.has_t_gates());
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &off_grid,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Direct { .. }
    ));
}

#[test]
fn test_stabilizer_rank_rejects_no_t() {
    let circuit = make_clifford_circuit();
    let result = run_with(
        BackendKind::StabilizerRank,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    );
    assert!(result.is_err());
}

#[test]
fn test_auto_clifford_plus_t_probabilities() {
    let circuit = make_general_circuit();
    assert!(circuit.is_clifford_plus_t());
    assert!(circuit.has_t_gates());

    let auto_result = run_with(
        BackendKind::Auto,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (i, (a, s)) in auto_probs.iter().zip(sv_probs.iter()).enumerate() {
        assert!(
            (a - s).abs() < 1e-10,
            "prob[{i}]: auto={a}, statevector={s}"
        );
    }
}

#[test]
fn test_auto_clifford_plus_t_shots() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);

    let result = run_shots_with(
        BackendKind::Auto,
        &c,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 100);
    for shot in &result.shots {
        assert_eq!(shot.len(), 2);
    }
}

#[test]
fn test_decomposed_mixed_clifford_and_t() {
    // Two independent subsystems: q0-q1 (Clifford+T), q2-q3 (Clifford-only)
    // Under decomposition, q2-q3 should route to Stabilizer, q0-q1 to StabilizerRank
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);

    let subs = c.independent_subsystems();
    assert_eq!(subs.len(), 2);

    let auto_result = run_with(
        BackendKind::Auto,
        &c,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_result = run_with(
        BackendKind::Statevector,
        &c,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (i, (a, s)) in auto_probs.iter().zip(sv_probs.iter()).enumerate() {
        assert!(
            (a - s).abs() < 1e-10,
            "prob[{i}]: auto={a}, statevector={s}"
        );
    }
}

#[test]
fn test_run_shots_with_noise_clifford_uses_compiled() {
    let n = 10;
    let mut circuit = crate::circuits::ghz_circuit(n);
    circuit.measure_all();
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let result = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &noise,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 100);
    assert!(result.shots[0].len() == n);
}

#[test]
fn test_run_shots_with_noise_statevector_brute() {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let result = run_shots_with_noise(
        BackendKind::Statevector,
        &circuit,
        &noise,
        50,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 50);
    assert_eq!(result.shots[0].len(), 3);
}

#[test]
fn test_run_shots_with_noise_auto_non_clifford() {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.001);
    let result = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &noise,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 100);
}

#[cfg(feature = "gpu")]
#[test]
fn test_run_shots_with_stabilizer_gpu_falls_back_for_reset_circuits() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_reset(0);
    circuit.add_measure(0, 0);

    let cpu = run_shots_with(
        BackendKind::Stabilizer,
        &circuit,
        8,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_shots_with(
        BackendKind::StabilizerGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        },
        &circuit,
        8,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    assert_eq!(gpu.shots, cpu.shots);
}

#[cfg(feature = "gpu")]
#[test]
fn test_run_shots_with_stabilizer_gpu_falls_back_for_conditionals() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: crate::circuit::smallvec![1],
    });
    circuit.add_measure(1, 1);

    let cpu = run_shots_with(
        BackendKind::Stabilizer,
        &circuit,
        256,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_shots_with(
        BackendKind::StabilizerGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        },
        &circuit,
        256,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    assert_eq!(gpu.shots, cpu.shots);
}

#[cfg(feature = "gpu")]
#[test]
fn test_run_shots_with_noise_stabilizer_gpu_matches_stabilizer() {
    let n = 8;
    let mut circuit = crate::circuits::ghz_circuit(n);
    circuit.measure_all();
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);

    let cpu = run_shots_with_noise(
        BackendKind::Stabilizer,
        &circuit,
        &noise,
        128,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_shots_with_noise(
        BackendKind::StabilizerGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        },
        &circuit,
        &noise,
        128,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    assert_eq!(gpu.shots, cpu.shots);
}

#[test]
fn test_run_marginals_bell_pair() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let m = run_marginals(&c, 42).unwrap();
    assert_eq!(m.len(), 2);
    assert!((m[0].0 - 0.5).abs() < 1e-10);
    assert!((m[0].1 - 0.5).abs() < 1e-10);
    assert!((m[1].0 - 0.5).abs() < 1e-10);
    assert!((m[1].1 - 0.5).abs() < 1e-10);
}

#[test]
fn test_run_marginals_x_gate() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    let m = run_marginals(&c, 42).unwrap();
    assert!((m[0].0 - 0.0).abs() < 1e-10);
    assert!((m[0].1 - 1.0).abs() < 1e-10);
    assert!((m[1].0 - 1.0).abs() < 1e-10);
    assert!((m[1].1 - 0.0).abs() < 1e-10);
}

#[test]
fn test_run_handles_backend_probability_failures() {
    let circuit = Circuit::new(1, 0);

    let mut unsupported = ProbabilityFailureBackend::new(ProbabilityFailure::Unsupported);
    let result = run_on(&mut unsupported, &circuit).unwrap();
    assert!(result.classical_bits.is_empty());
    assert!(result.probabilities.is_none());

    let mut invalid = ProbabilityFailureBackend::new(ProbabilityFailure::Invalid);
    let err = run_on(&mut invalid, &circuit).unwrap_err();

    assert!(matches!(err, PrismError::InvalidParameter { .. }));
}

#[test]
fn test_run_marginals_rejects_missing_probability_output() {
    let circuit = Circuit::new(65, 0);
    let run_result = simulate(&circuit)
        .backend(BackendKind::FactoredStabilizer)
        .seed(42)
        .run()
        .unwrap();
    assert!(run_result.probabilities.is_none());

    let err = simulate(&circuit)
        .backend(BackendKind::FactoredStabilizer)
        .seed(42)
        .marginals()
        .unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));
}

#[test]
fn test_run_marginals_clifford_t_spd_path() {
    let c = crate::circuits::clifford_t_circuit(14, 10, 0.1, 42);
    let m_spd = run_marginals(&c, 42).unwrap();
    assert_eq!(m_spd.len(), 14);
    for (p0, p1) in &m_spd {
        assert!(*p0 >= 0.0 && *p0 <= 1.0);
        assert!((p0 + p1 - 1.0).abs() < 1e-10);
    }

    let m_sv = run_marginals_with(
        BackendKind::Statevector,
        &c,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    for i in 0..14 {
        assert!(
            (m_spd[i].0 - m_sv[i].0).abs() < 1e-6,
            "qubit {i}: SPD p0={} vs SV p0={}",
            m_spd[i].0,
            m_sv[i].0
        );
    }
}

#[test]
fn auto_marginals_route_clifford_t_by_the_spd_budget() {
    let mut fits_spd = Circuit::new(22, 0);
    for q in 0..22 {
        fits_spd.add_gate(Gate::H, &[q]);
        fits_spd.add_gate(Gate::T, &[q]);
    }
    for q in 0..21 {
        fits_spd.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for i in 0..21 {
        let q = (7 * i + 3) % 22;
        fits_spd.add_gate(Gate::T, &[q]);
        fits_spd.add_gate(Gate::Cx, &[q, (q + 11) % 22]);
    }
    for (circuit, spd) in [
        (fits_spd, true),
        (crate::circuits::clifford_t_circuit(12, 12, 0.3, 42), false),
        (crate::circuits::clifford_t_circuit(12, 12, 0.5, 42), false),
    ] {
        let auto = simulate(&circuit).seed(42).marginals().unwrap();
        assert_eq!(
            auto.metadata.backend == ResolvedBackend::DeterministicPauli,
            spd,
            "{:?}",
            auto.metadata.backend
        );
        let sv = run_marginals_with(
            BackendKind::Statevector,
            &circuit,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        for (q, (a, s)) in auto.marginals.iter().zip(&sv).enumerate() {
            assert!((a.0 - s.0).abs() < 1e-10, "qubit {q}: {} vs {}", a.0, s.0);
        }
    }
}

// ---- Dispatch validation ----

#[test]
fn test_simulate_builder_run_matches_run() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.31), &[2]);

    let expected = run(&c, 42).unwrap();
    let actual = simulate(&c).seed(42).run().unwrap();

    assert_eq!(actual.classical_bits, expected.classical_bits);
    assert_eq!(
        actual.probabilities.unwrap().to_vec(),
        expected.probabilities.unwrap().to_vec()
    );
}

#[test]
fn test_simulate_builder_sample_counts_matches_run_counts() {
    let mut c = Circuit::new(4, 4);
    c.add_gate(Gate::Ry(0.25), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rx(0.17), &[2]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_measure(2, 2);
    c.add_measure(3, 3);

    let expected = run_counts(&c, 256, 42).unwrap();
    let actual = simulate(&c).seed(42).sample_counts(256).unwrap();

    assert_eq!(actual.num_classical_bits, c.num_classical_bits);
    assert_eq!(actual.counts, expected);
}

#[test]
fn test_simulate_builder_marginals_matches_run_marginals() {
    let c = crate::circuits::clifford_t_circuit(14, 10, 0.1, 42);
    let expected = run_marginals(&c, 42).unwrap();
    let actual = simulate(&c).seed(42).marginals().unwrap();

    assert_eq!(actual.marginals.len(), expected.len());
    for (a, b) in actual.marginals.iter().zip(expected.iter()) {
        assert!((a.0 - b.0).abs() < 1e-12);
        assert!((a.1 - b.1).abs() < 1e-12);
    }
}

#[test]
fn test_validate_factored_stabilizer_rejects_non_clifford() {
    let circuit = make_general_circuit();
    assert!(matches!(
        run_with(
            BackendKind::FactoredStabilizer,
            &circuit,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_stabilizer_rank_rejects_no_t_gates() {
    let circuit = make_clifford_circuit();
    assert!(matches!(
        run_with(
            BackendKind::StabilizerRank,
            &circuit,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_factored_stabilizer_accepts_clifford() {
    let circuit = make_clifford_circuit();
    let limits = ResolvedLimits::process_default();
    let got = run_with(BackendKind::FactoredStabilizer, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let sv = run_with(BackendKind::Statevector, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    crate::test_support::assert_probs_close(&got, &sv, 1e-10);
}

// ---- Pauli backend error paths ----

#[test]
fn test_pauli_backends_reject_mid_circuit_measurements() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        c[0] = measure q[0];
        cx q[0], q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();

    assert!(matches!(
        run_shots_with(
            BackendKind::StochasticPauli { num_samples: 100 },
            &circuit,
            10,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
    assert!(matches!(
        run_shots_with(
            BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 1e-3,
                    max_terms: 1000
                }
            },
            &circuit,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

// ---- Noisy simulation error paths ----

#[test]
fn test_pauli_backends_reject_generic_run() {
    let c = crate::circuits::clifford_t_circuit(4, 2, 0.1, 42);

    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::StochasticPauli { num_samples: 100 })
            .seed(42)
            .run()
            .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0
                }
            })
            .seed(42)
            .run()
            .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_pauli_backends_return_marginals_through_builder() {
    let c = crate::circuits::clifford_t_circuit(4, 2, 0.1, 42);

    let spp = simulate(&c)
        .backend(BackendKind::StochasticPauli { num_samples: 1_000 })
        .seed(42)
        .marginals()
        .unwrap();
    let spd = simulate(&c)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        })
        .seed(42)
        .marginals()
        .unwrap();

    assert_eq!(spp.marginals.len(), c.num_qubits);
    assert_eq!(spd.marginals.len(), c.num_qubits);
    assert!(
        spp.marginals
            .iter()
            .chain(spd.marginals.iter())
            .all(|(p0, p1)| *p0 >= 0.0 && *p0 <= 1.0 && (p0 + p1 - 1.0).abs() < 1e-10)
    );
}

// A controlled phase lowers to Z rotations, so the rejection case is a
// controlled Hadamard.
#[test]
fn test_pauli_marginals_reject_gates_outside_the_rotation_family() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::cu(Gate::H.matrix_2x2()), &[0, 1]);

    for err in pauli_marginal_errors(&c) {
        assert!(
            matches!(err, PrismError::BackendUnsupported { .. }),
            "{err:?}"
        );
    }

    let mut supported = Circuit::new(1, 0);
    supported.add_gate(Gate::H, &[0]);
    supported.add_gate(Gate::Rz(0.25), &[0]);
    supported.add_gate(Gate::Rx(0.25), &[0]);
    assert_eq!(
        simulate(&supported)
            .backend(BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0
                }
            })
            .seed(42)
            .marginals()
            .unwrap()
            .marginals
            .len(),
        1
    );
}

#[test]
fn test_pauli_marginals_reject_measurements_resets_and_conditionals() {
    let mut measured = Circuit::new(1, 1);
    measured.add_gate(Gate::H, &[0]);
    measured.add_gate(Gate::T, &[0]);
    measured.add_measure(0, 0);

    let mut reset = Circuit::new(1, 0);
    reset.add_gate(Gate::T, &[0]);
    reset.add_reset(0);

    let mut conditional = Circuit::new(2, 1);
    conditional.add_measure(0, 0);
    conditional.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::T,
        targets: smallvec![1],
    });

    for circuit in [&measured, &reset, &conditional] {
        for err in pauli_marginal_errors(circuit) {
            assert!(
                matches!(err, PrismError::IncompatibleBackend { .. }),
                "{err:?}"
            );
        }
    }
}

#[test]
fn test_noise_rejects_stabilizer_rank() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StabilizerRank,
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_noise_rejects_pauli_backends() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);

    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StochasticPauli { num_samples: 100 },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 1e-3,
                    max_terms: 1000
                }
            },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_noise_stabilizer_rejects_non_pauli_noise() {
    let circuit = make_clifford_circuit();
    let nm = noise::NoiseModel {
        after_gate: {
            let mut ag = vec![Vec::new(); circuit.instructions.len()];
            ag[0].push(noise::NoiseEvent {
                channel: noise::NoiseChannel::AmplitudeDamping { gamma: 0.1 },
                qubits: smallvec![0],
            });
            ag
        },
        readout: vec![None; circuit.num_classical_bits],
    };
    let err = run_shots_with_noise(
        BackendKind::Stabilizer,
        &circuit,
        &nm,
        10,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap_err();
    match err {
        crate::error::PrismError::IncompatibleBackend { reason, .. } => {
            assert!(reason.contains("Statevector"));
            assert!(reason.contains("Sparse"));
            assert!(reason.contains("Factored"));
        }
        other => panic!("expected IncompatibleBackend, got {other:?}"),
    }
}

#[test]
fn test_noise_auto_general_noise_avoids_stabilizer_dispatch() {
    let circuit = make_clifford_circuit();
    let nm = noise::NoiseModel::with_amplitude_damping(&circuit, 0.1);
    let result = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &nm,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
}

#[cfg(feature = "gpu")]
#[test]
fn test_noise_stabilizer_gpu_rejects_non_pauli_noise() {
    let circuit = make_clifford_circuit();
    let nm = noise::NoiseModel {
        after_gate: {
            let mut ag = vec![Vec::new(); circuit.instructions.len()];
            ag[0].push(noise::NoiseEvent {
                channel: noise::NoiseChannel::AmplitudeDamping { gamma: 0.1 },
                qubits: smallvec![0],
            });
            ag
        },
        readout: vec![None; circuit.num_classical_bits],
    };
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StabilizerGpu {
                context: crate::gpu::GpuContext::stub_for_tests(),
            },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_noise_stabilizer_rejects_non_clifford() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::Stabilizer,
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[cfg(feature = "gpu")]
#[test]
fn test_noise_stabilizer_gpu_rejects_non_clifford() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StabilizerGpu {
                context: crate::gpu::GpuContext::stub_for_tests(),
            },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

// ---- Backend smoke tests ----

fn assert_probs_match(kind: BackendKind, circuit: &Circuit, expected: &[f64], tol: f64) {
    let label = format!("{kind:?}");
    let result = run_with(kind, circuit, 42, &ResolvedLimits::process_default()).unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    assert_eq!(probs.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, b)) in probs.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < tol,
            "{label}: prob[{i}] = {a}, expected {b}"
        );
    }
}

#[test]
fn test_smoke_all_backends_clifford() {
    let circuit = make_clifford_circuit();
    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();

    for kind in [
        BackendKind::Stabilizer,
        BackendKind::FactoredStabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::TensorNetwork,
        BackendKind::Factored,
    ] {
        assert_probs_match(kind, &circuit, &sv_probs, 1e-8);
    }
}

#[test]
fn test_smoke_all_backends_general() {
    let circuit = make_general_circuit();
    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();

    for kind in [
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::TensorNetwork,
        BackendKind::Factored,
    ] {
        assert_probs_match(kind, &circuit, &sv_probs, 1e-8);
    }
}

#[test]
fn test_smoke_product_state() {
    let circuit = make_product_circuit();
    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();
    assert_probs_match(BackendKind::ProductState, &circuit, &sv_probs, 1e-8);
}

#[test]
fn test_smoke_stabilizer_rank() {
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_gate(Gate::T, &[2]);

    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();
    assert_probs_match(BackendKind::StabilizerRank, &circuit, &sv_probs, 1e-6);
}

// The prepared expectation terminals exist to skip dispatch and fusion per
// binding. A settle that declined everywhere would still pass every agreement
// test against `simulate`, so pin who answers.
#[test]
fn prepared_expectations_answer_from_the_held_backend() {
    let ansatz = crate::circuits::hardware_efficient_ansatz(12, 2, 42);
    let route = prepared_route(&BackendKind::Auto, &ansatz, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Held));
    assert!(matches!(route.observable, PreparedObservable::Grouped));

    let wide = crate::circuits::hardware_efficient_ansatz(TENSOR_ROUTE_MIN_QUBITS, 1, 42);
    let route = prepared_route(&BackendKind::Auto, &wide, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::TensorFirst));
    assert!(matches!(route.observable, PreparedObservable::Grouped));

    let kind = BackendKind::Mps { max_bond_dim: 64 };
    let route = prepared_route(&kind, &ansatz, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Held));
    assert!(matches!(route.observable, PreparedObservable::Held));

    let mut measured = Circuit::new(12, 1);
    measured.instructions = ansatz.instructions.clone();
    measured.add_measure(0, 0);
    let route = prepared_route(&BackendKind::Auto, &measured, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Simulate));
    assert!(matches!(route.observable, PreparedObservable::Simulate));
}
