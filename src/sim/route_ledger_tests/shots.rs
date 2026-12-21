use super::*;

pub(super) fn source_key(kind: &BackendKind, circuit: &Circuit, shots: usize) -> &'static str {
    shot_source_key(
        &prepare_shot_source(
            kind,
            circuit,
            shots,
            SEED,
            &ResolvedLimits::process_default(),
        )
        .unwrap(),
    )
}

#[test]
fn compiled_clifford_shots_follow_the_statevector() {
    let circuit = measure_all(&clifford(6));
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::Compiled"
    );
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::CompiledStabilizer);
    assert_eq!(
        result.metadata.engine.as_ref().map(engine_key),
        Some("Engine::CompiledSampler")
    );
    assert_counts_follow(
        "compiled",
        &shot_counts(&result),
        &unfused_probs(&circuit),
        shots,
    );
}

#[test]
fn deferred_clifford_shots_follow_the_closed_form() {
    // c0 = H|0> measured, reset, then c1 = (H|0> measured) xor c0 via CX from a
    // fresh qubit: four outcomes, uniform.
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_reset(0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(1, 1);
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::CompiledDeferred"
    );
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_counts_follow("deferred", &shot_counts(&result), &[0.25; 4], shots);
}

#[test]
fn guarded_clifford_shots_follow_the_closed_form() {
    // c0 and c1 read fair coins, and an X guarded on both reading 1 writes c2 = c0 and
    // c1: four outcomes, uniform.
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::RegisterEquals {
            offset: 0,
            size: 2,
            value: 0b11,
        },
        gate: Gate::X,
        targets: crate::circuit::smallvec![2],
    });
    circuit.add_measure(2, 2);
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::Guarded"
    );
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_counts_follow(
        "guarded",
        &shot_counts(&result),
        &[0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25],
        shots,
    );
}

#[test]
fn terminal_statevector_shots_follow_the_statevector() {
    let circuit = measure_all(&dense(6));
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::TerminalStatevector"
    );
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
    assert_counts_follow(
        "terminal statevector",
        &shot_counts(&result),
        &unfused_probs(&circuit),
        shots,
    );
}

#[test]
fn native_sampler_counts_follow_the_statevector() {
    let circuit = measure_all(&dense(6));
    let kind = BackendKind::Mps { max_bond_dim: 64 };
    assert_eq!(source_key(&kind, &circuit, 100), "ShotSource::Native");
    let shots = 4000;
    let counts = simulate(&circuit)
        .backend(kind)
        .seed(SEED)
        .sample_counts(shots)
        .unwrap();
    assert_eq!(counts.metadata.backend, ResolvedBackend::Mps);
    assert_counts_follow("native", &counts.counts, &unfused_probs(&circuit), shots);
}

pub(super) fn decomposable(n: usize) -> Circuit {
    let half = n / 2;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.35 + 0.1 * q as f64), &[q]);
    }
    for q in (0..half - 1).chain(half..n - 1) {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::T, &[1]);
    circuit
}

#[test]
fn terminal_probability_counts_follow_the_statevector() {
    let circuit = measure_all(&decomposable(8));
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::TerminalProbabilities"
    );
    let shots = 4000;
    let counts = simulate(&circuit).seed(SEED).sample_counts(shots).unwrap();
    assert_eq!(counts.metadata.backend, ResolvedBackend::Decomposed);
    assert_counts_follow(
        "terminal probabilities",
        &counts.counts,
        &unfused_probs(&circuit),
        shots,
    );
}

#[test]
fn explicit_stabilizer_rank_shots_follow_the_statevector() {
    let circuit = measure_all(&clifford_t(5, 2));
    assert_eq!(
        source_key(&BackendKind::StabilizerRank, &circuit, 100),
        "ShotSource::StabilizerRank"
    );
    let shots = 4000;
    let result = simulate(&circuit)
        .backend(BackendKind::StabilizerRank)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_counts_follow(
        "explicit stabilizer rank",
        &shot_counts(&result),
        &unfused_probs(&circuit),
        shots,
    );
}

#[test]
fn explicit_fermionic_gaussian_shots_follow_the_statevector() {
    use crate::engines::fermionic_gaussian::{add_bdg, add_fsim, add_givens};
    let mut base = Circuit::new(4, 0);
    base.add_gate(Gate::X, &[0]);
    add_givens(&mut base, 0, 0.55);
    add_bdg(&mut base, 2, 0.42);
    add_fsim(&mut base, 1, 0.37, 0.25);
    let circuit = measure_all(&base);
    let kind = BackendKind::FermionicGaussian { max_rank: 16 };
    assert_eq!(
        source_key(&kind, &circuit, 100),
        "ShotSource::FermionicGaussian"
    );
    let shots = 4000;
    let result = simulate(&circuit)
        .backend(kind)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert_counts_follow(
        "explicit fermionic gaussian",
        &shot_counts(&result),
        &unfused_probs(&circuit),
        shots,
    );
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn auto_clifford_register_shots_follow_the_statevector() {
    let circuit = measure_all(&clifford_t(5, 2));
    assert!(decide_clifford_register(
        &circuit,
        &ResolvedLimits::process_default()
    ));
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::StabilizerRank"
    );
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_counts_follow(
        "clifford register",
        &shot_counts(&result),
        &unfused_probs(&circuit),
        shots,
    );
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn auto_deferred_register_shots_follow_the_statevector() {
    // A reset on an untouched qubit keeps the circuit off the terminal register test, so
    // the deferred register takes it; two T gates fit the lowered register cap.
    let mut circuit = Circuit::new(13, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::T, &[1]);
    circuit.add_gate(Gate::H, &[1]);
    for q in 0..9 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::H, &[10]);
    circuit.add_gate(Gate::Cx, &[10, 11]);
    circuit.add_reset(12);
    let circuit = measure_all(&circuit);
    assert!(!decide_clifford_register(
        &circuit,
        &ResolvedLimits::process_default()
    ));
    assert_eq!(
        decide_mid_circuit_clifford_t(&circuit, 4000, &ResolvedLimits::process_default()),
        MidCircuitRoute::Register
    );
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_counts_follow(
        "deferred register",
        &shot_counts(&result),
        &unfused_probs(&circuit),
        shots,
    );
}

/// 31 qubits with `H` then `T` on each of `rotated` qubits, a `T` on qubit 0 after CX
/// gates from the others, then a CX chain over all of them, measured: each rotated qubit
/// joins the Clifford register, and the last `T` links them all into one unit.
fn wide_register_circuit(rotated: usize) -> Circuit {
    let n = 31;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..rotated {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
    }
    for q in 1..rotated {
        circuit.add_gate(Gate::Cx, &[q, 0]);
    }
    circuit.add_gate(Gate::T, &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    measure_all(&circuit)
}

pub(super) fn statevector_cap(qubits: usize) -> Limits {
    Limits::new().max_statevector_qubits(qubits)
}

#[test]
fn auto_wide_register_past_its_cap_takes_the_tree() {
    // One unit of 27 register qubits passes the widest table the split holds, so the
    // shots take the MPS the tree picks past the statevector cap.
    let circuit = wide_register_circuit(27);
    assert!(!decide_clifford_register(
        &circuit,
        &ResolvedLimits::resolve(Some(&statevector_cap(20)))
    ));

    let plan = simulate(&circuit)
        .limits(statevector_cap(20))
        .plan(Query::Shots(64))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mps);
    assert_eq!(plan.rule, RouteRule::NativeSampling);

    let result = simulate(&circuit)
        .limits(statevector_cap(20))
        .seed(SEED)
        .shots(64)
        .unwrap();
    assert_eq!(result.metadata.backend, plan.backend);
    assert_eq!(result.shots.len(), 64);
}

#[test]
fn require_exact_rejects_a_wide_register_past_its_cap_before_running() {
    let circuit = wide_register_circuit(27);
    let plan = simulate(&circuit)
        .limits(statevector_cap(20))
        .plan(Query::Shots(64))
        .unwrap();
    assert_ne!(plan.exactness, PlannedExactness::Exact);

    let err = simulate(&circuit)
        .limits(statevector_cap(20))
        .seed(SEED)
        .require_exact()
        .shots(64)
        .unwrap_err();
    match err {
        PrismError::IncompatibleBackend { backend, reason } => {
            assert_eq!(backend, "Mps");
            assert!(reason.contains("drop the requirement"), "{reason}");
        }
        other => panic!("expected IncompatibleBackend, got {other:?}"),
    }
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register cap is narrower than this circuit's register"
)]
fn auto_wide_register_within_its_cap_keeps_the_register() {
    // 21 T gates all on qubit 0 keep the register at one qubit, so the dry run admits
    // it past the T bound. Extra Hadamards on qubits 1..=9 push structural support past
    // the sparse pre-check so the circuit genuinely tests the register route.
    let mut circuit = Circuit::new(31, 0);
    circuit.add_gate(Gate::H, &[0]);
    for _ in 0..21 {
        circuit.add_gate(Gate::T, &[0]);
    }
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..30 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 1..=9 {
        circuit.add_gate(Gate::H, &[q]);
    }
    let circuit = measure_all(&circuit);
    assert!(decide_clifford_register(
        &circuit,
        &ResolvedLimits::resolve(Some(&statevector_cap(20)))
    ));

    let plan = simulate(&circuit)
        .limits(statevector_cap(20))
        .plan(Query::Shots(64))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::StabilizerRank);
    assert_eq!(plan.rule, RouteRule::CliffordRegister);

    let result = simulate(&circuit)
        .limits(statevector_cap(20))
        .seed(SEED)
        .shots(64)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    assert!(
        result
            .shots
            .iter()
            .all(|s| s[10..].iter().all(|&b| b == s[0]))
    );
}

// The mid-circuit Clifford+T route: one circuit on each side of each tier, the plan
// agreeing with the run on every one.

/// `clifford_t(n, t)` with qubit 0 measured into bit 0, `guard` on qubit 1 when it reads
/// one, qubit 0 reset and coupled back, and qubits 0 and 1 measured into bits 2 and 1.
fn mid_circuit(n: usize, t: usize, guard: Gate) -> Circuit {
    let mut circuit = clifford_t(n, t);
    circuit.num_classical_bits = 3;
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: guard,
        targets: SmallVec::from_slice(&[1]),
    });
    circuit.add_reset(0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 2);
    circuit.add_measure(1, 1);
    circuit
}

fn mid_route(circuit: &Circuit, shots: usize, limits: &Limits) -> MidCircuitRoute {
    decide_mid_circuit_clifford_t(circuit, shots, &ResolvedLimits::resolve(Some(limits)))
}

/// The plan's backend for `shots` shots is the one the run reports, and a plan that
/// promises an exact answer gets one.
pub(super) fn assert_plan_matches_run(
    label: &str,
    circuit: &Circuit,
    limits: Limits,
    shots: usize,
) -> ShotsResult {
    let plan = simulate(circuit)
        .limits(limits)
        .plan(Query::Shots(shots))
        .unwrap();
    let result = simulate(circuit)
        .limits(limits)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(plan.backend, result.metadata.backend, "{label}: backend");
    if plan.exactness == PlannedExactness::Exact {
        assert!(result.metadata.is_exact(), "{label}: exactness");
    }
    result
}

/// `new` against the stabilizer-rank branches `Auto` took before, on the same seed.
fn assert_matches_branches(label: &str, circuit: &Circuit, new: &ShotsResult) {
    let old = stabilizer_rank::sample_mps_branches_online(circuit, new.shots.len(), SEED).unwrap();
    assert_same_frequencies(label, new, &old);
}

/// Two samples outcome by outcome: frequencies within five standard deviations of their
/// difference plus one shot, `p` their pooled frequency.
pub(super) fn assert_same_frequencies(label: &str, new: &ShotsResult, old: &ShotsResult) {
    let shots = new.shots.len();
    assert_eq!(old.shots.len(), shots, "{label}: shot totals");
    let (new, old) = (shot_counts(new), shot_counts(old));
    let keys: std::collections::BTreeSet<&Vec<u64>> = new.keys().chain(old.keys()).collect();
    for key in keys {
        let a = new.get(key).copied().unwrap_or(0) as f64 / shots as f64;
        let b = old.get(key).copied().unwrap_or(0) as f64 / shots as f64;
        let p = (a + b) / 2.0;
        let bound = 5.0 * (p * (1.0 - p) * 2.0 / shots as f64).sqrt() + 1.0 / shots as f64;
        assert!(
            (a - b).abs() <= bound,
            "{label}: outcome {key:?} at {a} against {b}"
        );
    }
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn mid_circuit_route_takes_the_register_from_sixteen_qubits() {
    let circuit = mid_circuit(16, 2, Gate::X);
    let limits = Limits::new();
    assert_eq!(
        mid_route(&circuit, 4000, &limits),
        MidCircuitRoute::Register
    );
    let result = assert_plan_matches_run("16q register", &circuit, limits, 4000);
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_matches_branches("16q register", &circuit, &result);
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn mid_circuit_route_leaves_narrow_circuits_to_the_walk() {
    let circuit = mid_circuit(10, 4, Gate::Y);
    let limits = Limits::new();
    assert_eq!(mid_route(&circuit, 4000, &limits), MidCircuitRoute::Decline);
    let result = assert_plan_matches_run("10q walk", &circuit, limits, 4000);
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
    assert_matches_branches("10q walk", &circuit, &result);
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register cap is narrower than this circuit's register"
)]
fn mid_circuit_route_takes_a_fitting_register_past_the_cap() {
    let circuit = mid_circuit(12, 4, Gate::Z);
    let limits = statevector_cap(8);
    assert_eq!(
        mid_route(&circuit, 4000, &limits),
        MidCircuitRoute::Register
    );
    let result = assert_plan_matches_run("past the cap", &circuit, limits, 4000);
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_matches_branches("past the cap", &circuit, &result);
}

/// `mid_circuit` with the guarded Pauli replaced by an `S`, which keeps the measurement in
/// place.
fn guarded_s(n: usize, t: usize) -> Circuit {
    let mut circuit = mid_circuit(n, t, Gate::X);
    for inst in &mut circuit.instructions {
        if let Instruction::Conditional { gate, .. } = inst {
            *gate = Gate::S;
        }
    }
    circuit
}

#[test]
fn mid_circuit_branches_take_a_declined_circuit_past_the_cap() {
    let circuit = guarded_s(10, 2);
    let limits = statevector_cap(8);
    assert_eq!(
        mid_route(&circuit, 4000, &limits),
        MidCircuitRoute::Branches
    );
    let result = assert_plan_matches_run("branches", &circuit, limits, 4000);
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    let reference = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED + 1)
        .shots(4000)
        .unwrap();
    assert_same_frequencies("branches", &result, &reference);
}

#[test]
fn mid_circuit_route_declines_past_the_branch_bound() {
    for n in [10, 24] {
        let declined = guarded_s(n, MAX_AUTO_MID_CIRCUIT_BRANCH_T + 1);
        assert_eq!(
            mid_route(&declined, 64, &statevector_cap(8)),
            MidCircuitRoute::Decline
        );
        assert_eq!(
            mid_route(
                &guarded_s(n, MAX_AUTO_MID_CIRCUIT_BRANCH_T),
                64,
                &statevector_cap(8)
            ),
            MidCircuitRoute::Branches
        );
        let result = assert_plan_matches_run("past the bound", &declined, statevector_cap(8), 64);
        assert_ne!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    }
    // Under the cap the walk takes a declined circuit whatever its T count.
    assert_eq!(
        mid_route(&guarded_s(10, 2), 64, &Limits::new()),
        MidCircuitRoute::Decline
    );
}

/// [`wide_register_circuit`] over 27 qubits with a measurement of qubit 30 ahead of an `X`
/// on qubit 29, then every qubit measured: the deferred register holds a unit of 27.
fn wide_mid_circuit() -> Circuit {
    let mut circuit = wide_register_circuit(27);
    circuit
        .instructions
        .retain(|i| !matches!(i, Instruction::Measure { .. }));
    circuit.add_measure(30, 30);
    circuit.add_gate(Gate::X, &[29]);
    for q in 0..30 {
        circuit.add_measure(q, q);
    }
    circuit
}

#[test]
fn wide_mid_circuit_past_the_register_takes_the_tree() {
    let circuit = wide_mid_circuit();
    assert!(!circuit.has_terminal_measurements_only());
    assert_eq!(
        mid_route(&circuit, 64, &statevector_cap(20)),
        MidCircuitRoute::Decline
    );
    let result = assert_plan_matches_run("wide", &circuit, statevector_cap(20), 64);
    assert_eq!(result.metadata.backend, ResolvedBackend::Mps);
    assert_eq!(result.shots.len(), 64);

    let err = simulate(&circuit)
        .limits(statevector_cap(20))
        .seed(SEED)
        .require_exact()
        .shots(64)
        .unwrap_err();
    match err {
        PrismError::IncompatibleBackend { backend, reason } => {
            assert_eq!(backend, "Mps");
            assert!(reason.contains("drop the requirement"), "{reason}");
        }
        other => panic!("expected IncompatibleBackend, got {other:?}"),
    }

    let err = simulate(&circuit)
        .backend(BackendKind::StabilizerRank)
        .seed(SEED)
        .shots(64)
        .unwrap_err();
    match err {
        PrismError::BackendUnsupported { operation, .. } => {
            assert!(operation.contains("28 T gates"), "{operation}");
        }
        other => panic!("expected BackendUnsupported, got {other:?}"),
    }
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn terminal_reset_takes_the_register() {
    // A reset on a qubit no gate touches keeps the measurements terminal; the decision
    // that prices the deferred register takes it as it would without the reset.
    let mut circuit = register_rounds(20, 10, 1);
    circuit.num_qubits = 21;
    circuit
        .instructions
        .insert(0, Instruction::Reset { qubit: 20 });
    circuit.num_classical_bits = 21;
    circuit.add_measure(20, 20);
    assert!(circuit.has_terminal_measurements_only());
    assert_eq!(
        mid_route(&circuit, 1024, &Limits::new()),
        MidCircuitRoute::Register
    );
    assert_eq!(
        auto_shot_route(&circuit, Limits::new()),
        (ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister)
    );
    assert_auto_matches(
        "terminal reset",
        &circuit,
        Limits::new(),
        BackendKind::Statevector,
    );
}

// The Clifford register cost rule: one circuit on each side of each decision it
// reverses, each sampled against the route it replaced.

/// `rounds` rounds of `H T H` on each of the first `rotated` qubits, then a CX chain over
/// all `n`, measured: a register at most `rotated` wide under `rounds * rotated` T.
fn register_rounds(n: usize, rotated: usize, rounds: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for _ in 0..rounds {
        for q in 0..rotated {
            circuit.add_gate(Gate::H, &[q]);
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::H, &[q]);
        }
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    measure_all(&circuit)
}

fn register_dry_runs(circuit: &Circuit, limits: &Limits) -> (bool, usize) {
    let limits = ResolvedLimits::resolve(Some(limits));
    REGISTER_DRY_RUNS.with(|runs| runs.set(0));
    let takes = decide_clifford_register(circuit, &limits);
    (takes, REGISTER_DRY_RUNS.with(|runs| runs.get()))
}

/// `Auto` against `previous` on the same seed, outcome by outcome: the two frequencies
/// sit within five standard deviations of their difference, `p` from the exact state.
fn assert_auto_matches(label: &str, circuit: &Circuit, limits: Limits, previous: BackendKind) {
    let shots = 20_000;
    let probs = unfused_probs(circuit);
    let frequencies = |result: ShotsResult| {
        let mut binned = vec![0u64; probs.len()];
        for (key, count) in shot_counts(&result) {
            binned[count_index(&key)] += count;
        }
        binned
    };
    let auto = simulate(circuit)
        .limits(limits)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    let old = simulate(circuit)
        .backend(previous)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    let (auto, old) = (frequencies(auto), frequencies(old));
    for (index, &p) in probs.iter().enumerate() {
        let (a, b) = (
            auto[index] as f64 / shots as f64,
            old[index] as f64 / shots as f64,
        );
        let variance = (p * (1.0 - p)).max(0.0) * 2.0 / shots as f64;
        let bound = 5.0 * variance.sqrt() + 1.0 / shots as f64;
        assert!(
            (a - b).abs() <= bound,
            "{label}: outcome {index} at {a} against {b}, p {p}"
        );
    }
}

fn auto_shot_route(circuit: &Circuit, limits: Limits) -> (ResolvedBackend, RouteRule) {
    let plan = simulate(circuit)
        .limits(limits)
        .plan(Query::Shots(1024))
        .unwrap();
    (plan.backend, plan.rule)
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn cost_rule_takes_a_narrow_register_past_the_t_count() {
    // More T gates than qubits, on a register six wide.
    let circuit = register_rounds(16, 6, 3);
    assert!(circuit.t_count() > circuit.num_qubits);
    assert_eq!(register_dry_runs(&circuit, &Limits::new()), (true, 1));
    assert_eq!(
        auto_shot_route(&circuit, Limits::new()),
        (ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister)
    );
    assert_auto_matches(
        "narrow register",
        &circuit,
        Limits::new(),
        BackendKind::Statevector,
    );
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn cost_rule_takes_a_full_width_register_that_splits() {
    // 16 T gates on distinct qubits of 17: the register is 16 wide over a short circuit,
    // and the split holds it in parts far narrower than the dense pass.
    let circuit = register_rounds(17, 16, 1);
    assert_eq!(register_dry_runs(&circuit, &Limits::new()), (true, 1));
    assert_eq!(
        auto_shot_route(&circuit, Limits::new()),
        (ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister)
    );
    assert_auto_matches(
        "full-width register",
        &circuit,
        Limits::new(),
        BackendKind::Statevector,
    );
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn cost_rule_takes_the_register_above_the_cap_past_the_t_bound() {
    // Past the cap of 12 the 18 T gates exceed the wide T bound of 8, so the tree's
    // truncating MPS took these shots before.
    let circuit = register_rounds(16, 6, 3);
    assert_eq!(circuit.t_count(), 18);
    assert_eq!(register_dry_runs(&circuit, &statevector_cap(12)), (true, 0));
    assert_eq!(
        auto_shot_route(&circuit, statevector_cap(12)),
        (ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister)
    );
    let exact = simulate(&circuit)
        .limits(statevector_cap(12))
        .seed(SEED)
        .require_exact()
        .shots(64)
        .unwrap();
    assert_eq!(exact.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_auto_matches(
        "register above the cap",
        &circuit,
        statevector_cap(12),
        BackendKind::Statevector,
    );
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn cost_rule_takes_a_fitting_register_under_a_very_low_cap() {
    // The full-width register the statevector wins under the host cap, and a narrow
    // register past the T bound that needs a dry run, both with the cap at two qubits.
    let full_width = register_rounds(17, 16, 1);
    let narrow = register_rounds(22, 6, 4);
    assert!(narrow.t_count().min(narrow.num_qubits) > clifford_register::MAX_REGISTER_QUBITS);
    let cap = statevector_cap(2);
    assert_eq!(register_dry_runs(&full_width, &cap), (true, 0));
    assert_eq!(register_dry_runs(&narrow, &cap), (true, 1));
    for circuit in [&full_width, &narrow] {
        assert_eq!(
            auto_shot_route(circuit, statevector_cap(2)),
            (ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister)
        );
        let exact = simulate(circuit)
            .limits(statevector_cap(2))
            .seed(SEED)
            .require_exact()
            .shots(64)
            .unwrap();
        assert_eq!(exact.metadata.backend, ResolvedBackend::StabilizerRank);
    }
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn cost_rule_prices_small_blocks_by_their_register_parts() {
    // Two independent 8-qubit blocks with five rotated qubits each: the split prices the
    // register's parts, never wider than a block, below two 8-qubit dense runs.
    let mut circuit = Circuit::new(16, 0);
    for offset in [0, 8] {
        for q in offset..offset + 5 {
            circuit.add_gate(Gate::H, &[q]);
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::H, &[q]);
        }
        for q in offset..offset + 7 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let circuit = measure_all(&circuit);
    assert_eq!(circuit.t_count(), 10);
    assert_eq!(register_dry_runs(&circuit, &Limits::new()), (true, 1));
    assert_eq!(
        auto_shot_route(&circuit, Limits::new()),
        (ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister)
    );
    assert_auto_matches(
        "register over blocks",
        &circuit,
        Limits::new(),
        BackendKind::Statevector,
    );
}

#[test]
#[cfg_attr(
    prism_lowered_thresholds,
    ignore = "the lowered register constants price these circuits differently"
)]
fn cost_rule_admits_ten_t_layers_without_a_dry_run() {
    // The shape of `auto/clifford_t_shots`: ten layers of H and a CX chain, ten T gates.
    for n in [16, 20, 24] {
        let mut circuit = Circuit::new(n, 0);
        for layer in 0..10 {
            for q in 0..n {
                circuit.add_gate(Gate::H, &[q]);
            }
            circuit.add_gate(Gate::T, &[layer]);
            for q in 0..n - 1 {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        let circuit = measure_all(&circuit);
        assert_eq!(
            register_dry_runs(&circuit, &Limits::new()),
            (true, 0),
            "{n} qubits"
        );
    }
}

#[test]
fn per_shot_route_follows_the_closed_form() {
    // c0 reads Ry(theta)|0>, then a conditional X copies it onto q1, so c1 == c0
    // with P(1) = sin^2(theta / 2).
    let theta: f64 = 1.1;
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::Ry(theta), &[0]);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: crate::circuit::smallvec![1],
    });
    circuit.add_measure(1, 1);
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 100),
        "ShotSource::PerShot"
    );
    let p1 = (theta / 2.0).sin().powi(2);
    let shots = 4000;
    let result = simulate(&circuit).seed(SEED).shots(shots).unwrap();
    assert_counts_follow(
        "per shot",
        &shot_counts(&result),
        &[1.0 - p1, 0.0, 0.0, p1],
        shots,
    );
}

#[test]
fn compiled_count_regimes_follow_the_statevector() {
    // Rank 3, eight equally likely parity outcomes: the multinomial path from
    // 64 shots, the rank-space path from 32, and the chunked sampler below.
    let mut base = Circuit::new(6, 0);
    for q in 0..3 {
        base.add_gate(Gate::H, &[q]);
    }
    for (a, b) in [(0, 3), (1, 4), (2, 5), (3, 4), (4, 5)] {
        base.add_gate(Gate::Cx, &[a, b]);
    }
    let circuit = measure_all(&base);
    let probs = unfused_probs(&circuit);
    for shots in [20_000, 40, 20] {
        let counts = simulate(&circuit).seed(SEED).sample_counts(shots).unwrap();
        assert_eq!(counts.metadata.backend, ResolvedBackend::CompiledStabilizer);
        assert_counts_follow(
            &format!("compiled counts {shots}"),
            &counts.counts,
            &probs,
            shots,
        );
    }
}

#[test]
fn terminal_count_regimes_follow_the_statevector() {
    // Shots at or under the outcome count take the merged CDF; more shots than
    // outcomes keep the searched CDF with dense bins.
    let circuit = measure_all(&dense(4));
    let probs = unfused_probs(&circuit);
    for shots in [16, 8, 4000] {
        let counts = simulate(&circuit).seed(SEED).sample_counts(shots).unwrap();
        assert_eq!(counts.metadata.backend, ResolvedBackend::Statevector);
        assert_counts_follow(
            &format!("terminal counts {shots}"),
            &counts.counts,
            &probs,
            shots,
        );
    }
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn terminal_counts_past_the_dense_bin_cap_follow_the_statevector() {
    let circuit = measure_all(&dense(6));
    let shots = 8000;
    let counts = simulate(&circuit).seed(SEED).sample_counts(shots).unwrap();
    assert_counts_follow(
        "sparse bins",
        &counts.counts,
        &unfused_probs(&circuit),
        shots,
    );
}

/// Measured Clifford layers of `n + 1` gates each, so the depth ratio the noisy
/// sampler choice reads is `layers * (n + 1) / n`.
fn clifford_layers(n: usize, layers: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            if (q + layer) % 2 == 0 {
                circuit.add_gate(Gate::H, &[q]);
            } else {
                circuit.add_gate(Gate::S, &[q]);
            }
        }
        let a = layer % (n - 1);
        circuit.add_gate(Gate::Cx, &[a, a + 1]);
    }
    measure_all(&circuit)
}

#[test]
fn noisy_clifford_samplers_follow_the_density_matrix() {
    let shots = 4000;
    for (layers, engine) in [
        (1, "Engine::FrameSampler"),
        (8, "Engine::NoisyCompiledSampler"),
    ] {
        let circuit = clifford_layers(4, layers);
        let noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);
        let result = simulate(&circuit)
            .noise(&noise)
            .seed(SEED)
            .shots(shots)
            .unwrap();
        assert_eq!(result.metadata.backend, ResolvedBackend::CompiledStabilizer);
        assert_eq!(
            result.metadata.engine.as_ref().map(engine_key),
            Some(engine)
        );
        assert_counts_follow(
            engine,
            &shot_counts(&result),
            &dm_probs(&circuit, &noise),
            shots,
        );
    }
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn wide_frame_sampler_follows_the_density_matrix() {
    // Four gates per qubit sits between the narrow and the wide depth cutoffs, so
    // only the wide-register rule sends it to the frame sampler.
    let circuit = clifford_layers(8, 4);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);
    let shots = 4000;
    let result = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(
        result.metadata.engine.as_ref().map(engine_key),
        Some("Engine::FrameSampler")
    );
    assert_counts_follow(
        "wide frame",
        &shot_counts(&result),
        &dm_probs(&circuit, &noise),
        shots,
    );
}

#[test]
fn pauli_group_trajectories_follow_the_density_matrix() {
    let circuit = measure_all(&dense(4));
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    let shots = 4000;
    assert!(trajectory::PauliGroups::sample(&circuit, &noise, shots, SEED).is_some());
    let result = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
    assert_counts_follow(
        "pauli groups",
        &shot_counts(&result),
        &dm_probs(&circuit, &noise),
        shots,
    );
}

#[test]
fn replayed_group_trajectories_follow_the_closed_form() {
    // A non-Clifford gate keeps the circuit off the Clifford samplers, and the
    // mid-circuit measurement sends it to replayed groups. c0 = 1 unless the
    // first X flips back (rate p); c1 = not c0 unless the second X flips.
    let p = 0.1;
    let mut circuit = Circuit::new(1, 2);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 1);
    let mut noise = NoiseModel {
        after_gate: vec![Vec::new(); circuit.instructions.len()],
        readout: vec![None; 2],
    };
    noise.after_gate[0].push(NoiseEvent::pauli(0, p, 0.0, 0.0));
    noise.after_gate[3].push(NoiseEvent::pauli(0, p, 0.0, 0.0));
    let shots = 4000;
    assert!(trajectory::PauliGroups::sample(&circuit, &noise, shots, SEED).is_none());
    assert!(trajectory::PauliGroups::sample_replayed(&circuit, &noise, shots, SEED).is_some());
    let result = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    // Index is c0 + 2 c1.
    let want = [p * p, (1.0 - p) * (1.0 - p), p * (1.0 - p), (1.0 - p) * p];
    assert_counts_follow("replayed groups", &shot_counts(&result), &want, shots);
}

#[test]
fn general_noise_trajectories_follow_the_density_matrix() {
    let circuit = measure_all(&dense(4));
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.05);
    let shots = 4000;
    assert!(trajectory::PauliGroups::sample(&circuit, &noise, shots, SEED).is_none());
    let result = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
    assert_counts_follow(
        "trajectories",
        &shot_counts(&result),
        &dm_probs(&circuit, &noise),
        shots,
    );
}

// ---------------------------------------------------------------------------
// Marginal and expectation routes.
// ---------------------------------------------------------------------------
