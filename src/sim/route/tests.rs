use super::*;
use crate::NoiseChannel;
use crate::gates::Gate;
use crate::sim::prepared::PreparedCircuit;
use std::cell::Cell;

fn limits() -> ResolvedLimits {
    ResolvedLimits::resolve(None)
}

fn h_measure_chain(splits: usize) -> Circuit {
    let mut circuit = Circuit::new(1, 1);
    for _ in 0..=splits {
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_measure(0, 0);
    }
    circuit
}

#[test]
fn register_wins_without_a_dense_run_iff_the_register_fits() {
    let max = clifford_register::MAX_REGISTER_QUBITS;
    let calls = Cell::new(0);
    let split = || {
        calls.set(calls.get() + 1);
        Some(1.0)
    };
    assert!(register_wins(max, max + 5, max, None, split));
    assert_eq!(
        calls.get(),
        0,
        "a T bound within the register takes no dry run"
    );

    assert!(register_wins(max + 1, max + 5, max, None, split));
    assert_eq!(calls.get(), 1);
    assert!(!register_wins(max + 1, max + 5, max, None, || None));
}

#[test]
fn register_wins_on_the_bound_alone_when_it_undercuts_the_dense_run() {
    let never = || -> Option<f64> { panic!("no dry run expected") };
    assert!(register_wins(2, 4, 4, Some(f64::MAX), never));
    // Even a width-zero register costs something, so a free dense run beats a free split.
    assert!(!register_wins(2, 4, 4, Some(0.0), || Some(0.0)));
}

#[test]
fn register_split_wins_iff_its_passes_undercut_the_dense_run() {
    let max = clifford_register::MAX_REGISTER_QUBITS;
    let (t, qubits, measured) = (3 * max, 3 * max, 3 * max);
    let dense = 1.0e6;
    let even = dense / REGISTER_PASS_STATEVECTOR_AMPLITUDES;
    let wins = |split: Option<f64>| register_wins(t, qubits, measured, Some(dense), || split);
    assert!(wins(Some(0.9 * even)));
    assert!(!wins(Some(1.1 * even)));
    assert!(!wins(None));
}

#[test]
fn register_work_grows_with_width_and_caps_measured_rows_at_width() {
    for width in 0..8 {
        let here = clifford_register_work(width, 100.0, width);
        assert!(clifford_register_work(width + 1, 100.0, width + 1) > here);
        assert!(clifford_register_work(width, 200.0, width) > here);
        assert_eq!(clifford_register_work(width, 100.0, width + 7), here);
        if width > 0 {
            assert!(clifford_register_work(width, 100.0, width - 1) < here);
        }
    }
}

#[test]
fn walk_histories_counts_two_per_split_ahead_of_the_closing_measurements() {
    let mut terminal = Circuit::new(2, 2);
    terminal.add_gate(Gate::H, &[0]);
    terminal.add_measure(0, 0);
    terminal.add_measure(1, 1);
    assert_eq!(walk_histories(&terminal, 1000), 1);

    let chain = h_measure_chain(3);
    assert_eq!(walk_histories(&chain, 1000), 8);
    assert_eq!(walk_histories(&chain, 5), 5);
    assert_eq!(walk_histories(&chain, 0), 1);

    // A barrier inside the closing run does not end it.
    let mut closing = h_measure_chain(1);
    closing.add_barrier(&[0]);
    closing.add_measure(0, 0);
    assert_eq!(walk_histories(&closing, 1000), 2);

    // A reset of an entangled qubit splits; one on a product qubit would not.
    let mut reset = Circuit::new(2, 1);
    reset.add_gate(Gate::H, &[0]);
    reset.add_gate(Gate::Cx, &[0, 1]);
    reset.add_reset(0);
    reset.add_gate(Gate::H, &[0]);
    reset.add_measure(0, 0);
    assert_eq!(walk_histories(&reset, 1000), 2);

    assert_eq!(walk_histories(&h_measure_chain(70), 12345), 12345);
}

#[test]
fn tensor_expectations_start_at_their_width() {
    let observables = vec![vec![PauliTerm::z(0)]];
    let below = Circuit::new(TENSOR_ROUTE_MIN_QUBITS - 1, 0);
    assert!(decide_tensor_expectations(&below, &observables, &limits()).is_none());

    let at = Circuit::new(TENSOR_ROUTE_MIN_QUBITS, 0);
    assert!(decide_tensor_expectations(&at, &[], &limits()).is_none());
    // Observables are validated before any dry run.
    let bad = vec![vec![PauliTerm::z(TENSOR_ROUTE_MIN_QUBITS)]];
    assert!(matches!(
        decide_tensor_expectations(&at, &bad, &limits()),
        Some(Err(PrismError::InvalidQubit { .. }))
    ));
}

#[test]
fn tensor_over_mps_declines_without_observables() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    assert!(decide_tensor_over_mps(&circuit, &[], &limits()).is_none());
}

#[test]
fn register_subset_declines_past_its_width_and_on_measured_circuits() {
    let mut circuit = Circuit::new(MAX_REGISTER_SUBSET_QUBITS + 2, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    let wide: Vec<usize> = (0..=MAX_REGISTER_SUBSET_QUBITS).collect();
    assert!(decide_register_subset(&circuit, &wide, &limits()).is_none());

    circuit.add_measure(0, 0);
    assert!(decide_register_subset(&circuit, &[0], &limits()).is_none());
}

#[test]
fn terminal_statevector_candidate_names_only_statevector_kinds_when_explicit() {
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let limits = limits();
    assert!(terminal_statevector_candidate(
        &BackendKind::Statevector,
        &circuit,
        &limits
    ));
    for kind in [
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 8 },
        BackendKind::TensorNetwork,
        BackendKind::DensityMatrix,
    ] {
        assert!(
            !terminal_statevector_candidate(&kind, &circuit, &limits),
            "{kind:?}"
        );
    }
}

#[test]
fn explicit_pauli_kinds_keep_their_expectation_route_after_validation() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    let observables = vec![vec![PauliTerm::z(0)]];
    let limits = limits();
    let stochastic = BackendKind::StochasticPauli { num_samples: 17 };
    assert!(matches!(
        decide_expectations(&stochastic, &circuit, &observables, &limits),
        Ok(ExpectationRoute::Common(CommonObservableRoute::Stochastic(
            17
        )))
    ));
    let bad = vec![vec![PauliTerm::z(2)]];
    assert!(matches!(
        decide_expectations(&stochastic, &circuit, &bad, &limits),
        Err(PrismError::InvalidQubit { .. })
    ));
}

#[test]
fn clifford_expectations_take_exact_pauli_propagation_under_auto() {
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let observables = vec![vec![PauliTerm::z(0), PauliTerm::z(1)]];
    let route = decide_expectations(&BackendKind::Auto, &circuit, &observables, &limits()).unwrap();
    let ExpectationRoute::Common(CommonObservableRoute::Deterministic(truncation)) = route else {
        panic!("a Clifford circuit takes exact Pauli propagation");
    };
    assert!(!truncation.can_discard());
    assert_eq!(
        expectation_rule(&route, &BackendKind::Auto),
        RouteRule::SpdExact
    );
}

#[test]
fn expectation_rule_reports_explicit_kinds_as_explicit() {
    let exact = ExpectationRoute::Common(CommonObservableRoute::Deterministic(
        SpdTruncation::Threshold {
            epsilon: 0.0,
            max_terms: 0,
        },
    ));
    let truncating = ExpectationRoute::Common(CommonObservableRoute::Deterministic(
        SpdTruncation::Threshold {
            epsilon: 1e-6,
            max_terms: 0,
        },
    ));
    let explicit = BackendKind::DeterministicPauli {
        truncation: SpdTruncation::Threshold {
            epsilon: 0.0,
            max_terms: 0,
        },
    };
    assert_eq!(
        expectation_rule(&exact, &explicit),
        RouteRule::ExplicitBackend
    );
    assert_eq!(
        expectation_rule(&truncating, &BackendKind::Auto),
        RouteRule::Default
    );
    assert_eq!(
        expectation_rule(&ExpectationRoute::Statevector, &BackendKind::Statevector),
        RouteRule::ExplicitBackend
    );
    assert_eq!(
        expectation_rule(&ExpectationRoute::Statevector, &BackendKind::Auto),
        RouteRule::Default
    );
}

#[test]
fn backend_rule_names_the_auto_family_and_explicit_otherwise() {
    let mut entangled = Circuit::new(2, 0);
    entangled.add_gate(Gate::Cx, &[0, 1]);
    let product = Circuit::new(2, 0);
    for (plan, circuit, rule) in [
        (
            BackendPlan::ProductState,
            &product,
            RouteRule::NoEntanglingGates,
        ),
        (
            BackendPlan::FactoredStabilizer,
            &entangled,
            RouteRule::LargeCliffordBlocks,
        ),
        (
            BackendPlan::Sparse,
            &entangled,
            RouteRule::OverStatevectorCapSparse,
        ),
        (
            BackendPlan::Factored,
            &entangled,
            RouteRule::PartialIndependence,
        ),
        (BackendPlan::Factored, &product, RouteRule::Default),
    ] {
        assert_eq!(backend_rule(&BackendKind::Auto, circuit, &plan), rule);
        assert_eq!(
            backend_rule(&BackendKind::Sparse, circuit, &plan),
            RouteRule::ExplicitBackend
        );
    }
}

#[test]
fn decide_tensor_over_mps_for_plan_declines_when_planning_overhead_exhausts_budget() {
    let mut circuit = Circuit::new(32, 0);
    for layer in 0..4 {
        for q in (layer % 2..31).step_by(2) {
            circuit.add_gate(Gate::Ry(0.4), &[q]);
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let (mps_cost, _) = mps_apply_cost(&circuit, 256);
    let too_many_obs = (mps_cost / TENSOR_PLAN_MPS_COST_PER_OBSERVABLE) as usize + 1;
    let observables: Vec<Vec<PauliTerm>> = (0..too_many_obs)
        .map(|k| vec![PauliTerm::z(k % 32)])
        .collect();
    let plan = BackendPlan::Mps {
        max_bond_dim: 256,
        exact: false,
    };
    assert!(
        decide_tensor_over_mps_for_plan(&circuit, &observables, &plan, &limits()).is_none(),
        "planning overhead exceeding mps_cost must decline before planning"
    );
}

#[test]
fn decide_expectations_above_cap_probes_sparse_at_most_once() {
    let limits = ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(8)));
    let w_state = crate::circuits::w_state_circuit(32);
    let obs = vec![vec![PauliTerm::z(0)]];

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let route = decide_expectations(&BackendKind::Auto, &w_state, &obs, &limits).unwrap();
    assert!(matches!(
        route,
        ExpectationRoute::Common(CommonObservableRoute::SparseProbed(_))
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);

    let hea = crate::circuits::hardware_efficient_ansatz(32, 2, 42);
    let hea_obs: Vec<Vec<PauliTerm>> = (0..8).map(|k| vec![PauliTerm::z(k * 4)]).collect();
    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let route = decide_expectations(&BackendKind::Auto, &hea, &hea_obs, &limits).unwrap();
    assert!(matches!(
        route,
        ExpectationRoute::Common(CommonObservableRoute::Native(BackendPlan::Mps { .. }))
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let marginal = decide_marginals_after_spd(&BackendKind::Auto, &w_state, &limits).unwrap();
    assert!(matches!(
        marginal,
        MarginalRoute::Common(CommonObservableRoute::SparseProbed(_))
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
}

#[test]
fn auto_sparse_expectations_and_marginals_reuse_probe_state() {
    let limits = ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(16)));
    let circuit = crate::circuits::w_state_circuit(32);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
    ];

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    super::expectation::NATIVE_EXPECTATION_EXECUTIONS.with(|c| c.set(0));
    let auto_exp = super::expectation::run_expectation_values_reported(
        BackendKind::Auto,
        &circuit,
        &obs,
        42,
        &limits,
    )
    .unwrap();
    assert_eq!(auto_exp.metadata.backend, ResolvedBackend::Sparse);
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
    assert_eq!(
        super::expectation::NATIVE_EXPECTATION_EXECUTIONS.with(|c| c.get()),
        0
    );

    let sparse_exp = super::expectation::run_expectation_values_reported(
        BackendKind::Sparse,
        &circuit,
        &obs,
        42,
        &limits,
    )
    .unwrap();
    for (a, b) in auto_exp.values.iter().zip(&sparse_exp.values) {
        assert!((a - b).abs() < 1e-12, "mismatch {a} vs {b}");
    }

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    super::expectation::NATIVE_MARGINAL_EXECUTIONS.with(|c| c.set(0));
    let route = decide_marginals(&BackendKind::Auto, &circuit, &limits).unwrap();
    let auto_marg = super::expectation::execute_marginals(
        route,
        &BackendKind::Auto,
        &circuit,
        42,
        &limits,
        false,
    )
    .unwrap();
    assert_eq!(auto_marg.metadata.backend, ResolvedBackend::Sparse);
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
    assert_eq!(
        super::expectation::NATIVE_MARGINAL_EXECUTIONS.with(|c| c.get()),
        0
    );

    let sparse_route = decide_marginals(&BackendKind::Sparse, &circuit, &limits).unwrap();
    let sparse_marg = super::expectation::execute_marginals(
        sparse_route,
        &BackendKind::Sparse,
        &circuit,
        42,
        &limits,
        false,
    )
    .unwrap();
    for ((a0, a1), (b0, b1)) in auto_marg.marginals.iter().zip(&sparse_marg.marginals) {
        assert!((a0 - b0).abs() < 1e-12 && (a1 - b1).abs() < 1e-12);
    }
}

#[test]
fn auto_sparse_run_probes_once_and_matches_explicit_sparse() {
    let limits = crate::Limits::new().max_statevector_qubits(8);
    let mut circuit = crate::circuits::w_state_circuit(12);
    circuit.num_classical_bits = 12;
    for q in 0..12 {
        circuit.add_measure(q, q);
    }

    for require_exact in [false, true] {
        super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
        let mut req = crate::simulate(&circuit).seed(42).limits(limits);
        if require_exact {
            req = req.require_exact();
        }
        let auto = req.run().unwrap();
        assert_eq!(auto.metadata.backend, ResolvedBackend::Sparse);
        assert_eq!(
            super::dispatch::SPARSE_PROBES.with(|c| c.get()),
            1,
            "require_exact={require_exact}"
        );

        let explicit = crate::simulate(&circuit)
            .backend(BackendKind::Sparse)
            .seed(42)
            .limits(limits)
            .run()
            .unwrap();
        assert_eq!(auto.classical_bits, explicit.classical_bits);
    }
}

#[test]
fn auto_orbit_reuses_planned_symmetry_once_across_terminals() {
    let limits = ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(16)));
    let n = 20;
    let mut circ = Circuit::new(n, 0);
    for q in 0..n {
        circ.add_gate(Gate::H, &[q]);
    }
    for b0 in 0..4 {
        for b1 in (b0 + 1)..4 {
            for i in 0..5 {
                for j in 0..5 {
                    circ.add_gate(Gate::Rzz(0.31), &[b0 * 5 + i, b1 * 5 + j]);
                }
            }
        }
    }
    for q in 0..n {
        circ.add_gate(Gate::Rx(0.43), &[q]);
    }
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(5)],
    ];

    crate::engines::orbit::ORBIT_SYMMETRY_DETECTIONS.with(|c| c.set(0));
    let exp = super::expectation::run_expectation_values_reported(
        BackendKind::Auto,
        &circ,
        &obs,
        42,
        &limits,
    )
    .unwrap();
    assert_eq!(exp.metadata.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(
        crate::engines::orbit::ORBIT_SYMMETRY_DETECTIONS.with(|c| c.get()),
        1
    );

    crate::engines::orbit::ORBIT_SYMMETRY_DETECTIONS.with(|c| c.set(0));
    let route = decide_marginals(&BackendKind::Auto, &circ, &limits).unwrap();
    let marg =
        super::expectation::execute_marginals(route, &BackendKind::Auto, &circ, 42, &limits, false)
            .unwrap();
    assert_eq!(marg.metadata.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(
        crate::engines::orbit::ORBIT_SYMMETRY_DETECTIONS.with(|c| c.get()),
        1
    );

    let mut measured = circ.clone();
    measured.num_classical_bits = n;
    measured.measure_all();
    crate::engines::orbit::ORBIT_SYMMETRY_DETECTIONS.with(|c| c.set(0));
    let (_, meta) =
        crate::sim::run_counts_with(BackendKind::Auto, &measured, 16, 42, &limits).unwrap();
    assert_eq!(meta.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(
        crate::engines::orbit::ORBIT_SYMMETRY_DETECTIONS.with(|c| c.get()),
        1
    );
}

#[test]
fn auto_sparse_shots_reuses_probe_state_without_reexecuting() {
    let limits = ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(16)));
    let mut circuit = crate::circuits::w_state_circuit(32);
    circuit.num_classical_bits = 32;
    circuit.measure_all();

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    super::shot_routes::NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.set(0));
    let (auto_counts, meta) =
        crate::sim::run_counts_with(BackendKind::Auto, &circuit, 32, 42, &limits).unwrap();
    assert_eq!(meta.backend, ResolvedBackend::Sparse);
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
    assert_eq!(
        super::shot_routes::NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.get()),
        0
    );

    let (sparse_counts, _) =
        crate::sim::run_counts_with(BackendKind::Sparse, &circuit, 32, 42, &limits).unwrap();
    assert_eq!(auto_counts, sparse_counts);

    let auto_shots =
        crate::sim::run_shots_with(BackendKind::Auto, &circuit, 16, 42, &limits).unwrap();
    let sparse_shots =
        crate::sim::run_shots_with(BackendKind::Sparse, &circuit, 16, 42, &limits).unwrap();
    assert_eq!(auto_shots.shots, sparse_shots.shots);
}

#[test]
fn below_cap_sparse_routes_terminal_and_mid_circuit_circuits_without_perturbing_small_widths() {
    let cap_limits =
        ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(28)));

    // Small width (< 16) stays on Statevector.
    let mut w12 = crate::circuits::w_state_circuit(12);
    w12.measure_all();
    let (route12, _) = decide_shots_with_probe(&BackendKind::Auto, &w12, 32, &cap_limits).unwrap();
    assert!(matches!(route12, ShotRoute::TerminalStatevector(_)));

    // Below-cap W state (24q) takes Sparse via small probe with zero re-execution.
    let mut w24 = crate::circuits::w_state_circuit(24);
    w24.measure_all();
    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    super::shot_routes::NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.set(0));
    let (auto_counts, meta) =
        crate::sim::run_counts_with(BackendKind::Auto, &w24, 32, 42, &cap_limits).unwrap();
    assert_eq!(meta.backend, ResolvedBackend::Sparse);
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
    assert_eq!(
        super::shot_routes::NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.get()),
        0
    );
    let (sparse_counts, _) =
        crate::sim::run_counts_with(BackendKind::Sparse, &w24, 32, 42, &cap_limits).unwrap();
    assert_eq!(auto_counts, sparse_counts);

    // Below-cap exact 2^B sparse walk (24q, k=8): zero probes needed for both terminal and mid-circuit.
    let mut walk_term = crate::circuits::sparse_walk_circuit(24, 8, 2, 42);
    walk_term.measure_all();
    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let (route_term, _) =
        decide_shots_with_probe(&BackendKind::Auto, &walk_term, 32, &cap_limits).unwrap();
    assert!(matches!(
        route_term,
        ShotRoute::Native(BackendPlan::Sparse, _)
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 0);

    // Mid-circuit measurement sparse walk (24q, k=8) routes per-shot to Sparse.
    let mut walk_midm = crate::circuits::sparse_walk_circuit(24, 8, 2, 42);
    walk_midm.num_classical_bits = 24;
    walk_midm.add_measure(0, 0);
    walk_midm.add_gate(Gate::Cx, &[0, 1]);
    walk_midm.add_measure(1, 1);
    let midm_plan = simulate(&walk_midm)
        .limits(crate::Limits::new().max_statevector_qubits(28))
        .plan(Query::Shots(16))
        .unwrap();
    assert_eq!(midm_plan.backend, ResolvedBackend::Sparse);
    assert_eq!(midm_plan.rule, RouteRule::PerShot);
    let midm_auto = simulate(&walk_midm)
        .limits(crate::Limits::new().max_statevector_qubits(28))
        .seed(42)
        .shots(8)
        .unwrap();
    assert_eq!(midm_auto.metadata.backend, ResolvedBackend::Sparse);
    let midm_sparse = simulate(&walk_midm)
        .backend(BackendKind::Sparse)
        .limits(crate::Limits::new().max_statevector_qubits(28))
        .seed(42)
        .shots(8)
        .unwrap();
    assert_eq!(midm_auto.shots, midm_sparse.shots);
}

#[test]
fn below_cap_exact_low_bond_mps_routes_shots_and_expectations_with_zero_error() {
    let lim = crate::Limits::new().max_statevector_qubits(28);
    let rlim = ResolvedLimits::resolve(Some(&lim));

    // Shallow 24q brickwork and HEA terminal shots route to exact MPS.
    for circuit in [
        crate::circuits::brickwork_circuit(24, 4, 42),
        crate::circuits::hardware_efficient_ansatz(24, 2, 42),
    ] {
        let mut measured = circuit.clone();
        measured.measure_all();
        let plan = simulate(&measured)
            .limits(lim)
            .require_exact()
            .plan(Query::Shots(32))
            .unwrap();
        assert_eq!(plan.backend, ResolvedBackend::Mps);
        assert_eq!(plan.rule, RouteRule::NativeSampling);
        assert_eq!(plan.exactness, PlannedExactness::Exact);
        assert!(plan.would_fail.is_none());

        let shots = simulate(&measured)
            .limits(lim)
            .require_exact()
            .seed(42)
            .shots(32)
            .unwrap();
        assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
        assert!(shots.metadata.is_exact());
    }

    // Below-cap 20q 8-layer brickwork (exact 1D bond = 16) with wide observables where TN declines
    // routes to exact MPS and matches Statevector to machine precision.
    let bw20 = crate::circuits::brickwork_circuit(20, 8, 42);
    let wide_obs: Vec<Vec<PauliTerm>> = vec![
        (0..20).step_by(2).map(PauliTerm::z).collect(),
        vec![PauliTerm::x(0), PauliTerm::y(10), PauliTerm::z(19)],
    ];
    let route = decide_expectations(&BackendKind::Auto, &bw20, &wide_obs, &rlim).unwrap();
    assert!(matches!(
        route,
        ExpectationRoute::Common(CommonObservableRoute::Native(BackendPlan::Mps {
            exact: true,
            ..
        }))
    ));
    let auto_exp = simulate(&bw20)
        .limits(lim)
        .require_exact()
        .seed(42)
        .expectation_values_reported(&wide_obs)
        .unwrap();
    assert_eq!(auto_exp.metadata.backend, ResolvedBackend::Mps);
    assert!(auto_exp.metadata.is_exact());
    let sv_exp = simulate(&bw20)
        .backend(BackendKind::Statevector)
        .limits(lim)
        .seed(42)
        .expectation_values(&wide_obs)
        .unwrap();
    for (g, w) in auto_exp.values.iter().zip(&sv_exp) {
        assert!((g - w).abs() < 1e-10, "got {g} vs statevector {w}");
    }

    // Below-cap 20q 4-layer HEA ladder (exact 1D bond = 16) has a full-chain light cone so
    // scalar tensor contraction declines; marginals promote to exact MPS matching Statevector.
    let hea20 = crate::circuits::hardware_efficient_ansatz(20, 4, 42);
    let marg_plan = simulate(&hea20)
        .limits(lim)
        .require_exact()
        .plan(Query::Marginals)
        .unwrap();
    assert_eq!(marg_plan.backend, ResolvedBackend::Mps);
    assert_eq!(marg_plan.exactness, PlannedExactness::Exact);
    assert!(marg_plan.would_fail.is_none());

    let auto_marg = simulate(&hea20)
        .limits(lim)
        .require_exact()
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(auto_marg.metadata.backend, ResolvedBackend::Mps);
    assert!(auto_marg.metadata.is_exact());
    let sv_marg = simulate(&hea20)
        .backend(BackendKind::Statevector)
        .limits(lim)
        .seed(42)
        .marginals()
        .unwrap();
    for (q, (&(a0, a1), &(b0, b1))) in auto_marg
        .marginals
        .iter()
        .zip(&sv_marg.marginals)
        .enumerate()
    {
        assert!(
            (a0 - b0).abs() < 1e-10 && (a1 - b1).abs() < 1e-10,
            "marginal mismatch at qubit {q}: ({a0}, {a1}) vs ({b0}, {b1})"
        );
    }
}

// Every Rzz layer touches the whole register, so only a cone that drops the edges ZZ
// commutes with stays small enough to undercut the MPS estimate.
#[test]
fn above_cap_qaoa_edge_expectation_takes_tensor() {
    let n = 100;
    let mut qaoa = Circuit::new(n, 0);
    for q in 0..n {
        qaoa.add_gate(Gate::H, &[q]);
    }
    for layer in 0..3 {
        for q in 0..n {
            qaoa.add_gate(Gate::Rzz(0.4 + 0.1 * layer as f64), &[q, (q + 1) % n]);
        }
        for q in 0..n / 2 {
            qaoa.add_gate(Gate::Rzz(0.4 + 0.1 * layer as f64), &[q, q + n / 2]);
        }
        for q in 0..n {
            qaoa.add_gate(Gate::Rx(0.9 - 0.2 * layer as f64), &[q]);
        }
    }
    let obs = vec![vec![PauliTerm::z(0), PauliTerm::z(1)]];
    let cap = ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(24)));
    assert!(matches!(
        decide_expectations(&BackendKind::Auto, &qaoa, &obs, &cap).unwrap(),
        ExpectationRoute::Common(CommonObservableRoute::Tensor(_, RouteRule::TensorOverMps))
    ));
}

#[test]
fn above_cap_2d_grid_local_expectations_take_tensor_without_scaled_sparse_probe() {
    // 6x6 2D grid (36q) with 4 layers of rotations + nearest-neighbor 2D CZ edges.
    let (rows, cols) = (6usize, 6usize);
    let n = rows * cols;
    let mut grid = Circuit::new(n, 0);
    for layer in 0..4 {
        for q in 0..n {
            grid.add_gate(Gate::Ry(0.37 + 0.03 * (q + layer) as f64), &[q]);
            grid.add_gate(Gate::Rz(0.21 + 0.02 * q as f64), &[q]);
        }
        for r in 0..rows {
            for c in (layer % 2..cols - 1).step_by(2) {
                grid.add_gate(Gate::Cz, &[r * cols + c, r * cols + c + 1]);
            }
        }
        for r in (layer % 2..rows - 1).step_by(2) {
            for c in 0..cols {
                grid.add_gate(Gate::Cz, &[r * cols + c, (r + 1) * cols + c]);
            }
        }
    }

    let obs = vec![vec![PauliTerm::z(14)]];
    let cap = ResolvedLimits::resolve(Some(&crate::Limits::new().max_statevector_qubits(24)));
    // High MPS cost would otherwise scale sparse_support_probe up to 16,384 entries.
    assert!(dispatch::auto_sparse_support_cap(&grid, &cap) > fingerprint::SMALL_SPARSE_SUPPORT_CAP);

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let route = decide_expectations(&BackendKind::Auto, &grid, &obs, &cap).unwrap();
    assert!(matches!(
        route,
        ExpectationRoute::Common(CommonObservableRoute::Tensor(_, RouteRule::TensorOverMps))
    ));
    // Only the tiny 256-slot small probe ran; the scaled sparse_support_probe never ran.
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);

    let auto_val = simulate(&grid)
        .limits(crate::Limits::new().max_statevector_qubits(24))
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(auto_val.metadata.backend, ResolvedBackend::TensorNetwork);
    assert_eq!(auto_val.metadata.reason, RouteRule::TensorOverMps);
}

#[test]
fn auto_noisy_expectations_route_damped_circuits_to_pauli_path_with_l1_certificate() {
    // 10q HEA with 5 layers and p = 0.05 depolarizing noise: exact DensityMatrix oracle exists.
    let hea10 = crate::circuits::hardware_efficient_ansatz(10, 5, 42);
    let noise10 = NoiseModel::uniform_depolarizing(&hea10, 0.05);
    let obs10 = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
    ];

    let dm_exact = simulate(&hea10)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise10)
        .seed(42)
        .expectation_values(&obs10)
        .unwrap();

    // Sampled noisy expectations under Auto route to PauliPath and stay inside L1 tolerance.
    let sampled_plan = simulate(&hea10)
        .noise(&noise10)
        .plan(Query::ExpectationSampled {
            observables: &obs10,
            trajectories: 400,
        })
        .unwrap();
    assert_eq!(sampled_plan.backend, ResolvedBackend::PauliPath);
    assert_eq!(sampled_plan.rule, RouteRule::NoisyPauliPath);
    assert!(!sampled_plan.fallbacks.is_empty());

    let sampled = simulate(&hea10)
        .noise(&noise10)
        .seed(42)
        .expectation_values_sampled(&obs10, 400)
        .unwrap();
    assert_eq!(sampled.metadata.backend, ResolvedBackend::PauliPath);
    assert_eq!(sampled.metadata.reason, RouteRule::NoisyPauliPath);
    for (g, w) in sampled.values.iter().zip(&dm_exact) {
        assert!((g - w).abs() <= 0.01 + 1e-9, "sampled got {g} vs DM {w}");
    }

    // Analytic noisy expectations under Auto also route to PauliPath (and require_exact rejects).
    let analytic = simulate(&hea10)
        .noise(&noise10)
        .seed(42)
        .expectation_values_reported(&obs10)
        .unwrap();
    assert_eq!(analytic.metadata.backend, ResolvedBackend::PauliPath);
    assert_eq!(analytic.metadata.reason, RouteRule::NoisyPauliPath);
    for (g, w) in analytic.values.iter().zip(&dm_exact) {
        assert!((g - w).abs() <= 1e-3 + 1e-9, "analytic got {g} vs DM {w}");
    }
    assert!(
        simulate(&hea10)
            .noise(&noise10)
            .require_exact()
            .seed(42)
            .expectation_values(&obs10)
            .is_err()
    );

    // Wide 32q damped TFIM routes to PauliPath well above the statevector cap.
    let mut ising32 = Circuit::new(32, 0);
    for _ in 0..6 {
        for parity in [0usize, 1] {
            for q in (parity..31).step_by(2) {
                ising32.add_gate(Gate::Rzz(0.3), &[q, q + 1]);
            }
        }
        for q in 0..32 {
            ising32.add_gate(Gate::Rx(0.4), &[q]);
        }
    }
    let noise32 = NoiseModel::uniform_depolarizing(&ising32, 0.05);
    let obs32 = vec![vec![PauliTerm::z(15)]];
    let res32 = simulate(&ising32)
        .noise(&noise32)
        .seed(42)
        .expectation_values_sampled(&obs32, 256)
        .unwrap();
    assert_eq!(res32.metadata.backend, ResolvedBackend::PauliPath);
    assert_eq!(res32.metadata.reason, RouteRule::NoisyPauliPath);

    // When an observable's L1 discard exceeds the certificate tolerance within the term
    // budget, sampled Auto falls back to trajectory simulation instead of returning an
    // uncertified truncation.
    let wide_cone_obs = vec![vec![PauliTerm::z(4), PauliTerm::z(5)]];
    let fallback = simulate(&hea10)
        .noise(&noise10)
        .seed(42)
        .expectation_values_sampled(&wide_cone_obs, 32)
        .unwrap();
    assert_eq!(fallback.metadata.backend, ResolvedBackend::Statevector);
    assert_eq!(fallback.metadata.reason, RouteRule::PerShot);

    // Low noise (p = 0.001) does NOT trigger automatic PauliPath; stays on trajectories.
    let weak_noise = NoiseModel::uniform_depolarizing(&hea10, 0.001);
    let weak_plan = simulate(&hea10)
        .noise(&weak_noise)
        .plan(Query::ExpectationSampled {
            observables: &obs10,
            trajectories: 16,
        })
        .unwrap();
    assert_eq!(weak_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(weak_plan.rule, RouteRule::PerShot);
}

#[test]
fn below_cap_cpu_auto_real_statevector_plan_execution_and_controls() {
    use crate::circuit::Parameters;
    use crate::observable::PauliObservable;

    fn dense_real_circuit(n: usize) -> Circuit {
        let mut c = Circuit::new(n, 0);
        for layer in 0..5 {
            for q in 0..n {
                c.add_gate(Gate::Ry(0.19 * (q + 1) as f64 + 0.27 * layer as f64), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
            for q in 0..n / 2 {
                c.add_gate(Gate::Cx, &[q, (q + 5 + layer) % n]);
            }
        }
        for q in 0..n {
            c.add_gate(Gate::Ry(0.11 * (q + 1) as f64), &[q]);
        }
        c
    }

    let n = 20;
    let c20 = dense_real_circuit(n);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::x(14)],
        vec![PauliTerm::y(2), PauliTerm::y(17)],
        vec![PauliTerm::x(3), PauliTerm::z(11)],
        vec![PauliTerm::y(5)],
    ];

    // 1. Run: plan() and execution agree on RealStatevector and match Statevector probabilities.
    let run_plan = simulate(&c20).plan(Query::Run).unwrap();
    assert_eq!(run_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(run_plan.rule, RouteRule::RealStatevector);
    assert_eq!(run_plan.exactness, PlannedExactness::Exact);
    assert!(run_plan.would_fail.is_none());

    let run_auto = simulate(&c20).require_exact().seed(42).run().unwrap();
    assert_eq!(run_auto.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(run_auto.metadata.reason, RouteRule::RealStatevector);
    let run_sv = simulate(&c20)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .unwrap();
    let p_auto = run_auto.probabilities.unwrap().to_vec();
    let p_sv = run_sv.probabilities.unwrap().to_vec();
    assert_eq!(p_auto.len(), p_sv.len());
    for (i, (&a, &b)) in p_auto.iter().zip(&p_sv).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "run prob mismatch at {i}: {a} vs {b}"
        );
    }

    // 2. Expectations: plan() and execution agree and match Statevector across Z, XX, YY, XZ, odd Y.
    let exp_plan = simulate(&c20).plan(Query::Expectation(&obs)).unwrap();
    assert_eq!(exp_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(exp_plan.rule, RouteRule::RealStatevector);
    let exp_auto = simulate(&c20)
        .require_exact()
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(exp_auto.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(exp_auto.metadata.reason, RouteRule::RealStatevector);
    let exp_sv = simulate(&c20)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (i, (&a, &b)) in exp_auto.values.iter().zip(&exp_sv).enumerate() {
        assert!((a - b).abs() < 1e-12, "exp mismatch at {i}: {a} vs {b}");
    }
    assert_eq!(exp_auto.values[4], 0.0);

    // 3. Marginals: plan() and execution agree and match Statevector.
    let marg_plan = simulate(&c20).plan(Query::Marginals).unwrap();
    assert_eq!(marg_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(marg_plan.rule, RouteRule::RealStatevector);
    let marg_auto = simulate(&c20).seed(42).marginals().unwrap();
    assert_eq!(marg_auto.metadata.backend, ResolvedBackend::RealStatevector);
    let marg_sv = simulate(&c20)
        .backend(BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();
    for (i, (&(a0, a1), &(b0, b1))) in marg_auto
        .marginals
        .iter()
        .zip(&marg_sv.marginals)
        .enumerate()
    {
        assert!(
            (a0 - b0).abs() < 1e-12 && (a1 - b1).abs() < 1e-12,
            "marginal mismatch at {i}: ({a0}, {a1}) vs ({b0}, {b1})"
        );
    }

    // 4. Terminal shots and sample_counts: plan() and execution agree on RealStatevector + NativeSampling.
    let mut measured = c20.clone();
    measured.num_classical_bits = n;
    for q in 0..n {
        measured.add_measure(q, q);
    }
    let shots_plan = simulate(&measured).plan(Query::Shots(256)).unwrap();
    assert_eq!(shots_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(shots_plan.rule, RouteRule::NativeSampling);
    let counts_plan = simulate(&measured).plan(Query::Counts(1024)).unwrap();
    assert_eq!(counts_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(counts_plan.rule, RouteRule::NativeSampling);

    let shots_res = simulate(&measured).seed(42).shots(256).unwrap();
    assert_eq!(shots_res.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(shots_res.metadata.reason, RouteRule::NativeSampling);
    assert_eq!(shots_res.shots.len(), 256);

    let counts_res = simulate(&measured).seed(42).sample_counts(1024).unwrap();
    assert_eq!(
        counts_res.metadata.backend,
        ResolvedBackend::RealStatevector
    );
    assert_eq!(counts_res.metadata.reason, RouteRule::NativeSampling);
    assert_eq!(counts_res.counts.values().sum::<u64>(), 1024);

    // 5. Observable expectation and variance route to RealStatevector below cap instead of
    // short-circuiting through GroupedStatevector, matching the explicit Statevector oracle.
    let ham = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0)]),
        (0.7, vec![PauliTerm::x(1), PauliTerm::x(14)]),
    ])
    .unwrap();
    let obs_plan = simulate(&c20).plan(Query::Observable(&ham)).unwrap();
    assert_eq!(obs_plan.backend, ResolvedBackend::RealStatevector);
    let obs_res = simulate(&c20)
        .seed(42)
        .observable_expectation(&ham)
        .unwrap();
    assert_eq!(obs_res.metadata.backend, ResolvedBackend::RealStatevector);
    assert!(obs_res.variance.is_none());
    let sv_obs = simulate(&c20)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&ham)
        .unwrap();
    assert!(sv_obs.variance.is_some());
    assert!((obs_res.mean - sv_obs.mean).abs() < 1e-11);
    let var_res = simulate(&c20).seed(42).observable_variance(&ham).unwrap();
    assert_eq!(var_res.metadata.backend, ResolvedBackend::RealStatevector);
    let sv_var = simulate(&c20)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_variance(&ham)
        .unwrap();
    assert!((var_res.mean - sv_var.mean).abs() < 1e-11);
    assert!((var_res.variance - sv_var.variance).abs() < 1e-11);

    // 6. Diagnostics: StateVector uses RealStatevector; RDM/Entropy reroute to Statevector.
    let sv_plan = simulate(&c20).plan(Query::StateVector).unwrap();
    assert_eq!(sv_plan.backend, ResolvedBackend::RealStatevector);
    let rdm_plan = simulate(&c20)
        .plan(Query::ReducedDensityMatrix(&[0]))
        .unwrap();
    assert_eq!(rdm_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(rdm_plan.rule, RouteRule::DiagnosticReroute);
    let ent_plan = simulate(&c20).plan(Query::Entropy(&[0])).unwrap();
    assert_eq!(ent_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(ent_plan.rule, RouteRule::DiagnosticReroute);

    // 7. Overlap: real with real and real with complex match in both orders past export_cap.
    let mut complex20 = c20.clone();
    complex20.add_gate(Gate::Rz(0.37), &[0]);
    let tight_export = crate::Limits::new().max_export_qubits(16);
    let ov_rr = simulate(&c20)
        .limits(tight_export)
        .seed(42)
        .overlap(simulate(&c20).limits(tight_export).seed(42))
        .unwrap();
    assert!((ov_rr.fidelity - 1.0).abs() < 1e-12);
    let ov_rc = simulate(&c20)
        .limits(tight_export)
        .seed(42)
        .overlap(simulate(&complex20).limits(tight_export).seed(42))
        .unwrap();
    let ov_cr = simulate(&complex20)
        .limits(tight_export)
        .seed(42)
        .overlap(simulate(&c20).limits(tight_export).seed(42))
        .unwrap();
    let ov_ref = simulate(&c20)
        .backend(BackendKind::Statevector)
        .seed(42)
        .overlap(
            simulate(&complex20)
                .backend(BackendKind::Statevector)
                .seed(42),
        )
        .unwrap();
    assert!((ov_rc.fidelity - ov_ref.fidelity).abs() < 1e-12);
    assert!((ov_cr.fidelity - ov_ref.fidelity).abs() < 1e-12);

    // 8. PreparedCircuit reuses RealStatevector across bindings.
    let params = Parameters::all_rotations(&c20);
    let values: Vec<f64> = (0..params.num_slots())
        .map(|i| 0.25 + 0.01 * i as f64)
        .collect();
    let mut prep = PreparedCircuit::new(c20.clone(), params.clone()).unwrap();
    let prep_vals = prep.expectation_values(&values, &obs, 42).unwrap();
    let bound = params.bind(&c20, &values).unwrap();
    let ref_vals = simulate(&bound)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (i, (&a, &b)) in prep_vals.iter().zip(&ref_vals).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "prepared mismatch at {i}: {a} vs {b}"
        );
    }

    // 9. Negative controls stay on their existing routes.
    // Below floor (19q): stays on Statevector.
    let c19 = dense_real_circuit(19);
    assert_eq!(
        simulate(&c19).plan(Query::Run).unwrap().backend,
        ResolvedBackend::Statevector
    );
    // Complex gate (Rz): stays on Statevector.
    assert_eq!(
        simulate(&complex20).plan(Query::Run).unwrap().backend,
        ResolvedBackend::Statevector
    );
    // Measured run() and mid-circuit measurements: stay on Statevector.
    assert_eq!(
        simulate(&measured).plan(Query::Run).unwrap().backend,
        ResolvedBackend::Statevector
    );
    let mut mid = c20.clone();
    mid.num_classical_bits = 1;
    mid.add_measure(0, 0);
    mid.add_gate(Gate::Ry(0.2), &[1]);
    assert_eq!(
        simulate(&mid).plan(Query::Shots(16)).unwrap().backend,
        ResolvedBackend::Statevector
    );
    // Reset: stays on Statevector.
    let mut with_reset = c20.clone();
    with_reset.add_reset(0);
    assert_eq!(
        simulate(&with_reset).plan(Query::Run).unwrap().backend,
        ResolvedBackend::Statevector
    );
    // SaveSpec::DensityMatrix: stays on Statevector.
    let mut with_dm_save = c20.clone();
    with_dm_save.instructions.push(Instruction::Save {
        label: "dm".into(),
        spec: SaveSpec::DensityMatrix,
        qubits: crate::circuit::SmallVec::from_iter(0..n),
    });
    assert_eq!(
        simulate(&with_dm_save).plan(Query::Run).unwrap().backend,
        ResolvedBackend::Statevector
    );
    // Shallow 1D real circuit (exact 1D MPS bond = 16, deep enough for TN to decline) keeps
    // exact MPS on shots & expectations.
    let mut chain20 = Circuit::new(20, 20);
    for layer in 0..8 {
        for q in 0..20 {
            chain20.add_gate(Gate::Ry(0.2 + 0.05 * q as f64), &[q]);
        }
        for q in (layer % 2..19).step_by(2) {
            chain20.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let chain20_unitary = chain20.clone();
    for q in 0..20 {
        chain20.add_measure(q, q);
    }
    let chain_shot_plan = simulate(&chain20).plan(Query::Shots(64)).unwrap();
    assert_eq!(chain_shot_plan.backend, ResolvedBackend::Mps);
    assert_eq!(chain_shot_plan.exactness, PlannedExactness::Exact);
    let wide_z: Vec<Vec<PauliTerm>> = vec![
        (0..20).step_by(2).map(PauliTerm::z).collect(),
        vec![PauliTerm::x(0), PauliTerm::z(10), PauliTerm::x(19)],
    ];
    let chain_exp_plan = simulate(&chain20_unitary)
        .plan(Query::Expectation(&wide_z))
        .unwrap();
    assert_eq!(chain_exp_plan.backend, ResolvedBackend::Mps);
    assert_eq!(chain_exp_plan.exactness, PlannedExactness::Exact);
    // Noisy trajectory stays on Statevector.
    let noise20 = NoiseModel::uniform_depolarizing(&measured, 0.001);
    assert_eq!(
        simulate(&measured)
            .noise(&noise20)
            .plan(Query::Shots(8))
            .unwrap()
            .backend,
        ResolvedBackend::Statevector
    );
    // Odd Y PauliRot stays on Statevector (serial real kernel).
    let mut with_pauli_rot = c20.clone();
    with_pauli_rot.add_gate(
        Gate::PauliRot(Box::new(crate::gates::PauliRotData {
            theta: 0.3,
            axes: vec![
                crate::pauli::PauliAxis::Y,
                crate::pauli::PauliAxis::X,
                crate::pauli::PauliAxis::Z,
            ],
        })),
        &[0, 1, 2],
    );
    assert_eq!(
        simulate(&with_pauli_rot).plan(Query::Run).unwrap().backend,
        ResolvedBackend::Statevector
    );
    // SaveSpec::Probabilities stays eligible for RealStatevector.
    let mut with_prob_save = c20.clone();
    with_prob_save.instructions.push(Instruction::Save {
        label: "p".into(),
        spec: SaveSpec::Probabilities,
        qubits: crate::circuit::SmallVec::from_iter(0..n),
    });
    assert_eq!(
        simulate(&with_prob_save).plan(Query::Run).unwrap().backend,
        ResolvedBackend::RealStatevector
    );
    // Subset terminal measurement promotes to RealStatevector and returns exact shot count.
    let mut subset_meas = c20.clone();
    subset_meas.num_classical_bits = 4;
    subset_meas.add_measure(17, 0);
    subset_meas.add_measure(3, 1);
    subset_meas.add_measure(11, 2);
    subset_meas.add_measure(0, 3);
    let sub_counts = simulate(&subset_meas).seed(42).sample_counts(512).unwrap();
    assert_eq!(
        sub_counts.metadata.backend,
        ResolvedBackend::RealStatevector
    );
    assert_eq!(sub_counts.counts.values().sum::<u64>(), 512);
}

#[test]
fn sparse_probed_marginals_collapse_terminal_measurement() {
    let n = 16;
    let mut c = Circuit::new(n, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[0]);
    for q in 1..(n - 1) {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 2..10 {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::H, &[q]);
    }
    c.add_measure(0, 0);

    let rlim = limits();
    let fp = fingerprint::CircuitFingerprint::analyze(&c, 0);
    assert!(
        fp.log2_support_bound > 8,
        "circuit must skip exact_support_within and trigger probe_small_sparse"
    );
    let route = decide_marginals_after_spd(&BackendKind::Auto, &c, &rlim).unwrap();
    assert!(
        matches!(
            route,
            MarginalRoute::Common(CommonObservableRoute::Native(BackendPlan::Sparse))
        ),
        "terminal measurement must not use uncollapsed SparseProbed route"
    );

    let auto_m = simulate(&c).seed(42).marginals().unwrap();
    let sv_m = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();
    let sparse_m = simulate(&c)
        .backend(BackendKind::Sparse)
        .seed(42)
        .marginals()
        .unwrap();

    assert_eq!(auto_m.metadata.backend, ResolvedBackend::Sparse);
    assert!(
        (auto_m.marginals[0].0 - 1.0).abs() < 1e-10 || (auto_m.marginals[0].1 - 1.0).abs() < 1e-10,
        "qubit 0 must be collapsed, got {:?}",
        auto_m.marginals[0]
    );
    for q in 0..n {
        assert!(
            (auto_m.marginals[q].0 - sv_m.marginals[q].0).abs() < 1e-10
                && (auto_m.marginals[q].1 - sv_m.marginals[q].1).abs() < 1e-10,
            "auto vs statevector mismatch at qubit {q}: {:?} vs {:?}",
            auto_m.marginals[q],
            sv_m.marginals[q]
        );
        assert!(
            (auto_m.marginals[q].0 - sparse_m.marginals[q].0).abs() < 1e-10
                && (auto_m.marginals[q].1 - sparse_m.marginals[q].1).abs() < 1e-10,
            "auto vs explicit sparse mismatch at qubit {q}: {:?} vs {:?}",
            auto_m.marginals[q],
            sparse_m.marginals[q]
        );
    }
}

#[test]
fn prepared_route_require_exact_preserves_explicit_backend_kind() {
    let mut builder = crate::CircuitBuilder::new(10);
    for q in 0..10 {
        builder.ry(0.3 + 0.05 * q as f64, q).param(q);
    }
    for q in 0..9 {
        builder.cx(q, q + 1);
    }
    let (circuit, params) = builder.build_parametric();
    let hamiltonian = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();

    let mps = BackendKind::Mps { max_bond_dim: 4 };
    let mps_plan = simulate(&circuit)
        .backend(mps.clone())
        .require_exact()
        .plan(Query::GradientShift {
            hamiltonian: &hamiltonian,
            parameters: &params,
        })
        .unwrap();
    assert!(
        mps_plan.would_fail.is_some(),
        "explicit MPS shift plan must reject require_exact"
    );
    let mps_err = simulate(&circuit)
        .backend(mps)
        .require_exact()
        .seed(42)
        .expectation_gradient_shift(&hamiltonian, &params)
        .unwrap_err();
    assert!(
        matches!(mps_err, PrismError::IncompatibleBackend { .. }),
        "expected IncompatibleBackend for explicit MPS with require_exact, got {mps_err:?}"
    );

    let tn_bounded = BackendKind::TensorNetworkBounded { tolerance: 1e-4 };
    let tn_err = simulate(&circuit)
        .backend(tn_bounded)
        .require_exact()
        .seed(42)
        .expectation_gradient_shift(&hamiltonian, &params)
        .unwrap_err();
    match tn_err {
        PrismError::IncompatibleBackend { backend, .. } => {
            assert_eq!(backend, "TensorNetworkBounded");
        }
        other => panic!("expected IncompatibleBackend for TensorNetworkBounded, got {other:?}"),
    }
}

#[test]
fn prepared_circuit_auto_does_not_lock_sparse_from_zero_template_angles() {
    use crate::sim::prepared::PreparedCircuit;

    let n = 16;
    let mut builder = crate::CircuitBuilder::new(n);
    for q in 0..n {
        builder.rx(0.0, q).param(q);
    }
    for q in 0..(n - 1) {
        builder.cx(q, q + 1);
    }
    let (template, params) = builder.build_parametric();
    let limits = crate::Limits::new().max_sparse_qubits(10);
    let mut prepared =
        PreparedCircuit::with_limits(template.clone(), params.clone(), BackendKind::Auto, limits)
            .unwrap();

    let angles = [0.7; 16];
    let outcome = prepared.run(&angles, 42).unwrap();
    let bound = params.bind(&template, &angles).unwrap();
    let expected = simulate(&bound).limits(limits).seed(42).run().unwrap();

    let got_m = outcome.probabilities.unwrap().marginals();
    let want_m = expected.probabilities.unwrap().marginals();
    for (q, (g, w)) in got_m.iter().zip(&want_m).enumerate() {
        assert!(
            (g.0 - w.0).abs() < 1e-10 && (g.1 - w.1).abs() < 1e-10,
            "marginal mismatch at qubit {q}: {g:?} vs {w:?}"
        );
    }

    let obs = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(15)]];
    let got_exp = prepared.expectation_values(&angles, &obs, 42).unwrap();
    let want_exp = simulate(&bound)
        .limits(limits)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (g, w) in got_exp.iter().zip(&want_exp) {
        assert!((g - w).abs() < 1e-10, "{g} vs {w}");
    }
}

#[test]
fn tfim_32q_4steps_skips_tn_dry_run_and_clusters_on_exact_1d_mps() {
    let n = 32;
    let angle = 0.2;
    let mut tfim = Circuit::new(n, 0);
    for _ in 0..4 {
        for parity in [0, 1] {
            for i in (parity..n - 1).step_by(2) {
                tfim.add_gate(Gate::Rzz(angle), &[i, i + 1]);
            }
        }
        for q in 0..n {
            tfim.add_gate(Gate::Rx(angle), &[q]);
        }
    }
    let observables: Vec<Vec<PauliTerm>> = [2, 14, 20, 23]
        .into_iter()
        .map(|q| vec![PauliTerm::z(q)])
        .chain(
            [2, 5, 16, 19]
                .into_iter()
                .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)]),
        )
        .collect();
    let limits = crate::Limits::new().max_statevector_qubits(24);
    let resolved = ResolvedLimits::resolve(Some(&limits));

    // Must decline TN before planning.
    assert!(
        decide_tensor_over_mps(&tfim, &observables, &resolved).is_none(),
        "32q 4-step TFIM with 8 local observables must decline TN over MPS"
    );

    // Plan and execution must both take clustered exact Statevector rather than MPS.
    let plan = simulate(&tfim)
        .limits(limits)
        .plan(crate::sim::Query::Expectation(&observables))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Statevector);
    assert_eq!(plan.exactness, crate::sim::PlannedExactness::Exact);

    let got = simulate(&tfim)
        .limits(limits)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(got.metadata.backend, ResolvedBackend::Statevector);

    let want = simulate(&tfim)
        .backend(BackendKind::Mps { max_bond_dim: 256 })
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    for (g, w) in got.values.iter().zip(&want) {
        assert!((g - w).abs() < 1e-12, "tfim 32q mismatch: {g} vs {w}");
    }
}

#[test]
fn exact_1d_mps_declines_clustering_when_cones_exceed_max_sv_qubits() {
    // Depth-8 32q brickwork has exact 1D MPS bond 16, but interior Z cones reach 16q (> 14q).
    let n = 32;
    let mut c = Circuit::new(n, 0);
    for layer in 0..8 {
        for q in 0..n {
            c.add_gate(Gate::Ry(0.3 + 0.01 * q as f64), &[q]);
            c.add_gate(Gate::Rz(0.2 + 0.02 * layer as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let observables: Vec<Vec<PauliTerm>> = [2, 14, 20, 23]
        .into_iter()
        .map(|q| vec![PauliTerm::z(q)])
        .chain(
            [2, 5, 16, 19]
                .into_iter()
                .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)]),
        )
        .collect();
    let limits = crate::Limits::new().max_statevector_qubits(24);
    let plan = simulate(&c)
        .limits(limits)
        .plan(crate::sim::Query::Expectation(&observables))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mps);
}

#[test]
fn observable_variance_native_real_subspace_and_ptm_match_references() {
    use crate::backend::real_statevector::RealStatevectorBackend;
    use crate::circuit::noise::NoiseModel;
    use crate::observable::{OperatorTable, PauliObservable};

    // 1. RealStatevector operator_moments (including odd-Y terms whose H|psi> is imaginary)
    // and tiled pauli_expectations on a 10q real circuit with 250+ JW terms.
    let n = 10usize;
    let mut real_c = Circuit::new(n, 0);
    for layer in 0..2 {
        for q in 0..n {
            real_c.add_gate(Gate::Ry(0.19 + 0.07 * ((q + layer) as f64)), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            real_c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut jw_terms = crate::circuits::jordan_wigner_hamiltonian(n, 250, 0xDEAD_BEEF);
    // Append explicit odd-Y terms so both even-Y and odd-Y moment halves are exercised.
    jw_terms.push((0.73, vec![PauliTerm::y(0)]));
    jw_terms.push((
        -0.41,
        vec![PauliTerm::y(2), PauliTerm::x(5), PauliTerm::z(7)],
    ));
    jw_terms.push((0.25, Vec::new()));
    let jw_obs = PauliObservable::from_terms(jw_terms).unwrap();

    let mut rsv = RealStatevectorBackend::new(42);
    execute(&mut rsv, &real_c, &SimOptions::classical_only()).unwrap();
    let (offset, traceless) = jw_obs.split_identity();
    let table_terms: Vec<(f64, (usize, usize, u32))> = traceless
        .terms()
        .iter()
        .map(|(c, f)| (*c, crate::observable::pauli_masks(f, n).unwrap()))
        .collect();
    let table = OperatorTable::new(&table_terms);
    let (r_m1, r_m2) = rsv.operator_moments(&table).unwrap();
    let sv_var = simulate(&real_c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_variance(&jw_obs)
        .unwrap();
    assert!(((r_m1 + offset) - sv_var.mean).abs() < 1e-11);
    assert!(((r_m2 - r_m1 * r_m1) - sv_var.variance).abs() < 1e-10);

    let r_exp = rsv.observable_expectation_weighted(jw_obs.terms()).unwrap();
    assert!((r_exp - sv_var.mean).abs() < 1e-11);

    let raw_obs: Vec<Vec<PauliTerm>> = jw_obs.terms().iter().map(|(_, f)| f.clone()).collect();
    let r_paulis = rsv.pauli_expectations(&raw_obs).unwrap();
    let sv_paulis = simulate(&real_c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&raw_obs)
        .unwrap();
    for (i, (&a, &b)) in r_paulis.iter().zip(&sv_paulis).enumerate() {
        assert!(
            (a - b).abs() < 1e-11,
            "real pauli_expectations[{i}]: {a} vs {b}"
        );
    }

    // 2. Subspace observable_variance: both subspace-preserving and subspace-leaking Hamiltonians.
    let mut xy = Circuit::new(14, 0);
    for q in [0, 5, 10] {
        xy.add_gate(Gate::X, &[q]);
    }
    for q in 0..14 {
        let next = (q + 1) % 14;
        xy.add_gate(Gate::Rzz(0.21 + 0.01 * q as f64), &[q, next]);
        xy.add_pauli_rotation(0.17, &[PauliTerm::x(q), PauliTerm::x(next)]);
        xy.add_pauli_rotation(0.17, &[PauliTerm::y(q), PauliTerm::y(next)]);
    }
    let mut sub_ham = PauliObservable::new();
    sub_ham.add_term(0.5, Vec::new()).unwrap();
    for q in 0..14 {
        let next = (q + 1) % 14;
        sub_ham
            .add_term(0.4, vec![PauliTerm::z(q), PauliTerm::z(next)])
            .unwrap();
        sub_ham
            .add_term(-0.25, vec![PauliTerm::x(q), PauliTerm::x(next)])
            .unwrap();
        sub_ham
            .add_term(-0.25, vec![PauliTerm::y(q), PauliTerm::y(next)])
            .unwrap();
    }
    let sub_auto = simulate(&xy)
        .seed(42)
        .observable_variance(&sub_ham)
        .unwrap();
    let sub_sv = simulate(&xy)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_variance(&sub_ham)
        .unwrap();
    assert!((sub_auto.mean - sub_sv.mean).abs() < 1e-11);
    assert!((sub_auto.variance - sub_sv.variance).abs() < 1e-10);

    // Subspace-leaking observable (single X_0) must still yield exact variance via fallback.
    let leak_ham =
        PauliObservable::from_terms([(0.6, vec![PauliTerm::x(0)]), (0.4, vec![PauliTerm::z(1)])])
            .unwrap();
    let leak_auto = simulate(&xy)
        .seed(42)
        .observable_variance(&leak_ham)
        .unwrap();
    let leak_sv = simulate(&xy)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_variance(&leak_ham)
        .unwrap();
    assert!((leak_auto.mean - leak_sv.mean).abs() < 1e-11);
    assert!((leak_auto.variance - leak_sv.variance).abs() < 1e-10);

    // 3. PtmDensityMatrix single-pass observable_variance on an 8q noisy circuit.
    let mut dm_c = Circuit::new(8, 0);
    for q in 0..8 {
        dm_c.add_gate(Gate::Ry(0.31 + 0.05 * q as f64), &[q]);
        dm_c.add_gate(Gate::Rz(0.17 + 0.04 * q as f64), &[q]);
    }
    for q in 0..7 {
        dm_c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let noise = NoiseModel::uniform_depolarizing(&dm_c, 0.03);
    let dm_ham = PauliObservable::from_terms([
        (0.3, Vec::new()),
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(1), PauliTerm::x(2)]),
        (0.4, vec![PauliTerm::y(0), PauliTerm::y(3)]),
        (
            -0.35,
            vec![PauliTerm::z(2), PauliTerm::x(4), PauliTerm::y(5)],
        ),
        (0.25, vec![PauliTerm::x(0), PauliTerm::z(1)]),
    ])
    .unwrap();

    super::noise::PTM_ROUTED_EXECUTIONS.with(|c| c.set(0));
    let ptm_var = simulate(&dm_c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .observable_variance(&dm_ham)
        .unwrap();
    assert_eq!(
        super::noise::PTM_ROUTED_EXECUTIONS.with(|c| c.get()),
        1,
        "PTM observable_variance must evolve the noisy circuit once"
    );

    // Cross-check against direct complex DensityMatrixBackend evolution + traceless.square().
    let dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &dm_c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let (dm_off, dm_tr) = dm_ham.split_identity();
    let tr_masks: Vec<(usize, usize, u32)> = dm_tr
        .terms()
        .iter()
        .map(|(_, f)| crate::observable::pauli_masks(f, 8).unwrap())
        .collect();
    let tr_vals = dm.expectations_pauli(&tr_masks);
    let ref_centered: f64 = dm_tr
        .terms()
        .iter()
        .zip(tr_vals)
        .map(|((c, _), v)| c * v)
        .sum();
    let sq = dm_tr.square();
    let sq_masks: Vec<(usize, usize, u32)> = sq
        .terms()
        .iter()
        .map(|(_, f)| crate::observable::pauli_masks(f, 8).unwrap())
        .collect();
    let sq_vals = dm.expectations_pauli(&sq_masks);
    let ref_second: f64 = sq
        .terms()
        .iter()
        .zip(sq_vals)
        .map(|((c, _), v)| c * v)
        .sum();
    assert!((ptm_var.mean - (ref_centered + dm_off)).abs() < 1e-12);
    assert!((ptm_var.variance - (ref_second - ref_centered * ref_centered)).abs() < 1e-11);
}

#[test]
fn auto_noisy_shots_take_low_bond_mps_by_channel_width_and_rate() {
    let chain = |n: usize, layers: usize| {
        let mut circuit = Circuit::new(n, n);
        for layer in 0..layers {
            for q in 0..n {
                circuit.add_gate(Gate::Ry(0.3 + 0.1 * (q + layer) as f64), &[q]);
            }
            for q in 0..n - 1 {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        circuit.measure_all();
        circuit
    };
    let backend = |circuit: &Circuit, noise: &NoiseModel| {
        let plan = simulate(circuit)
            .noise(noise)
            .plan(Query::Shots(16))
            .unwrap();
        let run = simulate(circuit).noise(noise).seed(42).shots(16).unwrap();
        assert_eq!(run.metadata.backend, plan.backend);
        plan.backend
    };
    let mps = ResolvedBackend::Mps;
    let dense = ResolvedBackend::Statevector;

    let (c15, c16, c17, c18) = (chain(15, 3), chain(16, 3), chain(17, 3), chain(18, 3));
    let depolarizing = |c: &Circuit| NoiseModel::uniform_depolarizing(c, 1e-3);
    assert_eq!(backend(&c15, &depolarizing(&c15)), dense);
    assert_eq!(backend(&c16, &depolarizing(&c16)), mps);

    let damping = NoiseModel::with_amplitude_damping;
    assert_eq!(backend(&c17, &damping(&c17, 1e-3)), dense);
    assert_eq!(backend(&c18, &damping(&c18, 1e-3)), mps);
    assert_eq!(backend(&c18, &damping(&c18, 1e-5)), dense);

    let with_channel = |c: &Circuit, channel: NoiseChannel| {
        crate::sim::noise::NoiseBuilder::new()
            .after_gates(crate::sim::noise::GateFilter::all(), channel)
            .build(c)
            .unwrap()
    };
    let thermal = with_channel(
        &c18,
        NoiseChannel::ThermalRelaxation {
            t1: 100.0,
            t2: 80.0,
            gate_time: 0.1,
            excited_population: 0.1,
        },
    );
    assert_eq!(backend(&c18, &thermal), mps);
    let identity = [
        [num_complex::Complex64::ONE, num_complex::Complex64::ZERO],
        [num_complex::Complex64::ZERO, num_complex::Complex64::ONE],
    ];
    let custom = with_channel(
        &c18,
        NoiseChannel::Custom {
            kraus: vec![identity],
        },
    );
    assert_eq!(backend(&c18, &custom), dense);

    let deep = chain(18, 6);
    assert_eq!(backend(&deep, &damping(&deep, 1e-3)), dense);
}
