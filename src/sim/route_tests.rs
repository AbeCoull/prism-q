use super::*;
use crate::gates::Gate;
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
        Ok(ExpectationRoute::Stochastic(17))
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
    let ExpectationRoute::Deterministic(truncation) = route else {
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
    let exact = ExpectationRoute::Deterministic(SpdTruncation::Threshold {
        epsilon: 0.0,
        max_terms: 0,
    });
    let truncating = ExpectationRoute::Deterministic(SpdTruncation::Threshold {
        epsilon: 1e-6,
        max_terms: 0,
    });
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
        ExpectationRoute::Native(BackendPlan::Sparse)
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);

    let hea = crate::circuits::hardware_efficient_ansatz(32, 2, 42);
    let hea_obs: Vec<Vec<PauliTerm>> = (0..8).map(|k| vec![PauliTerm::z(k * 4)]).collect();
    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let route = decide_expectations(&BackendKind::Auto, &hea, &hea_obs, &limits).unwrap();
    assert!(matches!(
        route,
        ExpectationRoute::Native(BackendPlan::Mps { .. })
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);

    super::dispatch::SPARSE_PROBES.with(|c| c.set(0));
    let marginal = decide_marginals_after_spd(&BackendKind::Auto, &w_state, &limits).unwrap();
    assert!(matches!(
        marginal,
        MarginalRoute::Native(BackendPlan::Sparse)
    ));
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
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
        super::shot_routes::run_counts_with(BackendKind::Auto, &circuit, 32, 42, &limits).unwrap();
    assert_eq!(meta.backend, ResolvedBackend::Sparse);
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
    assert_eq!(
        super::shot_routes::NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.get()),
        0
    );

    let (sparse_counts, _) =
        super::shot_routes::run_counts_with(BackendKind::Sparse, &circuit, 32, 42, &limits)
            .unwrap();
    assert_eq!(auto_counts, sparse_counts);

    let auto_shots =
        super::shot_routes::run_shots_with(BackendKind::Auto, &circuit, 16, 42, &limits).unwrap();
    let sparse_shots =
        super::shot_routes::run_shots_with(BackendKind::Sparse, &circuit, 16, 42, &limits).unwrap();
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
        super::shot_routes::run_counts_with(BackendKind::Auto, &w24, 32, 42, &cap_limits).unwrap();
    assert_eq!(meta.backend, ResolvedBackend::Sparse);
    assert_eq!(super::dispatch::SPARSE_PROBES.with(|c| c.get()), 1);
    assert_eq!(
        super::shot_routes::NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.get()),
        0
    );
    let (sparse_counts, _) =
        super::shot_routes::run_counts_with(BackendKind::Sparse, &w24, 32, 42, &cap_limits)
            .unwrap();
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
        ExpectationRoute::Native(BackendPlan::Mps { exact: true, .. })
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
        ExpectationRoute::Tensor(_, RouteRule::TensorOverMps)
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
