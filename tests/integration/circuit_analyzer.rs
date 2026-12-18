//! Integration and planner-parity tests for the circuit feasibility analyzer.

use num_complex::Complex64;
use prism_q::circuits::{
    ghz_circuit, hardware_efficient_ansatz, independent_bell_pairs, qft_circuit, random_circuit,
    random_clifford_circuit,
};
use prism_q::{
    AnalysisMode, AnalysisOptions, BackendKind, ByteSize, Circuit, CircuitBuilder,
    ClassicalCondition, Feasibility, FeasibilityReasonCode, Gate, IndependenceBlocker, Limits,
    MemoryEstimateKind, NoiseModel, Parameters, PauliObservable, PauliTerm, PlannedExactness,
    PrismError, Query, RecommendationCode, ResolvedBackend, ShadowEnsemble, SpdTruncation, analyze,
    analyze_detailed, simulate,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn ghz_with_t(n: usize) -> Circuit {
    let mut c = ghz_circuit(n);
    c.add_gate(Gate::T, &[0]);
    c
}

#[test]
fn empty_and_single_qubit_circuits() {
    let empty = Circuit::new(0, 0);
    let rep = analyze(&empty).unwrap();
    assert_eq!(rep.plan, simulate(&empty).plan(Query::Run).unwrap());
    assert_eq!(rep.structure.num_qubits, 0);
    assert_eq!(rep.structure.gate_count, 0);
    assert_eq!(rep.structure.depth, 0);
    assert!(rep.structure.is_clifford_only);
    assert!(rep.structure.is_product_state_eligible);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);

    let single = CircuitBuilder::new(1).ry(0.5, 0).build();
    let rep = analyze(&single).unwrap();
    assert_eq!(rep.plan, simulate(&single).plan(Query::Run).unwrap());
    assert_eq!(rep.plan.backend, ResolvedBackend::ProductState);
    assert_eq!(rep.structure.num_qubits, 1);
    assert_eq!(rep.structure.single_qubit_gates, 1);
    assert_eq!(rep.structure.parameterized_gate_count, 1);
    assert!(rep.structure.is_real_eligible);
    assert!(rep.structure.is_product_state_eligible);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
}

#[test]
fn bell_state_and_product_state_circuits() {
    let bell = CircuitBuilder::new(2).h(0).cx(0, 1).build();
    let rep = analyze(&bell).unwrap();
    assert_eq!(rep.plan, simulate(&bell).plan(Query::Run).unwrap());
    assert_eq!(rep.plan.backend, ResolvedBackend::Stabilizer);
    assert!(rep.structure.is_clifford_only);
    assert!(rep.structure.is_real_eligible);
    assert!(!rep.structure.is_product_state_eligible);
    assert_eq!(rep.structure.gate_histogram.get("h"), Some(&1));
    assert_eq!(rep.structure.gate_histogram.get("cx"), Some(&1));
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
    assert!(rep.to_string().contains("PRISM-Q Circuit Analysis"));

    let small_prod = CircuitBuilder::new(6).h(0).rz(0.3, 2).ry(0.7, 5).build();
    let rep = analyze(&small_prod).unwrap();
    assert_eq!(rep.plan, simulate(&small_prod).plan(Query::Run).unwrap());
    assert_eq!(rep.plan.backend, ResolvedBackend::ProductState);
    assert!(rep.structure.is_product_state_eligible);
    assert_eq!(rep.structure.max_interaction_distance, 0);
    assert_eq!(rep.structure.interaction_component_count, 6);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);

    let wide_prod = CircuitBuilder::new(40).h(0).rz(0.3, 15).ry(0.7, 39).build();
    let rep = analyze(&wide_prod).unwrap();
    assert_eq!(rep.plan, simulate(&wide_prod).plan(Query::Run).unwrap());
    assert_eq!(rep.plan.backend, ResolvedBackend::Decomposed);
    assert!(rep.structure.is_product_state_eligible);
    assert_eq!(rep.structure.interaction_component_count, 40);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
}

#[test]
fn ghz_1000_qubits_overflow_safe_and_non_executing() {
    let ghz = ghz_circuit(1000);
    let rep = analyze(&ghz).unwrap();
    assert_eq!(rep.plan, simulate(&ghz).plan(Query::Run).unwrap());
    assert_eq!(rep.plan.backend, ResolvedBackend::Stabilizer);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
    assert_eq!(rep.plan.exactness, PlannedExactness::Exact);
    assert_eq!(rep.structure.num_qubits, 1000);
    assert_eq!(rep.structure.gate_count, 1000);
    assert!(rep.structure.is_clifford_only);
    assert!(rep.structure.is_nearest_neighbor);
    assert_eq!(
        rep.resources.reference.complex_statevector.size,
        ByteSize::PowerOfTwo {
            multiplier: 1,
            exponent: 1004,
        }
    );
    assert_eq!(
        rep.resources.reference.complex_statevector.size.to_string(),
        "2^1004 bytes"
    );
    assert_eq!(
        rep.resources.reference.density_matrix.size,
        ByteSize::PowerOfTwo {
            multiplier: 1,
            exponent: 2004,
        }
    );
    assert!(
        rep.resources
            .reference
            .stabilizer_tableau
            .size
            .exact_bytes()
            .is_some()
    );
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::StabilizerExplainsCliffordEfficiency)
    );
    let text = rep.to_string();
    assert!(text.contains("2^1004 bytes"), "{text}");
    assert!(text.contains("Stabilizer"), "{text}");
}

#[test]
fn ghz_with_t_gate_and_qft() {
    let c = ghz_with_t(40);
    let rep = analyze(&c).unwrap();
    assert_eq!(rep.plan, simulate(&c).plan(Query::Run).unwrap());
    assert_eq!(rep.plan.backend, ResolvedBackend::Sparse);
    assert!(!rep.structure.is_clifford_only);
    assert!(rep.structure.is_clifford_plus_t);
    assert_eq!(rep.structure.t_gate_count, 1);
    assert_eq!(rep.structure.lowered_t_count, Some(1));
    assert_eq!(rep.structure.log2_support_bound, Some(1));
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::NonCliffordBlocksStabilizer)
    );

    let qft = qft_circuit(10);
    let rep = analyze(&qft).unwrap();
    assert_eq!(rep.plan, simulate(&qft).plan(Query::Run).unwrap());
    assert!(!rep.structure.is_clifford_only);
    assert!(rep.structure.max_interaction_distance > 1);
    assert!(!rep.structure.is_nearest_neighbor);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
}

#[test]
fn random_clifford_and_non_clifford_circuits() {
    let rc = random_clifford_circuit(24, 42);
    let rep = analyze(&rc).unwrap();
    assert_eq!(rep.plan, simulate(&rc).plan(Query::Run).unwrap());
    assert!(rep.structure.is_clifford_only);
    assert_eq!(rep.plan.backend, ResolvedBackend::Stabilizer);

    let rnc = random_circuit(8, 5, 42);
    let rep = analyze(&rnc).unwrap();
    assert_eq!(rep.plan, simulate(&rnc).plan(Query::Run).unwrap());
    assert!(!rep.structure.is_clifford_only);
    assert!(rep.structure.non_clifford_gate_count > 0);
}

#[test]
fn disconnected_vs_classically_linked_components() {
    // Pure disconnected blocks (10 Bell pairs = 20 qubits).
    let disc = independent_bell_pairs(10);
    let rep = analyze(&disc).unwrap();
    assert_eq!(rep.plan, simulate(&disc).plan(Query::Run).unwrap());
    assert_eq!(rep.structure.interaction_component_count, 10);
    assert_eq!(rep.structure.independent_component_count, 10);
    assert_eq!(rep.structure.independent_largest_component, 2);
    assert!(rep.structure.can_decompose_independently);
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::IndependentComponentsReduceMemory)
    );

    // Two disjoint quantum pairs coupled by classical feed-forward.
    let mut c = Circuit::new(4, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(1, 0);
    c.instructions.push(prism_q::Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: prism_q::circuit::smallvec![2],
    });
    c.add_gate(Gate::Cx, &[2, 3]);
    let rep = analyze(&c).unwrap();
    assert_eq!(rep.plan, simulate(&c).plan(Query::Run).unwrap());
    assert_eq!(rep.structure.interaction_component_count, 2);
    assert_eq!(rep.structure.interaction_component_sizes, vec![2, 2]);
    assert_eq!(rep.structure.independent_component_count, 1);
    assert_eq!(rep.structure.independent_component_sizes, vec![4]);
    assert!(
        rep.structure
            .independence_blockers
            .contains(&IndependenceBlocker::ClassicalFeedbackCoupling)
    );
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::ClassicalDependenciesLimitDecomposition)
    );

    // Disjoint quantum pairs sharing one classical measurement bit.
    let mut shared = Circuit::new(4, 1);
    shared.add_gate(Gate::H, &[0]);
    shared.add_gate(Gate::Cx, &[0, 1]);
    shared.add_measure(0, 0);
    shared.add_gate(Gate::H, &[2]);
    shared.add_gate(Gate::Cx, &[2, 3]);
    shared.add_measure(2, 0);
    let rep = analyze(&shared).unwrap();
    assert_eq!(rep.structure.interaction_component_count, 2);
    assert_eq!(rep.structure.independent_component_count, 1);
    assert!(
        rep.structure
            .independence_blockers
            .contains(&IndependenceBlocker::SharedClassicalBitWriter)
    );
}

#[test]
fn mps_nearest_neighbor_and_highly_entangling_circuits() {
    let nn = hardware_efficient_ansatz(22, 2, 42);
    let rep = simulate(&nn)
        .limits(
            Limits::new()
                .max_statevector_qubits(16)
                .auto_mps_bond_dim(64),
        )
        .analyze(Query::Marginals)
        .unwrap();
    assert_eq!(
        rep.plan,
        simulate(&nn)
            .limits(
                Limits::new()
                    .max_statevector_qubits(16)
                    .auto_mps_bond_dim(64)
            )
            .plan(Query::Marginals)
            .unwrap()
    );
    assert!(rep.structure.is_nearest_neighbor);
    assert!(rep.structure.exact_1d_mps_bond.is_some());
    assert_eq!(rep.plan.backend, ResolvedBackend::Mps);
    // Approximate MPS within memory limits is still Feasible (exactness != feasibility).
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);

    // Highly entangling non-nearest-neighbor circuit above statevector cap.
    let mut ent = Circuit::new(32, 0);
    for q in 0..32 {
        ent.add_gate(Gate::Ry(0.4), &[q]);
    }
    for i in 0..16 {
        ent.add_gate(Gate::Cx, &[i, i + 16]);
    }
    for i in 0..31 {
        ent.add_gate(Gate::Cx, &[i, (i * 7 + 3) % 32]);
    }
    let req = simulate(&ent).limits(Limits::new().max_statevector_qubits(16));
    let rep = req.analyze(Query::Marginals).unwrap();
    assert_eq!(rep.plan, req.plan(Query::Marginals).unwrap());
    assert!(!rep.structure.is_nearest_neighbor);
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::NonNearestNeighborAffectsMps)
    );
}

#[test]
fn noisy_and_dynamic_circuits() {
    let mut c = CircuitBuilder::new(3).h(0).cx(0, 1).cx(1, 2).build();
    c.measure_all();
    let model = NoiseModel::uniform_depolarizing(&c, 0.01);

    // Auto + Run under noise fails (requires DensityMatrix or trajectories).
    let req = simulate(&c).noise(&model);
    let rep = req.analyze(Query::Run).unwrap();
    assert_eq!(rep.plan, req.plan(Query::Run).unwrap());
    assert!(rep.structure.has_noise);
    assert_eq!(rep.feasibility.status, Feasibility::Infeasible);
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::ConsiderNoisyTrajectories)
    );

    // DensityMatrix + Run under noise succeeds.
    let dm_req = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&model);
    let dm_rep = dm_req.analyze(Query::Run).unwrap();
    assert_eq!(dm_rep.plan, dm_req.plan(Query::Run).unwrap());
    assert_eq!(dm_rep.feasibility.status, Feasibility::Feasible);

    // Dynamic circuit with mid-circuit measurement and reset.
    let mut dyn_c = Circuit::new(2, 2);
    dyn_c.add_gate(Gate::H, &[0]);
    dyn_c.add_measure(0, 0);
    dyn_c.add_reset(0);
    dyn_c.add_gate(Gate::Cx, &[0, 1]);
    dyn_c.add_measure(1, 1);
    let rep = simulate(&dyn_c).analyze(Query::Shots(1000)).unwrap();
    assert_eq!(rep.plan, simulate(&dyn_c).plan(Query::Shots(1000)).unwrap());
    assert!(rep.structure.has_dynamic_ops);
    assert!(rep.structure.has_mid_circuit_measurements);
    assert_eq!(rep.structure.reset_count, 1);
    assert_eq!(rep.structure.measurement_count, 2);
}

#[test]
fn explicit_incompatible_insufficient_memory_oversized_probs_and_require_exact() {
    // Explicit incompatible backend: Stabilizer on non-Clifford circuit.
    let non_cliff = CircuitBuilder::new(3).h(0).t(0).cx(0, 1).build();
    let req = simulate(&non_cliff).backend(BackendKind::Stabilizer);
    let rep = req.analyze(Query::Run).unwrap();
    assert_eq!(rep.plan, req.plan(Query::Run).unwrap());
    assert_eq!(rep.feasibility.status, Feasibility::Infeasible);
    assert!(
        rep.feasibility
            .reasons
            .iter()
            .any(|r| r.code == FeasibilityReasonCode::IncompatibleBackend)
    );

    // Insufficient memory for explicit Statevector.
    let req = simulate(&non_cliff)
        .backend(BackendKind::Statevector)
        .limits(Limits::new().max_statevector_qubits(2));
    let rep = req.analyze(Query::Run).unwrap();
    assert_eq!(rep.plan, req.plan(Query::Run).unwrap());
    assert_eq!(rep.feasibility.status, Feasibility::Infeasible);
    assert!(
        rep.feasibility
            .reasons
            .iter()
            .any(|r| r.code == FeasibilityReasonCode::ResourceLimitExceeded)
    );
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::IncreaseResourceLimit)
    );

    // Oversized probability output.
    let req = simulate(&non_cliff)
        .backend(BackendKind::Statevector)
        .limits(Limits::new().max_probability_qubits(2));
    let rep = req.analyze(Query::Run).unwrap();
    assert_eq!(rep.plan, req.plan(Query::Run).unwrap());
    assert_eq!(rep.feasibility.status, Feasibility::Infeasible);
    assert!(
        rep.feasibility
            .reasons
            .iter()
            .any(|r| r.code == FeasibilityReasonCode::OutputDimensionExceedsLimit)
    );
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::UseMarginalsInsteadOfFullProbabilities)
    );

    // Exactness restriction rejecting approximate MPS above statevector cap.
    let wide = hardware_efficient_ansatz(24, 3, 42);
    let req = simulate(&wide)
        .limits(Limits::new().max_statevector_qubits(16))
        .require_exact();
    let rep = req.analyze(Query::Marginals).unwrap();
    assert_eq!(rep.plan, req.plan(Query::Marginals).unwrap());
    assert_eq!(rep.feasibility.status, Feasibility::Infeasible);
    assert!(
        rep.feasibility
            .reasons
            .iter()
            .any(|r| r.code == FeasibilityReasonCode::ExactnessConstraintViolated)
    );
    assert!(
        rep.recommendations
            .iter()
            .any(|r| r.code == RecommendationCode::RelaxExactnessRequirement)
    );

    // Unknown planner peak_memory (fusion active at >=10 qubits) does NOT imply infeasible.
    let fused_sv = random_circuit(12, 3, 42);
    let req = simulate(&fused_sv).backend(BackendKind::Statevector);
    let rep = req.analyze(Query::Run).unwrap();
    assert_eq!(rep.plan.peak_memory.kind, MemoryEstimateKind::Unknown);
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
}

#[test]
fn overflow_boundaries_and_parameterized_circuits() {
    // ByteSize overflow boundaries.
    assert_eq!(ByteSize::scaled_pow2(16, 1000).exact_bytes(), None);
    assert_eq!(
        ByteSize::scaled_pow2(16, 1000),
        ByteSize::PowerOfTwo {
            multiplier: 1,
            exponent: 1004,
        }
    );
    assert_eq!(ByteSize::scaled_pow2(16, u64::MAX), ByteSize::Unknown);
    assert_eq!(
        ByteSize::Exact(u128::MAX).checked_add(ByteSize::Exact(1)),
        ByteSize::Unknown
    );
    assert!((ByteSize::pow2(1004).log2_bytes().unwrap() - 1004.0).abs() < 1e-12);

    // Parameterized circuit with gradient query.
    let (circuit, params) = CircuitBuilder::new(4)
        .ry(0.2, 0)
        .param(0)
        .cx(0, 1)
        .rz(0.3, 1)
        .param(1)
        .cx(1, 2)
        .ry(0.4, 2)
        .param(2)
        .cx(2, 3)
        .build_parametric();
    let ham =
        PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0), PauliTerm::z(3)])]).unwrap();
    let query = Query::Gradient {
        hamiltonian: &ham,
        parameters: &params,
    };
    let req = simulate(&circuit);
    let rep = req.analyze(query).unwrap();
    assert_eq!(rep.plan, req.plan(query).unwrap());
    assert_eq!(rep.structure.parameterized_gate_count, 3);
    assert_eq!(rep.structure.linked_parameter_count, Some(3));
    assert_eq!(rep.query.num_parameters, Some(3));
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);

    // Invalid query input returns Err just like plan().
    let bad_obs = vec![vec![PauliTerm::z(99)]];
    assert!(matches!(
        req.analyze(Query::Expectation(&bad_obs)),
        Err(PrismError::InvalidQubit { .. })
    ));
}

#[test]
fn detailed_mode_candidates_and_json_output() {
    let bell = CircuitBuilder::new(2).h(0).cx(0, 1).build();
    let light = analyze(&bell).unwrap();
    assert_eq!(light.mode, AnalysisMode::Lightweight);
    assert!(light.candidates.is_empty());

    let detailed = analyze_detailed(&bell).unwrap();
    assert_eq!(detailed.mode, AnalysisMode::Detailed);
    assert_eq!(detailed.plan, light.plan);
    assert!(!detailed.candidates.is_empty());
    assert!(
        detailed
            .candidates
            .iter()
            .any(|c| c.backend == ResolvedBackend::Stabilizer && c.selected && c.eligible)
    );
    assert!(
        detailed
            .candidates
            .iter()
            .any(|c| c.backend == ResolvedBackend::ProductState && !c.eligible)
    );
    assert!(
        detailed
            .candidates
            .iter()
            .any(|c| c.backend == ResolvedBackend::Statevector && c.eligible && !c.selected)
    );

    let detailed_text = detailed.display_detailed().to_string();
    assert!(detailed_text.contains("Candidate Backends"));
    assert!(detailed_text.contains("Structure Details"));
    assert!(detailed_text.contains("Resource Breakdown"));

    let json = detailed.to_json();
    assert!(json.starts_with('{') && json.ends_with('}'));
    assert!(json.contains("\"feasibility\""));
    assert!(json.contains("\"candidates\""));
    assert!(json.contains("\"recommendations\""));
}

#[test]
fn does_not_execute_huge_shot_or_wide_circuit() {
    // 100M shots on a 500-qubit GHZ would take a very long time if executed;
    // analysis completes immediately without executing.
    let ghz = ghz_circuit(500);
    let query = Query::Shots(100_000_000);
    let rep = simulate(&ghz).analyze(query).unwrap();
    assert_eq!(rep.plan, simulate(&ghz).plan(query).unwrap());
    assert_eq!(rep.query.num_shots, Some(100_000_000));
    assert_eq!(rep.feasibility.status, Feasibility::Feasible);
}

#[test]
fn property_parity_with_planner_across_generated_requests() {
    let mut rng = StdRng::seed_from_u64(42);
    let backends = [
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::ProductState,
        BackendKind::Mps { max_bond_dim: 16 },
        BackendKind::DensityMatrix,
        BackendKind::Factored,
        BackendKind::TensorNetwork,
        BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 1e-6,
                max_terms: 64,
            },
        },
        BackendKind::StochasticPauli { num_samples: 32 },
    ];

    for case in 0..40 {
        let n = rng.random_range(1..=6);
        let depth = rng.random_range(0..=8);
        let mut c = Circuit::new(n, n);
        let clifford_only = case % 3 == 0;
        for _ in 0..depth {
            let q = rng.random_range(0..n);
            if n >= 2 && rng.random_bool(0.4) {
                let mut q2 = rng.random_range(0..n);
                while q2 == q {
                    q2 = rng.random_range(0..n);
                }
                c.add_gate(
                    if rng.random_bool(0.5) {
                        Gate::Cx
                    } else {
                        Gate::Cz
                    },
                    &[q, q2],
                );
            } else if clifford_only {
                let g = match rng.random_range(0..4) {
                    0 => Gate::H,
                    1 => Gate::S,
                    2 => Gate::X,
                    _ => Gate::Z,
                };
                c.add_gate(g, &[q]);
            } else {
                let g = match rng.random_range(0..5) {
                    0 => Gate::H,
                    1 => Gate::T,
                    2 => Gate::Rx(0.3),
                    3 => Gate::Ry(0.4),
                    _ => Gate::Rz(0.5),
                };
                c.add_gate(g, &[q]);
            }
        }
        if case % 4 == 0 {
            for q in 0..n {
                c.add_measure(q, q);
            }
        }

        let kind = backends[case % backends.len()].clone();
        let require_exact = case % 5 == 0;
        let max_sv = rng.random_range(2..=8);
        let limits = Limits::new()
            .max_statevector_qubits(max_sv)
            .max_probability_qubits(max_sv);

        let noise = (case % 7 == 0).then(|| NoiseModel::uniform_depolarizing(&c, 0.01));

        let init_amps = (case % 9 == 0 && noise.is_none()).then(|| {
            let mut v = vec![Complex64::new(0.0, 0.0); 1usize << n];
            v[0] = Complex64::new(1.0, 0.0);
            v
        });

        let mut req = simulate(&c).backend(kind).limits(limits);
        if require_exact {
            req = req.require_exact();
        }
        if let Some(ref m) = noise {
            req = req.noise(m);
        }
        if let Some(ref amps) = init_amps {
            req = req.initial_state(amps);
        }

        let obs = vec![vec![PauliTerm::z(0)]];
        let p_obs = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();
        let params = Parameters::all_rotations(&c);
        let sub = vec![0usize];
        let ensemble = ShadowEnsemble::LocalPauli;

        let queries = [
            Query::Run,
            Query::Shots(16),
            Query::Counts(16),
            Query::Marginals,
            Query::Expectation(&obs),
            Query::Observable(&p_obs),
            Query::StateVector,
            Query::ReducedDensityMatrix(&sub),
            Query::ClassicalShadows {
                ensemble: &ensemble,
                num_snapshots: 8,
            },
        ];

        for query in queries {
            let expected = req.plan(query);
            let actual = req.analyze_with(query, AnalysisOptions::lightweight());
            match (expected, actual) {
                (Ok(p), Ok(rep)) => {
                    assert_eq!(rep.plan, p, "case {case} query {query:?}");
                    if p.would_fail.is_some() {
                        assert_eq!(rep.feasibility.status, Feasibility::Infeasible);
                    }
                }
                (Err(e1), Err(e2)) => assert_eq!(e1, e2, "case {case} query {query:?}"),
                (e1, e2) => panic!("case {case} query {query:?} diverged: {e1:?} vs {e2:?}"),
            }
        }

        if params.num_slots() > 0
            && c.has_terminal_measurements_only()
            && c.measurement_map().is_empty()
        {
            let gq = Query::Gradient {
                hamiltonian: &p_obs,
                parameters: &params,
            };
            let expected = req.plan(gq);
            let actual = req.analyze(gq);
            match (expected, actual) {
                (Ok(p), Ok(rep)) => assert_eq!(rep.plan, p),
                (Err(e1), Err(e2)) => assert_eq!(e1, e2),
                (e1, e2) => panic!("case {case} gradient diverged: {e1:?} vs {e2:?}"),
            }
        }
    }
}

#[test]
fn wide_ghz_run_host_memory_is_exact_and_pow2_add_combines_close_exponents() {
    let ghz = ghz_circuit(1000);
    let rep = analyze(&ghz).unwrap();
    assert_eq!(
        rep.resources.selected_route.output_allocation.size,
        ByteSize::Exact(0)
    );
    assert_eq!(
        rep.resources.selected_route.host_memory.size,
        rep.resources.selected_route.state_storage.size
    );
    assert_eq!(
        rep.resources.selected_route.total_estimated.size,
        rep.resources.selected_route.state_storage.size
    );
    assert!(
        rep.resources
            .selected_route
            .host_memory
            .size
            .exact_bytes()
            .is_some()
    );

    let sum = ByteSize::scaled_pow2(16, 1000).checked_add(ByteSize::scaled_pow2(8, 1000));
    assert_eq!(
        sum,
        ByteSize::PowerOfTwo {
            multiplier: 3,
            exponent: 1003,
        }
    );
}

#[test]
fn gradient_host_memory_includes_adjoint_workspace() {
    let mut b = CircuitBuilder::new(6);
    b.ry(0.3, 0).param(0);
    for q in 0..5 {
        b.cx(q, q + 1);
    }
    b.t(0);
    let (c, params) = b.build_parametric();
    let h = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let query = Query::Gradient {
        hamiltonian: &h,
        parameters: &params,
    };

    let rep = simulate(&c)
        .backend(BackendKind::Statevector)
        .analyze(query)
        .unwrap();
    let sv_bytes = 16u128 << 6;
    assert_eq!(
        rep.resources.selected_route.state_storage.size,
        ByteSize::Exact(sv_bytes)
    );
    assert_eq!(
        rep.resources.selected_route.workspace.size,
        ByteSize::Exact(sv_bytes)
    );
    let host_bytes = rep
        .resources
        .selected_route
        .host_memory
        .size
        .exact_bytes()
        .expect("exact host memory");
    assert!(host_bytes >= 2 * sv_bytes);
}

#[test]
fn detailed_candidates_honor_explicit_parameterized_and_bounded_backends() {
    let mut c = ghz_circuit(4);
    c.add_gate(Gate::T, &[0]);

    let mps_rep = simulate(&c)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .analyze_detailed(Query::Run)
        .unwrap();
    let mps_selected: Vec<_> = mps_rep
        .candidates
        .iter()
        .filter(|cand| cand.selected)
        .collect();
    assert_eq!(mps_selected.len(), 1);
    assert_eq!(mps_selected[0].backend, ResolvedBackend::Mps);
    assert_eq!(
        mps_selected[0].configuration.as_deref(),
        Some("max_bond_dim=16")
    );

    let tnb_rep = simulate(&c)
        .backend(BackendKind::TensorNetworkBounded { tolerance: 1e-4 })
        .analyze_detailed(Query::Marginals)
        .unwrap();
    let tnb_selected: Vec<_> = tnb_rep
        .candidates
        .iter()
        .filter(|cand| cand.selected)
        .collect();
    assert_eq!(tnb_selected.len(), 1);
    assert_eq!(tnb_selected[0].backend, ResolvedBackend::TensorNetwork);
    assert_eq!(
        tnb_selected[0].configuration.as_deref(),
        Some("tolerance=0.0001")
    );
    assert!(
        tnb_rep
            .candidates
            .iter()
            .any(|cand| cand.backend == ResolvedBackend::TensorNetwork && !cand.selected)
    );
}

#[test]
fn intra_component_conditional_with_shared_writer_avoids_false_feedback_blocker() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);
    c.instructions.push(prism_q::Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: prism_q::circuit::smallvec![0],
    });
    c.add_measure(0, 1);
    c.add_gate(Gate::H, &[1]);
    c.add_measure(1, 1);

    let rep = analyze(&c).unwrap();
    assert_eq!(rep.structure.interaction_component_count, 2);
    assert_eq!(rep.structure.independent_component_count, 1);
    assert!(
        rep.structure
            .independence_blockers
            .contains(&IndependenceBlocker::SharedClassicalBitWriter)
    );
    assert!(
        !rep.structure
            .independence_blockers
            .contains(&IndependenceBlocker::ClassicalFeedbackCoupling)
    );
}

#[test]
fn prefused_multi_fused_and_batch_rzz_preserve_interaction_structure() {
    let id = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ];
    let mut c1 = Circuit::new(4, 0);
    c1.add_gate(
        Gate::MultiFused(Box::new(prism_q::gates::MultiFusedData::new(vec![
            (0, id),
            (1, id),
            (2, id),
            (3, id),
        ]))),
        &[0, 1, 2, 3],
    );
    let rep1 = analyze(&c1).unwrap();
    assert!(!rep1.structure.has_entangling_gates);
    assert_eq!(rep1.structure.interaction_component_count, 4);
    assert_eq!(rep1.structure.max_interaction_distance, 0);

    let mut c2 = Circuit::new(4, 0);
    c2.add_gate(
        Gate::BatchRzz(Box::new(prism_q::gates::BatchRzzData::new(vec![
            (0, 1, 0.5),
            (2, 3, 0.5),
        ]))),
        &[0, 1, 2, 3],
    );
    let rep2 = analyze(&c2).unwrap();
    assert!(rep2.structure.has_entangling_gates);
    assert_eq!(rep2.structure.interaction_component_count, 2);
    assert_eq!(rep2.structure.max_interaction_distance, 1);
}

#[test]
fn decomposed_mixed_clifford_and_non_clifford_blocks_size_per_component() {
    let mut c = Circuit::new(20, 0);
    // 16-qubit Clifford GHZ block on qubits 0..16
    c.add_gate(Gate::H, &[0]);
    for q in 0..15 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    // 4-qubit non-Clifford block on qubits 16..20
    c.add_gate(Gate::H, &[16]);
    c.add_gate(Gate::Ry(0.3), &[16]);
    for q in 16..19 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let rep = simulate(&c).analyze(Query::Run).unwrap();
    assert_eq!(rep.plan.backend, ResolvedBackend::Decomposed);
    let est = rep
        .resources
        .selected_route
        .state_storage
        .size
        .exact_bytes()
        .expect("exact decomposed estimate");
    let dense_both = (16u128 << 16) + (16u128 << 4);
    assert!(
        est < dense_both,
        "16q Clifford block should be sized as a stabilizer tableau, got {est} vs {dense_both}"
    );
}

#[test]
fn json_schema_uses_flat_estimates_snake_case_rule_and_alternatives() {
    let c = ghz_circuit(4);
    let rep = analyze_detailed(&c).unwrap();
    let json = rep.to_json();
    assert!(json.contains("\"size_kind\":"));
    assert!(json.contains("\"log2_bytes\":"));
    assert!(json.contains("\"alternatives\":"));
    assert!(json.contains("\"rule\":\"clifford_only\""));
}
