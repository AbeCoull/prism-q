use super::*;

#[test]
fn run_direct_families_match_the_unfused_statevector() {
    let cases = [
        (dense(6), ResolvedBackend::Statevector),
        (single_qubit_rotations(5), ResolvedBackend::ProductState),
        (clifford(6), ResolvedBackend::Stabilizer),
    ];
    for (circuit, backend) in cases {
        let route = plan_probability_route(
            &BackendKind::Auto,
            &circuit,
            &ResolvedLimits::process_default(),
        );
        assert_eq!(probability_route_key(&route), "ProbabilityRoute::Direct");
        let (_, partial) = analyze_independence(&circuit);
        assert_eq!(
            execution_plan_key(&resolve(
                &BackendKind::Auto,
                &circuit,
                partial,
                &ResolvedLimits::process_default()
            )),
            "ExecutionPlan::Backend"
        );
        let (probs, metadata) = run_probs(&circuit, BackendKind::Auto);
        assert_eq!(resolved_key(&metadata.backend), resolved_key(&backend));
        assert_close(
            resolved_key(&backend),
            &probs,
            &unfused_probs(&circuit),
            EPS,
        );
    }

    // A 6-qubit block and a 2-qubit block: too lopsided to decompose, so the
    // register runs as one factored state.
    let mut partial = dense(6);
    partial.num_qubits = 8;
    partial.add_gate(Gate::Ry(0.7), &[6]);
    partial.add_gate(Gate::Cx, &[6, 7]);
    partial.add_gate(Gate::T, &[7]);
    let (probs, metadata) = run_probs(&partial, BackendKind::Auto);
    assert_eq!(metadata.backend, ResolvedBackend::Factored);
    assert_close("factored", &probs, &unfused_probs(&partial), EPS);
}

#[test]
fn run_explicit_backends_match_the_unfused_statevector() {
    let circuit = dense(6);
    let want = unfused_probs(&circuit);
    let kinds = [
        (BackendKind::Sparse, ResolvedBackend::Sparse),
        (BackendKind::Mps { max_bond_dim: 64 }, ResolvedBackend::Mps),
        (BackendKind::Mpo { max_bond_dim: 64 }, ResolvedBackend::Mpo),
        (
            BackendKind::Camps { max_bond_dim: 64 },
            ResolvedBackend::Camps,
        ),
        (BackendKind::TensorNetwork, ResolvedBackend::TensorNetwork),
        (
            BackendKind::TensorNetworkBounded { tolerance: 1e-12 },
            ResolvedBackend::TensorNetwork,
        ),
        (
            BackendKind::TensorNetworkBp { max_bond_dim: 64 },
            ResolvedBackend::TensorNetworkBp,
        ),
        (BackendKind::DensityMatrix, ResolvedBackend::DensityMatrix),
        (BackendKind::Statevector, ResolvedBackend::Statevector),
    ];
    for (kind, backend) in kinds {
        let label = format!("{kind:?}");
        let (probs, metadata) = run_probs(&circuit, kind);
        assert_eq!(metadata.backend, backend, "{label}");
        assert_close(&label, &probs, &want, 1e-9);
    }
}

#[test]
fn run_decomposed_matches_the_unfused_statevector() {
    let mut circuit = dense(4);
    circuit.num_qubits = 8;
    for q in 4..8 {
        circuit.add_gate(Gate::Ry(0.2 * q as f64), &[q]);
    }
    for q in 4..7 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::T, &[5]);
    let route = plan_probability_route(
        &BackendKind::Auto,
        &circuit,
        &ResolvedLimits::process_default(),
    );
    assert_eq!(
        probability_route_key(&route),
        "ProbabilityRoute::Decomposed"
    );
    let (probs, metadata) = run_probs(&circuit, BackendKind::Auto);
    assert_eq!(metadata.backend, ResolvedBackend::Decomposed);
    assert_close("decomposed", &probs, &unfused_probs(&circuit), EPS);
}

fn bell_pairs(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
        circuit.add_gate(Gate::S, &[q + 1]);
    }
    circuit
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn run_factored_stabilizer_matches_the_unfused_statevector() {
    let circuit = bell_pairs(8);
    let route = plan_probability_route(
        &BackendKind::Auto,
        &circuit,
        &ResolvedLimits::process_default(),
    );
    assert_eq!(
        probability_route_key(&route),
        "ProbabilityRoute::FactoredStabilizer"
    );
    let (probs, metadata) = run_probs(&circuit, BackendKind::Auto);
    assert_eq!(metadata.backend, ResolvedBackend::FactoredStabilizer);
    assert_close("factored stabilizer", &probs, &unfused_probs(&circuit), EPS);
}

#[test]
fn run_temporal_clifford_matches_the_unfused_statevector() {
    let n = 8;
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::H, &[0]);
    for _ in 0..3 {
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3 + 0.05 * q as f64), &[q]);
    }
    let route = plan_probability_route(
        &BackendKind::Auto,
        &circuit,
        &ResolvedLimits::process_default(),
    );
    assert_eq!(
        probability_route_key(&route),
        "ProbabilityRoute::TemporalClifford"
    );
    let (probs, _) = run_probs(&circuit, BackendKind::Auto);
    assert_close("temporal clifford", &probs, &unfused_probs(&circuit), EPS);
}

#[test]
fn run_stabilizer_rank_matches_the_unfused_statevector() {
    let circuit = clifford_t(5, 2);
    let (_, partial) = analyze_independence(&circuit);
    assert_eq!(
        execution_plan_key(&resolve(
            &BackendKind::StabilizerRank,
            &circuit,
            partial,
            &ResolvedLimits::process_default()
        )),
        "ExecutionPlan::StabilizerRank"
    );
    let (probs, metadata) = run_probs(&circuit, BackendKind::StabilizerRank);
    assert_eq!(metadata.backend, ResolvedBackend::StabilizerRank);
    assert_close("stabilizer rank", &probs, &unfused_probs(&circuit), EPS);
}

#[test]
fn run_fermionic_gaussian_matches_the_unfused_statevector() {
    use crate::engines::fermionic_gaussian::{add_bdg, add_fsim, add_givens};
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::X, &[0]);
    add_givens(&mut circuit, 0, 0.55);
    add_bdg(&mut circuit, 2, 0.42);
    add_fsim(&mut circuit, 1, 0.37, 0.25);
    let kind = BackendKind::FermionicGaussian { max_rank: 16 };
    let (_, partial) = analyze_independence(&circuit);
    assert_eq!(
        execution_plan_key(&resolve(
            &kind,
            &circuit,
            partial,
            &ResolvedLimits::process_default()
        )),
        "ExecutionPlan::FermionicGaussian"
    );
    let (probs, metadata) = run_probs(&circuit, kind);
    assert_eq!(metadata.backend, ResolvedBackend::FermionicGaussian);
    assert!(metadata.is_exact());
    assert_close("fermionic gaussian", &probs, &unfused_probs(&circuit), EPS);
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "past the full probability cap the branch fallback needs millions of terms"
)]
fn run_stabilizer_rank_holds_its_probability_cap() {
    let cap = stabilizer_rank::MAX_PROBABILITY_REGISTER_QUBITS;
    for (width, register) in [(cap, true), (cap + 1, false)] {
        let mut circuit = Circuit::new(width, 0);
        for q in 0..width {
            circuit.add_gate(Gate::H, &[q]);
            circuit.add_gate(Gate::T, &[q]);
        }
        for q in 0..width {
            circuit.add_gate(Gate::Cx, &[q, (q + 1) % width]);
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(Gate::T, &[0]);
        let sr = stabilizer_rank::run_stabilizer_rank(&circuit, SEED).unwrap();
        assert_eq!(sr.num_terms == 1 << width, register, "{width} qubits");
        assert_close(
            "stabilizer rank cap",
            &sr.probabilities,
            &unfused_probs(&circuit),
            EPS,
        );
    }
}

#[test]
fn run_declines_the_pauli_engines_cleanly() {
    let circuit = clifford_t(4, 1);
    let kinds = [
        BackendKind::StochasticPauli { num_samples: 64 },
        BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        },
        BackendKind::PauliPath {
            epsilon: 0.0,
            max_terms: 0,
        },
    ];
    let mut seen = Vec::new();
    for kind in kinds {
        seen.push(execution_plan_key(&resolve(
            &kind,
            &circuit,
            false,
            &ResolvedLimits::process_default(),
        )));
        let err = simulate(&circuit).backend(kind.clone()).seed(SEED).run();
        assert!(
            matches!(err, Err(PrismError::IncompatibleBackend { .. })),
            "{kind:?}: {err:?}"
        );
    }
    assert_eq!(
        seen,
        [
            "ExecutionPlan::StochasticPauli",
            "ExecutionPlan::DeterministicPauli",
            "ExecutionPlan::PauliPath"
        ]
    );
}

#[test]
fn noisy_run_reads_the_exact_mixture() {
    // X then a bit flip of rate p: P(1) = 1 - p, <Z> = 2p - 1, and the shot
    // record carries the same rate.
    let p = 0.2;
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let noise = noise_on_every_gate(
        &circuit,
        NoiseChannel::Pauli {
            px: p,
            py: 0.0,
            pz: 0.0,
        },
    );
    // Flip rates compose: q0 flips once (after X) and again (after CX); q1
    // inherits the first flip and takes its own.
    let flip0 = 2.0 * p * (1.0 - p);
    let p0_one = 1.0 - flip0;
    let dm = BackendKind::DensityMatrix;

    let run = simulate(&circuit)
        .backend(dm.clone())
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(run.metadata.backend, ResolvedBackend::DensityMatrix);
    let probs = run.probabilities.unwrap().to_vec();
    assert!((marginals_of(&probs, 2)[1] - p0_one).abs() < EPS);

    let marginals = simulate(&circuit)
        .backend(dm.clone())
        .noise(&noise)
        .seed(SEED)
        .marginals()
        .unwrap();
    assert!((marginals.marginals[0].1 - p0_one).abs() < EPS);

    let z0 = simulate(&circuit)
        .backend(dm.clone())
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&[vec![PauliTerm::z(0)]])
        .unwrap();
    assert!((z0[0] - (1.0 - 2.0 * p0_one)).abs() < EPS);

    let rho = simulate(&circuit)
        .backend(dm.clone())
        .noise(&noise)
        .seed(SEED)
        .reduced_density_matrix(&[0])
        .unwrap();
    assert!((rho.data[3].re - p0_one).abs() < EPS);
    assert!(rho.data[1].norm() < EPS);

    let mut measured = circuit.clone();
    measured.add_measure(0, 0);
    measured.add_measure(1, 1);
    let mut measured_noise = noise.clone();
    measured_noise.after_gate.extend([Vec::new(), Vec::new()]);
    let shots = 4000;
    let result = simulate(&measured)
        .backend(dm)
        .noise(&measured_noise)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::DensityMatrix);
    assert_counts_follow("dm shots", &shot_counts(&result), &probs, shots);
}

#[test]
fn initial_state_terminals_match_the_unfused_statevector() {
    let n = 4;
    let start: Vec<Complex64> = (0..1 << n)
        .map(|j| Complex64::new(1.0 + j as f64, 0.5 * j as f64))
        .collect();
    let norm = start.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    let start: Vec<Complex64> = start.iter().map(|a| a / norm).collect();
    let circuit = dense(n);

    let mut oracle = StatevectorBackend::new(SEED);
    oracle.init_from_amplitudes(start.clone(), 0).unwrap();
    for instruction in &circuit.instructions {
        oracle.apply(instruction).unwrap();
    }
    let state = oracle.export_statevector().unwrap();
    let probs: Vec<f64> = state.iter().map(|a| a.norm_sqr()).collect();

    let run = simulate(&circuit)
        .initial_state(&start)
        .seed(SEED)
        .run()
        .unwrap();
    assert_close(
        "initial run",
        &run.probabilities.unwrap().to_vec(),
        &probs,
        EPS,
    );

    let marginals = simulate(&circuit)
        .initial_state(&start)
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_close(
        "initial marginals",
        &flatten(&marginals.marginals),
        &marginals_of(&probs, n),
        EPS,
    );

    let obs = observables(n);
    let values = simulate(&circuit)
        .initial_state(&start)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let want: Vec<f64> = obs.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close("initial expectations", &values, &want, EPS);

    let measured = measure_all(&circuit);
    let shots = 4000;
    let result = simulate(&measured)
        .initial_state(&start)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_counts_follow("initial shots", &shot_counts(&result), &probs, shots);
}

#[test]
fn run_batch_split_matches_the_unfused_statevector() {
    let circuits: Vec<Circuit> = (3..7).map(dense).collect();
    #[cfg(feature = "parallel")]
    assert!(runs_split_across_workers(&BackendKind::Auto, 6));
    let outcomes = run_batch(&circuits, BackendKind::Auto, SEED).unwrap();
    for (circuit, outcome) in circuits.iter().zip(outcomes) {
        assert_close(
            "batch",
            &outcome.probabilities.unwrap().to_vec(),
            &unfused_probs(circuit),
            EPS,
        );
    }
}

#[test]
fn probabilities_of_matches_the_unfused_statevector() {
    let circuit = dense(5);
    let probs = unfused_probs(&circuit);
    let got = simulate(&circuit)
        .seed(SEED)
        .probabilities_of(&[3, 1])
        .unwrap();
    let mut want = vec![0.0; 4];
    for (j, p) in probs.iter().enumerate() {
        want[((j >> 3) & 1) | (((j >> 1) & 1) << 1)] += p;
    }
    assert_close("probabilities_of", &got, &want, EPS);
}

// ---------------------------------------------------------------------------
// Shot routes.
// ---------------------------------------------------------------------------
