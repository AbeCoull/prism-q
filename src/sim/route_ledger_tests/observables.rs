use super::*;

#[test]
fn marginal_routes_match_the_unfused_statevector() {
    // Explicit kinds, so neither the Pauli nor the tensor route of `Auto` answers.
    // The stabilizer answers natively; a decomposed register has no single backend
    // to ask and reads the merged distribution.
    let cases = [
        (
            clifford(6),
            BackendKind::Stabilizer,
            ResolvedBackend::Stabilizer,
        ),
        (
            decomposable(8),
            BackendKind::Factored,
            ResolvedBackend::Decomposed,
        ),
    ];
    for (circuit, kind, backend) in cases {
        let result = simulate(&circuit)
            .backend(kind)
            .seed(SEED)
            .marginals()
            .unwrap();
        assert_eq!(result.metadata.backend, backend);
        assert_close(
            resolved_key(&backend),
            &flatten(&result.marginals),
            &marginals_of(&unfused_probs(&circuit), circuit.num_qubits),
            EPS,
        );
    }
}

#[test]
fn pauli_engine_marginals_match_the_unfused_statevector() {
    let circuit = clifford_t(5, 2);
    let want = marginals_of(&unfused_probs(&circuit), 5);
    let spd = simulate(&circuit)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        })
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(spd.metadata.backend, ResolvedBackend::DeterministicPauli);
    assert_close("spd", &flatten(&spd.marginals), &want, EPS);

    let samples = 20_000;
    let spp = simulate(&circuit)
        .backend(BackendKind::StochasticPauli {
            num_samples: samples,
        })
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(spp.metadata.backend, ResolvedBackend::StochasticPauli);
    assert_close("spp", &flatten(&spp.marginals), &want, 0.05);
}

/// Every qubit anchored by `H T`, a CX ladder, then 21 more T gates: each is an excess
/// rotation with a `Z` axis along the ladder, so one register part spans all 22 qubits with
/// more excess rotations than it propagates, and the register parts decline. The axes
/// commute with every `Z` marginal, so the Pauli sum stays at one term.
fn register_declined() -> Circuit {
    let n = 22;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::Cx, &[n - 1, 0]);
    for i in 0..21 {
        let q = (7 * i + 3) % n;
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_gate(Gate::Cx, &[q, (q + 11) % n]);
    }
    circuit
}

#[test]
fn auto_spd_marginals_match_the_unfused_statevector() {
    let circuit = register_declined();
    let result = simulate(&circuit).seed(SEED).marginals().unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::DeterministicPauli);
    assert_close(
        "auto spd",
        &flatten(&result.marginals),
        &marginals_of(&unfused_probs(&circuit), circuit.num_qubits),
        EPS,
    );
}

#[test]
fn auto_register_parts_match_the_unfused_statevector() {
    let n = 12;
    let circuit = clifford_t(n, 4);
    let state = unfused_state(&circuit);
    let probs = unfused_probs(&circuit);

    let obs = observables(n);
    let result = simulate(&circuit)
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::StabilizerRank);
    let want: Vec<f64> = obs.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close("expectations", &result.values, &want, EPS);

    let marginals = simulate(&circuit).seed(SEED).marginals().unwrap();
    assert_eq!(marginals.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_close(
        "marginals",
        &flatten(&marginals.marginals),
        &marginals_of(&probs, n),
        EPS,
    );

    let qubits = [5, 0, 11];
    assert!(
        decide_register_subset(&circuit, &qubits, &ResolvedLimits::process_default()).is_some()
    );
    let mut want = vec![0.0; 8];
    for (index, p) in probs.iter().enumerate() {
        let key = qubits
            .iter()
            .enumerate()
            .fold(0, |acc, (i, &q)| acc | ((index >> q) & 1) << i);
        want[key] += p;
    }
    let got = simulate(&circuit)
        .seed(SEED)
        .probabilities_of(&qubits)
        .unwrap();
    assert_close("probabilities_of", &got, &want, EPS);
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn auto_tensor_route_matches_the_unfused_statevector() {
    let n = 6;
    let circuit = dense(n);
    let state = unfused_state(&circuit);
    let obs = observables(n);
    assert!(
        decide_tensor_expectations(&circuit, &obs, &ResolvedLimits::process_default()).is_some()
    );

    let result = simulate(&circuit)
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::TensorNetwork);
    let want: Vec<f64> = obs.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close("tensor expectations", &result.values, &want, EPS);

    let marginals = simulate(&circuit).seed(SEED).marginals().unwrap();
    assert_eq!(marginals.metadata.backend, ResolvedBackend::TensorNetwork);
    assert_close(
        "tensor marginals",
        &flatten(&marginals.marginals),
        &marginals_of(&unfused_probs(&circuit), n),
        EPS,
    );
}

#[test]
fn expectation_routes_match_the_unfused_statevector() {
    let n = 6;
    let cases = [
        (
            clifford(n),
            BackendKind::Auto,
            ResolvedBackend::DeterministicPauli,
        ),
        (
            dense(n),
            BackendKind::Statevector,
            ResolvedBackend::Statevector,
        ),
        (
            dense(n),
            BackendKind::TensorNetwork,
            ResolvedBackend::TensorNetwork,
        ),
        (
            dense(n),
            BackendKind::Mps { max_bond_dim: 64 },
            ResolvedBackend::Mps,
        ),
        (dense(n), BackendKind::Sparse, ResolvedBackend::Sparse),
        (
            decomposable(8),
            BackendKind::Factored,
            ResolvedBackend::Factored,
        ),
        (
            single_qubit_rotations(n),
            BackendKind::ProductState,
            ResolvedBackend::ProductState,
        ),
        (
            clifford(n),
            BackendKind::Stabilizer,
            ResolvedBackend::DeterministicPauli,
        ),
    ];
    for (circuit, kind, backend) in cases {
        let label = format!("{kind:?}");
        let obs = observables(n);
        let state = unfused_state(&circuit);
        let result = simulate(&circuit)
            .backend(kind)
            .seed(SEED)
            .expectation_values_reported(&obs)
            .unwrap();
        assert_eq!(result.metadata.backend, backend, "{label}");
        let want: Vec<f64> = obs.iter().map(|o| pauli_value(&state, o)).collect();
        assert_close(&label, &result.values, &want, 1e-9);
    }
}

#[test]
fn sampled_expectations_carry_errors_that_cover_the_statevector() {
    let circuit = clifford_t(5, 2);
    let state = unfused_state(&circuit);
    let obs = observables(5);
    let result = simulate(&circuit)
        .backend(BackendKind::StochasticPauli {
            num_samples: 20_000,
        })
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::StochasticPauli);
    let errors = result.std_errors.unwrap();
    for ((got, err), o) in result.values.iter().zip(&errors).zip(&obs) {
        let want = pauli_value(&state, o);
        assert!(
            (got - want).abs() <= 6.0 * err + 1e-9,
            "{got} vs {want} +- {err}"
        );
    }
}

#[test]
fn pauli_path_matches_the_density_matrix() {
    let circuit = dense(4);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.03);
    let obs = observables(4);
    let kind = BackendKind::PauliPath {
        epsilon: 0.0,
        max_terms: 0,
    };
    assert_eq!(
        execution_plan_key(&resolve(
            &kind,
            &circuit,
            false,
            &ResolvedLimits::process_default()
        )),
        "ExecutionPlan::PauliPath"
    );
    let path = simulate(&circuit)
        .backend(kind)
        .noise(&noise)
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(path.metadata.backend, ResolvedBackend::PauliPath);
    let dm = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    assert_close("pauli path", &path.values, &dm, 1e-9);
}

pub(super) fn many_term_observable(n: usize) -> PauliObservable {
    // Eight Z-only terms share one commuting group: 28 pairwise products, past the
    // pair-mask budget, so the group takes the dedicated pass. The X terms form
    // small groups that stay on the pair masks.
    let mut terms: Vec<(f64, Vec<PauliTerm>)> = (0..n)
        .map(|q| (0.3 + 0.1 * q as f64, vec![PauliTerm::z(q)]))
        .collect();
    terms.push((0.7, vec![PauliTerm::z(0), PauliTerm::z(1)]));
    terms.push((-0.4, vec![PauliTerm::z(2), PauliTerm::z(5)]));
    terms.push((0.5, vec![PauliTerm::x(0), PauliTerm::x(1)]));
    terms.push((0.2, vec![PauliTerm::y(3)]));
    terms.push((1.5, Vec::new()));
    PauliObservable::from_terms(terms).unwrap()
}

pub(super) fn observable_value(state: &[Complex64], observable: &PauliObservable) -> f64 {
    observable
        .terms()
        .iter()
        .map(|(c, factors)| c * pauli_value(state, factors))
        .sum()
}

#[test]
fn grouped_observable_routes_match_the_unfused_statevector() {
    let n = 6;
    let observable = many_term_observable(n);
    for (circuit, kind, grouped) in [
        (dense(n), BackendKind::Auto, true),
        (dense(n), BackendKind::Statevector, true),
        (clifford(n), BackendKind::Auto, false),
        (dense(n), BackendKind::Mps { max_bond_dim: 64 }, false),
    ] {
        let label = format!("{kind:?}");
        let state = unfused_state(&circuit);
        let result = simulate(&circuit)
            .backend(kind)
            .seed(SEED)
            .observable_expectation(&observable)
            .unwrap();
        assert_eq!(result.variance.is_some(), grouped, "{label}");
        assert!(
            (result.mean - observable_value(&state, &observable)).abs() < 1e-9,
            "{label}"
        );
    }
}

#[test]
fn observable_variance_matches_the_unfused_statevector() {
    let n = 6;
    let circuit = dense(n);
    let state = unfused_state(&circuit);
    let observable = many_term_observable(n);
    let mean = observable_value(&state, &observable);
    let square = observable.square();
    let second = observable_value(&state, &square);
    let result = simulate(&circuit)
        .seed(SEED)
        .observable_variance(&observable)
        .unwrap();
    assert!((result.mean - mean).abs() < 1e-9);
    assert!((result.variance - (second - mean * mean)).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// State diagnostics and gradients.
// ---------------------------------------------------------------------------

fn reduced_density(state: &[Complex64], qubits: &[usize]) -> Vec<Complex64> {
    let k = qubits.len();
    let side = 1usize << k;
    let mask: usize = qubits.iter().map(|&q| 1 << q).sum();
    let deposit = |t: usize| -> usize {
        (0..k)
            .filter(|&i| (t >> i) & 1 == 1)
            .map(|i| 1 << qubits[i])
            .sum()
    };
    let extract = |j: usize| -> usize { (0..k).map(|i| ((j >> qubits[i]) & 1) << i).sum() };
    let mut rho = vec![Complex64::new(0.0, 0.0); side * side];
    for (a, amp) in state.iter().enumerate() {
        let rest = a & !mask;
        for t in 0..side {
            let b = rest | deposit(t);
            rho[extract(a) * side + t] += amp * state[b].conj();
        }
    }
    rho
}

#[test]
fn state_diagnostics_match_the_unfused_statevector() {
    let n = 5;
    for (circuit, kind) in [
        (dense(n), BackendKind::Auto),
        (dense(n), BackendKind::Mps { max_bond_dim: 64 }),
        (clifford(n), BackendKind::Stabilizer),
        (dense(n), BackendKind::Sparse),
    ] {
        let label = format!("{kind:?}");
        let state = unfused_state(&circuit);
        let got = simulate(&circuit)
            .backend(kind.clone())
            .seed(SEED)
            .state_vector()
            .unwrap();
        let fidelity = got
            .iter()
            .zip(&state)
            .map(|(a, b)| a.conj() * b)
            .sum::<Complex64>()
            .norm_sqr();
        assert!(
            (fidelity - 1.0).abs() < 1e-9,
            "{label}: fidelity {fidelity}"
        );

        let qubits = [3, 0];
        let rho = simulate(&circuit)
            .backend(kind)
            .seed(SEED)
            .reduced_density_matrix(&qubits)
            .unwrap();
        let want = reduced_density(&state, &qubits);
        for (g, w) in rho.data.iter().zip(&want) {
            assert!((g - w).norm() < 1e-9, "{label}: {g} vs {w}");
        }
    }
}

#[test]
fn entanglement_entropy_matches_the_closed_form() {
    // Ry(theta) then CX: Schmidt weights cos^2(theta / 2) and sin^2(theta / 2).
    let theta: f64 = 0.9;
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::Ry(theta), &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[2]);
    let (c, s) = ((theta / 2.0).cos().powi(2), (theta / 2.0).sin().powi(2));
    let want = -(c * c.ln() + s * s.ln());
    for kind in [
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 8 },
    ] {
        let result = simulate(&circuit)
            .backend(kind.clone())
            .seed(SEED)
            .entanglement_entropy(&[0])
            .unwrap();
        assert!((result.entropy - want).abs() < 1e-9, "{kind:?}");
    }
}

#[test]
fn overlap_matches_the_unfused_statevector() {
    let n = 5;
    let (a, b) = (clifford(n), {
        let mut b = clifford(n);
        b.add_gate(Gate::H, &[2]);
        b
    });
    let want = |x: &Circuit, y: &Circuit| {
        unfused_state(x)
            .iter()
            .zip(&unfused_state(y))
            .map(|(p, q)| p.conj() * q)
            .sum::<Complex64>()
            .norm_sqr()
    };
    let native = simulate(&a)
        .backend(BackendKind::Stabilizer)
        .seed(SEED)
        .overlap(simulate(&b).backend(BackendKind::Stabilizer).seed(SEED))
        .unwrap();
    assert!((native.fidelity - want(&a, &b)).abs() < EPS);

    let (c, d) = (dense(n), single_qubit_rotations(n));
    let mixed = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .overlap(
            simulate(&d)
                .backend(BackendKind::Mps { max_bond_dim: 16 })
                .seed(SEED),
        )
        .unwrap();
    assert!((mixed.fidelity - want(&c, &d)).abs() < EPS);
}

#[test]
fn gradients_match_finite_differences() {
    let n = 4;
    let circuit = dense(n);
    let params = Parameters::all_rotations(&circuit);
    let values = params.values(&circuit).unwrap();
    let hamiltonian = PauliObservable::from_terms([
        (0.8, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(2)]),
    ])
    .unwrap();
    let energy = |values: &[f64]| -> f64 {
        let bound = params.bind(&circuit, values).unwrap();
        let state = unfused_state(&bound);
        hamiltonian
            .terms()
            .iter()
            .map(|(c, factors)| c * pauli_value(&state, factors))
            .sum()
    };
    let h = 1e-5;
    let want: Vec<f64> = (0..values.len())
        .map(|i| {
            let mut up = values.clone();
            let mut down = values.clone();
            up[i] += h;
            down[i] -= h;
            (energy(&up) - energy(&down)) / (2.0 * h)
        })
        .collect();

    let adjoint = simulate(&circuit)
        .seed(SEED)
        .expectation_gradient(&hamiltonian, &params)
        .unwrap();
    assert!((adjoint.value - energy(&values)).abs() < EPS);
    assert_close("adjoint", &adjoint.gradient, &want, 1e-6);

    let shift = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .expectation_gradient_shift(&hamiltonian, &params)
        .unwrap();
    assert_close("shift", &shift.gradient, &want, 1e-6);
}

// ---------------------------------------------------------------------------
// Prepared templates.
// ---------------------------------------------------------------------------
