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
    // Under --cfg prism_lowered_thresholds, TENSOR_ROUTE_MIN_QUBITS drops to 4, so
    // Auto routes the shallow 2-layer 6-qubit brickwork to TensorNetwork instead of
    // GroupedStatevector (still matching the unfused statevector mean).
    let auto_grouped = !cfg!(prism_lowered_thresholds);
    for (circuit, kind, grouped) in [
        (dense(n), BackendKind::Auto, auto_grouped),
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

    let vjp = simulate(&circuit)
        .seed(SEED)
        .expectation_vjp(std::slice::from_ref(&hamiltonian), &[1.0], &params)
        .unwrap();
    assert!((vjp.values[0] - energy(&values)).abs() < EPS);
    assert_close("vjp", &vjp.gradient, &want, 1e-6);

    let jacobian = simulate(&circuit)
        .seed(SEED)
        .expectation_jacobian(std::slice::from_ref(&hamiltonian), &params)
        .unwrap();
    assert!((jacobian.values[0] - energy(&values)).abs() < EPS);
    assert_close("jacobian", &jacobian.jacobian[0], &want, 1e-6);

    let shift = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .expectation_gradient_shift(&hamiltonian, &params)
        .unwrap();
    assert_close("shift", &shift.gradient, &want, 1e-6);
}

#[test]
fn below_cap_specialized_observable_expectation_and_variance_match_statevector() {
    let limits = ResolvedLimits::process_default();

    let assert_observable_route =
        |label: &str, circuit: &Circuit, obs: &PauliObservable, expected: ResolvedBackend| {
            let plan = simulate(circuit)
                .plan(crate::sim::Query::Observable(obs))
                .unwrap();
            assert_eq!(plan.backend, expected, "{label}: plan backend");

            let exp = simulate(circuit)
                .seed(SEED)
                .observable_expectation(obs)
                .unwrap();
            assert_eq!(exp.metadata.backend, expected, "{label}: exp backend");

            let var = simulate(circuit)
                .seed(SEED)
                .observable_variance(obs)
                .unwrap();
            assert_eq!(var.metadata.backend, expected, "{label}: var backend");

            let sv_exp = simulate(circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .observable_expectation(obs)
                .unwrap();
            let sv_var = simulate(circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .observable_variance(obs)
                .unwrap();
            assert!(
                (exp.mean - sv_exp.mean).abs() < 1e-9,
                "{label}: mean {} vs {}",
                exp.mean,
                sv_exp.mean
            );
            assert!(
                (var.mean - sv_var.mean).abs() < 1e-9,
                "{label}: var.mean {} vs {}",
                var.mean,
                sv_var.mean
            );
            assert!(
                (var.variance - sv_var.variance).abs() < 1e-9,
                "{label}: variance {} vs {}",
                var.variance,
                sv_var.variance
            );
        };

    // 1. ProductState (below cap, non-Clifford single-qubit rotations).
    let prod = single_qubit_rotations(10);
    let prod_obs = PauliObservable::from_terms([
        (0.6, vec![PauliTerm::z(0)]),
        (-0.4, vec![PauliTerm::x(3), PauliTerm::z(7)]),
    ])
    .unwrap();
    assert_observable_route("product", &prod, &prod_obs, ResolvedBackend::ProductState);

    // 2. CliffordRegister (12q Clifford+T with 4 T gates).
    let ct = clifford_t(12, 4);
    let ct_obs = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0)]),
        (0.3, vec![PauliTerm::x(1), PauliTerm::z(5)]),
    ])
    .unwrap();
    assert_observable_route(
        "clifford_register",
        &ct,
        &ct_obs,
        ResolvedBackend::StabilizerRank,
    );

    // 3. ZxPhaseTeleport (3q Clifford+T: below MIN_AUTO_REGISTER_EXPECTATION_QUBITS
    // even under lowered thresholds, and the T/Tdg pair teleports away to Clifford).
    let mut zx = Circuit::new(3, 0);
    for q in 0..3 {
        zx.add_gate(Gate::H, &[q]);
    }
    zx.add_gate(Gate::T, &[0]);
    zx.add_gate(Gate::Cx, &[0, 1]);
    zx.add_gate(Gate::H, &[1]);
    zx.add_gate(Gate::Cx, &[1, 2]);
    zx.add_gate(Gate::Cx, &[1, 2]);
    zx.add_gate(Gate::H, &[1]);
    zx.add_gate(Gate::Cx, &[0, 1]);
    zx.add_gate(Gate::Tdg, &[0]);
    zx.add_gate(Gate::Cx, &[0, 1]);
    zx.add_gate(Gate::Cx, &[1, 2]);
    let zx_obs = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0)]),
        (-0.3, vec![PauliTerm::x(1), PauliTerm::z(2)]),
    ])
    .unwrap();
    assert_observable_route(
        "zx_teleport",
        &zx,
        &zx_obs,
        ResolvedBackend::DeterministicPauli,
    );

    // 4. HypergraphC3 (14q H + CCZ).
    let mut hg = Circuit::new(14, 0);
    for q in 0..14 {
        hg.add_gate(Gate::H, &[q]);
    }
    let ccz = Gate::mcu(Gate::Z.matrix_2x2(), 2);
    for i in 0..12 {
        hg.add_gate(ccz.clone(), &[i, i + 1, i + 2]);
    }
    let hg_obs = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::x(0), PauliTerm::z(1)]),
        (-0.4, vec![PauliTerm::x(4)]),
    ])
    .unwrap();
    assert_observable_route("hypergraph_c3", &hg, &hg_obs, ResolvedBackend::CubicPhase);

    // 5. OrbitQuotient (18q symmetric K_{6,6,6} QAOA, dim 7^3 = 343).
    let mut orb = Circuit::new(18, 0);
    for q in 0..18 {
        orb.add_gate(Gate::H, &[q]);
    }
    for b0 in 0..3 {
        for b1 in (b0 + 1)..3 {
            for i in 0..6 {
                for j in 0..6 {
                    orb.add_gate(Gate::Rzz(0.31), &[b0 * 6 + i, b1 * 6 + j]);
                }
            }
        }
    }
    for q in 0..18 {
        orb.add_gate(Gate::Rx(0.43), &[q]);
    }
    let orb_obs = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0)]),
        (0.8, vec![PauliTerm::z(0), PauliTerm::z(6)]),
    ])
    .unwrap();
    assert_observable_route(
        "orbit_quotient",
        &orb,
        &orb_obs,
        ResolvedBackend::OrbitQuotient,
    );

    // 6. Sparse (16q W-state below cap).
    let w16 = crate::circuits::w_state_circuit(16);
    let w_obs = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0)]),
        (-0.6, vec![PauliTerm::z(3), PauliTerm::z(11)]),
    ])
    .unwrap();
    assert_observable_route("sparse", &w16, &w_obs, ResolvedBackend::Sparse);

    // 7. TensorNetwork (18q shallow local 1D brickwork with local Z terms).
    let mut tn = Circuit::new(18, 0);
    for layer in 0..2 {
        for q in 0..18 {
            tn.add_gate(Gate::Ry(0.3 + 0.02 * q as f64), &[q]);
            tn.add_gate(Gate::Rz(0.2 + 0.03 * layer as f64), &[q]);
        }
        for q in (layer % 2..17).step_by(2) {
            tn.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let tn_obs =
        PauliObservable::from_terms([(0.6, vec![PauliTerm::z(2)]), (-0.5, vec![PauliTerm::z(12)])])
            .unwrap();
    assert_observable_route(
        "tensor_network",
        &tn,
        &tn_obs,
        ResolvedBackend::TensorNetwork,
    );

    // 8. Factored (14q two disjoint 7-qubit complex blocks with a 7-qubit Mcu in each
    // block so tensor size 4^7 exceeds AUTO_EXPECTATION_PEAK_BOUND even under lowered
    // thresholds).
    let mut fact = Circuit::new(14, 0);
    let mcu_rx = Gate::mcu(Gate::Rx(0.41).matrix_2x2(), 6);
    for base in [0usize, 7] {
        for q in base..base + 7 {
            fact.add_gate(Gate::Ry(0.4 + 0.07 * q as f64), &[q]);
            fact.add_gate(Gate::Rz(0.3 + 0.05 * q as f64), &[q]);
        }
        for q in base..base + 6 {
            fact.add_gate(Gate::Cx, &[q, q + 1]);
        }
        let targets: Vec<usize> = (base..base + 7).collect();
        fact.add_gate(mcu_rx.clone(), &targets);
    }
    let fact_obs = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0), PauliTerm::z(7)]),
        (-0.3, vec![PauliTerm::x(2), PauliTerm::y(9)]),
    ])
    .unwrap();
    assert_observable_route("factored", &fact, &fact_obs, ResolvedBackend::Factored);

    // 9. Exact 1D MPS (20q depth-8 1D complex chain: bond dim <= 16 fits exact 1D MPS,
    // while depth-8 full-chain light cones exceed AUTO_EXPECTATION_PEAK_BOUND so scalar TN
    // declines).
    if limits.statevector_qubits.value >= 20 {
        let mut mps_c = Circuit::new(20, 0);
        for layer in 0..8 {
            for q in 0..20 {
                mps_c.add_gate(Gate::Ry(0.25 + 0.01 * q as f64), &[q]);
                mps_c.add_gate(Gate::Rz(0.19 + 0.02 * layer as f64), &[q]);
            }
            for q in (layer % 2..19).step_by(2) {
                mps_c.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        let mps_obs = PauliObservable::from_terms([(
            0.7,
            (0..20)
                .map(|q| {
                    if q % 2 == 0 {
                        PauliTerm::z(q)
                    } else {
                        PauliTerm::x(q)
                    }
                })
                .collect(),
        )])
        .unwrap();
        assert_observable_route("exact_1d_mps", &mps_c, &mps_obs, ResolvedBackend::Mps);
    }
}

#[test]
fn product_state_shots_use_native_sampling_past_decomposition_floor() {
    let limits = ResolvedLimits::process_default();
    for n in [8usize, 16, 80] {
        let mut circuit = Circuit::new(n, n);
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.35 + 0.01 * (q % 11) as f64), &[q]);
        }
        circuit.measure_all();

        let (route, _) = decide_shots_with_probe(&BackendKind::Auto, &circuit, 512, &limits)
            .expect("decide_shots_with_probe");
        assert!(
            matches!(route, ShotRoute::Native(BackendPlan::ProductState, _)),
            "n={n} product circuit must take ShotRoute::Native(ProductState)"
        );

        let plan = simulate(&circuit)
            .plan(crate::sim::Query::Shots(512))
            .unwrap();
        assert_eq!(plan.backend, ResolvedBackend::ProductState);
        assert_eq!(plan.rule, RouteRule::NativeSampling);

        let shots = simulate(&circuit).seed(SEED).shots(2_000).unwrap();
        assert_eq!(shots.metadata.backend, ResolvedBackend::ProductState);
        assert_eq!(shots.metadata.reason, RouteRule::NativeSampling);
        assert_eq!(shots.shots.len(), 2_000);

        // Verify empirical p1 on qubit 0 matches closed-form sin^2(0.35 / 2).
        let ones = shots.shots.iter().filter(|row| row[0]).count();
        let emp_p1 = ones as f64 / shots.shots.len() as f64;
        let exact_p1 = (0.35_f64 / 2.0).sin().powi(2);
        assert!(
            (emp_p1 - exact_p1).abs() < 0.03,
            "n={n}: empirical p1={emp_p1:.4} vs exact {exact_p1:.4}"
        );

        let counts = simulate(&circuit).seed(SEED).sample_counts(512).unwrap();
        assert_eq!(counts.metadata.backend, ResolvedBackend::ProductState);
        assert_eq!(counts.metadata.reason, RouteRule::NativeSampling);
        assert_eq!(counts.counts.values().sum::<u64>(), 512);
    }
}

#[test]
fn factored_stabilizer_marginals_use_native_pauli_expectations() {
    let limits = ResolvedLimits::process_default();

    // Multi-block Clifford circuit (36 independent Bell pairs = 72 qubits) that triggers
    // ProbabilityRoute::FactoredStabilizer under both Auto and explicit FactoredStabilizer
    // and crosses the 64-qubit dense probability limit.
    let mut wide = Circuit::new(72, 0);
    for pair in 0..36 {
        let a = 2 * pair;
        let b = a + 1;
        if pair % 3 == 0 {
            wide.add_gate(Gate::H, &[a]);
            wide.add_gate(Gate::Cx, &[a, b]);
        } else if pair % 3 == 1 {
            wide.add_gate(Gate::X, &[a]);
            wide.add_gate(Gate::Cx, &[a, b]);
        } else {
            wide.add_gate(Gate::X, &[b]);
        }
    }

    for kind in [BackendKind::Auto, BackendKind::FactoredStabilizer] {
        let route = decide_marginals(&kind, &wide, &limits).unwrap();
        assert!(
            matches!(
                route,
                MarginalRoute::Common(CommonObservableRoute::Native(
                    BackendPlan::FactoredStabilizer
                ))
            ),
            "{kind:?}: expected native FactoredStabilizer marginal route"
        );

        let plan = simulate(&wide)
            .backend(kind.clone())
            .plan(crate::sim::Query::Marginals)
            .unwrap();
        assert_eq!(plan.backend, ResolvedBackend::FactoredStabilizer);
        assert!(plan.would_fail.is_none());

        let result = simulate(&wide)
            .backend(kind.clone())
            .seed(SEED)
            .marginals()
            .unwrap();
        assert_eq!(result.metadata.backend, ResolvedBackend::FactoredStabilizer);
        assert_eq!(result.marginals.len(), 72);
        for pair in 0..36 {
            let (a, b) = (2 * pair, 2 * pair + 1);
            let (want_a, want_b) = match pair % 3 {
                0 => ((0.5, 0.5), (0.5, 0.5)),
                1 => ((0.0, 1.0), (0.0, 1.0)),
                _ => ((1.0, 0.0), (0.0, 1.0)),
            };
            assert!(
                (result.marginals[a].0 - want_a.0).abs() < EPS
                    && (result.marginals[b].0 - want_b.0).abs() < EPS,
                "{kind:?} pair {pair}: got ({:?}, {:?})",
                result.marginals[a],
                result.marginals[b]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Prepared templates.
// ---------------------------------------------------------------------------
