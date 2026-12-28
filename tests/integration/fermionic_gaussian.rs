//! Golden integration tests for the production fermionic Gaussian engine (AS-SFGS).

use crate::common::SEED;
use prism_q::circuit::dynamic::{ClassicalType, DynamicProgramBuilder};
use prism_q::engines::fermionic_gaussian::{
    add_bdg, add_fsim, add_fswap, add_givens, add_heisenberg, add_jw_hopping, add_jw_pairing,
    probe_circuit,
};
use prism_q::{
    BackendKind, Circuit, Exactness, Gate, Limits, NoiseModel, PauliObservable, PauliTerm,
    PlannedExactness, PrismError, Query, ResolvedBackend, RouteRule, simulate, simulate_program,
};

const TOL: f64 = 1e-9;

fn build_exact_interacting_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::X, &[0]);
    if n > 3 {
        c.add_gate(Gate::X, &[3]);
    }
    add_givens(&mut c, 0, 0.52);
    add_bdg(&mut c, 1, 0.38);
    if n >= 4 {
        add_fswap(&mut c, 2);
        add_jw_hopping(&mut c, 0, n - 1, 0.41);
        add_jw_pairing(&mut c, 1, n - 1, 0.29);
    }
    add_fsim(&mut c, 0, 0.44, 0.35);
    if n >= 4 {
        add_heisenberg(&mut c, 2, 0.31, 0.27);
    }
    c.add_gate(Gate::Rz(0.63), &[0]);
    c.add_gate(Gate::Rzz(0.45), &[0, n - 1]);
    c
}

fn build_free_fermion_circuit(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for layer in 0..layers {
        for q in (layer % 2..n.saturating_sub(1)).step_by(2) {
            let theta = 0.25 + 0.03 * ((q + layer) % 7) as f64;
            if (q + layer).is_multiple_of(3) {
                add_bdg(&mut c, q, theta);
            } else {
                add_givens(&mut c, q, theta);
            }
        }
        if n >= 4 {
            let p = layer % (n / 2);
            let q = n - 1 - p;
            if p < q {
                add_jw_hopping(&mut c, p, q, 0.22);
            }
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.11 * ((q % 5) as f64 + 1.0)), &[q]);
        }
    }
    c
}

#[test]
fn explicit_terminals_match_statevector_oracle() {
    let n = 6;
    let circuit = build_exact_interacting_circuit(n);
    let probe = probe_circuit(&circuit).expect("circuit lowers cleanly");
    assert!(probe.has_non_diagonal_2q);
    assert_eq!(probe.num_quartic_ops, 3);

    let kind = BackendKind::FermionicGaussian { max_rank: 16 };

    // 1. run() probabilities and metadata.
    let sv_run = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .run()
        .unwrap();
    let fg_run = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(fg_run.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(fg_run.metadata.reason, RouteRule::ExplicitBackend);
    assert!(fg_run.metadata.is_exact());
    let sv_probs = sv_run.probabilities.unwrap().to_vec();
    let fg_probs = fg_run.probabilities.unwrap().to_vec();
    for (i, (&a, &b)) in sv_probs.iter().zip(&fg_probs).enumerate() {
        assert!((a - b).abs() < TOL, "prob[{i}]: sv={a} vs fg={b}");
    }

    // 2. marginals().
    let sv_marg = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .marginals()
        .unwrap();
    let fg_marg = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(fg_marg.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert!(fg_marg.metadata.is_exact());
    for (q, (&(s0, s1), &(f0, f1))) in sv_marg.marginals.iter().zip(&fg_marg.marginals).enumerate()
    {
        assert!((s0 - f0).abs() < TOL && (s1 - f1).abs() < TOL, "q={q}");
    }

    // 3. expectation_values() across I, Z, ZZ, JW strings, weight-4 even parity,
    //    weight-3 Z, and odd-parity strings (must be exact 0.0).
    let observables = vec![
        vec![],
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(1), PauliTerm::z(4)],
        vec![
            PauliTerm::x(0),
            PauliTerm::z(1),
            PauliTerm::z(2),
            PauliTerm::y(3),
        ],
        vec![
            PauliTerm::y(1),
            PauliTerm::z(2),
            PauliTerm::z(3),
            PauliTerm::z(4),
            PauliTerm::x(5),
        ],
        vec![PauliTerm::x(0), PauliTerm::x(2)],
        vec![PauliTerm::y(0), PauliTerm::y(3)],
        vec![
            PauliTerm::x(0),
            PauliTerm::y(1),
            PauliTerm::x(4),
            PauliTerm::y(5),
        ],
        vec![PauliTerm::z(0), PauliTerm::z(2), PauliTerm::z(5)],
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(2), PauliTerm::z(4)],
        vec![PauliTerm::x(0), PauliTerm::y(1), PauliTerm::x(2)],
    ];
    let sv_exp = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();
    let fg_exp = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(fg_exp.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert!(fg_exp.metadata.is_exact());
    for (idx, (&want, &got)) in sv_exp.iter().zip(&fg_exp.values).enumerate() {
        assert!(
            (want - got).abs() < TOL,
            "observable[{idx}]: sv={want} vs fg={got}"
        );
    }

    // 4. observable_expectation() and observable_variance().
    let ham = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0)]),
        (-0.3, vec![PauliTerm::z(1), PauliTerm::z(4)]),
        (
            0.4,
            vec![
                PauliTerm::x(0),
                PauliTerm::z(1),
                PauliTerm::z(2),
                PauliTerm::x(3),
            ],
        ),
        (0.2, vec![PauliTerm::x(0), PauliTerm::y(2)]),
    ])
    .unwrap();
    let sv_obs = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    let fg_obs = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    assert_eq!(fg_obs.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert!((sv_obs.mean - fg_obs.mean).abs() < TOL);

    let sv_var = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .observable_variance(&ham)
        .unwrap();
    let fg_var = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .observable_variance(&ham)
        .unwrap();
    assert_eq!(fg_var.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert!((sv_var.variance - fg_var.variance).abs() < TOL);

    // 5. state_vector() and overlap() (native FG vs FG, and cross-backend FG vs SV).
    let sv_vec = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .state_vector()
        .unwrap();
    let fg_vec = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .state_vector()
        .unwrap();
    assert_eq!(sv_vec.len(), fg_vec.len());
    for (i, (&a, &b)) in sv_vec.iter().zip(&fg_vec).enumerate() {
        assert!((a - b).norm() < TOL, "amp[{i}]: sv={a} vs fg={b}");
    }

    let mut circuit2 = circuit.clone();
    add_givens(&mut circuit2, 1, 0.35);
    let sv_ov = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .overlap(
            simulate(&circuit2)
                .backend(BackendKind::Statevector)
                .seed(SEED),
        )
        .unwrap();
    let fg_ov = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .overlap(simulate(&circuit2).backend(kind.clone()).seed(SEED))
        .unwrap();
    assert_eq!(fg_ov.left.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(fg_ov.right.backend, ResolvedBackend::FermionicGaussian);
    assert!((sv_ov.fidelity - fg_ov.fidelity).abs() < TOL);

    let mixed_ov = simulate(&circuit)
        .backend(kind.clone())
        .seed(SEED)
        .overlap(
            simulate(&circuit2)
                .backend(BackendKind::Statevector)
                .seed(SEED),
        )
        .unwrap();
    assert_eq!(mixed_ov.left.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(mixed_ov.right.backend, ResolvedBackend::Statevector);
    assert!((sv_ov.fidelity - mixed_ov.fidelity).abs() < TOL);

    // 6. shots() and sample_counts() on terminal-measured circuit.
    let mut measured = circuit.clone();
    measured.measure_all();
    let n_shots = 8_000;
    let fg_shots = simulate(&measured)
        .backend(kind.clone())
        .seed(SEED)
        .shots(n_shots)
        .unwrap();
    assert_eq!(
        fg_shots.metadata.backend,
        ResolvedBackend::FermionicGaussian
    );
    assert_eq!(fg_shots.shots.len(), n_shots);

    let fg_counts = simulate(&measured)
        .backend(kind)
        .seed(SEED)
        .sample_counts(n_shots)
        .unwrap();
    assert_eq!(
        fg_counts.metadata.backend,
        ResolvedBackend::FermionicGaussian
    );
    let mut emp = vec![0.0; 1 << n];
    for (key, &cnt) in &fg_counts.counts {
        emp[key[0] as usize] = cnt as f64 / n_shots as f64;
    }
    let tvd: f64 = 0.5
        * emp
            .iter()
            .zip(&sv_probs)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
    assert!(tvd < 0.03, "sampling TVD too large: {tvd}");
}

#[test]
fn auto_routes_oversize_free_fermion_exact_and_honors_require_exact() {
    let n = 40;
    let circuit = build_free_fermion_circuit(n, 4);
    let limits = Limits::new().max_statevector_qubits(16);

    let plan = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .plan(Query::Marginals)
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(plan.rule, RouteRule::FermionicGaussian);
    assert_eq!(plan.exactness, PlannedExactness::Exact);
    assert!(plan.would_fail.is_none());

    let marg = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(marg.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(marg.metadata.reason, RouteRule::FermionicGaussian);
    assert!(marg.metadata.is_exact());
    assert_eq!(marg.marginals.len(), n);

    // Wide native overlap at n = 40 (well past dense export cap) with zero 2^n allocation.
    let mut shifted = circuit.clone();
    add_givens(&mut shifted, 10, 0.2);
    let ov = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .overlap(simulate(&shifted).limits(limits).require_exact().seed(SEED))
        .unwrap();
    assert_eq!(ov.left.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(ov.right.backend, ResolvedBackend::FermionicGaussian);
    assert!(ov.fidelity > 0.0 && ov.fidelity < 1.0);

    // Wide shots & counts at n = 40.
    let mut measured = circuit.clone();
    measured.measure_all();
    let shots = simulate(&measured)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(64)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::FermionicGaussian);
    assert_eq!(shots.shots.len(), 64);
}

#[test]
fn certified_fidelity_bound_and_min_fidelity_estimate_contract() {
    let n = 8;
    let mut c = build_free_fermion_circuit(n, 2);
    for k in 0..10 {
        let p = k % (n - 1);
        c.add_gate(Gate::Rzz(0.45), &[p, p + 1]);
    }
    // Low rank forces compression with certified F_lb < 1.0.
    let low_rank = BackendKind::FermionicGaussian { max_rank: 4 };
    let plan = simulate(&c)
        .backend(low_rank.clone())
        .plan(Query::Run)
        .unwrap();
    assert_eq!(
        plan.exactness,
        PlannedExactness::Approximate {
            bound_reported: true
        }
    );

    let err = simulate(&c)
        .backend(low_rank.clone())
        .require_exact()
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(matches!(err, PrismError::IncompatibleBackend { .. }));

    let approx = simulate(&c)
        .backend(low_rank.clone())
        .seed(SEED)
        .run()
        .unwrap();
    assert!(matches!(
        approx.metadata.exactness,
        Exactness::Approximate {
            fidelity_lower_bound: Some(f_lb)
        } if f_lb < 1.0
    ));
    let f_lb = approx.metadata.fidelity_lower_bound().unwrap();

    // True overlap against Statevector must satisfy F_exact >= F_lb - 1e-12.
    let ov = simulate(&c)
        .backend(low_rank.clone())
        .seed(SEED)
        .overlap(simulate(&c).backend(BackendKind::Statevector).seed(SEED))
        .unwrap();
    assert!(
        ov.fidelity >= f_lb - 1e-12,
        "F_exact={} < F_lb={f_lb}",
        ov.fidelity
    );

    // Enforcing min_fidelity_estimate above f_lb aborts cleanly.
    let floor = (f_lb + 0.05).min(0.999);
    let aborted = simulate(&c)
        .backend(low_rank)
        .limits(Limits::new().min_fidelity_estimate(floor))
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(
            &aborted,
            PrismError::IncompatibleBackend { backend, reason }
                if backend == "FermionicGaussian" && reason.contains("min_fidelity_estimate")
        ),
        "{aborted:?}"
    );
}

#[test]
fn validation_and_unsupported_terminals_match_plan() {
    let valid = build_free_fermion_circuit(4, 1);

    // max_rank == 0 is InvalidParameter for both plan() and execution.
    let zero_rank = BackendKind::FermionicGaussian { max_rank: 0 };
    assert!(matches!(
        simulate(&valid).backend(zero_rank.clone()).plan(Query::Run),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        simulate(&valid).backend(zero_rank).seed(SEED).run(),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Non-fermionic gate rejected in plan().would_fail and execution.
    let mut non_fermionic = Circuit::new(3, 0);
    non_fermionic.add_gate(Gate::H, &[0]);
    non_fermionic.add_gate(Gate::Cx, &[0, 1]);
    let kind = BackendKind::FermionicGaussian { max_rank: 16 };
    let bad_plan = simulate(&non_fermionic)
        .backend(kind.clone())
        .plan(Query::Run)
        .unwrap();
    assert!(matches!(
        bad_plan.would_fail,
        Some(PrismError::BackendUnsupported { .. })
    ));
    assert!(matches!(
        simulate(&non_fermionic)
            .backend(kind.clone())
            .seed(SEED)
            .run(),
        Err(PrismError::BackendUnsupported { .. })
    ));

    // Noise rejected cleanly.
    let noise = NoiseModel::uniform_depolarizing(&valid, 0.01);
    let noisy_plan = simulate(&valid)
        .backend(kind.clone())
        .noise(&noise)
        .plan(Query::Run)
        .unwrap();
    assert!(noisy_plan.would_fail.is_some());
    assert!(
        simulate(&valid)
            .backend(kind.clone())
            .noise(&noise)
            .seed(SEED)
            .run()
            .is_err()
    );

    // RDM and entanglement_entropy report BackendUnsupported in plan and execution.
    let rdm_plan = simulate(&valid)
        .backend(kind.clone())
        .plan(Query::ReducedDensityMatrix(&[0, 1]))
        .unwrap();
    assert!(matches!(
        rdm_plan.would_fail,
        Some(PrismError::BackendUnsupported { .. })
    ));
    assert!(matches!(
        simulate(&valid)
            .backend(kind.clone())
            .seed(SEED)
            .reduced_density_matrix(&[0, 1]),
        Err(PrismError::BackendUnsupported { .. })
    ));
    let ent_plan = simulate(&valid)
        .backend(kind.clone())
        .plan(Query::Entropy(&[0, 1]))
        .unwrap();
    assert!(matches!(
        ent_plan.would_fail,
        Some(PrismError::BackendUnsupported { .. })
    ));
    assert!(matches!(
        simulate(&valid)
            .backend(kind.clone())
            .seed(SEED)
            .entanglement_entropy(&[0, 1]),
        Err(PrismError::BackendUnsupported { .. })
    ));

    // Below statevector cap, Auto keeps non-fermionic and small circuits off FermionicGaussian.
    let auto_small = simulate(&valid).plan(Query::Run).unwrap();
    assert_ne!(auto_small.backend, ResolvedBackend::FermionicGaussian);
}

/// Nearest-neighbour hopping and pairing on `[first, first + width)`, which `Auto` sends
/// to the fermionic engine once the circuit is past the statevector cap.
fn add_free_chain(c: &mut Circuit, first: usize, width: usize) {
    for q in (first..first + width).step_by(3) {
        c.add_gate(Gate::X, &[q]);
    }
    for layer in 0..3 {
        for q in (first + layer % 2..first + width - 1).step_by(2) {
            let theta = 0.3 + 0.07 * ((q + layer) % 5) as f64;
            if (q + layer).is_multiple_of(3) {
                add_bdg(c, q, theta);
            } else {
                add_givens(c, q, theta);
            }
        }
    }
}

const CHAIN: usize = 16;

fn chain_over_the_cap() -> (Circuit, Limits) {
    let mut c = Circuit::new(CHAIN, 0);
    add_free_chain(&mut c, 0, CHAIN);
    let limits = Limits::new().max_statevector_qubits(CHAIN - 2);
    let plan = simulate(&c).limits(limits).plan(Query::Marginals).unwrap();
    assert_eq!(
        plan.backend,
        ResolvedBackend::FermionicGaussian,
        "the chain must reach the fermionic route for these tests to cover its fallbacks"
    );
    (c, limits)
}

fn one_rates(shots: &[Vec<bool>]) -> Vec<f64> {
    (0..shots[0].len())
        .map(|bit| shots.iter().filter(|row| row[bit]).count() as f64 / shots.len() as f64)
        .collect()
}

fn assert_rates_close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (bit, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < tol, "bit {bit}: {g} against {w}");
    }
}

/// Hopping layers with up to `quartic` interactions of `angle` between them.
fn interacting_chain(n: usize, layers: usize, quartic: usize, angle: f64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    let mut placed = 0;
    for layer in 0..layers {
        for q in (layer % 2..n - 1).step_by(2) {
            add_givens(&mut c, q, 0.35 + 0.05 * ((q + layer) % 7) as f64);
            if layer > 0 && layer + 1 < layers && placed < quartic {
                c.add_gate(Gate::Rzz(angle), &[q, q + 1]);
                placed += 1;
            }
        }
    }
    c
}

fn planned_shots_backend(circuit: &Circuit, limits: Limits) -> ResolvedBackend {
    let mut measured = circuit.clone();
    measured.measure_all();
    let plan = simulate(&measured).limits(limits).plan(Query::Shots(64));
    plan.unwrap().backend
}

#[test]
fn auto_prefers_an_exact_mps_to_a_compressed_superposition() {
    let n = 22;
    let c = interacting_chain(n, 4, 64, 0.45);
    let quartic = probe_circuit(&c).unwrap().num_quartic_ops;
    assert!((6..=64).contains(&quartic), "{quartic}");
    let limits = Limits::new().max_statevector_qubits(16);

    let observables = vec![(0..n).step_by(2).map(PauliTerm::z).collect::<Vec<_>>()];
    let auto = simulate(&c)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    let want = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::Mps);
    assert!(auto.metadata.is_exact());
    assert!((auto.values[0] - want[0]).abs() < TOL);

    let mut measured = c.clone();
    measured.measure_all();
    let shots = simulate(&measured)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
    assert!(shots.metadata.is_exact());
    let want = simulate(&measured)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_rates_close(&one_rates(&shots.shots), &one_rates(&want.shots), 0.05);

    assert_eq!(planned_shots_backend(&c, limits), ResolvedBackend::Mps);
    // An exact rank keeps the fermionic engine.
    let free = build_free_fermion_circuit(n, 3);
    assert_eq!(
        planned_shots_backend(&free, limits),
        ResolvedBackend::FermionicGaussian
    );
}

#[test]
fn auto_weighs_the_mps_when_compression_would_lose_the_state() {
    let limits = Limits::new().max_statevector_qubits(16);
    let n = 22;
    let strong = interacting_chain(n, 8, 50, 0.45);
    let mut measured = strong.clone();
    measured.measure_all();
    let got = simulate(&measured)
        .limits(limits)
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_eq!(got.metadata.backend, ResolvedBackend::Mps);
    assert!(got.metadata.fidelity_lower_bound().unwrap_or(1.0) > 0.999);
    let want = simulate(&measured)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_rates_close(&one_rates(&got.shots), &one_rates(&want.shots), 0.05);

    // Weak interactions survive compression, and a deep chain is past the MPS too.
    for (circuit, limits) in [
        (interacting_chain(n, 8, 50, 0.03), limits),
        (interacting_chain(40, 24, 32, 0.45), limits),
        (strong, limits.auto_mps_bond_dim(8)),
    ] {
        assert_eq!(
            planned_shots_backend(&circuit, limits),
            ResolvedBackend::FermionicGaussian
        );
    }
    // Rzz(pi) is a single term, so any number of them keeps the state.
    assert_eq!(
        planned_shots_backend(&interacting_chain(n, 8, 50, std::f64::consts::PI), limits),
        ResolvedBackend::FermionicGaussian
    );
}

#[test]
fn auto_noisy_shots_over_the_cap_run_on_mps() {
    let (mut c, limits) = chain_over_the_cap();
    c.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&c, 0.02);

    let plan = simulate(&c)
        .limits(limits)
        .noise(&noise)
        .plan(Query::Shots(4000))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mps);

    let got = simulate(&c)
        .limits(limits)
        .noise(&noise)
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_eq!(got.metadata.backend, ResolvedBackend::Mps);
    let want = simulate(&c)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_rates_close(&one_rates(&got.shots), &one_rates(&want.shots), 0.05);
}

#[test]
fn auto_sampled_expectations_over_the_cap_run_on_mps() {
    let (c, limits) = chain_over_the_cap();
    let observables = vec![vec![PauliTerm::z(0), PauliTerm::z(3)]];
    let query = Query::ExpectationSampled {
        observables: &observables,
        trajectories: 32,
    };
    let plan = simulate(&c).limits(limits).plan(query).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mps);

    let got = simulate(&c)
        .limits(limits)
        .seed(SEED)
        .expectation_values_sampled(&observables, 32)
        .unwrap();
    let want = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();
    assert!((got.values[0] - want[0]).abs() < TOL);
}

#[test]
fn auto_independent_chains_over_the_cap_sample_on_mps_blocks() {
    let width = 34;
    let mut c = Circuit::new(2 * width, 0);
    add_free_chain(&mut c, 0, width);
    add_free_chain(&mut c, width, width);
    let limits = Limits::new().max_statevector_qubits(16);
    let want = simulate(&c)
        .backend(BackendKind::FermionicGaussian { max_rank: 1 })
        .seed(SEED)
        .marginals()
        .unwrap();
    let want: Vec<f64> = want.marginals.iter().map(|&(_, one)| one).collect();

    c.measure_all();
    simulate(&c)
        .limits(limits)
        .plan(Query::Shots(2000))
        .unwrap();
    let got = simulate(&c).limits(limits).seed(SEED).shots(2000).unwrap();
    assert_rates_close(&one_rates(&got.shots), &want, 0.06);
}

#[test]
fn auto_reduced_density_and_entropy_over_the_cap_match_the_statevector() {
    let (c, limits) = chain_over_the_cap();
    let subsystem = [0, 1, 2, 3];

    for query in [
        Query::ReducedDensityMatrix(&[2, 3]),
        Query::Entropy(&subsystem),
    ] {
        let plan = simulate(&c).limits(limits).plan(query).unwrap();
        assert_eq!(plan.backend, ResolvedBackend::Mps);
        assert!(plan.would_fail.is_none());
    }

    let rdm = |kind: BackendKind, limits: Limits| {
        simulate(&c)
            .backend(kind)
            .limits(limits)
            .seed(SEED)
            .reduced_density_matrix(&[2, 3])
            .unwrap()
    };
    let got = rdm(BackendKind::Auto, limits);
    let want = rdm(BackendKind::Statevector, Limits::new());
    assert_eq!(got.metadata.backend, ResolvedBackend::Mps);
    for (g, w) in got.data.iter().zip(&want.data) {
        assert!((g - w).norm() < TOL, "{g} against {w}");
    }

    let entropy = |kind: BackendKind, limits: Limits| {
        simulate(&c)
            .backend(kind)
            .limits(limits)
            .seed(SEED)
            .entanglement_entropy(&subsystem)
            .unwrap()
    };
    let got = entropy(BackendKind::Auto, limits);
    let want = entropy(BackendKind::Statevector, Limits::new());
    assert_eq!(got.metadata.backend, ResolvedBackend::Mps);
    assert!((got.entropy - want.entropy).abs() < TOL);
}

/// A classical loop hides from the route's circuit view, so a program of fermionic gates
/// still needs a backend that walks its control flow.
#[test]
fn auto_dynamic_loop_over_the_cap_runs_on_mps() {
    let (c, limits) = chain_over_the_cap();
    let mut b = DynamicProgramBuilder::new(CHAIN, CHAIN);
    let pass = b.declare("pass", ClassicalType::Int { width: 8 }, 0i64.into());
    let again = b.expr("pass < 1").unwrap();
    let next = b.expr("pass + 1").unwrap();
    b.begin_while("once", again);
    b.append(&c);
    b.assign(pass, next);
    b.end().unwrap();
    for q in 0..CHAIN {
        b.add_measure(q, q);
    }
    let program = b.build().unwrap();
    let got = simulate_program(&program)
        .limits(limits)
        .seed(SEED)
        .shots(2000)
        .unwrap();
    assert_eq!(got.metadata.backend, ResolvedBackend::Mps);
    let want = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .marginals()
        .unwrap();
    let want: Vec<f64> = want.marginals.iter().map(|&(_, one)| one).collect();
    assert_rates_close(&one_rates(&got.shots), &want, 0.06);
}
