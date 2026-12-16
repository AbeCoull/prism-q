#[cfg(feature = "parallel")]
use prism_q::ThreadPool;
use prism_q::backend::Backend;
use prism_q::{
    BackendKind, CircuitBuilder, GateFilter, NoiseBuilder, NoiseChannel, NoiseModel,
    PauliObservable, PauliTerm, ReadoutError, ResolvedBackend, RobustShadowCalibration,
    ShadowEnsemble, StabilizerBackend, simulate,
};

fn ghz_circuit(n: usize) -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(n);
    b.h(0);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    b.build()
}

fn non_clifford_circuit(n: usize) -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.4 * (q as f64 + 1.0), q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.rx(0.3 * (q as f64 + 0.5), q);
    }
    b.build()
}

#[test]
fn noisy_trajectory_shadows_match_exact_density_matrix() {
    let c = non_clifford_circuit(3);
    let depol = NoiseModel::uniform_depolarizing(&c, 0.04);
    let damp = NoiseModel::with_amplitude_damping(&c, 0.05);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(1), PauliTerm::y(2)],
    ];

    for (label, model) in [("depol", &depol), ("amp_damp", &damp)] {
        let exact = simulate(&c)
            .backend(BackendKind::DensityMatrix)
            .noise(model)
            .seed(42)
            .expectation_values(&obs)
            .expect("exact dm");

        for kind in [
            BackendKind::Statevector,
            BackendKind::Mps { max_bond_dim: 32 },
        ] {
            let shadow = simulate(&c)
                .backend(kind.clone())
                .noise(model)
                .seed(777)
                .classical_shadows(ShadowEnsemble::LocalPauli, 16_000)
                .expect("noisy trajectory shadow");
            let ests = shadow.estimate_paulis(&obs, 11).unwrap();
            for i in 0..obs.len() {
                assert!(
                    (ests[i].median_of_means - exact[i]).abs() < 0.08,
                    "{label} {kind:?} obs[{i}]: got {} exact {}",
                    ests[i].median_of_means,
                    exact[i]
                );
            }
        }
    }
}

#[test]
fn noisy_trajectory_shadows_past_density_matrix_cap_on_mps_and_stabilizer() {
    // 16-qubit noisy GHZ: well past DensityMatrix cap, runs via Stabilizer and MPS trajectories.
    let ghz = ghz_circuit(16);
    let noise = NoiseModel::uniform_depolarizing(&ghz, 0.01);

    let stab_shadow = simulate(&ghz)
        .noise(&noise)
        .seed(123)
        .classical_shadows(ShadowEnsemble::LocalPauli, 4_000)
        .expect("16q stabilizer noisy shadow");
    assert_eq!(stab_shadow.metadata.backend, ResolvedBackend::Stabilizer);

    let mps_shadow = simulate(&ghz)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .noise(&noise)
        .seed(123)
        .classical_shadows(ShadowEnsemble::LocalPauli, 2_000)
        .expect("16q mps noisy shadow");
    assert_eq!(mps_shadow.metadata.backend, ResolvedBackend::Mps);

    // Adjacent Z_0 Z_1 correlation should stay strongly positive (~0.95) under 1% depol.
    let zz_s = stab_shadow
        .estimate_pauli(&[PauliTerm::z(0), PauliTerm::z(1)], 9)
        .unwrap();
    let zz_m = mps_shadow
        .estimate_pauli(&[PauliTerm::z(0), PauliTerm::z(1)], 9)
        .unwrap();
    assert!(
        zz_s.median_of_means > 0.80,
        "stab ZZ={}",
        zz_s.median_of_means
    );
    assert!(
        zz_m.median_of_means > 0.80,
        "mps ZZ={}",
        zz_m.median_of_means
    );
}

#[test]
fn derandomized_pauli_is_unbiased_and_beats_uniform_variance() {
    // Structured 6-qubit Hamiltonian with weight-3 and weight-4 terms where
    // uniform random LocalPauli hits each term only ~1/27 to 1/81 of shots.
    let c = non_clifford_circuit(6);
    let mut ham = PauliObservable::new();
    ham.add_term(0.25, vec![]).unwrap();
    ham.add_term(1.0, vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(2)])
        .unwrap();
    ham.add_term(
        -0.8,
        vec![
            PauliTerm::x(0),
            PauliTerm::x(1),
            PauliTerm::y(2),
            PauliTerm::z(3),
        ],
    )
    .unwrap();
    ham.add_term(
        0.6,
        vec![
            PauliTerm::y(2),
            PauliTerm::z(3),
            PauliTerm::x(4),
            PauliTerm::x(5),
        ],
    )
    .unwrap();
    ham.add_term(
        -0.5,
        vec![
            PauliTerm::z(1),
            PauliTerm::z(2),
            PauliTerm::z(4),
            PauliTerm::z(5),
        ],
    )
    .unwrap();

    let exact = simulate(&c)
        .seed(42)
        .observable_expectation(&ham)
        .unwrap()
        .mean;

    let m = 2_000usize;
    let derand = simulate(&c)
        .seed(55)
        .classical_shadows(ShadowEnsemble::derandomized_pauli(ham.clone()), m)
        .expect("derandomized shadow");
    assert_eq!(derand.ensemble_name(), "derandomized_pauli");

    let unif = simulate(&c)
        .seed(55)
        .classical_shadows(ShadowEnsemble::LocalPauli, m)
        .expect("uniform shadow");

    let d_est = derand.estimate_observable(&ham, 9).expect("derand est");
    let u_est = unif.estimate_observable(&ham, 9).expect("unif est");

    assert!(
        (d_est.mean - exact).abs() < 0.08,
        "derandomized est={} exact={exact}",
        d_est.mean
    );
    assert!(
        d_est.std_error < u_est.std_error,
        "expected derandomized std_error ({}) < uniform std_error ({})",
        d_est.std_error,
        u_est.std_error
    );
}

#[test]
fn robust_shadow_calibration_mitigates_readout_and_gate_noise_local_pauli() {
    // Symmetric readout error p = 0.08 attenuates weight-k Paulis by (1 - 2p)^k = 0.84^k.
    let n = 4usize;
    let p = 0.08;
    let readout = vec![Some(ReadoutError { p01: p, p10: p }); n];
    let cal = RobustShadowCalibration::calibrate_with_readout(
        n,
        ShadowEnsemble::LocalPauli,
        readout.clone(),
        24_000,
        1001,
        3,
    )
    .expect("robust local calibration");

    let expected_f1 = 1.0 - 2.0 * p;
    let expected_f2 = expected_f1 * expected_f1;
    assert!(
        (cal.weight_factors[1] - expected_f1).abs() < 0.03,
        "f1={} expected={expected_f1}",
        cal.weight_factors[1]
    );
    assert!(
        (cal.weight_factors[2] - expected_f2).abs() < 0.05,
        "f2={} expected={expected_f2}",
        cal.weight_factors[2]
    );

    // Prepare GHZ(4) with same readout noise on shadow outcomes.
    let ghz = ghz_circuit(n);
    let model = NoiseModel {
        after_gate: vec![Vec::new(); ghz.noise_slot_count()],
        readout,
    };
    let noisy_shadow = simulate(&ghz)
        .noise(&model)
        .seed(2002)
        .classical_shadows(ShadowEnsemble::LocalPauli, 24_000)
        .expect("noisy ghz shadow");

    let zz = vec![PauliTerm::z(0), PauliTerm::z(1)];
    let raw = noisy_shadow.estimate_pauli(&zz, 11).unwrap();
    let mit = noisy_shadow
        .estimate_pauli_mitigated(&zz, 11, &cal)
        .unwrap();
    // Raw ZZ is biased down to ~0.84^2 = 0.7056; mitigated recovers ~1.0!
    assert!(
        raw.median_of_means < 0.80,
        "expected biased raw ZZ, got {}",
        raw.median_of_means
    );
    assert!(
        (mit.median_of_means - 1.0).abs() < 0.08,
        "mitigated ZZ={} expected ~1.0",
        mit.median_of_means
    );
}

#[test]
fn robust_shadow_calibration_mitigates_global_clifford_fidelity() {
    let n = 3usize;
    let builder = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.01 },
        )
        .uniform_readout_error(0.05, 0.05);

    let cal = RobustShadowCalibration::calibrate(
        n,
        ShadowEnsemble::GlobalClifford,
        &builder,
        6_000,
        3003,
        n,
    )
    .expect("robust global calibration");
    let f = cal.global_factor.expect("global factor");
    assert!(
        f > 0.3 && f < 0.95,
        "unexpected global attenuation factor f={f}"
    );

    let ghz = ghz_circuit(n);
    let noisy_shadow = simulate(&ghz)
        .shadow_noise(&builder)
        .seed(4004)
        .classical_shadows(ShadowEnsemble::GlobalClifford, 6_000)
        .expect("noisy global shadow");

    let mut target = StabilizerBackend::new(0);
    target.init(n, 0).unwrap();
    target.apply_instructions(&ghz.instructions).unwrap();

    let raw = noisy_shadow
        .estimate_fidelity_stabilizer(&target, 11)
        .unwrap();
    let mit = noisy_shadow
        .estimate_fidelity_stabilizer_mitigated(&target, 11, &cal)
        .unwrap();
    assert!(
        raw.median_of_means < 0.85,
        "expected biased raw fidelity, got {}",
        raw.median_of_means
    );
    assert!(
        (mit.median_of_means - 1.0).abs() < 0.12,
        "mitigated fidelity={} expected ~1.0",
        mit.median_of_means
    );
}

#[cfg(feature = "parallel")]
#[test]
fn noisy_trajectory_shadow_thread_count_determinism() {
    let c = non_clifford_circuit(4);
    let noise = NoiseModel::uniform_depolarizing(&c, 0.03);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
    ];

    let p1 = ThreadPool::with_threads(1).unwrap();
    let p4 = ThreadPool::with_threads(4).unwrap();
    let s1 = p1.install(|| {
        simulate(&c)
            .noise(&noise)
            .seed(808)
            .classical_shadows(ShadowEnsemble::LocalPauli, 512)
            .unwrap()
    });
    let s4 = p4.install(|| {
        simulate(&c)
            .noise(&noise)
            .seed(808)
            .classical_shadows(ShadowEnsemble::LocalPauli, 512)
            .unwrap()
    });
    assert_eq!(
        s1.estimate_paulis(&obs, 8).unwrap(),
        s4.estimate_paulis(&obs, 8).unwrap()
    );
}
