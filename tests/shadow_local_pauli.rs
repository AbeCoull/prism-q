#[cfg(feature = "parallel")]
use prism_q::ThreadPool;
use prism_q::{
    BackendKind, CircuitBuilder, Gate, NoiseModel, PauliObservable, PauliTerm, PlannedExactness,
    Query, ResolvedBackend, ShadowEnsemble, simulate,
};

fn bell_circuit() -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(2);
    b.h(0).cx(0, 1);
    b.build()
}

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
        b.ry(0.37 * (q as f64 + 1.0), q);
        b.rz(0.21 * (q as f64 + 1.0), q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.rx(0.43 * (q as f64 + 0.5), q);
    }
    b.build()
}

#[test]
fn gate_size_invariant_preserved() {
    assert_eq!(std::mem::size_of::<Gate>(), 16);
}

#[test]
fn local_pauli_convergence_across_backends() {
    let c = non_clifford_circuit(4);
    let obs_list = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(1), PauliTerm::y(2)],
    ];
    let exact = simulate(&c)
        .seed(42)
        .expectation_values(&obs_list)
        .expect("exact expectations");

    let mut ham = PauliObservable::new();
    ham.add_term(0.5, vec![]).unwrap();
    ham.add_term(1.2, vec![PauliTerm::z(0), PauliTerm::z(1)])
        .unwrap();
    ham.add_term(-0.7, vec![PauliTerm::x(2)]).unwrap();
    let exact_ham = simulate(&c)
        .seed(42)
        .observable_expectation(&ham)
        .expect("exact ham")
        .mean;

    let exact_rdm = simulate(&c)
        .seed(42)
        .reduced_density_matrix(&[0, 1])
        .expect("exact rdm");
    let exact_purity = exact_rdm.purity();

    let backends = [
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::DensityMatrix,
    ];

    for kind in backends {
        let shadow = simulate(&c)
            .backend(kind.clone())
            .seed(12345)
            .classical_shadows(ShadowEnsemble::LocalPauli, 24_000)
            .expect("shadow acquisition");
        assert_eq!(shadow.num_qubits(), 4);
        assert_eq!(shadow.num_snapshots(), 24_000);

        let ests = shadow.estimate_paulis(&obs_list, 15).expect("paulis");
        for (i, est) in ests.iter().enumerate() {
            let err = (est.median_of_means - exact[i]).abs();
            assert!(
                err < 0.08,
                "backend={kind:?} obs[{i}]: est={} exact={} err={err}",
                est.median_of_means,
                exact[i]
            );
            assert!(est.shadow_norm_bound > 0.0);
        }

        let ham_est = shadow.estimate_observable(&ham, 15).expect("observable");
        assert!(
            (ham_est.median_of_means - exact_ham).abs() < 0.10,
            "backend={kind:?} ham: est={} exact={exact_ham}",
            ham_est.median_of_means
        );

        let rdm = shadow
            .estimate_reduced_density_matrix(&[0, 1])
            .expect("shadow rdm");
        let max_entry_err = rdm
            .data
            .iter()
            .zip(&exact_rdm.data)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_entry_err < 0.06,
            "backend={kind:?} rdm max_entry_err={max_entry_err}"
        );

        let purity = shadow.estimate_purity(&[0, 1], 10).expect("purity");
        assert!(
            (purity.median_of_means - exact_purity).abs() < 0.08,
            "backend={kind:?} purity: est={} exact={exact_purity}",
            purity.median_of_means
        );

        let renyi = shadow.estimate_renyi2_entropy(&[0, 1], 10).expect("renyi2");
        let exact_renyi = -exact_purity.ln();
        assert!(
            (renyi.median_of_means - exact_renyi).abs() < 0.15,
            "backend={kind:?} renyi2: est={} exact={exact_renyi}",
            renyi.median_of_means
        );
    }
}

#[test]
fn local_pauli_stabilizer_and_product_backends() {
    // GHZ state on Stabilizer backend (also Auto route for Clifford).
    let ghz = ghz_circuit(6);
    let shadow = simulate(&ghz)
        .seed(77)
        .classical_shadows(ShadowEnsemble::LocalPauli, 16_000)
        .expect("ghz shadow");
    assert_eq!(shadow.metadata.backend, ResolvedBackend::Stabilizer);

    let zz = shadow
        .estimate_pauli(&[PauliTerm::z(0), PauliTerm::z(5)], 11)
        .expect("ZZ");
    assert!(
        (zz.median_of_means - 1.0).abs() < 0.08,
        "ZZ={}",
        zz.median_of_means
    );

    let z0 = shadow.estimate_pauli(&[PauliTerm::z(0)], 11).expect("Z0");
    assert!(z0.median_of_means.abs() < 0.06, "Z0={}", z0.median_of_means);

    // Subsystem purity of 1 qubit in GHZ is 0.5.
    let p_single = shadow.estimate_purity(&[0], 9).expect("single purity");
    assert!(
        (p_single.median_of_means - 0.5).abs() < 0.06,
        "purity(q0)={}",
        p_single.median_of_means
    );

    // ProductState backend (Auto route for 0 entangling gates).
    let mut pb = CircuitBuilder::new(5);
    pb.h(0).s(0).ry(0.7, 1).x(2).rx(1.1, 3).h(4);
    let prod = pb.build();
    let p_shadow = simulate(&prod)
        .seed(99)
        .classical_shadows(ShadowEnsemble::LocalPauli, 16_000)
        .expect("product shadow");
    assert_eq!(p_shadow.metadata.backend, ResolvedBackend::ProductState);

    let y0 = p_shadow.estimate_pauli(&[PauliTerm::y(0)], 11).expect("Y0");
    assert!(
        (y0.median_of_means - 1.0).abs() < 0.06,
        "Y0={}",
        y0.median_of_means
    );
    let z2 = p_shadow.estimate_pauli(&[PauliTerm::z(2)], 11).expect("Z2");
    assert!(
        (z2.median_of_means + 1.0).abs() < 0.06,
        "Z2={}",
        z2.median_of_means
    );
}

#[test]
fn local_pauli_cross_shadow_overlap() {
    let bell = bell_circuit();
    let mut b2 = CircuitBuilder::new(2);
    b2.h(0).cx(0, 1).z(0);
    let bell_minus = b2.build();

    let s1 = simulate(&bell)
        .seed(101)
        .classical_shadows(ShadowEnsemble::LocalPauli, 8_000)
        .expect("s1");
    let s2 = simulate(&bell)
        .seed(202)
        .classical_shadows(ShadowEnsemble::LocalPauli, 8_000)
        .expect("s2");
    let s_orth = simulate(&bell_minus)
        .seed(303)
        .classical_shadows(ShadowEnsemble::LocalPauli, 8_000)
        .expect("s_orth");

    let same = s1.estimate_overlap(&s2, None, 9).expect("same overlap");
    assert!(
        (same.median_of_means - 1.0).abs() < 0.08,
        "same overlap={}",
        same.median_of_means
    );

    let orth = s1.estimate_overlap(&s_orth, None, 9).expect("orth overlap");
    assert!(
        orth.median_of_means.abs() < 0.08,
        "orth overlap={}",
        orth.median_of_means
    );
}

#[test]
fn local_pauli_large_mps_zero_clone_smoke() {
    // 24-qubit shallow circuit on MPS: confirms zero-clone canonical local Pauli
    // works well past dense caps at low bond dimension.
    let mut b = CircuitBuilder::new(24);
    for q in 0..24 {
        b.ry(0.5, q);
    }
    for q in (0..23).step_by(2) {
        b.cx(q, q + 1);
    }
    let c = b.build();

    let shadow = simulate(&c)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .seed(42)
        .classical_shadows(ShadowEnsemble::LocalPauli, 4_000)
        .expect("mps 24q shadow");
    assert_eq!(shadow.metadata.backend, ResolvedBackend::Mps);

    let exact_z0 = simulate(&c)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .seed(42)
        .expectation_values(&[
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(0), PauliTerm::z(1)],
        ])
        .expect("exact mps");
    let ests = shadow
        .estimate_paulis(
            &[
                vec![PauliTerm::z(0)],
                vec![PauliTerm::z(0), PauliTerm::z(1)],
            ],
            9,
        )
        .expect("mps shadow est");
    assert!((ests[0].median_of_means - exact_z0[0]).abs() < 0.08);
    assert!((ests[1].median_of_means - exact_z0[1]).abs() < 0.12);
}

#[test]
fn local_pauli_noisy_density_matrix() {
    let bell = bell_circuit();
    let noise = NoiseModel::uniform_depolarizing(&bell, 0.05);
    let obs = vec![
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
    ];
    let exact = simulate(&bell)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values(&obs)
        .expect("exact noisy dm");

    let shadow = simulate(&bell)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .classical_shadows(ShadowEnsemble::LocalPauli, 16_000)
        .expect("noisy dm shadow");
    let ests = shadow.estimate_paulis(&obs, 11).expect("est");
    for i in 0..obs.len() {
        assert!(
            (ests[i].median_of_means - exact[i]).abs() < 0.08,
            "noisy dm obs[{i}]: est={} exact={}",
            ests[i].median_of_means,
            exact[i]
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn local_pauli_thread_count_determinism() {
    let c = non_clifford_circuit(5);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::y(2)],
        vec![PauliTerm::z(3), PauliTerm::z(4)],
    ];

    for kind in [
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 32 },
        BackendKind::DensityMatrix,
    ] {
        let p1 = ThreadPool::with_threads(1).expect("pool 1");
        let p4 = ThreadPool::with_threads(4).expect("pool 4");

        let s1 = p1.install(|| {
            simulate(&c)
                .backend(kind.clone())
                .seed(2025)
                .classical_shadows(ShadowEnsemble::LocalPauli, 512)
                .expect("s1")
        });
        let s4 = p4.install(|| {
            simulate(&c)
                .backend(kind.clone())
                .seed(2025)
                .classical_shadows(ShadowEnsemble::LocalPauli, 512)
                .expect("s4")
        });

        let e1 = p1.install(|| s1.estimate_paulis(&obs, 8).unwrap());
        let e4 = p4.install(|| s4.estimate_paulis(&obs, 8).unwrap());
        assert_eq!(e1, e4, "determinism mismatch on backend={kind:?}");
    }
}

#[test]
fn plan_classical_shadows_reports_route_and_memory() {
    let ghz = ghz_circuit(6);
    let plan = simulate(&ghz)
        .plan(Query::ClassicalShadows {
            ensemble: &ShadowEnsemble::LocalPauli,
            num_snapshots: 1000,
        })
        .expect("plan");
    assert_eq!(plan.backend, ResolvedBackend::Stabilizer);
    assert_eq!(
        plan.exactness,
        PlannedExactness::Estimated { samples: 1000 }
    );
    assert!(plan.peak_memory.bytes.is_some());
    assert!(plan.would_fail.is_none());

    // require_exact flags would_fail on plan and errors at execution.
    let exact_plan = simulate(&ghz)
        .require_exact()
        .plan(Query::ClassicalShadows {
            ensemble: &ShadowEnsemble::LocalPauli,
            num_snapshots: 100,
        })
        .expect("exact plan");
    assert!(exact_plan.would_fail.is_some());
    assert!(
        simulate(&ghz)
            .require_exact()
            .seed(1)
            .classical_shadows(ShadowEnsemble::LocalPauli, 100)
            .is_err()
    );

    // Zero snapshots returns InvalidParameter.
    assert!(
        simulate(&ghz)
            .plan(Query::ClassicalShadows {
                ensemble: &ShadowEnsemble::LocalPauli,
                num_snapshots: 0,
            })
            .is_err()
    );
}

#[test]
fn local_pauli_prefix_reuse_matches_naive_per_snapshot_distribution() {
    // Compare prefix-reused acquisition across Statevector, MPS, Stabilizer,
    // and DensityMatrix against exact single- and two-qubit expectations on a
    // 3-qubit GHZ state, verifying identical distribution statistics.
    let c = ghz_circuit(3);
    let obs = vec![
        vec![PauliTerm::x(0), PauliTerm::x(1), PauliTerm::x(2)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
        vec![PauliTerm::y(0), PauliTerm::y(1), PauliTerm::x(2)],
    ];
    let exact = simulate(&c).seed(42).expectation_values(&obs).unwrap();

    for kind in [
        BackendKind::Statevector,
        BackendKind::Stabilizer,
        BackendKind::Mps { max_bond_dim: 16 },
        BackendKind::DensityMatrix,
    ] {
        let shadow = simulate(&c)
            .backend(kind.clone())
            .seed(777)
            .classical_shadows(ShadowEnsemble::LocalPauli, 32_000)
            .expect("shadow");
        let ests = shadow.estimate_paulis(&obs, 16).unwrap();
        for i in 0..obs.len() {
            assert!(
                (ests[i].median_of_means - exact[i]).abs() < 0.12,
                "kind={kind:?} obs[{i}]: got {} expected {}",
                ests[i].median_of_means,
                exact[i]
            );
        }
    }
}
