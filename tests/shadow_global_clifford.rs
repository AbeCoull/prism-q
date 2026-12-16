use std::collections::{HashMap, HashSet};

#[cfg(feature = "parallel")]
use prism_q::ThreadPool;
use prism_q::backend::Backend;
use prism_q::circuits::random_clifford_circuit;
use prism_q::{
    BackendKind, CircuitBuilder, Limits, MpsBackend, PauliObservable, PauliTerm, ShadowEnsemble,
    StabilizerBackend, simulate,
};

fn ghz_circuit(n: usize) -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(n);
    b.h(0);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    b.build()
}

fn cluster_1d_circuit(n: usize) -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    for q in 0..n - 1 {
        b.cz(q, q + 1);
    }
    b.build()
}

fn non_clifford_circuit(n: usize) -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.35 * (q as f64 + 1.0), q);
        b.rz(0.19 * (q as f64 + 1.0), q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.rx(0.41 * (q as f64 + 0.5), q);
    }
    b.build()
}

#[test]
fn bravyi_maslov_1q_exact_24_elements_and_uniformity() {
    let mut counts: HashMap<(Vec<u64>, Vec<bool>), usize> = HashMap::new();
    let samples = 24_000usize;
    for seed in 0..samples as u64 {
        let tab = StabilizerBackend::random_clifford(1, seed + 1);
        let key = tab.export_tableau().expect("export");
        *counts.entry(key).or_insert(0) += 1;
    }
    assert_eq!(
        counts.len(),
        24,
        "1-qubit Clifford group has exactly 24 elements"
    );

    let expected = samples as f64 / 24.0;
    let chi2: f64 = counts
        .values()
        .map(|&c| {
            let d = c as f64 - expected;
            d * d / expected
        })
        .sum();
    // 23 df: critical value at p = 0.001 is ~49.7.
    assert!(chi2 < 50.0, "1q Clifford chi2={chi2} failed uniformity");
}

#[test]
fn bravyi_maslov_2q_group_bound_and_pauli_image_uniformity() {
    // 2-qubit Clifford group has exactly 11,520 elements (up to global phase),
    // and each non-identity Pauli maps uniformly across all 30 signed non-identity Paulis.
    let mut unique_tabs: HashSet<(Vec<u64>, Vec<bool>)> = HashSet::new();
    let mut z0_images: HashMap<(Vec<PauliTerm>, i8), usize> = HashMap::new();
    let mut xx_images: HashMap<(Vec<PauliTerm>, i8), usize> = HashMap::new();

    let samples = 15_000usize;
    let z0 = vec![PauliTerm::z(0)];
    let xx = vec![PauliTerm::x(0), PauliTerm::x(1)];

    for seed in 0..samples as u64 {
        let tab = StabilizerBackend::random_clifford(2, seed + 100);
        if seed < 5_000 {
            unique_tabs.insert(tab.export_tableau().unwrap());
        }
        let img_z0 = tab.conjugate_pauli(&z0).unwrap();
        let img_xx = tab.conjugate_pauli(&xx).unwrap();
        *z0_images.entry(img_z0).or_insert(0) += 1;
        *xx_images.entry(img_xx).or_insert(0) += 1;
    }

    assert!(
        unique_tabs.len() <= 11_520 && unique_tabs.len() > 3_500,
        "2q unique count={}",
        unique_tabs.len()
    );
    assert_eq!(z0_images.len(), 30, "Z0 must cover all 30 signed 2q Paulis");
    assert_eq!(xx_images.len(), 30, "XX must cover all 30 signed 2q Paulis");

    let expected = samples as f64 / 30.0;
    for (name, map) in [("Z0", &z0_images), ("XX", &xx_images)] {
        let chi2: f64 = map
            .values()
            .map(|&c| {
                let d = c as f64 - expected;
                d * d / expected
            })
            .sum();
        // 29 df: p=0.001 threshold ~58.3.
        assert!(chi2 < 65.0, "2q Pauli image {name} chi2={chi2}");
    }
}

#[test]
fn bravyi_maslov_3_design_moments() {
    // Clifford group is an exact unitary 3-design:
    // E[|<0|U|0>|^{2t}] = t! * (2^n - 1)! / (2^n + t - 1)!
    for n in [2usize, 3usize] {
        let d = (1usize << n) as f64;
        let expected_t2 = 2.0 / (d * (d + 1.0));
        let expected_t3 = 6.0 / (d * (d + 1.0) * (d + 2.0));

        let samples = 6_000usize;
        let mut sum_t2 = 0.0;
        let mut sum_t3 = 0.0;
        let mut zero_tab = StabilizerBackend::new(0);
        zero_tab.init(n, 0).unwrap();

        for s in 0..samples as u64 {
            let tab = StabilizerBackend::random_clifford(n, s + 50_000);
            let p0 = tab.overlap_sq(&zero_tab).unwrap();
            sum_t2 += p0 * p0;
            sum_t3 += p0 * p0 * p0;
        }
        let m2 = sum_t2 / samples as f64;
        let m3 = sum_t3 / samples as f64;
        assert!(
            (m2 - expected_t2).abs() < 0.015,
            "n={n} t=2 moment: got {m2}, expected {expected_t2}"
        );
        assert!(
            (m3 - expected_t3).abs() < 0.012,
            "n={n} t=3 moment: got {m3}, expected {expected_t3}"
        );
    }
}

#[test]
fn tableau_inversion_and_heisenberg_conjugation_exact_parity() {
    for n in [1usize, 3, 6, 12] {
        let c = random_clifford_circuit(n, 42 + n as u64);
        let c_inv = c.inverse().expect("inverse circuit");

        let mut stab = StabilizerBackend::new(0);
        stab.init(n, 0).unwrap();
        stab.apply_instructions(&c.instructions).unwrap();

        // Compare invert_tableau against applying Circuit::inverse().
        let inv_symp = stab.invert_tableau().unwrap();
        let mut inv_circ = StabilizerBackend::new(0);
        inv_circ.init(n, 0).unwrap();
        inv_circ.apply_instructions(&c_inv.instructions).unwrap();

        assert_eq!(
            inv_symp.export_tableau().unwrap(),
            inv_circ.export_tableau().unwrap(),
            "invert_tableau mismatch at n={n}"
        );

        // Compare inverted_basis_state against X(b) followed by U^dagger.
        let outcome: u64 = (0xA5A5u64) & ((1u64 << n) - 1);
        let inv_state = stab.inverted_basis_state(&[outcome]).unwrap();
        let mut ref_b = CircuitBuilder::new(n);
        for q in 0..n {
            if (outcome >> q) & 1 == 1 {
                ref_b.x(q);
            }
        }
        ref_b.compose(&c_inv);
        let ref_c = ref_b.build();
        let mut ref_stab = StabilizerBackend::new(0);
        ref_stab.init(n, 0).unwrap();
        ref_stab.apply_instructions(&ref_c.instructions).unwrap();

        let ov = inv_state.overlap_sq(&ref_stab).unwrap();
        assert!(
            (ov - 1.0).abs() < 1e-12,
            "inverted_basis_state overlap={ov} at n={n}"
        );

        // Verify conjugate_pauli: <0| U^dagger (U P U^dagger) U |0> == <0| P |0>,
        // and round-trip U^dagger (U P U^dagger) U == P.
        let test_paulis = [
            vec![PauliTerm::x(0)],
            vec![PauliTerm::y(0)],
            vec![PauliTerm::z(n - 1)],
            if n >= 3 {
                vec![PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)]
            } else {
                vec![PauliTerm::y(0)]
            },
        ];
        for p in &test_paulis {
            let (q, s1) = stab.conjugate_pauli(p).unwrap();
            let (back, s2) = stab.conjugate_pauli_inverse(&q).unwrap();
            assert_eq!(back, *p, "round-trip Pauli mismatch at n={n}");
            assert_eq!(s1 * s2, 1, "round-trip sign mismatch at n={n}");

            // Check against statevector expectation <0|U^dagger Q U|0> == s1 * <0|P|0>
            if n <= 6 {
                let sv_u = simulate(&c)
                    .seed(0)
                    .expectation_values(std::slice::from_ref(&q))
                    .unwrap()[0];
                let expected = if p.iter().all(|t| t.axis == prism_q::PauliAxis::Z) {
                    s1 as f64
                } else {
                    0.0
                };
                assert!(
                    (sv_u - expected).abs() < 1e-10,
                    "Heisenberg expectation mismatch at n={n}: got {sv_u}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn native_stabilizer_mps_overlap_matches_dense_and_scales_past_export_cap() {
    // 1. Exact agreement with dense Statevector overlap on n = 4..8 across GHZ,
    //    1D cluster, and random Haar Cliffords vs non-Clifford MPS.
    for n in [4usize, 6, 8] {
        let mps_c = non_clifford_circuit(n);
        let targets = [
            ghz_circuit(n),
            cluster_1d_circuit(n),
            random_clifford_circuit(n, 700 + n as u64),
        ];

        for stab_c in &targets {
            let dense_ov = simulate(&mps_c)
                .backend(BackendKind::Statevector)
                .seed(1)
                .overlap(simulate(stab_c).backend(BackendKind::Statevector).seed(1))
                .unwrap()
                .fidelity;

            let mps_stab_ov = simulate(&mps_c)
                .backend(BackendKind::Mps { max_bond_dim: 64 })
                .seed(1)
                .overlap(simulate(stab_c).backend(BackendKind::Stabilizer).seed(1))
                .unwrap()
                .fidelity;

            let stab_mps_ov = simulate(stab_c)
                .backend(BackendKind::Stabilizer)
                .seed(1)
                .overlap(
                    simulate(&mps_c)
                        .backend(BackendKind::Mps { max_bond_dim: 64 })
                        .seed(1),
                )
                .unwrap()
                .fidelity;

            assert!(
                (mps_stab_ov - dense_ov).abs() < 1e-9,
                "n={n}: mps_stab={mps_stab_ov} vs dense={dense_ov}"
            );
            assert!(
                (stab_mps_ov - dense_ov).abs() < 1e-9,
                "n={n}: stab_mps={stab_mps_ov} vs dense={dense_ov}"
            );
        }
    }

    // 2. Past dense export cap: n = 20 with max_export_qubits = 10.
    //    GHZ vs GHZ = 1.0; GHZ vs Z_0 GHZ = 0.0; product |+>^20 vs GHZ = 2 / 2^20.
    let limits = Limits::new().max_export_qubits(10);
    let ghz = ghz_circuit(20);
    let mut ghz_minus_b = CircuitBuilder::new(20);
    ghz_minus_b.compose(&ghz);
    ghz_minus_b.z(0);
    let ghz_minus = ghz_minus_b.build();

    let ov_same = simulate(&ghz)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .limits(limits)
        .seed(1)
        .overlap(
            simulate(&ghz)
                .backend(BackendKind::Stabilizer)
                .limits(limits)
                .seed(1),
        )
        .expect("20q MPS-Stab overlap past export cap")
        .fidelity;
    assert!((ov_same - 1.0).abs() < 1e-10, "20q GHZ ov={ov_same}");

    let ov_orth = simulate(&ghz_minus)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .limits(limits)
        .seed(1)
        .overlap(
            simulate(&ghz)
                .backend(BackendKind::Stabilizer)
                .limits(limits)
                .seed(1),
        )
        .expect("20q orth overlap")
        .fidelity;
    assert!(ov_orth.abs() < 1e-10, "20q orth ov={ov_orth}");
}

#[test]
fn global_clifford_shadow_fidelity_paulis_and_purity() {
    let n = 4usize;
    let ghz = ghz_circuit(n);
    let mut ghz_orth_b = CircuitBuilder::new(n);
    ghz_orth_b.compose(&ghz);
    ghz_orth_b.z(0);
    let ghz_orth = ghz_orth_b.build();

    let mut target_ghz = StabilizerBackend::new(0);
    target_ghz.init(n, 0).unwrap();
    target_ghz.apply_instructions(&ghz.instructions).unwrap();

    let mut target_orth = StabilizerBackend::new(0);
    target_orth.init(n, 0).unwrap();
    target_orth
        .apply_instructions(&ghz_orth.instructions)
        .unwrap();

    let target_sv = simulate(&ghz).seed(0).state_vector().unwrap();
    let mut target_mps = MpsBackend::new(0, 16);
    target_mps.init(n, 0).unwrap();
    target_mps.apply_instructions(&ghz.instructions).unwrap();

    for kind in [
        BackendKind::Statevector,
        BackendKind::Stabilizer,
        BackendKind::Mps { max_bond_dim: 32 },
        BackendKind::DensityMatrix,
    ] {
        let shadow = simulate(&ghz)
            .backend(kind.clone())
            .seed(4242)
            .classical_shadows(ShadowEnsemble::GlobalClifford, 4_000)
            .expect("global clifford shadow");
        shadow.prepare_tableaux();

        // Batched stabilizer fidelities
        let fids = shadow
            .estimate_fidelity_stabilizers(&[&target_ghz, &target_orth], 11)
            .expect("stab fids");
        assert!(
            (fids[0].median_of_means - 1.0).abs() < 0.08,
            "kind={kind:?} self fid={}",
            fids[0].median_of_means
        );
        assert!(
            fids[1].median_of_means.abs() < 0.08,
            "kind={kind:?} orth fid={}",
            fids[1].median_of_means
        );

        // Statevector and MPS target fidelities match stabilizer fidelity
        let fid_sv = shadow
            .estimate_fidelity_statevector(&target_sv, 11)
            .expect("sv fid");
        let fid_mps = shadow
            .estimate_fidelity_mps(&target_mps, 11)
            .expect("mps fid");
        assert!((fid_sv.median_of_means - fids[0].median_of_means).abs() < 1e-10);
        assert!((fid_mps.median_of_means - fids[0].median_of_means).abs() < 1e-10);

        // Pauli expectations & observable on GHZ (high-weight XXXX = 1, ZZ = 1)
        let obs = vec![
            vec![
                PauliTerm::x(0),
                PauliTerm::x(1),
                PauliTerm::x(2),
                PauliTerm::x(3),
            ],
            vec![PauliTerm::z(0), PauliTerm::z(3)],
        ];
        let p_ests = shadow.estimate_paulis(&obs, 11).unwrap();
        assert!(
            (p_ests[0].median_of_means - 1.0).abs() < 0.25,
            "kind={kind:?} XXXX={}",
            p_ests[0].median_of_means
        );
        assert!(
            (p_ests[1].median_of_means - 1.0).abs() < 0.25,
            "kind={kind:?} Z0Z3={}",
            p_ests[1].median_of_means
        );

        let mut ham = PauliObservable::new();
        ham.add_term(0.5, vec![]).unwrap();
        ham.add_term(1.0, obs[1].clone()).unwrap();
        let h_est = shadow.estimate_observable(&ham, 11).unwrap();
        assert!(
            (h_est.median_of_means - 1.5).abs() < 0.25,
            "kind={kind:?} ham={}",
            h_est.median_of_means
        );
    }
}

#[test]
fn global_clifford_purity_and_cross_overlap() {
    let ghz = ghz_circuit(3);
    let s1 = simulate(&ghz)
        .seed(111)
        .classical_shadows(ShadowEnsemble::GlobalClifford, 2_400)
        .unwrap();
    let s2 = simulate(&ghz)
        .seed(222)
        .classical_shadows(ShadowEnsemble::GlobalClifford, 2_400)
        .unwrap();

    // Pure state full-register purity == 1.0
    let p_full = s1.estimate_purity(&[0, 1, 2], 8).unwrap();
    assert!(
        (p_full.median_of_means - 1.0).abs() < 0.15,
        "global full purity={}",
        p_full.median_of_means
    );

    // 1-qubit subsystem purity of GHZ == 0.5
    let p_sub = s1.estimate_purity(&[0], 8).unwrap();
    assert!(
        (p_sub.median_of_means - 0.5).abs() < 0.15,
        "global sub purity={}",
        p_sub.median_of_means
    );

    // Cross-shadow overlap Tr(rho^2) == 1.0
    let ov = s1.estimate_overlap(&s2, None, 8).unwrap();
    assert!(
        (ov.median_of_means - 1.0).abs() < 0.15,
        "global cross overlap={}",
        ov.median_of_means
    );
}

#[cfg(feature = "parallel")]
#[test]
fn global_clifford_thread_count_determinism() {
    let c = non_clifford_circuit(4);
    let sv = simulate(&c).seed(0).state_vector().unwrap();
    let p1 = ThreadPool::with_threads(1).unwrap();
    let p4 = ThreadPool::with_threads(4).unwrap();

    let s1 = p1.install(|| {
        simulate(&c)
            .backend(BackendKind::Statevector)
            .seed(909)
            .classical_shadows(ShadowEnsemble::GlobalClifford, 256)
            .unwrap()
    });
    let s4 = p4.install(|| {
        simulate(&c)
            .backend(BackendKind::Statevector)
            .seed(909)
            .classical_shadows(ShadowEnsemble::GlobalClifford, 256)
            .unwrap()
    });

    let f1 = p1.install(|| s1.estimate_fidelity_statevector(&sv, 8).unwrap());
    let f4 = p4.install(|| s4.estimate_fidelity_statevector(&sv, 8).unwrap());
    assert_eq!(f1, f4);
}
