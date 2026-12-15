use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use prism_q::sim::noise::NoiseModel;
use prism_q::{BackendKind, Circuit, Gate, PauliTerm, Query, ResolvedBackend, simulate};

const SEED: u64 = 42;

fn shuffled_brickwork(n: usize, depth: usize, seed: u64) -> (Circuit, Circuit, Vec<usize>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let mut native = Circuit::new(n, 0);
    let mut shuffled = Circuit::new(n, 0);
    for layer in 0..depth {
        for (q, &pq) in perm.iter().enumerate() {
            let a = rng.random_range(0.1..2.4);
            let b = rng.random_range(0.1..2.4);
            native.add_gate(Gate::Ry(a), &[q]);
            native.add_gate(Gate::Rz(b), &[q]);
            shuffled.add_gate(Gate::Ry(a), &[pq]);
            shuffled.add_gate(Gate::Rz(b), &[pq]);
        }
        let mut q = layer % 2;
        while q + 1 < n {
            native.add_gate(Gate::Cx, &[q, q + 1]);
            shuffled.add_gate(Gate::Cx, &[perm[q], perm[q + 1]]);
            q += 2;
        }
    }
    (native, shuffled, perm)
}

#[test]
fn mps_permuted_1d_brickwork_matches_statevector_and_native_bond() {
    let (native, shuffled, _perm) = shuffled_brickwork(12, 8, 0xDEAD_BEEF);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(3), PauliTerm::y(7)],
        vec![PauliTerm::z(11)],
    ];

    let sv = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let mps_shuf = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    let mps_nat = simulate(&native)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();

    for (g, w) in mps_shuf.values.iter().zip(&sv) {
        assert!(
            (g - w).abs() < 1e-12,
            "MPS expectation mismatch: {g} vs {w}"
        );
    }
    // Recovered 1D order achieves the same low peak bond dimension as the native 1D chain.
    assert_eq!(mps_shuf.metadata.bond, mps_nat.metadata.bond);

    // Verify probabilities, marginals, and reduced density matrix all unmap logical qubits.
    let sv_p = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let mps_p = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    for (g, w) in mps_p.iter().zip(&sv_p) {
        assert!((g - w).abs() < 1e-12);
    }

    let sv_rdm = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .reduced_density_matrix(&[2, 9])
        .unwrap();
    let mps_rdm = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .reduced_density_matrix(&[2, 9])
        .unwrap();
    for (g, w) in mps_rdm.data.iter().zip(&sv_rdm.data) {
        assert!((g - w).norm() < 1e-12);
    }
}

#[test]
fn mpo_permuted_1d_noisy_brickwork_matches_density_matrix() {
    let (_native, shuffled, _perm) = shuffled_brickwork(8, 4, SEED);
    let noise = NoiseModel::uniform_depolarizing(&shuffled, 0.02);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(5)],
        vec![PauliTerm::y(7)],
    ];

    let dm = simulate(&shuffled)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let mpo = simulate(&shuffled)
        .backend(BackendKind::Mpo { max_bond_dim: 64 })
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    for (g, w) in mpo.iter().zip(&dm) {
        assert!(
            (g - w).abs() < 1e-11,
            "MPO expectation mismatch: {g} vs {w}"
        );
    }

    let dm_m = simulate(&shuffled)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .marginals()
        .unwrap();
    let mpo_m = simulate(&shuffled)
        .backend(BackendKind::Mpo { max_bond_dim: 64 })
        .noise(&noise)
        .seed(SEED)
        .marginals()
        .unwrap();
    for (g, w) in mpo_m.marginals.iter().zip(&dm_m.marginals) {
        assert!((g.0 - w.0).abs() < 1e-11 && (g.1 - w.1).abs() < 1e-11);
    }
}

#[test]
fn auto_unlocks_exact_mps_on_permuted_low_bond_1d_chain() {
    // 22q depth-4 brickwork has exact 1D MPS bond <= 4; after permuting qubit indices,
    // 1D order recovery lets Auto recognize the exact low-bond chain for sampling
    // instead of falling back to dense statevector.
    let (_native, shuffled, _perm) = shuffled_brickwork(22, 4, SEED);
    let mut with_meas = shuffled.clone();
    with_meas.num_classical_bits = 22;
    for q in 0..22 {
        with_meas.add_measure(q, q);
    }
    let plan = simulate(&with_meas).plan(Query::Shots(128)).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mps);
    assert_eq!(plan.exactness, prism_q::PlannedExactness::Exact);

    // Also verify exact marginal parity on the reordered 22q chain under explicit MPS.
    let mps_res = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .seed(SEED)
        .marginals()
        .unwrap();
    let sv_res = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .marginals()
        .unwrap();
    for (g, w) in mps_res.marginals.iter().zip(&sv_res.marginals) {
        assert!((g.0 - w.0).abs() < 1e-11 && (g.1 - w.1).abs() < 1e-11);
    }
    // Exercise shot sampling on Auto too so execution and plan agree.
    let shots = simulate(&with_meas).seed(SEED).shots(32).unwrap();
    assert_eq!(shots.shots.len(), 32);
    assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
}
