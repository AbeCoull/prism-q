use super::*;
use crate::gates::Gate;
use crate::sim::{BackendKind, simulate};
use num_complex::Complex64;

fn build_qaoa(n: usize, edges: &[(usize, usize, f64)], gammas: &[f64], betas: &[f64]) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for (&g, &b) in gammas.iter().zip(betas.iter()) {
        for &(u, v, w) in edges {
            c.add_gate(Gate::Rzz(g * w), &[u, v]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(b), &[q]);
        }
    }
    c
}

fn complete_multipartite_edges(block_sizes: &[usize]) -> (usize, Vec<(usize, usize, f64)>) {
    let mut offsets = Vec::new();
    let mut n = 0;
    for &sz in block_sizes {
        offsets.push(n);
        n += sz;
    }
    let mut edges = Vec::new();
    for bi in 0..block_sizes.len() {
        for bj in (bi + 1)..block_sizes.len() {
            for i in 0..block_sizes[bi] {
                for j in 0..block_sizes[bj] {
                    edges.push((offsets[bi] + i, offsets[bj] + j, 1.0));
                }
            }
        }
    }
    (n, edges)
}

fn sv_expect_z(sv: &[Complex64], q: usize) -> f64 {
    sv.iter()
        .enumerate()
        .map(|(x, a)| {
            let s = if ((x >> q) & 1) == 0 { 1.0 } else { -1.0 };
            a.norm_sqr() * s
        })
        .sum()
}

fn sv_expect_zz(sv: &[Complex64], u: usize, v: usize) -> f64 {
    sv.iter()
        .enumerate()
        .map(|(x, a)| {
            let s = if ((x >> u) & 1) == ((x >> v) & 1) {
                1.0
            } else {
                -1.0
            };
            a.norm_sqr() * s
        })
        .sum()
}

#[test]
fn twin_block_dicke_matches_statevector_and_born_sampling() {
    let (n, edges) = complete_multipartite_edges(&[3, 3, 3]);
    let mut circ = build_qaoa(n, &edges, &[0.31, 0.57], &[0.65, 0.42]);
    // Add block-uniform Rz and intra-block CPhase to exercise full diagonal + Z_2-broken paths.
    for q in 0..3 {
        circ.add_gate(Gate::Rz(0.25), &[q]);
    }
    for i in 0..3 {
        for j in (i + 1)..3 {
            circ.add_gate(Gate::cphase(0.4), &[i, j]);
        }
    }
    for q in 0..n {
        circ.add_gate(Gate::Ry(0.35), &[q]);
    }

    let sv = simulate(&circ)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();
    let state = simulate_orbit(&circ, &OrbitOptions::default()).unwrap();
    assert_eq!(
        state.report().symmetry,
        OrbitSymmetryKind::TwinBlocks {
            block_sizes: vec![3, 3, 3]
        }
    );
    assert_eq!(state.report().reduced_dim, 64);
    assert!((state.norm_sqr() - 1.0).abs() < 1e-13);

    for q in [0, 3, 6] {
        assert!((state.expect_z(q).unwrap() - sv_expect_z(&sv, q)).abs() < 1e-13);
    }
    for (u, v) in [(0, 1), (0, 3), (3, 7), (6, 8)] {
        assert!((state.expect_zz(u, v).unwrap() - sv_expect_zz(&sv, u, v)).abs() < 1e-13);
    }

    // Verify exact Born sampling matches statevector <Z_0 Z_3> within 4 sigma.
    let shots = 20_000usize;
    let counts = state.sample_counts(shots, 42);
    let total: u64 = counts.values().sum();
    assert_eq!(total as usize, shots);
    let est_zz: f64 = counts
        .iter()
        .map(|(k, &cnt)| {
            let b0 = k[0] & 1;
            let b3 = (k[0] >> 3) & 1;
            let sign = if b0 == b3 { 1.0 } else { -1.0 };
            sign * (cnt as f64) / shots as f64
        })
        .sum();
    let exact_zz = sv_expect_zz(&sv, 0, 3);
    assert!((est_zz - exact_zz).abs() < 4.0 / (shots as f64).sqrt());
}

#[test]
fn dicke_scales_to_60q_community_qaoa() {
    let (n, edges) = complete_multipartite_edges(&[15, 15, 15, 15]);
    let gammas: Vec<f64> = (0..10).map(|k| 0.15 + 0.04 * k as f64).collect();
    let betas: Vec<f64> = (0..10).map(|k| 0.70 - 0.03 * k as f64).collect();
    let circ = build_qaoa(n, &edges, &gammas, &betas);

    let state = simulate_orbit(&circ, &OrbitOptions::default()).unwrap();
    assert_eq!(state.report().reduced_dim, 65_536);
    assert!((state.norm_sqr() - 1.0).abs() < 1e-12);
    assert!(state.expect_zz(0, 15).unwrap().abs() <= 1.0 + 1e-12);

    let counts = state.sample_counts(64, 42);
    let total: u64 = counts.values().sum();
    assert_eq!(total, 64);
}

#[test]
fn ring_orbit_handles_permuted_qubits_and_matches_statevector() {
    let n = 10usize;
    let perm = [3, 7, 1, 9, 0, 5, 2, 8, 4, 6];
    let edges: Vec<(usize, usize, f64)> =
        (0..n).map(|i| (perm[i], perm[(i + 1) % n], 1.0)).collect();
    let circ = build_qaoa(n, &edges, &[0.35, 0.61, 0.49], &[0.72, 0.45, 0.31]);

    let sv = simulate(&circ)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();
    let state = simulate_orbit(&circ, &OrbitOptions::default()).unwrap();
    assert_eq!(
        state.report().symmetry,
        OrbitSymmetryKind::Ring {
            num_qubits: n,
            z2_flip: true
        }
    );
    assert!(state.report().cached_csr);
    assert!((state.norm_sqr() - 1.0).abs() < 1e-13);
    assert!((state.expect_z(0).unwrap() - sv_expect_z(&sv, 0)).abs() < 1e-13);
    for &(u, v, _) in &edges[..3] {
        assert!((state.expect_zz(u, v).unwrap() - sv_expect_zz(&sv, u, v)).abs() < 1e-13);
    }
    // Check non-adjacent ring pair too.
    assert!(
        (state.expect_zz(perm[0], perm[3]).unwrap() - sv_expect_zz(&sv, perm[0], perm[3])).abs()
            < 1e-13
    );

    // Check matrix-free path (max_csr_bytes = 0) gives identical results.
    let mf_state = simulate_orbit(&circ, &OrbitOptions::default().with_max_csr_bytes(0)).unwrap();
    assert!(!mf_state.report().cached_csr);
    assert!(
        (mf_state.expect_zz(perm[0], perm[1]).unwrap()
            - state.expect_zz(perm[0], perm[1]).unwrap())
        .abs()
            < 1e-13
    );

    // Check Born sampling parity on permuted ring.
    let shots = 20_000usize;
    let counts = state.sample_counts(shots, 42);
    let (u, v) = (perm[0], perm[1]);
    let est_zz: f64 = counts
        .iter()
        .map(|(k, &cnt)| {
            let bu = (k[0] >> u) & 1;
            let bv = (k[0] >> v) & 1;
            let sign = if bu == bv { 1.0 } else { -1.0 };
            sign * (cnt as f64) / shots as f64
        })
        .sum();
    assert!((est_zz - sv_expect_zz(&sv, u, v)).abs() < 4.0 / (shots as f64).sqrt());
}

#[test]
fn torus_orbit_matches_statevector_with_and_without_z2() {
    let (lx, ly) = (3usize, 4usize);
    let n = lx * ly;
    let mut edges = Vec::new();
    for r in 0..ly {
        for c in 0..lx {
            let u = r * lx + c;
            edges.push((u, r * lx + (c + 1) % lx, 1.0));
            edges.push((u, ((r + 1) % ly) * lx + c, 1.0));
        }
    }
    let mut circ = build_qaoa(n, &edges, &[0.31, 0.52], &[0.63, 0.41]);
    // Add uniform Rz to break Z_2 while preserving full torus symmetry.
    for q in 0..n {
        circ.add_gate(Gate::Rz(0.27), &[q]);
    }
    for q in 0..n {
        circ.add_gate(Gate::Rx(0.33), &[q]);
    }

    let sv = simulate(&circ)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();
    let state = simulate_orbit(&circ, &OrbitOptions::default()).unwrap();
    assert!(matches!(
        state.report().symmetry,
        OrbitSymmetryKind::Torus {
            lx: 3,
            ly: 4,
            z2_flip: false
        } | OrbitSymmetryKind::Torus {
            lx: 4,
            ly: 3,
            z2_flip: false
        }
    ));
    assert!((state.norm_sqr() - 1.0).abs() < 1e-13);
    assert!((state.expect_z(0).unwrap() - sv_expect_z(&sv, 0)).abs() < 1e-13);
    assert!((state.expect_zz(0, 1).unwrap() - sv_expect_zz(&sv, 0, 1)).abs() < 1e-13);
    assert!((state.expect_zz(0, 3).unwrap() - sv_expect_zz(&sv, 0, 3)).abs() < 1e-13);
}

#[test]
fn disordered_weights_abort_and_dimension_cap_enforced() {
    let n = 20usize;
    let mut edges = Vec::new();
    for i in 0..n {
        let w = 0.5 + 0.0137 * ((i * 17 + 3) % n) as f64 + 0.0001 * i as f64;
        edges.push((i, (i + 1) % n, w));
        edges.push((i, (i + 3) % n, w * 1.13));
    }
    let disordered = build_qaoa(n, &edges, &[0.3, 0.5], &[0.4, 0.6]);
    let err = simulate_orbit(&disordered, &OrbitOptions::default()).unwrap_err();
    assert!(matches!(err, PrismError::IncompatibleBackend { .. }));

    let (ns, sym_edges) = complete_multipartite_edges(&[5, 5, 5]);
    let sym_circ = build_qaoa(ns, &sym_edges, &[0.3], &[0.4]);
    let cap_err =
        simulate_orbit(&sym_circ, &OrbitOptions::default().with_max_dimension(50)).unwrap_err();
    assert!(matches!(cap_err, PrismError::ResourceLimit(_)));
}

#[test]
fn ccz_3q_and_non_finite_angles_are_rejected_without_hanging() {
    let mut ccz = Circuit::new(4, 0);
    for q in 0..4 {
        ccz.add_gate(Gate::H, &[q]);
    }
    ccz.add_gate(Gate::mcu(Gate::Z.matrix_2x2(), 2), &[0, 1, 2]);
    assert!(probe_orbit_plan(&ccz, &OrbitOptions::default()).is_none());
    assert!(simulate_orbit(&ccz, &OrbitOptions::default()).is_err());

    let mut nan_circ = Circuit::new(4, 0);
    for q in 0..4 {
        nan_circ.add_gate(Gate::H, &[q]);
    }
    nan_circ
        .instructions
        .push(crate::circuit::Instruction::Gate {
            gate: Gate::Rzz(f64::NAN),
            targets: crate::circuit::SmallVec::from_slice(&[0, 1]),
        });
    nan_circ.add_gate(Gate::Rx(0.2), &[0]);
    assert!(probe_orbit_plan(&nan_circ, &OrbitOptions::default()).is_none());
}

#[test]
fn burnside_probe_matches_quotient_dim_and_large_beta_rx_matches_sv() {
    for n in [6usize, 8, 9] {
        let edges: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, (i + 1) % n, 1.0)).collect();
        let circ = build_qaoa(n, &edges, &[0.31], &[7.9 * std::f64::consts::PI + 0.27]);
        let probe = probe_orbit_plan(&circ, &OrbitOptions::default()).unwrap();
        let state = simulate_orbit(&circ, &OrbitOptions::default()).unwrap();
        assert_eq!(probe.reduced_dim, state.report().reduced_dim);
        let sv = simulate(&circ)
            .backend(BackendKind::Statevector)
            .seed(42)
            .state_vector()
            .unwrap();
        assert!((state.expect_z(0).unwrap() - sv_expect_z(&sv, 0)).abs() < 1e-12);
        assert!((state.expect_zz(0, 1).unwrap() - sv_expect_zz(&sv, 0, 1)).abs() < 1e-12);
    }

    let (lx, ly) = (3usize, 4usize);
    let mut t_edges = Vec::new();
    for x in 0..lx {
        for y in 0..ly {
            let u = x * ly + y;
            t_edges.push((u, ((x + 1) % lx) * ly + y, 1.0));
            t_edges.push((u, x * ly + (y + 1) % ly, 1.0));
        }
    }
    let torus = build_qaoa(lx * ly, &t_edges, &[0.25], &[0.35]);
    let probe = probe_orbit_plan(&torus, &OrbitOptions::default()).unwrap();
    let state = simulate_orbit(&torus, &OrbitOptions::default()).unwrap();
    assert_eq!(probe.reduced_dim, state.report().reduced_dim);
}

#[test]
fn huge_distinct_angles_do_not_collide_into_false_twin_blocks() {
    let mut circ = Circuit::new(4, 0);
    for q in 0..4 {
        circ.add_gate(Gate::H, &[q]);
    }
    circ.add_gate(Gate::Rzz(0.3), &[0, 2]);
    circ.add_gate(Gate::Rzz(0.3), &[0, 3]);
    circ.add_gate(Gate::Rzz(0.3), &[1, 2]);
    circ.add_gate(Gate::Rzz(0.3), &[1, 3]);
    circ.add_gate(Gate::Rx(1e8), &[0]);
    circ.add_gate(Gate::Rx(2e8), &[1]);
    circ.add_gate(Gate::Rx(0.4), &[2]);
    circ.add_gate(Gate::Rx(0.4), &[3]);
    assert!(probe_orbit_plan(&circ, &OrbitOptions::default()).is_none());
    assert!(simulate_orbit(&circ, &OrbitOptions::default()).is_err());
}

#[test]
fn orbit_sampling_never_emits_zero_prob_first_state() {
    // Flip every qubit to |1111> so index 0 (|0000>) has probability 0.
    let mut circ = Circuit::new(4, 0);
    for q in 0..4 {
        circ.add_gate(Gate::X, &[q]);
    }
    circ.add_gate(Gate::Rzz(0.25), &[0, 2]);
    circ.add_gate(Gate::Rzz(0.25), &[0, 3]);
    circ.add_gate(Gate::Rzz(0.25), &[1, 2]);
    circ.add_gate(Gate::Rzz(0.25), &[1, 3]);
    let state = simulate_orbit(&circ, &OrbitOptions::default()).unwrap();
    let samples = state.sample_basis_states(128, 42);
    for shot in 0..128 {
        for q in 0..4 {
            assert!(samples.bit(shot, q), "expected |1111> on shot {shot}");
        }
    }
}
