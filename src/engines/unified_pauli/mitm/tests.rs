use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::error::PrismError;
use crate::{CircuitBuilder, StatevectorBackend};

fn build_1d_kicked_ising(n: usize, steps: usize, j_angle: f64, h_angle: f64) -> Circuit {
    let mut cb = CircuitBuilder::new(n);
    for _ in 0..steps {
        for q in (0..n.saturating_sub(1)).step_by(2) {
            cb.rzz(j_angle, q, q + 1);
        }
        for q in (1..n.saturating_sub(1)).step_by(2) {
            cb.rzz(j_angle, q, q + 1);
        }
        for q in 0..n {
            cb.rx(h_angle, q);
        }
    }
    cb.build()
}

fn build_1d_qaoa(n: usize, p_layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cb = CircuitBuilder::new(n);
    for q in 0..n {
        cb.h(q);
    }
    for _ in 0..p_layers {
        let gamma = 0.2 + 0.5 * rng.random::<f64>();
        let beta = 0.15 + 0.4 * rng.random::<f64>();
        for q in (0..n.saturating_sub(1)).step_by(2) {
            cb.rzz(gamma, q, q + 1);
        }
        for q in (1..n.saturating_sub(1)).step_by(2) {
            cb.rzz(gamma, q, q + 1);
        }
        for q in 0..n {
            cb.rx(beta, q);
        }
    }
    cb.build()
}

fn build_1d_brickwork_hea(n: usize, layers: usize, angle_scale: f64, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cb = CircuitBuilder::new(n);
    for l in 0..layers {
        for q in 0..n {
            let a = (rng.random::<f64>() * 2.0 - 1.0) * angle_scale;
            let b = (rng.random::<f64>() * 2.0 - 1.0) * angle_scale;
            cb.ry(a, q);
            cb.rz(b, q);
        }
        for q in (l % 2..n.saturating_sub(1)).step_by(2) {
            cb.cx(q, q + 1);
        }
    }
    cb.build()
}

fn build_staircase_hea(n: usize, layers: usize, angle_scale: f64, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cb = CircuitBuilder::new(n);
    for _ in 0..layers {
        for q in 0..n {
            let a = (rng.random::<f64>() * 2.0 - 1.0) * angle_scale;
            let b = (rng.random::<f64>() * 2.0 - 1.0) * angle_scale;
            cb.ry(a, q);
            cb.rz(b, q);
        }
        for q in 0..n.saturating_sub(1) {
            cb.cx(q, q + 1);
        }
    }
    cb.build()
}

fn build_2d_kicked_ising(
    rows: usize,
    cols: usize,
    steps: usize,
    j_angle: f64,
    h_angle: f64,
) -> Circuit {
    let n = rows * cols;
    let idx = |r: usize, c: usize| -> usize {
        if r.is_multiple_of(2) {
            r * cols + c
        } else {
            r * cols + (cols - 1 - c)
        }
    };
    let mut cb = CircuitBuilder::new(n);
    for _ in 0..steps {
        for r in 0..rows {
            for c in (0..cols - 1).step_by(2) {
                cb.rzz(j_angle, idx(r, c), idx(r, c + 1));
            }
            for c in (1..cols - 1).step_by(2) {
                cb.rzz(j_angle, idx(r, c), idx(r, c + 1));
            }
        }
        for c in 0..cols {
            for r in (0..rows - 1).step_by(2) {
                cb.rzz(j_angle, idx(r, c), idx(r + 1, c));
            }
            for r in (1..rows - 1).step_by(2) {
                cb.rzz(j_angle, idx(r, c), idx(r + 1, c));
            }
        }
        for q in 0..n {
            cb.rx(h_angle, q);
        }
    }
    cb.build()
}

fn exact_sv_expectation(circuit: &Circuit, observable: &[PauliTerm]) -> f64 {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let obs = [observable.to_vec()];
    sv.pauli_expectations(&obs).unwrap()[0]
}

fn exact_sv_observable(circuit: &Circuit, observable: &PauliObservable) -> f64 {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let obs_list: Vec<Vec<PauliTerm>> = observable
        .terms()
        .iter()
        .map(|(_, ops)| ops.clone())
        .collect();
    let vals = sv.pauli_expectations(&obs_list).unwrap();
    vals.iter()
        .zip(observable.terms())
        .map(|(&v, (w, _))| v * w)
        .sum()
}

fn assert_mitm_exact_matches_statevector(name: &str, circuit: &Circuit, n: usize) {
    let observables = [
        vec![PauliTerm::z(n / 2)],
        vec![PauliTerm::x(n / 2)],
        vec![PauliTerm::y(n / 2)],
        vec![PauliTerm::y(3), PauliTerm::z(6)],
        vec![PauliTerm::x(1), PauliTerm::y(4), PauliTerm::z(8)],
    ];

    for obs in &observables {
        let exact = exact_sv_expectation(circuit, obs);
        for kernel in [
            MitmContractKernel::K0Windowed,
            MitmContractKernel::K1LeftTrie,
            MitmContractKernel::K2SplitMidpointTrie,
        ] {
            for sched in [
                MitmScheduleMode::FixedFraction(0.0),
                MitmScheduleMode::FixedFraction(0.5),
                MitmScheduleMode::FixedFraction(1.0),
                MitmScheduleMode::FixedLayer(2),
                MitmScheduleMode::OnlinePingPong,
            ] {
                let (res, _, _, _) = run_mitm_observable_profiled(
                    circuit,
                    obs,
                    MitmOptions {
                        mps_max_bond_dim: 128,
                        mps_svd_epsilon: 1e-13,
                        spd_truncation: SpdTruncation::Threshold {
                            epsilon: 0.0,
                            max_terms: 0,
                        },
                        schedule: sched,
                        ..Default::default()
                    },
                    kernel,
                )
                .unwrap();
                let err = (res.value - exact).abs();
                assert!(
                    err < 1e-10,
                    "mismatch on {name} obs={obs:?} kernel={kernel:?} sched={sched:?}: \
                     got={} exact={} err={err:.3e}",
                    res.value,
                    exact
                );
                assert!(
                    res.certified_error_bound < 1e-9,
                    "expected near-zero cert on exact run, got {:.3e}",
                    res.certified_error_bound
                );
            }
        }
    }
}

#[test]
fn mitm_exact_matches_statevector_kicked_ising() {
    let n = 10;
    assert_mitm_exact_matches_statevector(
        "kicked_ising",
        &build_1d_kicked_ising(n, 4, 0.7, 0.5),
        n,
    );
}

#[test]
fn mitm_exact_matches_statevector_qaoa() {
    let n = 10;
    assert_mitm_exact_matches_statevector("qaoa", &build_1d_qaoa(n, 3, 42), n);
}

#[test]
fn mitm_exact_matches_statevector_brickwork_hea() {
    let n = 10;
    assert_mitm_exact_matches_statevector(
        "brickwork_hea",
        &build_1d_brickwork_hea(n, 4, 0.45, 42),
        n,
    );
}

#[test]
fn mitm_exact_matches_statevector_staircase_hea() {
    let n = 10;
    assert_mitm_exact_matches_statevector("staircase_hea", &build_staircase_hea(n, 3, 0.35, 42), n);
}

#[test]
fn mitm_exact_matches_statevector_grid_2x5() {
    let n = 10;
    assert_mitm_exact_matches_statevector("grid_2x5", &build_2d_kicked_ising(2, 5, 2, 0.6, 0.4), n);
}

#[test]
fn mitm_exact_with_non_adjacent_swaps_and_pauli_observable() {
    let n = 8;
    let mut cb = CircuitBuilder::new(n);
    for q in 0..n {
        cb.ry(0.4 + 0.1 * q as f64, q);
    }
    cb.cx(0, 5);
    cb.rzz(0.65, 2, 7);
    cb.cx(1, 6);
    for q in 0..n {
        cb.rx(0.35, q);
    }
    cb.rzz(0.55, 0, 4);
    cb.cx(3, 7);
    let circuit = cb.build();

    let mut ham = PauliObservable::new();
    ham.add_term(1.25, vec![]).unwrap();
    for q in 0..n - 1 {
        ham.add_term(1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .unwrap();
    }
    for q in 0..n {
        ham.add_term(-0.4, vec![PauliTerm::y(q)]).unwrap();
        ham.add_term(0.3, vec![PauliTerm::x(q)]).unwrap();
    }
    let exact = exact_sv_observable(&circuit, &ham);

    let r1 = run_mitm_weighted_observable(
        &circuit,
        &ham,
        MitmOptions {
            mps_max_bond_dim: 64,
            spd_truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
            schedule: MitmScheduleMode::FixedFraction(0.5),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (r1.value - exact).abs() < 1e-10,
        "weighted mismatch: got={} exact={}",
        r1.value,
        exact
    );

    let r2 = run_mitm_hamiltonian_parallel(
        &circuit,
        &ham,
        2,
        SpdTruncation::Threshold {
            epsilon: 0.0,
            max_terms: 0,
        },
        MitmOptions {
            mps_max_bond_dim: 64,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (r2.value - exact).abs() < 1e-10,
        "parallel ham mismatch: got={} exact={}",
        r2.value,
        exact
    );
}

#[test]
fn mitm_certified_error_bound_zero_violations_under_truncation() {
    let n = 12;
    let circuits = [
        ("kicked_ising", build_1d_kicked_ising(n, 6, 0.75, 0.55)),
        ("brickwork_hea", build_1d_brickwork_hea(n, 6, 0.65, 42)),
        ("qaoa", build_1d_qaoa(n, 4, 42)),
    ];
    let obs = [
        vec![PauliTerm::z(n / 2)],
        vec![PauliTerm::y(n / 2), PauliTerm::x(n / 2 + 1)],
    ];

    let mut checked = 0usize;
    for (name, circuit) in &circuits {
        for o in &obs {
            let exact = exact_sv_expectation(circuit, o);
            for &chi in &[2usize, 4, 8, 16] {
                for &max_terms in &[8usize, 32, 128, 512] {
                    for sched in [
                        MitmScheduleMode::FixedFraction(0.25),
                        MitmScheduleMode::FixedFraction(0.5),
                        MitmScheduleMode::FixedFraction(0.75),
                        MitmScheduleMode::OnlinePingPong,
                    ] {
                        let res = run_mitm_observable(
                            circuit,
                            o,
                            MitmOptions {
                                mps_max_bond_dim: chi,
                                mps_svd_epsilon: 1e-12,
                                spd_truncation: SpdTruncation::Budget { max_terms },
                                target_error: 1e-2,
                                schedule: sched,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                        let actual_err = (res.value - exact).abs();
                        assert!(
                            actual_err <= res.certified_error_bound + 1e-11,
                            "certificate violation on {name} chi={chi} M={max_terms} sched={sched:?}: \
                             actual={actual_err:.6e} > bound={:.6e} (spd_l1={:.3e}, mps_err={:.3e})",
                            res.certified_error_bound,
                            res.spd_discarded_l1,
                            res.mps_error_term
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked >= 200);
}

#[test]
fn mitm_edge_cases_and_validation() {
    let empty = CircuitBuilder::new(4).build();
    let res = run_mitm_observable(&empty, &[PauliTerm::z(2)], MitmOptions::default()).unwrap();
    assert!((res.value - 1.0).abs() < 1e-12);
    assert_eq!(res.certified_error_bound, 0.0);

    let id_res = run_mitm_observable(&empty, &[], MitmOptions::default()).unwrap();
    assert!((id_res.value - 1.0).abs() < 1e-12);
    assert_eq!(id_res.certified_error_bound, 0.0);

    // Invalid bond dimension
    let err = run_mitm_observable(
        &empty,
        &[PauliTerm::z(0)],
        MitmOptions {
            mps_max_bond_dim: 0,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));

    // Invalid svd epsilon
    let err = run_mitm_observable(
        &empty,
        &[PauliTerm::z(0)],
        MitmOptions {
            mps_svd_epsilon: 1.0,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));

    // Invalid FixedFraction
    let err = run_mitm_observable(
        &empty,
        &[PauliTerm::z(0)],
        MitmOptions {
            schedule: MitmScheduleMode::FixedFraction(1.5),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));

    // Out-of-range observable qubit
    let err = run_mitm_observable(&empty, &[PauliTerm::z(4)], MitmOptions::default()).unwrap_err();
    assert!(matches!(err, PrismError::InvalidQubit { .. }));

    // Non-unitary circuit with measurement is rejected
    let mut cb = CircuitBuilder::new_with_classical(2, 1);
    cb.h(0);
    cb.measure(0, 0);
    let meas = cb.build();
    let err = run_mitm_observable(&meas, &[PauliTerm::z(0)], MitmOptions::default()).unwrap_err();
    assert!(matches!(err, PrismError::IncompatibleBackend { .. }));
}
