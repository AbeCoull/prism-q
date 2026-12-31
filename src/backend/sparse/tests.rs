use super::*;
use crate::circuit::Circuit;
use crate::sim;

const EPS: f64 = 1e-12;

fn run_sparse(circuit: &Circuit) -> SparseBackend {
    let mut b = SparseBackend::new(42);
    sim::run_on(&mut b, circuit).unwrap();
    b
}

fn run_sparse_probs(circuit: &Circuit) -> Vec<f64> {
    let b = run_sparse(circuit);
    b.probabilities().unwrap()
}

#[test]
fn test_init_zero_state() {
    let mut b = SparseBackend::new(42);
    b.init(3, 0).unwrap();
    assert_eq!(b.state_u64().len(), 1);
    assert!((b.state_u64()[&0].re - 1.0).abs() < EPS);
}

#[test]
fn test_x_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::X, &[0]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    assert!(b.state_u64().contains_key(&1));
    assert!((b.state_u64()[&1].norm() - 1.0).abs() < EPS);
}

#[test]
fn test_h_creates_superposition() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 2);
    assert!((b.state_u64()[&0].norm_sqr() - 0.5).abs() < EPS);
    assert!((b.state_u64()[&1].norm_sqr() - 0.5).abs() < EPS);
}

#[test]
fn test_hh_is_identity() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[0]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    assert!((b.state_u64()[&0].re - 1.0).abs() < EPS);
}

#[test]
fn test_cx_bell_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 2);
    assert!((b.state_u64()[&0].norm_sqr() - 0.5).abs() < EPS);
    assert!((b.state_u64()[&3].norm_sqr() - 0.5).abs() < EPS);
}

#[test]
fn test_cz_phase() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    assert!((b.state_u64()[&3].re - (-1.0)).abs() < EPS);
}

#[test]
fn test_swap() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Swap, &[0, 1]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    assert!(b.state_u64().contains_key(&1));
}

#[test]
fn test_rx_pi() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(std::f64::consts::PI), &[0]);
    let probs = run_sparse_probs(&c);
    assert!(probs[0].abs() < EPS);
    assert!((probs[1] - 1.0).abs() < EPS);
}

#[test]
fn test_rz_preserves_sparsity() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rz(1.234), &[0]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    assert!((b.state_u64()[&0].norm() - 1.0).abs() < EPS);
}

#[test]
fn test_measure_collapses() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    let outcome = b.classical_results()[0];
    if outcome {
        assert!(b.state_u64().contains_key(&1));
    } else {
        assert!(b.state_u64().contains_key(&0));
    }
}

#[test]
fn test_measure_deterministic() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);

    let b1 = run_sparse(&c);
    let b2 = run_sparse(&c);
    assert_eq!(b1.classical_results()[0], b2.classical_results()[0]);
}

#[test]
fn test_probs_bell() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let probs = run_sparse_probs(&c);
    assert!((probs[0] - 0.5).abs() < EPS);
    assert!(probs[1].abs() < EPS);
    assert!(probs[2].abs() < EPS);
    assert!((probs[3] - 0.5).abs() < EPS);
}

#[test]
fn test_probs_zero_state() {
    let c = Circuit::new(3, 0);
    let probs = run_sparse_probs(&c);
    assert!((probs[0] - 1.0).abs() < EPS);
    let rest: f64 = probs[1..].iter().sum();
    assert!(rest.abs() < EPS);
}

#[test]
fn test_pruning() {
    let mut b = SparseBackend::new(42);
    b.init(1, 0).unwrap();
    b.insert_u64(1, Complex64::new(1e-20, 0.0));
    assert_eq!(b.state_u64().len(), 2);
    b.prune();
    assert_eq!(b.state_u64().len(), 1);
    assert!(b.state_u64().contains_key(&0));
}

#[test]
fn test_fused_gate() {
    let h_mat = Gate::H.matrix_2x2();
    let t_mat = Gate::T.matrix_2x2();
    let zero = Complex64::new(0.0, 0.0);
    let mut fused = [[zero; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                fused[i][j] += t_mat[i][k] * h_mat[k][j];
            }
        }
    }

    let mut c1 = Circuit::new(1, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::T, &[0]);
    let p1 = run_sparse_probs(&c1);

    let mut c2 = Circuit::new(1, 0);
    c2.add_gate(Gate::Fused(Box::new(fused)), &[0]);
    let p2 = run_sparse_probs(&c2);

    for (a, b) in p1.iter().zip(p2.iter()) {
        assert!((a - b).abs() < EPS);
    }
}

#[test]
fn test_default_epsilon_reports_exact() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let b = run_sparse(&c);
    assert_eq!(b.epsilon, DEFAULT_EPSILON);
    assert_eq!(b.exactness(), crate::metadata::Exactness::Exact);
}

#[test]
fn test_zero_epsilon_still_drops_exact_zeros() {
    let mut b = SparseBackend::new(42);
    b.set_prune_epsilon(0.0);
    b.init(1, 0).unwrap();
    b.insert_u64(1, Complex64::new(0.0, 0.0));
    let zero = Complex64::new(0.0, 0.0);
    let half = Complex64::new(0.5, 0.0);
    b.apply_1q_matrix(0, &[[half, zero], [zero, half]]).unwrap();
    assert_eq!(b.state_u64().len(), 1);
    assert!(b.state_u64().contains_key(&0));
}

#[test]
fn test_lowering_epsilon_keeps_the_approximate_report() {
    let theta = 2.0 * (0.1_f64).sqrt().asin();
    let mut b = SparseBackend::new(42);
    b.set_prune_epsilon(0.2);
    b.init(1, 0).unwrap();
    b.apply_1q_matrix(0, &Gate::Ry(theta).matrix_2x2()).unwrap();
    b.set_prune_epsilon(DEFAULT_EPSILON);
    match b.exactness() {
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!((bound - 0.9).abs() < EPS),
        other => panic!("lowering the threshold hid discarded weight: {other:?}"),
    }
}

#[test]
fn test_raised_epsilon_drops_weight_and_reports_bound() {
    // Ry puts weight 0.1 on |1>; a 0.2 threshold drops it at the prune
    // after the general-path gate.
    let theta = 2.0 * (0.1_f64).sqrt().asin();
    let mut b = SparseBackend::new(42);
    b.set_prune_epsilon(0.2);
    b.init(1, 0).unwrap();
    b.apply(&Instruction::Gate {
        gate: Gate::Ry(theta),
        targets: crate::circuit::SmallVec::from_slice(&[0]),
    })
    .unwrap();
    assert_eq!(b.state_u64().len(), 1);
    assert!(b.state_u64().contains_key(&0));
    match b.exactness() {
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!((bound - 0.9).abs() < EPS),
        other => panic!("expected a bounded Approximate, got {other:?}"),
    }
}

// H puts 0.5 on each of |00>, |01>; Ry on q1 then splits each into
// 0.45 and 0.05. A 0.06 threshold drops both 0.05 entries, and the two
// kept entries must come back to 0.5 each rather than 0.45, which a
// unit-total CDF fold would otherwise hand to the highest kept state.
#[test]
fn test_prune_renormalizes_kept_entries() {
    let theta = 2.0 * (0.1_f64).sqrt().asin();
    let mut b = SparseBackend::new(42);
    b.set_prune_epsilon(0.06);
    b.init(2, 0).unwrap();
    b.apply_1q_matrix(0, &Gate::H.matrix_2x2()).unwrap();
    b.apply_1q_matrix(1, &Gate::Ry(theta).matrix_2x2()).unwrap();
    assert_eq!(b.state_u64().len(), 2);

    let probs = b.probabilities().unwrap();
    let total: f64 = probs.iter().sum();
    assert!((total - 1.0).abs() < EPS, "probabilities sum to {total}");
    assert!((probs[0] - 0.5).abs() < EPS);
    assert!((probs[1] - 0.5).abs() < EPS);
    assert_eq!(probs[2], 0.0);
    assert_eq!(probs[3], 0.0);

    let z1 = b.pauli_expectations(&[vec![PauliTerm::z(1)]]).unwrap();
    assert!((z1[0] - 1.0).abs() < EPS);
    match b.exactness() {
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!((bound - 0.9).abs() < EPS),
        other => panic!("expected a bounded Approximate, got {other:?}"),
    }
}

#[test]
fn test_epsilon_survives_init_weight_does_not() {
    let theta = 2.0 * (0.1_f64).sqrt().asin();
    let mut b = SparseBackend::new(42);
    b.set_prune_epsilon(0.2);
    b.init(1, 0).unwrap();
    b.apply_1q_matrix(0, &Gate::Ry(theta).matrix_2x2()).unwrap();
    assert!(b.pruned_weight > 0.0);
    b.init(1, 0).unwrap();
    match b.exactness() {
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert_eq!(bound, 1.0),
        other => panic!("expected Approximate after init, got {other:?}"),
    }
}

#[test]
#[should_panic(expected = "prune epsilon")]
fn test_prune_epsilon_rejects_one() {
    SparseBackend::new(42).set_prune_epsilon(1.0);
}

#[test]
fn test_y_gate_amplitude() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Y, &[0]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    assert!((b.state_u64()[&1] - Complex64::new(0.0, 1.0)).norm() < EPS);
}

// Distinct phases on the two antidiagonal coefficients, so a swapped
// a01/a10 assignment fails on amplitudes, not just norms.
#[test]
fn test_antidiagonal_fused_amplitudes() {
    let t = Gate::T.matrix_2x2();
    let zero = Complex64::new(0.0, 0.0);
    let fused = [[zero, t[1][1]], [t[0][0], zero]];

    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Fused(Box::new(fused)), &[0]);
    let b = run_sparse(&c);

    let h = 1.0 / 2.0_f64.sqrt();
    assert_eq!(b.state_u64().len(), 2);
    assert!((b.state_u64()[&0] - t[1][1] * h).norm() < EPS);
    assert!((b.state_u64()[&1] - t[0][0] * h).norm() < EPS);
}

#[test]
fn test_antidiagonal_subunit_prunes() {
    let mut b = SparseBackend::new(42);
    b.init(1, 0).unwrap();
    b.insert_u64(1, Complex64::new(1.5e-14, 0.0));
    let zero = Complex64::new(0.0, 0.0);
    let half = Complex64::new(0.5, 0.0);
    b.apply_1q_matrix(0, &[[zero, half], [half, zero]]).unwrap();
    assert_eq!(b.state_u64().len(), 1);
    assert!(b.state_u64().contains_key(&1));
}

#[test]
fn test_ghz_4_sparse() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    for i in 0..3 {
        c.add_gate(Gate::Cx, &[i, i + 1]);
    }
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 2);
    assert!((b.state_u64()[&0].norm_sqr() - 0.5).abs() < EPS);
    assert!((b.state_u64()[&15].norm_sqr() - 0.5).abs() < EPS);
}

#[test]
fn test_cu_phase_applies_phase() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_4), &[0, 1]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 1);
    let expected = Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4);
    assert!((b.state_u64()[&3] - expected).norm() < EPS);
}

#[test]
fn test_cu_phase_no_action_control_zero() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::cphase(1.0), &[0, 1]);
    let b = run_sparse(&c);
    let h = 1.0 / 2.0_f64.sqrt();
    assert!((b.state_u64()[&0].re - h).abs() < EPS);
    assert!((b.state_u64()[&2].re - h).abs() < EPS);
    assert!(!b.state_u64().contains_key(&1));
    assert!(!b.state_u64().contains_key(&3));
}

#[test]
fn test_cu_phase_matches_cz() {
    let mut c1 = Circuit::new(2, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::H, &[1]);
    c1.add_gate(Gate::cphase(std::f64::consts::PI), &[0, 1]);

    let mut c2 = Circuit::new(2, 0);
    c2.add_gate(Gate::H, &[0]);
    c2.add_gate(Gate::H, &[1]);
    c2.add_gate(Gate::Cz, &[0, 1]);

    let b1 = run_sparse(&c1);
    let b2 = run_sparse(&c2);

    for (&idx, &amp1) in b1.state_u64() {
        let amp2 = b2
            .state_u64()
            .get(&idx)
            .copied()
            .unwrap_or(Complex64::new(0.0, 0.0));
        assert!((amp1 - amp2).norm() < EPS, "mismatch at idx {idx}");
    }
}

#[test]
fn test_diagonal_1q_in_place() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::P(1.234), &[0]);
    let b = run_sparse(&c);
    assert_eq!(b.state_u64().len(), 2);
    let h = 1.0 / 2.0_f64.sqrt();
    assert!((b.state_u64()[&0].re - h).abs() < EPS);
    assert!((b.state_u64()[&1] - Complex64::from_polar(h, 1.234)).norm() < EPS);
}

#[test]
fn test_batch_rzz_matches_individual() {
    use crate::gates::BatchRzzData;

    let edges = vec![(0usize, 1usize, 0.7f64), (1, 2, 1.3)];

    let mut c1 = Circuit::new(3, 0);
    for q in 0..3 {
        c1.add_gate(Gate::H, &[q]);
    }
    for &(q0, q1, theta) in &edges {
        c1.add_gate(Gate::Rzz(theta), &[q0, q1]);
    }
    let b1 = run_sparse(&c1);

    let mut c2 = Circuit::new(3, 0);
    for q in 0..3 {
        c2.add_gate(Gate::H, &[q]);
    }
    c2.add_gate(Gate::BatchRzz(Box::new(BatchRzzData { edges })), &[0, 1, 2]);
    let b2 = run_sparse(&c2);

    for (&idx, &amp1) in b1.state_u64() {
        let amp2 = b2
            .state_u64()
            .get(&idx)
            .copied()
            .unwrap_or(Complex64::new(0.0, 0.0));
        assert!((amp1 - amp2).norm() < EPS, "mismatch at idx {idx}");
    }
}

#[test]
fn test_diagonal_batch_matches_individual() {
    use crate::gates::{DiagEntry, DiagonalBatchData};

    let mut c1 = Circuit::new(3, 0);
    for q in 0..3 {
        c1.add_gate(Gate::H, &[q]);
    }
    c1.add_gate(Gate::S, &[0]);
    c1.add_gate(Gate::Cz, &[0, 1]);
    c1.add_gate(Gate::Rzz(0.9), &[1, 2]);
    let b1 = run_sparse(&c1);

    let s_mat = Gate::S.matrix_2x2();
    let mut c2 = Circuit::new(3, 0);
    for q in 0..3 {
        c2.add_gate(Gate::H, &[q]);
    }
    c2.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: vec![
                DiagEntry::Phase1q {
                    qubit: 0,
                    d0: s_mat[0][0],
                    d1: s_mat[1][1],
                },
                DiagEntry::Phase2q {
                    q0: 0,
                    q1: 1,
                    phase: Complex64::new(-1.0, 0.0),
                },
                DiagEntry::Parity2q {
                    q0: 1,
                    q1: 2,
                    same: Complex64::from_polar(1.0, -0.45),
                    diff: Complex64::from_polar(1.0, 0.45),
                },
            ],
        })),
        &[0, 1, 2],
    );
    let b2 = run_sparse(&c2);

    for (&idx, &amp1) in b1.state_u64() {
        let amp2 = b2
            .state_u64()
            .get(&idx)
            .copied()
            .unwrap_or(Complex64::new(0.0, 0.0));
        assert!((amp1 - amp2).norm() < EPS, "mismatch at idx {idx}");
    }
}

#[test]
fn test_batch_phase_matches_individual() {
    use crate::gates::BatchPhaseData;
    use smallvec::smallvec;

    let phase1 = Complex64::from_polar(1.0, 0.5);
    let phase2 = Complex64::from_polar(1.0, 1.2);

    let mut c1 = Circuit::new(3, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::H, &[1]);
    c1.add_gate(Gate::H, &[2]);
    c1.add_gate(Gate::cphase(0.5), &[0, 1]);
    c1.add_gate(Gate::cphase(1.2), &[0, 2]);
    let p1 = run_sparse_probs(&c1);

    let mut c2 = Circuit::new(3, 0);
    c2.add_gate(Gate::H, &[0]);
    c2.add_gate(Gate::H, &[1]);
    c2.add_gate(Gate::H, &[2]);
    c2.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec![(1, phase1), (2, phase2)],
        })),
        &[0, 1, 2],
    );
    let p2 = run_sparse_probs(&c2);

    for (a, b) in p1.iter().zip(p2.iter()) {
        assert!((a - b).abs() < EPS, "probs mismatch: {a} vs {b}");
    }
}

#[test]
fn test_wide_128q_gates_sampling_expectations_overlap_rdm_schmidt() {
    use crate::gates::{DiagEntry, DiagonalBatchData};

    let n = 128usize;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 63]);
    c.add_gate(Gate::Cx, &[63, 64]);
    c.add_gate(Gate::Cx, &[64, 127]);
    c.add_gate(Gate::P(0.45), &[127]);
    c.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: vec![DiagEntry::Phase2q {
                q0: 64,
                q1: 127,
                phase: Complex64::from_polar(1.0, 0.35),
            }],
        })),
        &[64, 127],
    );

    let mut b = run_sparse(&c);
    assert_eq!(b.entry_count(), 2);
    let key_all: u128 = (1u128 << 0) | (1u128 << 63) | (1u128 << 64) | (1u128 << 127);
    let h = 1.0 / 2.0_f64.sqrt();
    assert!((b.state_u128()[&0] - Complex64::new(h, 0.0)).norm() < EPS);
    let expected_phase = Complex64::from_polar(h, 0.80);
    assert!((b.state_u128()[&key_all] - expected_phase).norm() < EPS);

    // Multi-word sampling must populate high word bits (qubits 64 and 127).
    let samples = b.sample_basis_states(64, 42).unwrap();
    assert_eq!(samples.words_per_shot(), 2);
    let mut saw_zero = false;
    let mut saw_all = false;
    for w in samples.words().as_chunks::<2>().0 {
        let combined = (w[0] as u128) | ((w[1] as u128) << 64);
        if combined == 0 {
            saw_zero = true;
        } else if combined == key_all {
            saw_all = true;
        } else {
            panic!("unexpected 128q basis sample {combined:#x}");
        }
    }
    assert!(saw_zero && saw_all);

    // Pauli expectations across word boundary (X, Y, Z on qubits 0, 63, 64, 127).
    let obs = vec![
        vec![PauliTerm::z(64), PauliTerm::z(127)],
        vec![PauliTerm::z(0), PauliTerm::z(127)],
        vec![
            PauliTerm::x(0),
            PauliTerm::x(63),
            PauliTerm::x(64),
            PauliTerm::x(127),
        ],
        vec![
            PauliTerm::x(0),
            PauliTerm::x(63),
            PauliTerm::x(64),
            PauliTerm::y(127),
        ],
    ];
    let exps = b.pauli_expectations(&obs).unwrap();
    assert!((exps[0] - 1.0).abs() < EPS);
    assert!((exps[1] - 1.0).abs() < EPS);
    assert!((exps[2] - 0.80_f64.cos()).abs() < EPS);
    assert!((exps[3] - 0.80_f64.sin()).abs() < EPS);

    // Overlap against an identical 128q state and an orthogonal one.
    let same = run_sparse(&c);
    assert!((b.overlap_sq(&same).unwrap() - 1.0).abs() < EPS);
    let mut c_orth = c.clone();
    c_orth.add_gate(Gate::Z, &[127]);
    let orth = run_sparse(&c_orth);
    assert!(b.overlap_sq(&orth).unwrap().abs() < EPS);

    // Reduced density matrix and Schmidt values across the 64-bit boundary.
    let rho = b.reduced_density_matrix(&[64, 127]).unwrap();
    assert!((rho[0].re - 0.5).abs() < EPS);
    assert!((rho[15].re - 0.5).abs() < EPS);
    let schmidt = b.schmidt_values(&[0, 64]).unwrap();
    assert_eq!(schmidt.len(), 2);
    assert!((schmidt[0] - h).abs() < EPS);
    assert!((schmidt[1] - h).abs() < EPS);
}

#[test]
fn test_native_unitary_2q_3q_4q_matches_statevector() {
    use crate::backend::statevector::StatevectorBackend;

    // Build deterministic non-trivial k-qubit unitaries by exporting a dense
    // statevector column-by-column from a small circuit.
    let circuit_unitary = |sub: &Circuit| -> Vec<Complex64> {
        let k = sub.num_qubits;
        let dim = 1usize << k;
        let mut mat = vec![Complex64::new(0.0, 0.0); dim * dim];
        for col in 0..dim {
            let mut prep = Circuit::new(k, 0);
            for q in 0..k {
                if (col >> (k - 1 - q)) & 1 == 1 {
                    prep.add_gate(Gate::X, &[q]);
                }
            }
            for inst in &sub.instructions {
                prep.instructions.push(inst.clone());
            }
            let mut sv = StatevectorBackend::new(42);
            sim::run_on(&mut sv, &prep).unwrap();
            let amps = sv.export_statevector().unwrap();
            for row in 0..dim {
                // Convert little-endian statevector index to MSB-first row index.
                let mut sv_idx = 0usize;
                for q in 0..k {
                    if (row >> (k - 1 - q)) & 1 == 1 {
                        sv_idx |= 1 << q;
                    }
                }
                mat[row * dim + col] = amps[sv_idx];
            }
        }
        mat
    };

    for (k, targets) in [
        (2usize, vec![3usize, 1]),
        (3usize, vec![4usize, 0, 2]),
        (4usize, vec![2usize, 4, 1, 0]),
    ] {
        let sub = crate::circuits::hardware_efficient_ansatz(k, 2, 0xDEAD_BEEF + k as u64);
        let u_gate = Gate::unitary(circuit_unitary(&sub), k).unwrap();

        let mut c = Circuit::new(5, 0);
        c.add_gate(Gate::H, &[0]);
        c.add_gate(Gate::Ry(0.61), &[2]);
        c.add_gate(Gate::Cx, &[0, 4]);
        c.add_gate(u_gate, &targets);

        let sparse = run_sparse(&c);
        let mut sv = StatevectorBackend::new(42);
        sim::run_on(&mut sv, &c).unwrap();
        let got = sparse.export_statevector().unwrap();
        let want = sv.export_statevector().unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).norm() < 1e-11, "k={k} amp[{i}]: sparse={g}, sv={w}");
        }

        // Verify plan() + simulate() agree for explicit BackendKind::Sparse.
        let plan = sim::simulate(&c)
            .backend(crate::BackendKind::Sparse)
            .seed(42)
            .plan(crate::sim::Query::Run)
            .unwrap();
        assert!(plan.would_fail.is_none());
        let outcome = sim::simulate(&c)
            .backend(crate::BackendKind::Sparse)
            .seed(42)
            .run()
            .unwrap();
        assert_eq!(
            outcome.metadata.backend,
            crate::metadata::ResolvedBackend::Sparse
        );
    }
}

#[test]
fn test_native_unitary_on_100q_sparse_register() {
    use crate::backend::statevector::StatevectorBackend;

    // 3-qubit unitary acting on qubits [0, 64, 99] inside a 100q register.
    let sub = crate::circuits::hardware_efficient_ansatz(3, 2, 0x1234_5678);
    let mut mat = vec![Complex64::new(0.0, 0.0); 64];
    for col in 0..8usize {
        let mut prep = Circuit::new(3, 0);
        for q in 0..3 {
            if (col >> (2 - q)) & 1 == 1 {
                prep.add_gate(Gate::X, &[q]);
            }
        }
        for inst in &sub.instructions {
            prep.instructions.push(inst.clone());
        }
        let mut sv = StatevectorBackend::new(42);
        sim::run_on(&mut sv, &prep).unwrap();
        let amps = sv.export_statevector().unwrap();
        for row in 0..8usize {
            let mut sv_idx = 0usize;
            for q in 0..3 {
                if (row >> (2 - q)) & 1 == 1 {
                    sv_idx |= 1 << q;
                }
            }
            mat[row * 8 + col] = amps[sv_idx];
        }
    }

    let u3 = Gate::unitary(mat, 3).unwrap();
    let mut wide = Circuit::new(100, 0);
    wide.add_gate(Gate::X, &[64]);
    wide.add_gate(u3.clone(), &[0, 64, 99]);

    let mut small = Circuit::new(3, 0);
    small.add_gate(Gate::X, &[1]);
    small.add_gate(u3, &[0, 1, 2]);

    let b_wide = run_sparse(&wide);
    let mut sv_small = StatevectorBackend::new(42);
    sim::run_on(&mut sv_small, &small).unwrap();

    let obs_wide = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::y(64)],
        vec![PauliTerm::x(99)],
        vec![PauliTerm::x(0), PauliTerm::y(64), PauliTerm::z(99)],
    ];
    let obs_small = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::y(1)],
        vec![PauliTerm::x(2)],
        vec![PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)],
    ];
    let got = b_wide.pauli_expectations(&obs_wide).unwrap();
    let want = sv_small.pauli_expectations(&obs_small).unwrap();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-11, "100q unitary obs[{i}]: {g} vs {w}");
    }
}

#[test]
fn test_native_pauli_rot_variants_match_statevector() {
    use crate::backend::statevector::StatevectorBackend;
    use crate::gates::{MultiPauliRotData, PauliRotData, pauli_rot_masks};
    use crate::pauli::PauliAxis;

    assert!(SparseBackend::new(42).supports_pauli_rotation());

    // Exercise Z-only diagonal, theta=0, theta=pi pure flip, theta=2pi global phase,
    // empty/identity string, weight-1, and multi-qubit mixed X/Y/Z rotations.
    let mut c = Circuit::new(5, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.73), &[1]);
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::Rx(0.41), &[3]);
    c.add_gate(Gate::H, &[4]);

    // Direct backend.apply with empty targets applies global phase exp(-i*theta/2).
    {
        let mut empty_b = SparseBackend::new(42);
        empty_b.init(2, 0).unwrap();
        empty_b
            .apply(&Instruction::Gate {
                gate: Gate::PauliRot(Box::new(PauliRotData {
                    theta: 0.6,
                    axes: vec![],
                })),
                targets: crate::circuit::SmallVec::new(),
            })
            .unwrap();
        let expected = Complex64::from_polar(1.0, -0.3);
        assert!((empty_b.state_u64()[&0] - expected).norm() < EPS);
    }
    // Raw single-qubit PauliRot variants (bypassing Circuit::add_pauli_rotation lowering).
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.55,
            axes: vec![PauliAxis::X],
        })),
        &[1],
    );
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: -0.42,
            axes: vec![PauliAxis::Y],
        })),
        &[2],
    );
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.87,
            axes: vec![PauliAxis::Z],
        })),
        &[3],
    );
    // Z-only multi-qubit rotation.
    c.add_pauli_rotation(0.91, &[PauliTerm::z(0), PauliTerm::z(2), PauliTerm::z(4)]);
    // Angle 0 (no-op) and 2*pi (global -1) and pi (pure antidiagonal flip).
    c.add_pauli_rotation(0.0, &[PauliTerm::x(0), PauliTerm::y(1)]);
    c.add_pauli_rotation(
        std::f64::consts::TAU,
        &[PauliTerm::x(1), PauliTerm::y(3), PauliTerm::z(4)],
    );
    c.add_pauli_rotation(
        std::f64::consts::PI,
        &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(3)],
    );
    // General multi-qubit X/Y/Z strings covering num_y % 4 in {0, 1, 2, 3}.
    c.add_pauli_rotation(0.37, &[PauliTerm::x(0), PauliTerm::x(1), PauliTerm::z(2)]);
    c.add_pauli_rotation(0.51, &[PauliTerm::y(0), PauliTerm::x(2), PauliTerm::z(4)]);
    c.add_pauli_rotation(-0.63, &[PauliTerm::y(1), PauliTerm::y(2), PauliTerm::x(3)]);
    c.add_pauli_rotation(
        0.29,
        &[
            PauliTerm::y(0),
            PauliTerm::y(1),
            PauliTerm::y(3),
            PauliTerm::z(4),
        ],
    );

    // MultiPauliRot batch.
    let (x1, z1, _) = pauli_rot_masks(&[0, 2, 4], &[PauliAxis::X, PauliAxis::Y, PauliAxis::Z]);
    let (x2, z2, _) = pauli_rot_masks(&[1, 3], &[PauliAxis::Z, PauliAxis::Z]);
    let (x3, z3, _) = pauli_rot_masks(&[0, 1, 3], &[PauliAxis::Y, PauliAxis::Y, PauliAxis::X]);
    c.add_gate(
        Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: vec![(x1, z1, 0.33), (x2, z2, -0.47), (x3, z3, 0.25)],
        })),
        &[0, 1, 2, 3, 4],
    );

    let sparse = run_sparse(&c);
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &c).unwrap();

    let got = sparse.export_statevector().unwrap();
    let want = sv.export_statevector().unwrap();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() < 1e-11, "amp[{i}]: sparse={g} sv={w}");
    }
}

#[test]
fn test_prepared_route_and_binding_pauli_rot_on_sparse() {
    use crate::observable::PauliObservable;
    use crate::{BackendKind, CircuitBuilder, PreparedCircuit};

    let mut builder = CircuitBuilder::new(4);
    builder
        .h(0)
        .cx(0, 1)
        .pauli_rotation(0.0, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)])
        .param(0)
        .pauli_rotation(0.0, &[PauliTerm::z(1), PauliTerm::z(2), PauliTerm::z(3)])
        .param(1)
        .pauli_rotation(0.0, &[PauliTerm::y(0), PauliTerm::x(2), PauliTerm::y(3)])
        .param(2);
    let (template, params) = builder.build_parametric();

    let cached = sim::prepared_route(&BackendKind::Sparse, &template, None);
    assert!(
        cached.is_some(),
        "Sparse must cache PreparedRoute for PauliRot circuits"
    );

    let mut prepared =
        PreparedCircuit::with_backend(template.clone(), params.clone(), BackendKind::Sparse)
            .unwrap();
    assert!(prepared.reuses_fusion_plan());

    let obs_list = vec![
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(3)],
        vec![PauliTerm::y(1), PauliTerm::y(3)],
    ];
    let weighted = PauliObservable::from_terms([
        (0.7, obs_list[0].clone()),
        (-0.4, obs_list[1].clone()),
        (0.25, obs_list[2].clone()),
    ])
    .unwrap();

    for angles in [[0.3, -0.7, 1.1], [1.4, 0.2, -0.9], [0.0, 0.5, 0.0]] {
        let sparse_run = prepared.run(&angles, 42).unwrap();
        assert_eq!(
            sparse_run.metadata.backend,
            crate::metadata::ResolvedBackend::Sparse
        );
        let bound = params.bind(&template, &angles).unwrap();
        let sv_run = sim::simulate(&bound)
            .backend(BackendKind::Statevector)
            .seed(42)
            .run()
            .unwrap();
        let sp_probs: Vec<f64> = sparse_run.probabilities.unwrap().iter().collect();
        let sv_probs: Vec<f64> = sv_run.probabilities.unwrap().iter().collect();
        for (i, (a, b)) in sp_probs.iter().zip(&sv_probs).enumerate() {
            assert!(
                (a - b).abs() < 1e-11,
                "angles={angles:?} p[{i}]: {a} vs {b}"
            );
        }

        let sp_exp = prepared.expectation_values(&angles, &obs_list, 42).unwrap();
        let sv_exp = sim::simulate(&bound)
            .backend(BackendKind::Statevector)
            .seed(42)
            .expectation_values(&obs_list)
            .unwrap();
        for (i, (a, b)) in sp_exp.iter().zip(&sv_exp).enumerate() {
            assert!(
                (a - b).abs() < 1e-11,
                "angles={angles:?} exp[{i}]: {a} vs {b}"
            );
        }

        let sp_obs = prepared
            .observable_expectation(&angles, &weighted, 42)
            .unwrap();
        let sv_obs = sim::simulate(&bound)
            .backend(BackendKind::Statevector)
            .seed(42)
            .observable_expectation(&weighted)
            .unwrap();
        assert!((sp_obs.mean - sv_obs.mean).abs() < 1e-11);
    }
}

#[test]
fn test_cu_mcu_diagonal_antidiagonal_and_general_match_statevector() {
    use crate::backend::statevector::StatevectorBackend;

    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let i_pos = Complex64::new(0.0, 1.0);
    let i_neg = Complex64::new(0.0, -1.0);

    // Diagonal CRz, general diagonal Cu, antidiagonal CY, general antidiagonal Cu,
    // general branching Cu, plus MCX, MCY, MCRz, general antidiagonal and branching MCU.
    let crz = Gate::Cu(Box::new(Gate::Rz(0.93).matrix_2x2()));
    let diag_cu = Gate::Cu(Box::new([
        [Complex64::from_polar(1.0, 0.4), zero],
        [zero, Complex64::from_polar(1.0, -1.1)],
    ]));
    let cy = Gate::Cu(Box::new([[zero, i_neg], [i_pos, zero]]));
    let anti_cu = Gate::Cu(Box::new([
        [zero, Complex64::from_polar(1.0, 0.65)],
        [Complex64::from_polar(1.0, -0.35), zero],
    ]));
    let gen_cu = Gate::Cu(Box::new(Gate::Ry(0.81).matrix_2x2()));

    let mcx = Gate::mcu([[zero, one], [one, zero]], 2);
    let mcx3 = Gate::mcu([[zero, one], [one, zero]], 3);
    let mcy = Gate::mcu([[zero, i_neg], [i_pos, zero]], 2);
    let mcrz = Gate::mcu(Gate::Rz(-0.77).matrix_2x2(), 2);
    let anti_mcu = Gate::mcu(
        [
            [zero, Complex64::from_polar(1.0, -0.5)],
            [Complex64::from_polar(1.0, 0.8), zero],
        ],
        2,
    );
    let gen_mcu = Gate::mcu(Gate::Rx(0.62).matrix_2x2(), 2);

    let mut c = Circuit::new(5, 0);
    for q in 0..5 {
        c.add_gate(Gate::Ry(0.31 + 0.17 * q as f64), &[q]);
    }
    c.add_gate(crz, &[0, 3]);
    c.add_gate(diag_cu, &[1, 4]);
    c.add_gate(cy, &[2, 0]);
    c.add_gate(anti_cu, &[3, 1]);
    c.add_gate(gen_cu, &[4, 2]);
    c.add_gate(mcx, &[0, 1, 4]);
    c.add_gate(mcrz, &[1, 3, 2]);
    c.add_gate(mcy, &[2, 4, 0]);
    c.add_gate(anti_mcu, &[0, 3, 1]);
    c.add_gate(mcx3, &[0, 2, 3, 4]);
    c.add_gate(gen_mcu, &[1, 2, 3]);

    let sparse = run_sparse(&c);
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &c).unwrap();
    let got = sparse.export_statevector().unwrap();
    let want = sv.export_statevector().unwrap();
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() < 1e-11, "amp[{idx}]: sparse={g} sv={w}");
    }

    // Diagonal and antidiagonal Cu/Mcu preserve entry count and must run at the entry cap.
    let limits = crate::Limits::default().max_sparse_qubits(2); // entry cap = 4
    let mut capped = Circuit::new(4, 0);
    capped.add_gate(Gate::H, &[0]);
    capped.add_gate(Gate::H, &[1]); // 4 entries == cap
    capped.add_gate(Gate::Cu(Box::new(Gate::Rz(0.5).matrix_2x2())), &[0, 2]);
    capped.add_gate(Gate::Cu(Box::new([[zero, i_neg], [i_pos, zero]])), &[1, 3]);
    capped.add_gate(Gate::mcu([[zero, one], [one, zero]], 2), &[0, 1, 2]);
    capped.add_gate(Gate::mcu(Gate::Rz(0.7).matrix_2x2(), 2), &[0, 1, 3]);
    let res = sim::simulate(&capped)
        .backend(crate::BackendKind::Sparse)
        .limits(limits)
        .seed(42)
        .run()
        .expect("diagonal and antidiagonal Cu/Mcu must not trigger growth error at cap");
    assert_eq!(
        res.metadata.backend,
        crate::metadata::ResolvedBackend::Sparse
    );
}

#[test]
fn test_bijective_permutation_gates_and_monomial_2q_match_statevector() {
    use crate::backend::statevector::StatevectorBackend;

    let zero = Complex64::new(0.0, 0.0);
    let p0 = Complex64::from_polar(1.0, 0.2);
    let p1 = Complex64::from_polar(1.0, -0.5);
    let p2 = Complex64::from_polar(1.0, 1.1);
    let p3 = Complex64::from_polar(1.0, -1.7);

    // Diagonal monomial 4x4 (dest = [0, 1, 2, 3]).
    let diag_2q = [
        [p0, zero, zero, zero],
        [zero, p1, zero, zero],
        [zero, zero, p2, zero],
        [zero, zero, zero, p3],
    ];
    // Fixed-point permutation (dest = [0, 2, 1, 3], phased SWAP / iSWAP shape).
    let fixed_perm_2q = [
        [p0, zero, zero, zero],
        [zero, zero, p2, zero],
        [zero, p1, zero, zero],
        [zero, zero, zero, p3],
    ];
    // Derangement (dest = [3, 2, 1, 0], phased X tensor X).
    let derange_2q = [
        [zero, zero, zero, p3],
        [zero, zero, p2, zero],
        [zero, p1, zero, zero],
        [p0, zero, zero, zero],
    ];

    let mut c = Circuit::new(4, 0);
    // Start with 0% active control CX and 0% differing SWAP on |0000>.
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Swap, &[2, 3]);
    // Single-entry X, Y, derangement, 100% active CX, 100% differing SWAP.
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Y, &[2]);
    c.add_gate(Gate::Swap, &[1, 3]);
    c.add_gate(Gate::Fused2q(Box::new(derange_2q)), &[0, 2]);
    // Multi-entry superposition exercising partial-move (50% active) and all-active paths.
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.63), &[2]);
    c.add_gate(Gate::Cx, &[0, 3]);
    c.add_gate(Gate::Swap, &[0, 1]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Y, &[3]);
    c.add_gate(Gate::Fused2q(Box::new(diag_2q)), &[0, 1]);
    c.add_gate(Gate::Fused2q(Box::new(fixed_perm_2q)), &[1, 2]);
    c.add_gate(Gate::Fused2q(Box::new(derange_2q)), &[2, 3]);
    // 100% active CX on multi-entry state (set qubit 3 to |1> after collapsing or X on fresh qubit).
    c.add_gate(Gate::Cx, &[1, 0]);
    c.add_gate(Gate::Swap, &[3, 0]);

    let sparse = run_sparse(&c);
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &c).unwrap();
    let got = sparse.export_statevector().unwrap();
    let want = sv.export_statevector().unwrap();
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() < 1e-11, "amp[{idx}]: sparse={g} sv={w}");
    }
}

#[test]
fn test_large_support_parallel_gates_observables_rdm_and_overlap() {
    use crate::backend::statevector::StatevectorBackend;
    use crate::gates::{BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData};
    use smallvec::smallvec;

    // 16 qubits with H on every qubit produces 65536 entries >= MIN_STATES_FOR_PAR_BRANCH,
    // exercising every parallel gate, observable, RDM, and overlap path.
    let n = 16usize;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Z, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::P(0.41), &[3]);
    c.add_gate(Gate::Rz(0.73), &[4]);
    c.add_gate(Gate::Ry(0.55), &[5]);
    c.add_gate(Gate::Cz, &[6, 7]);
    c.add_gate(Gate::Rzz(0.39), &[8, 9]);
    c.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData {
            edges: vec![(0, 1, 0.25), (2, 3, -0.35)],
        })),
        &[0, 1, 2, 3],
    );
    c.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec![
                (10, Complex64::from_polar(1.0, 0.5)),
                (11, Complex64::from_polar(1.0, -0.7)),
            ],
        })),
        &[12, 10, 11],
    );
    c.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: vec![
                DiagEntry::Phase1q {
                    qubit: 9,
                    d0: Complex64::new(1.0, 0.0),
                    d1: Complex64::from_polar(1.0, 0.3),
                },
                DiagEntry::Phase2q {
                    q0: 4,
                    q1: 5,
                    phase: Complex64::from_polar(1.0, -0.6),
                },
            ],
        })),
        &[4, 5, 9],
    );
    // Diagonal, antidiagonal, and general Cu/Mcu at support >= MIN_STATES_FOR_PAR_BRANCH.
    c.add_gate(Gate::Cu(Box::new(Gate::Rz(0.61).matrix_2x2())), &[0, 6]);
    c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.47).matrix_2x2())), &[1, 7]);
    c.add_gate(Gate::mcu(Gate::Rz(-0.52).matrix_2x2(), 2), &[2, 3, 8]);
    c.add_gate(Gate::mcu(Gate::Rx(0.33).matrix_2x2(), 2), &[4, 5, 9]);
    // Z-only and general branching PauliRot at support >= MIN_STATES_FOR_PAR_BRANCH.
    c.add_pauli_rotation(0.44, &[PauliTerm::z(0), PauliTerm::z(6), PauliTerm::z(12)]);
    c.add_pauli_rotation(0.29, &[PauliTerm::x(1), PauliTerm::y(7), PauliTerm::z(11)]);
    // Non-monomial Fused2q at support >= MIN_STATES_FOR_PAR_BRANCH: (Rx(0.7) x I) * CX * (Ry(0.4) x I).
    let dense_2q = {
        let ry = Gate::Ry(0.4).matrix_2x2();
        let rx = Gate::Rx(0.7).matrix_2x2();
        let id = Gate::Id.matrix_2x2();
        let a = crate::gates::kron_2x2(&ry, &id);
        let cx = Gate::Cx.matrix_4x4();
        let b = crate::gates::kron_2x2(&id, &rx);
        let mul4 = |x: &[[Complex64; 4]; 4], y: &[[Complex64; 4]; 4]| {
            let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    for k in 0..4 {
                        out[r][c] += x[r][k] * y[k][c];
                    }
                }
            }
            out
        };
        mul4(&b, &mul4(&cx, &a))
    };
    c.add_gate(Gate::Fused2q(Box::new(dense_2q)), &[10, 12]);

    let mut sparse = run_sparse(&c);
    assert!(sparse.entry_count() >= MIN_STATES_FOR_PAR_BRANCH);
    assert!(sparse.entry_count() >= MIN_STATES_FOR_PAR_INPLACE);
    assert!(sparse.entry_count() >= MIN_STATES_FOR_PAR_QUERY);
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &c).unwrap();

    let got = sparse.export_statevector().unwrap();
    let want = sv.export_statevector().unwrap();
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() < 1e-11, "16q amp[{idx}]: sparse={g} sv={w}");
    }

    // Parallel Pauli expectations (Z-only and general X/Y/Z).
    let obs = vec![
        vec![PauliTerm::z(0), PauliTerm::z(6), PauliTerm::z(12)],
        vec![PauliTerm::x(1), PauliTerm::y(7), PauliTerm::z(11)],
        vec![PauliTerm::y(2), PauliTerm::x(10)],
        vec![PauliTerm::z(5)],
    ];
    let sp_exp = sparse.pauli_expectations(&obs).unwrap();
    let sv_exp = sv.pauli_expectations(&obs).unwrap();
    for (i, (a, b)) in sp_exp.iter().zip(&sv_exp).enumerate() {
        assert!((a - b).abs() < 1e-11, "16q exp[{i}]: {a} vs {b}");
    }

    // Parallel 1q and 2q reduced density matrices.
    let sp_rdm1 = sparse.reduced_density_matrix_1q(7).unwrap();
    let sv_rdm1 = sv.reduced_density_matrix_1q(7).unwrap();
    for r in 0..2 {
        for col in 0..2 {
            assert!((sp_rdm1[r][col] - sv_rdm1[r][col]).norm() < 1e-11);
        }
    }
    let sp_rdm2 = sparse.reduced_density_matrix(&[1, 10]).unwrap();
    let sv_rdm2 = sv.reduced_density_matrix(&[1, 10]).unwrap();
    for (i, (a, b)) in sp_rdm2.iter().zip(&sv_rdm2).enumerate() {
        assert!((a - b).norm() < 1e-11, "16q rdm2[{i}]: {a} vs {b}");
    }

    // Parallel overlap_sq (self and perturbed state).
    let mut c2 = Circuit::new(n, 0);
    for q in 0..n {
        c2.add_gate(Gate::H, &[q]);
    }
    c2.add_gate(Gate::Rz(0.8), &[0]);
    let sparse2 = run_sparse(&c2);
    let mut sv2 = StatevectorBackend::new(42);
    sim::run_on(&mut sv2, &c2).unwrap();
    assert!((sparse.overlap_sq(&sparse).unwrap() - 1.0).abs() < 1e-11);
    let sp_ov = sparse.overlap_sq(&sparse2).unwrap();
    let sv_ov = sv.overlap_sq(&sv2).unwrap();
    assert!((sp_ov - sv_ov).abs() < 1e-11, "overlap: {sp_ov} vs {sv_ov}");
}

#[test]
fn test_wide_multi_word_keys_130_200_260_qubits() {
    use crate::backend::statevector::StatevectorBackend;

    // Exercise both inline 4-word WideKey (130q, 200q) and heap-spilled 5-word WideKey (260q).
    for (n, active) in [
        (130usize, [0usize, 63, 64, 127, 129]),
        (200usize, [0usize, 64, 128, 191, 199]),
        (260usize, [0usize, 64, 128, 192, 259]),
    ] {
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        let i_pos = Complex64::new(0.0, 1.0);
        let i_neg = Complex64::new(0.0, -1.0);

        let build = |q: [usize; 5], width: usize| -> Circuit {
            let mut c = Circuit::new(width, 0);
            c.add_gate(Gate::H, &[q[0]]);
            c.add_gate(Gate::Cx, &[q[0], q[1]]);
            c.add_gate(Gate::Cx, &[q[1], q[2]]);
            c.add_gate(Gate::Cx, &[q[2], q[3]]);
            c.add_gate(Gate::Cx, &[q[3], q[4]]);
            c.add_gate(Gate::Swap, &[q[1], q[4]]);
            c.add_gate(
                Gate::Cu(Box::new(Gate::Rz(0.75).matrix_2x2())),
                &[q[0], q[4]],
            );
            c.add_gate(
                Gate::Cu(Box::new([[zero, i_neg], [i_pos, zero]])),
                &[q[2], q[3]],
            );
            c.add_gate(
                Gate::mcu([[zero, one], [one, zero]], 3),
                &[q[0], q[1], q[2], q[4]],
            );
            c.add_gate(
                Gate::mcu(Gate::Rz(-0.45).matrix_2x2(), 2),
                &[q[0], q[3], q[4]],
            );
            c.add_pauli_rotation(
                0.52,
                &[PauliTerm::z(q[0]), PauliTerm::z(q[2]), PauliTerm::z(q[4])],
            );
            c.add_pauli_rotation(
                0.37,
                &[
                    PauliTerm::x(q[0]),
                    PauliTerm::y(q[2]),
                    PauliTerm::z(q[3]),
                    PauliTerm::x(q[4]),
                ],
            );
            c
        };

        let wide_c = build(active, n);
        let small_c = build([0, 1, 2, 3, 4], 5);

        let mut wide = run_sparse(&wide_c);
        let mut sv = StatevectorBackend::new(42);
        sim::run_on(&mut sv, &small_c).unwrap();

        // Check WideKey storage and word count.
        let expected_words = n.div_ceil(64);
        assert!(
            wide.state_wide()
                .keys()
                .all(|k| k.words().len() == expected_words)
        );
        let sample_key = WideKey::from_bits(n, &[active[0], active[4]]);
        assert_eq!(sample_key.words().len(), expected_words);

        // Pauli expectations across all 5 words match 5q Statevector reference.
        let obs_wide = vec![
            vec![PauliTerm::z(active[0]), PauliTerm::z(active[4])],
            vec![
                PauliTerm::x(active[0]),
                PauliTerm::y(active[2]),
                PauliTerm::z(active[4]),
            ],
            vec![PauliTerm::y(active[1]), PauliTerm::x(active[3])],
            vec![PauliTerm::z(active[2])],
        ];
        let obs_small = vec![
            vec![PauliTerm::z(0), PauliTerm::z(4)],
            vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)],
            vec![PauliTerm::y(1), PauliTerm::x(3)],
            vec![PauliTerm::z(2)],
        ];
        let got_exp = wide.pauli_expectations(&obs_wide).unwrap();
        let want_exp = sv.pauli_expectations(&obs_small).unwrap();
        for (i, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
            assert!((g - w).abs() < 1e-11, "{n}q exp[{i}]: {g} vs {w}");
        }

        // 1q and 2q RDM across word boundaries match 5q Statevector reference.
        let got_rdm1 = wide.reduced_density_matrix_1q(active[4]).unwrap();
        let want_rdm1 = sv.reduced_density_matrix_1q(4).unwrap();
        for r in 0..2 {
            for col in 0..2 {
                assert!((got_rdm1[r][col] - want_rdm1[r][col]).norm() < 1e-11);
            }
        }
        let got_rdm2 = wide
            .reduced_density_matrix(&[active[0], active[4]])
            .unwrap();
        let want_rdm2 = sv.reduced_density_matrix(&[0, 4]).unwrap();
        for (i, (g, w)) in got_rdm2.iter().zip(&want_rdm2).enumerate() {
            assert!((g - w).norm() < 1e-11, "{n}q rdm2[{i}]: {g} vs {w}");
        }

        // Overlap against identical and orthogonal wide states.
        let wide_same = run_sparse(&wide_c);
        assert!((wide.overlap_sq(&wide_same).unwrap() - 1.0).abs() < 1e-11);
        let mut wide_flip = wide_c.clone();
        wide_flip.add_gate(Gate::X, &[active[4]]);
        let wide_other = run_sparse(&wide_flip);
        let mut small_flip = small_c.clone();
        small_flip.add_gate(Gate::X, &[4]);
        let mut sv_other = StatevectorBackend::new(42);
        sim::run_on(&mut sv_other, &small_flip).unwrap();
        assert!(
            (wide.overlap_sq(&wide_other).unwrap() - sv.overlap_sq(&sv_other).unwrap()).abs()
                < 1e-11
        );

        // Sampling writes all words and preserves support bits.
        let samples = wide.sample_basis_states(32, 42).unwrap();
        assert_eq!(samples.words_per_shot(), expected_words);
        for shot_idx in 0..32 {
            let shot_words =
                &samples.words()[shot_idx * expected_words..(shot_idx + 1) * expected_words];
            let key_present = wide.state_wide().keys().any(|k| k.words() == shot_words);
            assert!(key_present, "{n}q sampled state not in sparse support");
        }

        // Measurement and reset on top qubit > 128.
        let mut meas_c = Circuit::new(n, 2);
        meas_c.add_gate(Gate::X, &[active[0]]);
        meas_c.add_gate(Gate::Cx, &[active[0], active[4]]);
        meas_c.add_measure(active[4], 0);
        meas_c.add_reset(active[4]);
        meas_c.add_measure(active[4], 1);
        let meas_b = run_sparse(&meas_c);
        assert!(meas_b.classical_results()[0]);
        assert!(!meas_b.classical_results()[1]);
    }

    // Reusing one SparseBackend across U64 -> U128 -> Wide(130) -> Wide(260) -> U64.
    let mut reusable = SparseBackend::new(42);
    for n in [10usize, 100, 130, 260, 8] {
        let mut c = Circuit::new(n, 1);
        c.add_gate(Gate::X, &[n - 1]);
        c.add_measure(n - 1, 0);
        sim::run_on(&mut reusable, &c).unwrap();
        assert!(reusable.classical_results()[0], "reuse failed at {n}q");
    }
}

#[test]
fn test_auto_routes_wide_sparse_above_128_qubits() {
    use crate::metadata::ResolvedBackend;

    // 150q sparse-friendly circuit (entangling + non-Clifford) routes to Sparse under Auto.
    let n = 150usize;
    let mut friendly = Circuit::new(n, 1);
    friendly.add_gate(Gate::X, &[0]);
    for q in 1..n {
        friendly.add_gate(Gate::Cx, &[q - 1, q]);
    }
    friendly.add_gate(Gate::P(0.4), &[n - 1]);
    friendly.add_measure(n - 1, 0);

    let outcome = sim::simulate(&friendly)
        .backend(crate::BackendKind::Auto)
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(outcome.metadata.backend, ResolvedBackend::Sparse);
    assert!(outcome.classical_bits[0]);

    // 200q GHZ + non-Clifford phase (2-state support) routes to Sparse under Auto.
    let mut ghz = Circuit::new(200, 0);
    ghz.add_gate(Gate::H, &[0]);
    for q in 1..200 {
        ghz.add_gate(Gate::Cx, &[q - 1, q]);
    }
    ghz.add_gate(Gate::P(0.5), &[199]);
    let exp = sim::simulate(&ghz)
        .backend(crate::BackendKind::Auto)
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(0), PauliTerm::z(199)]])
        .unwrap();
    assert!((exp[0] - 1.0).abs() < EPS);
    let plan = sim::simulate(&ghz)
        .backend(crate::BackendKind::Auto)
        .seed(42)
        .plan(sim::Query::Run)
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Sparse);
}

fn run_unfused(circuit: &Circuit) -> SparseBackend {
    let mut b = SparseBackend::new(42);
    b.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        b.apply(inst).unwrap();
    }
    b
}

#[test]
fn test_parallel_branches_with_missing_partners_match_statevector() {
    use crate::backend::statevector::StatevectorBackend;

    // Qubit 17 holds x0 x1 + x2 x3 + x4 (mod 2), so the support is half the register and
    // the partner under a flip of qubit 0 exists only where x1 = 0.
    let n = 18;
    let mut base = Circuit::new(n, 0);
    for q in 0..n - 1 {
        base.add_gate(Gate::Ry(0.9 + 0.07 * q as f64), &[q]);
        base.add_gate(Gate::P(0.3 + 0.11 * q as f64), &[q]);
    }
    let ccx = Gate::mcu(Gate::X.matrix_2x2(), 2);
    base.add_gate(ccx.clone(), &[0, 1, 17]);
    base.add_gate(ccx, &[2, 3, 17]);
    base.add_gate(Gate::Cx, &[4, 17]);
    let support = 1usize << (n - 1);
    assert!(support >= MIN_STATES_FOR_PAR_BRANCH);
    assert_eq!(run_unfused(&base).entry_count(), support);

    let dense = crate::gates::kron_2x2(&Gate::Ry(0.4).matrix_2x2(), &Gate::Rx(0.7).matrix_2x2());
    let with_gate = |add: &dyn Fn(&mut Circuit)| {
        let mut c = base.clone();
        add(&mut c);
        c
    };
    let cases = [
        (
            "cu",
            with_gate(&|c| {
                c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.47).matrix_2x2())), &[5, 0]);
            }),
        ),
        (
            "mcu",
            with_gate(&|c| {
                c.add_gate(Gate::mcu(Gate::Ry(0.33).matrix_2x2(), 2), &[5, 6, 0]);
            }),
        ),
        (
            "pauli rotation",
            with_gate(&|c| {
                c.add_pauli_rotation(0.29, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(7)]);
            }),
        ),
        (
            "fused 2q",
            with_gate(&|c| {
                c.add_gate(Gate::Fused2q(Box::new(dense)), &[0, 2]);
            }),
        ),
    ];
    for (label, circuit) in cases {
        let sparse = run_unfused(&circuit);
        let count = sparse.entry_count();
        assert!(count > support, "{label}: no partner was missing");
        assert!(count < 2 * support, "{label}: no partner was present");
        let mut sv = StatevectorBackend::new(42);
        sim::run_on(&mut sv, &circuit).unwrap();
        let got = sparse.export_statevector().unwrap();
        let want = sv.export_statevector().unwrap();
        for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).norm() < 1e-12, "{label} amp[{idx}]: {g} vs {w}");
        }
    }
}

fn map_builds(b: &SparseBackend) -> usize {
    with_storage!(&b.storage, s => s.entries.map_builds())
}

fn is_flat(b: &SparseBackend) -> bool {
    with_storage!(&b.storage, s => s.entries.is_flat())
}

/// Schoolbook `k x k` multiplier on `5k + 1` qubits with both inputs in superposition.
fn multiplier_circuit(k: usize) -> Circuit {
    let ccx = |c: &mut Circuit, a: usize, b: usize, t: usize| {
        c.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &[a, b, t]);
    };
    let addend = |j: usize| 2 * k + j;
    let mut c = Circuit::new(5 * k + 1, 0);
    for q in 0..2 * k {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..k {
        let sum = |j: usize| 3 * k + i + j;
        let below = |j: usize| if j == 0 { 5 * k } else { addend(j - 1) };
        for j in 0..k {
            ccx(&mut c, j, k + i, addend(j));
        }
        for j in 0..k {
            c.add_gate(Gate::Cx, &[addend(j), sum(j)]);
            c.add_gate(Gate::Cx, &[addend(j), below(j)]);
            ccx(&mut c, below(j), sum(j), addend(j));
        }
        c.add_gate(Gate::Cx, &[addend(k - 1), sum(k)]);
        for j in (0..k).rev() {
            ccx(&mut c, below(j), sum(j), addend(j));
            c.add_gate(Gate::Cx, &[addend(j), below(j)]);
            c.add_gate(Gate::Cx, &[below(j), sum(j)]);
        }
        for j in 0..k {
            ccx(&mut c, j, k + i, addend(j));
        }
    }
    c
}

#[test]
fn test_multiplier_builds_one_map_per_branching_gate() {
    let k = 8;
    let circuit = multiplier_circuit(k);
    let mut b = run_sparse(&circuit);
    assert_eq!(circuit.instructions.len(), 16 + 8 * (8 * k + 1));
    assert_eq!(b.entry_count(), 1 << (2 * k));
    assert_eq!(map_builds(&b), 2 * k);
    assert!(is_flat(&b));

    let samples = b.sample_basis_states(64, 7).unwrap();
    for shot in 0..64 {
        let word = samples.words()[shot * samples.words_per_shot()] as usize;
        let field = |start: usize, len: usize| (word >> start) & ((1 << len) - 1);
        assert_eq!(field(3 * k, 2 * k), field(0, k) * field(k, k));
    }
    b.pauli_expectations(&[vec![PauliTerm::z(0)]]).unwrap();
    b.reduced_density_matrix(&[0, 1]).unwrap();
    assert_eq!(map_builds(&b), 2 * k);

    for q in 0..5 * k + 1 {
        b.reduced_density_matrix_1q(q).unwrap();
    }
    b.pauli_expectations(&[vec![PauliTerm::x(0)]]).unwrap();
    assert_eq!(map_builds(&b), 2 * k + 1);
}

#[test]
fn test_alternating_branch_and_permutation_builds_one_map_per_branch() {
    let mut c = Circuit::new(8, 0);
    for q in 0..7 {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    assert_eq!(map_builds(&run_sparse(&c)), 7);
}

#[test]
fn test_lookup_index_never_outlives_a_write() {
    use crate::backend::statevector::StatevectorBackend;

    let n = 4;
    let observables = [
        vec![PauliTerm::x(0)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(1)],
        vec![PauliTerm::y(1), PauliTerm::x(3)],
    ];
    let mut prep = Circuit::new(n, 1);
    for q in 0..n {
        prep.add_gate(Gate::Ry(0.4 + 0.3 * q as f64), &[q]);
    }
    prep.add_gate(Gate::Cx, &[0, 2]);

    let mut writes = Circuit::new(n, 1);
    writes.add_gate(Gate::Cx, &[2, 1]);
    writes.add_gate(Gate::P(0.7), &[1]);
    writes.add_gate(Gate::X, &[0]);
    writes.add_gate(Gate::Y, &[3]);
    writes.add_gate(Gate::Rx(0.9), &[2]);
    writes.add_gate(Gate::Swap, &[0, 3]);
    writes.add_gate(Gate::Rzz(0.6), &[0, 1]);
    writes.add_measure(1, 0);
    writes.add_gate(Gate::H, &[1]);
    writes.add_gate(Gate::Cx, &[1, 3]);
    writes.add_reset(3);
    writes.add_gate(Gate::X, &[3]);

    let mut sparse = run_sparse(&prep);
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &prep).unwrap();
    for (step, inst) in writes.instructions.iter().enumerate() {
        let fork = sparse.clone_logical();
        let before = sparse.pauli_expectations(&observables).unwrap();
        sparse.apply(inst).unwrap();
        sv.apply(inst).unwrap();
        let got = sparse.pauli_expectations(&observables).unwrap();
        let want = sv.pauli_expectations(&observables).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-11, "step {step}: sparse={g} sv={w}");
        }
        for q in 0..n {
            let got = sparse.reduced_density_matrix_1q(q).unwrap();
            let want = sv.reduced_density_matrix_1q(q).unwrap();
            assert!((got[1][0] - want[1][0]).norm() < 1e-11, "step {step} q{q}");
        }
        let forked = fork.pauli_expectations(&observables).unwrap();
        for (f, b) in forked.iter().zip(&before) {
            assert!((f - b).abs() < 1e-12, "step {step}: fork={f} before={b}");
        }
    }
}

#[test]
fn test_wide_key_relabels_match_a_narrow_run() {
    let logical = 6;
    let build = |width: usize, place: &dyn Fn(usize) -> usize| {
        let mut c = Circuit::new(width, 2);
        for q in 0..4 {
            c.add_gate(Gate::Ry(0.5 + 0.2 * q as f64), &[place(q)]);
        }
        for q in 0..logical - 1 {
            c.add_gate(Gate::Cx, &[place(q), place(q + 1)]);
            c.add_gate(Gate::Rz(0.3 + 0.1 * q as f64), &[place(q + 1)]);
        }
        c.add_gate(Gate::X, &[place(5)]);
        c.add_gate(Gate::Y, &[place(4)]);
        c.add_gate(Gate::Swap, &[place(0), place(5)]);
        c.add_gate(
            Gate::mcu(Gate::X.matrix_2x2(), 2),
            &[place(1), place(5), place(3)],
        );
        c.add_gate(
            Gate::Cu(Box::new(Gate::Y.matrix_2x2())),
            &[place(2), place(4)],
        );
        c.add_measure(place(3), 0);
        c.add_gate(Gate::Cx, &[place(5), place(3)]);
        c.add_reset(place(1));
        c.add_gate(Gate::H, &[place(1)]);
        c.add_gate(Gate::Cx, &[place(1), place(4)]);
        c.add_measure(place(4), 1);
        c
    };
    let narrow = run_unfused(&build(logical, &|q| q));
    assert!(narrow.entry_count() > 2);

    for width in [100, 128, 200, 300] {
        let place = move |q: usize| q * (width - 1) / (logical - 1);
        let wide = run_unfused(&build(width, &place));
        assert!(is_flat(&wide));
        assert_eq!(wide.classical_results(), narrow.classical_results());
        assert_eq!(wide.entry_count(), narrow.entry_count());
        for (&key, &want) in narrow.state_u64() {
            let bits: Vec<usize> = (0..logical)
                .filter(|q| key >> q & 1 == 1)
                .map(place)
                .collect();
            let got = if width <= 128 {
                wide.state_u128()[&bits.iter().fold(0u128, |k, b| k | 1 << b)]
            } else {
                wide.state_wide()[&WideKey::from_bits(width, &bits)]
            };
            assert!((got - want).norm() < EPS, "{width}q key {key:b}");
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_normalize_is_bitwise_equal_across_thread_counts() {
    let entries: Vec<(u64, Complex64)> = (0..100_021u64)
        .map(|i| {
            let x = i as f64;
            let amp = Complex64::new((1.3 * x).sin(), (0.7 * x).cos() / (1.0 + x));
            (i * 0x9E37_79B9, amp)
        })
        .collect();
    assert!(entries.len() >= super::entries::MIN_ENTRIES_FOR_PAR_LIST);

    let normalize = || -> Vec<u64> {
        let mut b = SparseBackend::from_u64_entries(
            64,
            0,
            42,
            &ResolvedLimits::process_default(),
            &entries,
        )
        .unwrap();
        let mut bits = vec![b.normalize_state().unwrap().to_bits()];
        // The lookup makes the second pass run on the map form.
        b.state_u64();
        b.normalize_state().unwrap();
        assert!(!is_flat(&b));
        bits.push(b.normalize_state().unwrap().to_bits());
        for (key, _) in &entries {
            let amp = b.state_u64()[key];
            bits.extend([amp.re.to_bits(), amp.im.to_bits()]);
        }
        bits
    };
    let run = |threads: usize, held: bool| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            if held {
                crate::backend::with_serial_kernels(normalize)
            } else {
                normalize()
            }
        })
    };
    let serial = run(1, false);
    assert!(run(8, true) == serial, "serial kernels");
    for threads in [2, 3, 8] {
        for _ in 0..5 {
            assert!(run(threads, false) == serial, "{threads} threads");
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_entry_updates_stay_on_a_worker_held_by_a_split_run() {
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::thread::{ThreadId, current};

    let list: Vec<(u64, Complex64)> = (0..1u64 << 17)
        .map(|key| (key, Complex64::new(1.0, 0.0)))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        crate::backend::with_serial_kernels(|| {
            let seen: Mutex<HashSet<ThreadId>> = Mutex::default();
            let visit = || {
                seen.lock().unwrap().insert(current().id());
            };
            let mut store = entries::EntryStore::from_list(list);
            store.relabel(|key, _| {
                visit();
                *key ^= 1;
            });
            store.scale_each(|_, _| visit());
            store.lookup();
            store.scale_each(|_, _| visit());
            assert!(!store.is_flat());
            assert_eq!(seen.into_inner().unwrap(), HashSet::from([current().id()]));
        });
    });
}
