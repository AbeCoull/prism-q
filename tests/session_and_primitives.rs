//! Comprehensive correctness, metamorphic, and differential tests for:
//! 1. Arbitrary-width unitaries (1q..8q, dense/diagonal/permutation/controlled).
//! 2. Native projection, postselection, measurement, and reset.
//! 3. Arbitrary-width Kraus channels (DM exact + trajectory convergence).
//! 4. Persistent simulation sessions (all supported backends + Auto migration).
//! 5. Immutable checkpoints, restoration, branching, and RNG semantics.

use std::f64::consts::PI;

use num_complex::Complex64;
use prism_q::gates::MAX_UNITARY_QUBITS;
use prism_q::{
    BackendKind, Circuit, CircuitBuilder, ClassicalCondition, DensityMatrixBackend, Gate, Limits,
    NoiseChannel, NoiseEvent, NoiseModel, PauliAxis, PauliObservable, PauliTerm, PrismError,
    ResolvedBackend, Session, StatevectorBackend, simulate,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "gpu")]
mod gpu_device;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Generate a deterministic random unitary via Gram-Schmidt on Gaussian entries.
fn random_unitary(num_qubits: usize, seed: u64) -> Vec<Complex64> {
    let dim = 1usize << num_qubits;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cols: Vec<Vec<Complex64>> = (0..dim)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    let u1: f64 = rng.random::<f64>().max(1e-15);
                    let u2: f64 = rng.random::<f64>();
                    let r = (-2.0 * u1.ln()).sqrt();
                    let theta = 2.0 * PI * u2;
                    Complex64::new(r * theta.cos(), r * theta.sin())
                })
                .collect()
        })
        .collect();

    for j in 0..dim {
        for i in 0..j {
            let dot: Complex64 = cols[i]
                .iter()
                .zip(cols[j].iter())
                .map(|(a, b)| a.conj() * b)
                .sum();
            let (left, right) = cols.split_at_mut(j);
            for (dst, &src) in right[0].iter_mut().zip(left[i].iter()) {
                *dst -= dot * src;
            }
        }
        let norm = cols[j].iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
        for v in &mut cols[j] {
            *v /= norm;
        }
    }

    let mut mat = vec![ZERO; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            mat[r * dim + c] = cols[c][r];
        }
    }
    mat
}

fn adjoint_matrix(mat: &[Complex64], dim: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            out[r * dim + c] = mat[c * dim + r].conj();
        }
    }
    out
}

/// Independent reference: apply a k-qubit row-major matrix (`targets[0]` = MSB)
/// to an n-qubit statevector directly from definition.
fn ref_apply_matrix_sv(
    state: &[Complex64],
    targets: &[usize],
    mat: &[Complex64],
) -> Vec<Complex64> {
    let k = targets.len();
    let dim = 1usize << k;
    let len = state.len();
    let mut out = vec![ZERO; len];
    for (idx, slot) in out.iter_mut().enumerate() {
        let mut r_bits = 0usize;
        for (i, &t) in targets.iter().enumerate() {
            r_bits |= ((idx >> t) & 1) << (k - 1 - i);
        }
        let mut cleared = idx;
        for &t in targets {
            cleared &= !(1usize << t);
        }
        let mut acc = ZERO;
        for c_bits in 0..dim {
            let mut src_idx = cleared;
            for (i, &t) in targets.iter().enumerate() {
                src_idx |= ((c_bits >> (k - 1 - i)) & 1) << t;
            }
            acc += mat[r_bits * dim + c_bits] * state[src_idx];
        }
        *slot = acc;
    }
    out
}

/// Independent reference: apply `rho' = sum_m K_m rho K_m^dagger` directly.
fn ref_apply_kraus_dm(
    rho: &[Complex64],
    num_qubits: usize,
    targets: &[usize],
    kraus: &[Vec<Complex64>],
) -> Vec<Complex64> {
    let d = 1usize << num_qubits;
    let mut out = vec![ZERO; d * d];
    for op in kraus {
        // Apply K on columns of rho: tmp[r, c] = (K * rho)[r, c]
        let mut tmp = vec![ZERO; d * d];
        for c in 0..d {
            let col: Vec<Complex64> = (0..d).map(|r| rho[r * d + c]).collect();
            let k_col = ref_apply_matrix_sv(&col, targets, op);
            for r in 0..d {
                tmp[r * d + c] = k_col[r];
            }
        }
        // Apply K^* on rows of tmp: (tmp * K^dagger)[r, c] = sum_j tmp[r, j] * conj(K[c, j])
        let conj_op: Vec<Complex64> = op.iter().map(Complex64::conj).collect();
        for r in 0..d {
            let row = &tmp[r * d..(r + 1) * d];
            let k_row = ref_apply_matrix_sv(row, targets, &conj_op);
            for c in 0..d {
                out[r * d + c] += k_row[c];
            }
        }
    }
    out
}

/// Construct a valid random CPTP channel on `num_qubits` with `num_ops` Kraus
/// operators by partitioning the first `dim` columns of a `(num_ops * dim)` unitary.
fn random_cptp_kraus(num_qubits: usize, num_ops: usize, seed: u64) -> Vec<Vec<Complex64>> {
    assert!(num_ops.is_power_of_two());
    let extra = num_ops.trailing_zeros() as usize;
    let big_u = random_unitary(num_qubits + extra, seed);
    let dim = 1usize << num_qubits;
    let big_dim = dim * num_ops;
    let mut ops = Vec::with_capacity(num_ops);
    for m in 0..num_ops {
        let mut op = vec![ZERO; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                op[r * dim + c] = big_u[(m * dim + r) * big_dim + c];
            }
        }
        ops.push(op);
    }
    ops
}

fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0f64, f64::max)
}

fn random_prep_circuit(num_qubits: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = CircuitBuilder::new(num_qubits);
    for q in 0..num_qubits {
        b.ry(rng.random::<f64>() * PI, q)
            .rz(rng.random::<f64>() * 2.0 * PI, q);
    }
    for q in 0..num_qubits.saturating_sub(1) {
        b.cx(q, q + 1);
    }
    for q in 0..num_qubits {
        b.rx(rng.random::<f64>() * PI, q);
    }
    b.build()
}

// ============================================================================
// 1. Arbitrary-Width Unitary Tests
// ============================================================================

#[test]
fn wide_unitaries_5q_through_8q_match_reference_and_invert() {
    for &(n, ref targets, seed) in &[
        (6usize, vec![4, 3, 2, 1, 0], 101u64),  // contiguous bottom 5q
        (7, vec![5, 4, 3, 2, 1], 102),          // low_free = 1 run path 5q
        (7, vec![6, 1, 4, 0, 3], 103),          // non-contiguous scattered 5q
        (7, vec![5, 4, 3, 2, 1, 0], 104),       // contiguous bottom 6q
        (8, vec![7, 2, 5, 0, 4, 6], 105),       // scattered 6q
        (8, vec![6, 5, 4, 3, 2, 1, 0], 106),    // contiguous bottom 7q
        (8, vec![7, 5, 3, 1, 6, 4, 2], 107),    // low_free = 1 7q
        (8, vec![7, 6, 5, 4, 3, 2, 1, 0], 108), // full-register 8q
        (9, vec![8, 1, 6, 3, 0, 7, 4, 2], 109), // non-contiguous 8q on 9q
    ] {
        let k = targets.len();
        let dim = 1usize << k;
        let u = random_unitary(k, seed);
        let u_dag = adjoint_matrix(&u, dim);

        let prep = random_prep_circuit(n, seed + 1000);
        let base_sv = simulate(&prep)
            .backend(BackendKind::Statevector)
            .seed(42)
            .state_vector()
            .unwrap();

        let expected = ref_apply_matrix_sv(&base_sv, targets, &u);

        let mut c = prep.clone();
        c.add_unitary(u.clone(), targets).unwrap();
        let got = simulate(&c)
            .backend(BackendKind::Statevector)
            .seed(42)
            .state_vector()
            .unwrap();
        let err = max_diff(&got, &expected);
        assert!(
            err < 1e-12,
            "n={n}, k={k}, targets={targets:?}: max error {err:.3e}"
        );

        // Verify U^dagger U |psi> == |psi> including exact global phase.
        let mut roundtrip = c;
        roundtrip.add_unitary(u_dag, targets).unwrap();
        let back = simulate(&roundtrip)
            .backend(BackendKind::Statevector)
            .seed(42)
            .state_vector()
            .unwrap();
        let rt_err = max_diff(&back, &base_sv);
        assert!(rt_err < 1e-12, "n={n}, k={k} roundtrip error {rt_err:.3e}");
    }
}

#[test]
fn wide_diagonal_and_permutation_unitaries_match_reference() {
    let n = 7;
    let targets = [5, 2, 0, 6, 3]; // 5q non-contiguous
    let k = targets.len();
    let dim = 1usize << k;
    let prep = random_prep_circuit(n, 777);
    let base_sv = simulate(&prep)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();

    // Non-2-body arbitrary 5q diagonal unitary (e.g., 5-body Toffoli phase + random phases).
    let mut rng = ChaCha8Rng::seed_from_u64(888);
    let mut diag_mat = vec![ZERO; dim * dim];
    for i in 0..dim {
        let theta = rng.random::<f64>() * 2.0 * PI;
        diag_mat[i * dim + i] = Complex64::from_polar(1.0, theta);
    }
    let expected_diag = ref_apply_matrix_sv(&base_sv, &targets, &diag_mat);
    let mut c_diag = prep.clone();
    c_diag.add_unitary(diag_mat, &targets).unwrap();
    let got_diag = simulate(&c_diag)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();
    assert!(max_diff(&got_diag, &expected_diag) < 1e-12);

    // Arbitrary 5q permutation with complex phases.
    let mut perm_mat = vec![ZERO; dim * dim];
    for r in 0..dim {
        let c = (r * 7 + 5) % dim;
        let phase = Complex64::from_polar(1.0, (r as f64) * 0.37);
        perm_mat[r * dim + c] = phase;
    }
    let expected_perm = ref_apply_matrix_sv(&base_sv, &targets, &perm_mat);
    let mut c_perm = prep;
    c_perm.add_unitary(perm_mat, &targets).unwrap();
    let got_perm = simulate(&c_perm)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();
    assert!(max_diff(&got_perm, &expected_perm) < 1e-12);
}

#[test]
fn wide_unitary_density_matrix_and_global_phase_cancellation() {
    let n = 6;
    let targets = [4, 1, 5, 0, 2]; // 5q non-contiguous
    let u = random_unitary(5, 314);
    let phase = Complex64::from_polar(1.0, 1.234);
    let u_phased: Vec<Complex64> = u.iter().map(|&v| v * phase).collect();

    let prep = random_prep_circuit(n, 271);

    let mut s_sv = Session::new(n, BackendKind::Statevector, 42).unwrap();
    s_sv.apply_circuit(&prep).unwrap();
    s_sv.apply_unitary(u.clone(), &targets).unwrap();
    let psi = s_sv.state_vector().unwrap();

    let mut s_sv_p = Session::new(n, BackendKind::Statevector, 42).unwrap();
    s_sv_p.apply_circuit(&prep).unwrap();
    s_sv_p.apply_unitary(u_phased.clone(), &targets).unwrap();
    let psi_p = s_sv_p.state_vector().unwrap();
    // Global phase preserved on statevector.
    let scaled_psi: Vec<Complex64> = psi.iter().map(|&v| v * phase).collect();
    assert!(max_diff(&psi_p, &scaled_psi) < 1e-12);

    // Density matrix: U rho U^dagger matches |psi><psi| and cancels global phase.
    let mut s_dm = Session::new(n, BackendKind::DensityMatrix, 42).unwrap();
    s_dm.apply_circuit(&prep).unwrap();
    s_dm.apply_unitary(u_phased, &targets).unwrap();
    let rho = s_dm.density_matrix().unwrap();
    let d = 1usize << n;
    let mut expected_rho = vec![ZERO; d * d];
    for r in 0..d {
        for c in 0..d {
            expected_rho[r * d + c] = psi[r] * psi[c].conj();
        }
    }
    assert!(max_diff(&rho, &expected_rho) < 1e-12);
}

#[test]
fn controlled_and_negative_controlled_unitaries_match_reference() {
    let n = 6;
    let prep = random_prep_circuit(n, 555);
    let u2 = random_unitary(2, 556);
    let controls = [0, 4];
    let control_values = [false, true]; // |0> on q0, |1> on q4
    let targets = [3, 1];

    // Circuit API.
    let mut c = prep.clone();
    c.add_controlled_unitary(u2.clone(), &controls, &control_values, &targets)
        .unwrap();
    let got_circuit = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();

    // Session direct controlled kernel on Statevector and DensityMatrix.
    let mut s_sv = Session::new(n, BackendKind::Statevector, 42).unwrap();
    s_sv.apply_circuit(&prep).unwrap();
    s_sv.apply_controlled_unitary(u2.clone(), &controls, &control_values, &targets)
        .unwrap();
    let got_session = s_sv.state_vector().unwrap();
    assert!(max_diff(&got_circuit, &got_session) < 1e-12);

    let mut s_dm = Session::new(n, BackendKind::DensityMatrix, 42).unwrap();
    s_dm.apply_circuit(&prep).unwrap();
    s_dm.apply_controlled_unitary(u2, &controls, &control_values, &targets)
        .unwrap();
    let rho = s_dm.density_matrix().unwrap();
    let d = 1usize << n;
    for r in 0..d {
        for c_idx in 0..d {
            let want = got_session[r] * got_session[c_idx].conj();
            assert!((rho[r * d + c_idx] - want).norm() < 1e-12);
        }
    }
}

#[test]
fn unitary_validation_rejects_invalid_inputs_and_preserves_state() {
    let mut s = Session::new(4, BackendKind::Statevector, 42).unwrap();
    s.apply_gate(&Gate::H, &[0]).unwrap();
    let before = s.state_vector().unwrap();

    // Non-unitary
    assert!(s.apply_unitary(vec![ONE, ONE, ZERO, ONE], &[0]).is_err());
    // Wrong dimension
    assert!(s.apply_unitary(vec![ONE; 5], &[0]).is_err());
    // Duplicate targets
    assert!(s.apply_unitary(random_unitary(2, 1), &[1, 1]).is_err());
    // Out-of-range target
    assert!(s.apply_unitary(random_unitary(1, 2), &[4]).is_err());
    // Non-finite
    assert!(
        s.apply_unitary(vec![Complex64::new(f64::NAN, 0.0); 4], &[0])
            .is_err()
    );
    // Above MAX_UNITARY_QUBITS
    assert!(Gate::unitary(Vec::new(), MAX_UNITARY_QUBITS + 1).is_err());

    assert_eq!(s.state_vector().unwrap(), before);
}

// ============================================================================
// 2. Arbitrary-Width Kraus Channel Tests
// ============================================================================

#[test]
fn kraus_3q_and_4q_density_matrix_match_reference() {
    for &(n, ref targets, num_ops, seed) in &[
        (5usize, vec![3, 1, 4], 4usize, 201u64), // 3q non-contiguous
        (5, vec![4, 2, 0], 2, 202),              // 3q reversed stride
        (5, vec![4, 1, 3, 0], 4, 203),           // 4q non-contiguous
        (4, vec![3, 2, 1, 0], 4, 204),           // 4q full register
    ] {
        let k = targets.len();
        let kraus = random_cptp_kraus(k, num_ops, seed);
        let channel = NoiseChannel::kraus(kraus.clone(), k).unwrap();
        let prep = random_prep_circuit(n, seed + 500);

        let mut s = Session::new(n, BackendKind::DensityMatrix, 42).unwrap();
        s.apply_circuit(&prep).unwrap();
        let rho_before = s.density_matrix().unwrap();
        let expected = ref_apply_kraus_dm(&rho_before, n, targets, &kraus);

        s.apply_channel(&channel, targets).unwrap();
        let got = s.density_matrix().unwrap();
        let err = max_diff(&got, &expected);
        assert!(
            err < 1e-12,
            "n={n} k={k} targets={targets:?}: err={err:.3e}"
        );

        // Verify trace preservation, Hermiticity, and non-negative diagonal.
        let d = 1usize << n;
        let trace: Complex64 = (0..d).map(|i| got[i * d + i]).sum();
        assert!((trace.re - 1.0).abs() < 1e-12 && trace.im.abs() < 1e-12);
        for r in 0..d {
            assert!(got[r * d + r].re >= -1e-12);
            for c in r + 1..d {
                assert!((got[r * d + c] - got[c * d + r].conj()).norm() < 1e-12);
            }
        }
    }
}

#[test]
fn kraus_diagonal_3q_and_1q_2q_lowering_agree() {
    // 3-qubit diagonal dephasing channel.
    let p = 0.25f64;
    let dim = 8;
    let mut k0 = vec![ZERO; dim * dim];
    let mut k1 = vec![ZERO; dim * dim];
    for i in 0..dim {
        k0[i * dim + i] = Complex64::new((1.0 - p).sqrt(), 0.0);
        let sign = if i.count_ones() % 2 == 0 { 1.0 } else { -1.0 };
        k1[i * dim + i] = Complex64::new(p.sqrt() * sign, 0.0);
    }
    let ch3 = NoiseChannel::kraus(vec![k0.clone(), k1.clone()], 3).unwrap();
    let prep = random_prep_circuit(4, 303);
    let mut s = Session::new(4, BackendKind::DensityMatrix, 42).unwrap();
    s.apply_circuit(&prep).unwrap();
    let rho0 = s.density_matrix().unwrap();
    let expected = ref_apply_kraus_dm(&rho0, 4, &[3, 0, 2], &[k0, k1]);
    s.apply_channel(&ch3, &[3, 0, 2]).unwrap();
    assert!(max_diff(&s.density_matrix().unwrap(), &expected) < 1e-12);

    // 1q and 2q NoiseChannel::kraus lower to Custom / Kraus2q and agree with DM.
    let k1q = random_cptp_kraus(1, 2, 304);
    let ch1 = NoiseChannel::kraus(k1q, 1).unwrap();
    assert!(matches!(ch1, NoiseChannel::Custom { .. }));
    let k2q = random_cptp_kraus(2, 4, 305);
    let ch2 = NoiseChannel::kraus(k2q, 2).unwrap();
    assert!(matches!(ch2, NoiseChannel::Kraus2q { .. }));

    // Also works through NoiseModel + simulate(DensityMatrix).
    let mut noise = NoiseModel {
        after_gate: vec![Vec::new(); prep.instructions.len()],
        readout: Vec::new(),
    };
    noise.after_gate[0].push(NoiseEvent {
        channel: ch3,
        qubits: smallvec::smallvec![0, 2, 3],
    });
    let res = simulate(&prep)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap();
    let sum_p: f64 = res.probabilities.expect("probs").iter().sum();
    assert!((sum_p - 1.0).abs() < 1e-12);
}

#[test]
fn kraus_3q_trajectory_converges_to_exact_density_matrix() {
    let n = 4;
    let targets = [3, 1, 0];
    let kraus = random_cptp_kraus(3, 4, 404);
    let channel = NoiseChannel::kraus(kraus, 3).unwrap();
    let prep = random_prep_circuit(n, 405);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::new(0, PauliAxis::Z)]),
        (
            0.5,
            vec![
                PauliTerm::new(1, PauliAxis::X),
                PauliTerm::new(3, PauliAxis::Z),
            ],
        ),
    ])
    .unwrap();

    let mut dm = Session::new(n, BackendKind::DensityMatrix, 42).unwrap();
    dm.apply_circuit(&prep).unwrap();
    dm.apply_channel(&channel, &targets).unwrap();
    let exact = dm.expectation(&obs).unwrap();

    let mut sv = Session::new(n, BackendKind::Statevector, 12345).unwrap();
    sv.apply_circuit(&prep).unwrap();
    let cp = sv.checkpoint().unwrap();

    let num_shots = 4000usize;
    let mut sum = 0.0;
    for _ in 0..num_shots {
        sv.restore_with_rng(&cp, false).unwrap();
        sv.apply_channel_trajectory(&channel, &targets).unwrap();
        sum += sv.expectation(&obs).unwrap();
    }
    let mean = sum / num_shots as f64;
    // Standard error <= 1.5 / sqrt(4000) ~ 0.024; 5-sigma bound ~ 0.12.
    assert!(
        (mean - exact).abs() < 0.08,
        "trajectory mean {mean:.4} vs exact {exact:.4}"
    );
}

#[test]
fn kraus_validation_rejects_invalid_channels() {
    assert!(NoiseChannel::kraus(vec![], 3).is_err());
    assert!(NoiseChannel::kraus(vec![vec![ONE; 64]], 3).is_err()); // not CPTP
    assert!(NoiseChannel::kraus(vec![vec![ONE; 16]], 3).is_err()); // wrong length
    assert!(NoiseChannel::kraus(vec![vec![Complex64::new(f64::INFINITY, 0.0); 4]], 1).is_err());
}

// ============================================================================
// 3. Native Projection, Measurement, and Reset Tests
// ============================================================================

#[test]
fn projection_bell_ghz_impossible_and_unnormalized_guards() {
    for backend in [
        BackendKind::Statevector,
        BackendKind::DensityMatrix,
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 16 },
    ] {
        let mut s = Session::new(3, backend.clone(), 42).unwrap();
        let ghz = CircuitBuilder::new(3).h(0).cx(0, 1).cx(1, 2).build();
        s.apply_circuit(&ghz).unwrap();

        let p = s.project(0, true, true).unwrap();
        assert!((p - 0.5).abs() < 1e-12, "backend={backend:?} p={p}");

        // Now qubits 1 and 2 must deterministically be |1>.
        let before_probs = s.probabilities().unwrap();
        assert!((before_probs[0b111] - 1.0).abs() < 1e-12);

        // Impossible postselection onto |0> must error and preserve state.
        assert!(s.project(1, false, true).is_err());
        assert_eq!(s.probabilities().unwrap(), before_probs);

        // Deterministic postselection onto |1> succeeds with probability 1.0.
        let p2 = s.project(2, true, true).unwrap();
        assert!((p2 - 1.0).abs() < 1e-12);
    }

    // Unnormalized projection guard on Statevector and DensityMatrix.
    for backend in [BackendKind::Statevector, BackendKind::DensityMatrix] {
        let mut s = Session::new(2, backend, 42).unwrap();
        s.apply_gate(&Gate::H, &[0]).unwrap();
        s.apply_gate(&Gate::Cx, &[0, 1]).unwrap();
        let p = s.project(0, true, false).unwrap();
        assert!((p - 0.5).abs() < 1e-12);
        assert!(!s.is_normalized());

        // Probability-dependent operations reject unnormalized states.
        assert!(s.probabilities().is_err());
        assert!(s.measure(1).is_err());
        assert!(s.sample(10).is_err());
        assert!(s.project(1, true, true).is_err());

        // normalize() returns squared norm / trace (~0.5) and re-enables queries.
        let norm_before = s.normalize().unwrap();
        assert!((norm_before - 0.5).abs() < 1e-12);
        assert!(s.is_normalized());
        assert!((s.probabilities().unwrap()[0b11] - 1.0).abs() < 1e-12);
    }
}

#[test]
fn entangled_reset_exact_dm_vs_sampled_statevector_and_teleportation() {
    // Exact DM reset on qubit 0 of Bell state (|00> + |11>)/sqrt(2) gives
    // |0><0| (x) I/2: populations 0.5 on |00> and 0.5 on |10> (q1=1, q0=0).
    let bell = CircuitBuilder::new(2).h(0).cx(0, 1).build();
    let mut dm = Session::new(2, BackendKind::DensityMatrix, 42).unwrap();
    dm.apply_circuit(&bell).unwrap();
    dm.reset(0).unwrap();
    let probs = dm.probabilities().unwrap();
    assert!((probs[0b00] - 0.5).abs() < 1e-12);
    assert!((probs[0b10] - 0.5).abs() < 1e-12);
    assert!(probs[0b01].abs() < 1e-12 && probs[0b11].abs() < 1e-12);
    // Reset idempotence.
    let rho1 = dm.density_matrix().unwrap();
    dm.reset(0).unwrap();
    assert!(max_diff(&dm.density_matrix().unwrap(), &rho1) < 1e-12);

    // Pure-state trajectory reset produces pure |00> or |10> (~50/50 across shots).
    let mut sv = Session::new(2, BackendKind::Statevector, 7).unwrap();
    sv.apply_circuit(&bell).unwrap();
    let cp = sv.checkpoint().unwrap();
    let mut count_q1_one = 0usize;
    for _ in 0..400 {
        sv.restore_with_rng(&cp, false).unwrap();
        sv.reset(0).unwrap();
        let p = sv.probabilities().unwrap();
        // Always pure and q0 == 0.
        assert!(p[0b01] < 1e-12 && p[0b11] < 1e-12);
        if p[0b10] > 0.99 {
            count_q1_one += 1;
        } else {
            assert!(p[0b00] > 0.99);
        }
    }
    assert!(
        (150..=250).contains(&count_q1_one),
        "got {count_q1_one}/400"
    );

    // Quantum teleportation of arbitrary state |psi> = Rz(0.9) Ry(1.1) |0> from q0 to q2.
    let mut target_prep = Session::new(1, BackendKind::Statevector, 1).unwrap();
    target_prep.apply_gate(&Gate::Ry(1.1), &[0]).unwrap();
    target_prep.apply_gate(&Gate::Rz(0.9), &[0]).unwrap();
    let target_sv = target_prep.state_vector().unwrap();

    for seed in 0..20u64 {
        let mut s = Session::new(3, BackendKind::Statevector, seed).unwrap();
        s.apply_gate(&Gate::Ry(1.1), &[0]).unwrap();
        s.apply_gate(&Gate::Rz(0.9), &[0]).unwrap();
        s.apply_gate(&Gate::H, &[1]).unwrap();
        s.apply_gate(&Gate::Cx, &[1, 2]).unwrap();
        s.apply_gate(&Gate::Cx, &[0, 1]).unwrap();
        s.apply_gate(&Gate::H, &[0]).unwrap();

        let m0 = s.measure(0).unwrap();
        let m1 = s.measure(1).unwrap();
        if m1 {
            s.apply_gate(&Gate::X, &[2]).unwrap();
        }
        if m0 {
            s.apply_gate(&Gate::Z, &[2]).unwrap();
        }
        s.reset(0).unwrap();
        s.reset(1).unwrap();

        let full = s.state_vector().unwrap();
        // q0=0, q1=0 -> amplitudes live at indices 0 (q2=0) and 4 (q2=1).
        let overlap = (full[0].conj() * target_sv[0] + full[4].conj() * target_sv[1]).norm();
        assert!(
            (overlap - 1.0).abs() < 1e-12,
            "teleportation fidelity {overlap} on seed {seed}"
        );
    }
}

// ============================================================================
// 4. Persistent Session & Auto-Migration Tests
// ============================================================================

#[test]
fn segmented_session_matches_monolithic_and_preserves_classical_control() {
    let n = 6;
    let mut monolithic = Circuit::new(n, 2);
    let mut segments = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(9001);
    for _ in 0..120 {
        let mut seg = Circuit::new(n, 0);
        let q0 = rng.random_range(0..n);
        let q1 = (q0 + 1 + rng.random_range(0..n - 1)) % n;
        let theta = rng.random::<f64>() * PI;
        seg.add_gate(Gate::Ry(theta), &[q0]);
        seg.add_gate(Gate::Cx, &[q0, q1]);
        monolithic.add_gate(Gate::Ry(theta), &[q0]);
        monolithic.add_gate(Gate::Cx, &[q0, q1]);
        segments.push(seg);
    }

    let expected = simulate(&monolithic)
        .backend(BackendKind::Statevector)
        .seed(42)
        .state_vector()
        .unwrap();

    let mut session = Session::new(n, BackendKind::Statevector, 42).unwrap();
    for seg in &segments {
        session.apply_circuit(seg).unwrap();
    }
    let got = session.state_vector().unwrap();
    assert!(max_diff(&got, &expected) < 1e-12);

    // Non-destructive sampling preserves exact statevector.
    let counts = session.sample_counts(200).unwrap();
    assert_eq!(counts.values().sum::<usize>(), 200);
    assert_eq!(session.state_vector().unwrap(), got);

    // Classical register persists across separate circuit submissions.
    let mut dyn_s = Session::new(2, BackendKind::Auto, 42).unwrap();
    let c1 = CircuitBuilder::new_with_classical(2, 1)
        .x(0)
        .measure(0, 0)
        .build();
    let mut c2 = CircuitBuilder::new_with_classical(2, 1);
    c2.conditional(ClassicalCondition::BitIsOne(0), Gate::X, &[1]);
    dyn_s.apply_circuit(&c1).unwrap();
    dyn_s.apply_circuit(&c2.build()).unwrap();
    assert_eq!(dyn_s.classical_results(), &[true]);
    assert!((dyn_s.probabilities().unwrap()[0b11] - 1.0).abs() < 1e-12);
}

#[test]
fn auto_session_migrates_safely_and_guards_1000_qubits() {
    // 1000-qubit Auto session: ProductState -> Stabilizer -> rejects non-Clifford safely.
    let mut big = Session::new(1000, BackendKind::Auto, 42).unwrap();
    assert_eq!(big.backend(), ResolvedBackend::ProductState);
    assert!(big.memory_usage() < 100_000);

    let clifford = CircuitBuilder::new(1000).h(0).cx(0, 1).cx(1, 999).build();
    big.apply_circuit(&clifford).unwrap();
    assert_eq!(big.backend(), ResolvedBackend::Stabilizer);

    let non_clifford = CircuitBuilder::new(1000).t(0).build();
    let err = big.apply_circuit(&non_clifford).unwrap_err();
    assert!(
        matches!(err, PrismError::ResourceLimit(_)),
        "expected ResourceLimit, got {err:?}"
    );
    // Stabilizer state preserved after failed migration.
    assert_eq!(big.backend(), ResolvedBackend::Stabilizer);
    let p = big.project(0, true, true).unwrap();
    assert!((p - 0.5).abs() < 1e-12);
    assert!(big.measure(999).unwrap());

    // Small Auto session migrates through Product -> Stabilizer -> Statevector -> DensityMatrix.
    let mut small = Session::new(3, BackendKind::Auto, 42).unwrap();
    assert_eq!(small.backend(), ResolvedBackend::ProductState);
    small.apply_gate(&Gate::H, &[0]).unwrap();
    assert_eq!(small.backend(), ResolvedBackend::ProductState);
    small.apply_gate(&Gate::Cx, &[0, 1]).unwrap();
    assert_eq!(small.backend(), ResolvedBackend::Stabilizer);
    small.apply_gate(&Gate::T, &[0]).unwrap();
    assert_eq!(small.backend(), ResolvedBackend::Statevector);
    small
        .apply_channel(&NoiseChannel::Depolarizing { p: 0.1 }, &[0])
        .unwrap();
    assert_eq!(small.backend(), ResolvedBackend::DensityMatrix);

    // Explicit Statevector session declines exact apply_channel (no silent stochastic fallback).
    let mut explicit_sv = Session::new(2, BackendKind::Statevector, 42).unwrap();
    let err = explicit_sv
        .apply_channel(&NoiseChannel::Depolarizing { p: 0.1 }, &[0])
        .unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));
}

// ============================================================================
// 5. Checkpointing, Restoration, and Branching Tests
// ============================================================================

#[test]
fn sparse_checkpoint_memory_counts_only_the_saved_entries() {
    let n = 40;
    let mut session = Session::new(n, BackendKind::Sparse, 42).unwrap();
    for q in 0..8 {
        session.apply_gate(&Gate::H, &[q]).unwrap();
    }
    session.apply_gate(&Gate::Cx, &[0, 20]).unwrap();
    for q in 0..4 {
        session.project(q, true, true).unwrap();
    }
    let saved = 16 * std::mem::size_of::<(u64, Complex64)>();
    assert_eq!(session.checkpoint().unwrap().memory_usage(), saved);

    let x = PauliObservable::from_terms([(1.0, vec![PauliTerm::x(5)])]).unwrap();
    assert!((session.expectation(&x).unwrap() - 1.0).abs() < 1e-12);
    assert!(session.memory_usage() > saved);
    assert_eq!(session.checkpoint().unwrap().memory_usage(), saved);
}

#[test]
fn checkpoint_immutability_replay_branching_and_survival_after_drop() {
    let n = 6;
    let prefix = random_prep_circuit(n, 601);
    let suffix_a = random_prep_circuit(n, 602);
    let suffix_b = random_prep_circuit(n, 603);

    let mut session = Session::new(n, BackendKind::Statevector, 42).unwrap();
    session.apply_circuit(&prefix).unwrap();
    let prefix_sv = session.state_vector().unwrap();
    let cp = session.checkpoint().unwrap();
    assert_eq!(cp.num_qubits(), n);
    assert_eq!(cp.backend(), ResolvedBackend::Statevector);
    assert_eq!(
        cp.memory_usage(),
        (1usize << n) * std::mem::size_of::<Complex64>()
    );

    // Repeated restoration produces identical results.
    session.apply_circuit(&suffix_a).unwrap();
    let run_a1 = session.state_vector().unwrap();
    session.restore(&cp).unwrap();
    assert_eq!(session.state_vector().unwrap(), prefix_sv);
    session.apply_circuit(&suffix_b).unwrap();
    let run_b = session.state_vector().unwrap();
    session.restore(&cp).unwrap();
    session.apply_circuit(&suffix_a).unwrap();
    assert_eq!(session.state_vector().unwrap(), run_a1);
    assert!(max_diff(&run_a1, &run_b) > 1e-3);

    // Deterministic RNG replay via restore(&cp) vs independent streams via restore_with_rng(false).
    session.restore(&cp).unwrap();
    let s1 = session.sample(200).unwrap();
    session.restore(&cp).unwrap();
    let s2 = session.sample(200).unwrap();
    assert_eq!(s1, s2);

    session.restore_with_rng(&cp, false).unwrap();
    let s3 = session.sample(200).unwrap();
    assert_ne!(s1, s3);

    // Fork creates independent branches with independent seeds.
    session.restore(&cp).unwrap();
    let mut branch_a = session.fork(Some(10)).unwrap();
    let mut branch_b = session.fork(Some(20)).unwrap();
    branch_a.apply_circuit(&suffix_a).unwrap();
    branch_b.apply_circuit(&suffix_b).unwrap();
    assert_eq!(branch_a.state_vector().unwrap(), run_a1);
    assert_eq!(branch_b.state_vector().unwrap(), run_b);
    assert_eq!(session.state_vector().unwrap(), prefix_sv);

    // Checkpoint survives dropping the original session.
    drop(session);
    let mut revived = Session::from_checkpoint(&cp, None).unwrap();
    assert_eq!(revived.state_vector().unwrap(), prefix_sv);
    revived.apply_circuit(&suffix_a).unwrap();
    assert_eq!(revived.state_vector().unwrap(), run_a1);
}

#[test]
fn measurement_branching_weighted_expectation_matches_exact() {
    let n = 5;
    let prefix = random_prep_circuit(n, 701);
    let branch_zero = random_prep_circuit(n, 702);
    let branch_one = random_prep_circuit(n, 703);
    let obs = PauliObservable::from_terms([
        (
            1.0,
            vec![
                PauliTerm::new(0, PauliAxis::Z),
                PauliTerm::new(4, PauliAxis::Z),
            ],
        ),
        (-0.4, vec![PauliTerm::new(2, PauliAxis::X)]),
    ])
    .unwrap();

    let mut s = Session::new(n, BackendKind::Statevector, 42).unwrap();
    s.apply_circuit(&prefix).unwrap();
    let cp = s.checkpoint().unwrap();

    s.restore(&cp).unwrap();
    let p0 = s.project(2, false, true).unwrap();
    s.apply_circuit(&branch_zero).unwrap();
    let e0 = s.expectation(&obs).unwrap();

    s.restore(&cp).unwrap();
    let p1 = s.project(2, true, true).unwrap();
    s.apply_circuit(&branch_one).unwrap();
    let e1 = s.expectation(&obs).unwrap();

    assert!((p0 + p1 - 1.0).abs() < 1e-12);
    let weighted = p0 * e0 + p1 * e1;

    // Cross-check against exact density-matrix evolution of the two projected branches.
    let mut dm = Session::new(n, BackendKind::DensityMatrix, 42).unwrap();
    dm.apply_circuit(&prefix).unwrap();
    let dm_cp = dm.checkpoint().unwrap();
    let p0_dm = dm.project(2, false, true).unwrap();
    dm.apply_circuit(&branch_zero).unwrap();
    let e0_dm = dm.expectation(&obs).unwrap();
    dm.restore(&dm_cp).unwrap();
    let p1_dm = dm.project(2, true, true).unwrap();
    dm.apply_circuit(&branch_one).unwrap();
    let e1_dm = dm.expectation(&obs).unwrap();

    let weighted_dm = p0_dm * e0_dm + p1_dm * e1_dm;
    assert!((weighted - weighted_dm).abs() < 1e-12);
}

#[test]
fn checkpoint_preserves_native_representation_and_rejects_mismatches() {
    // 100-qubit Stabilizer checkpoint stays Stabilizer (never materializes 2^100).
    let mut stab = Session::new(100, BackendKind::Stabilizer, 42).unwrap();
    let c = CircuitBuilder::new(100).h(0).cx(0, 50).cx(50, 99).build();
    stab.apply_circuit(&c).unwrap();
    let cp = stab.checkpoint().unwrap();
    assert_eq!(cp.backend(), ResolvedBackend::Stabilizer);
    assert!(cp.memory_usage() < 1_000_000);

    // Mismatched width restoration fails without corrupting session.
    let mut other = Session::new(4, BackendKind::Statevector, 42).unwrap();
    other.apply_gate(&Gate::H, &[0]).unwrap();
    let before = other.state_vector().unwrap();
    assert!(other.restore(&cp).is_err());
    assert_eq!(other.state_vector().unwrap(), before);

    // Resource limit enforcement on dense session creation.
    let tight = Limits::new().max_statevector_qubits(4);
    let err = Session::with_limits(5, BackendKind::Statevector, 42, &tight);
    assert!(matches!(err, Err(PrismError::ResourceLimit(_))));

    // Direct StatevectorBackend / DensityMatrixBackend native methods also work standalone.
    let mut sv_raw = StatevectorBackend::new(42);
    prism_q::backend::Backend::init(&mut sv_raw, 2, 0).unwrap();
    prism_q::backend::Backend::apply(
        &mut sv_raw,
        &prism_q::Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        },
    )
    .unwrap();
    assert!((sv_raw.project_qubit(0, true, true).unwrap() - 0.5).abs() < 1e-12);
    assert!(sv_raw.measure_qubit(0).unwrap());
    sv_raw.reset_qubit(0).unwrap();
    assert!(!sv_raw.measure_qubit(0).unwrap());

    let mut dm_raw = DensityMatrixBackend::new(42);
    prism_q::backend::Backend::init(&mut dm_raw, 2, 0).unwrap();
    assert!((dm_raw.project_qubit(0, false, true).unwrap() - 1.0).abs() < 1e-12);
    dm_raw.reset_qubit(0).unwrap();
}

#[test]
fn wide_batched_k3_k4_unitary_matches_roundtrip_and_layouts() {
    // Exercise batched faer GEMM paths at k=4 (n=14) and k=3 (n=16) across
    // contiguous bottom, low-free runs, and scattered layouts.
    for &(n, k, ref layouts) in &[
        (
            14usize,
            4usize,
            [vec![3, 2, 1, 0], vec![5, 3, 2, 1], vec![0, 4, 9, 13]],
        ),
        (
            16usize,
            3usize,
            [vec![2, 1, 0], vec![7, 4, 2], vec![0, 7, 15]],
        ),
    ] {
        let u = random_unitary(k, 700 + (n * 10 + k) as u64);
        let u_dag = adjoint_matrix(&u, 1 << k);
        let g = Gate::unitary(u, k).unwrap();
        let g_dag = Gate::unitary(u_dag, k).unwrap();

        let mut s = Session::new(n, BackendKind::Statevector, 42).unwrap();
        let mut b = CircuitBuilder::new(n);
        for q in 0..n {
            b.ry(0.2 + 0.05 * q as f64, q);
        }
        for q in 0..n - 1 {
            b.cx(q, q + 1);
        }
        s.apply_circuit(&b.build()).unwrap();
        let orig = s.state_vector().unwrap();

        for targets in layouts {
            s.apply_gate(&g, targets).unwrap();
            s.apply_gate(&g_dag, targets).unwrap();
            let after = s.state_vector().unwrap();
            let err = max_diff(&after, &orig);
            assert!(
                err < 1e-12,
                "k={k} n={n} layout={targets:?} roundtrip err={err}"
            );
        }
    }
}

#[test]
fn deferred_and_fused_restore_matches_eager_at_15_qubits() {
    let n = 15usize;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.25 + 0.03 * q as f64, q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    let prefix = b.build();

    let mut s = Session::new(n, BackendKind::Statevector, 42).unwrap();
    s.apply_circuit(&prefix).unwrap();
    let cp = s.checkpoint().unwrap();
    let expected_sv = s.state_vector().unwrap();
    let mut obs = PauliObservable::new();
    obs.add_term(
        0.7,
        vec![
            PauliTerm::new(0, PauliAxis::Z),
            PauliTerm::new(14, PauliAxis::Z),
        ],
    )
    .unwrap();
    obs.add_term(-0.3, vec![PauliTerm::new(7, PauliAxis::X)])
        .unwrap();
    let expected_exp = s.expectation(&obs).unwrap();
    let expected_probs = s.probabilities().unwrap();

    // Mutate session away from checkpoint, then restore (deferred at n >= 14).
    s.apply_gate(&Gate::X, &[0]).unwrap();
    s.restore(&cp).unwrap();

    // Zero-copy read paths must match exact checkpoint state.
    assert!((s.expectation(&obs).unwrap() - expected_exp).abs() < 1e-12);
    let probs_ro = s.probabilities().unwrap();
    let p_err = probs_ro
        .iter()
        .zip(&expected_probs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(p_err < 1e-13);
    assert!(max_diff(&s.state_vector().unwrap(), &expected_sv) < 1e-13);

    // Zero-copy sampling replays deterministically.
    let draw_a = s.sample(64).unwrap();
    s.restore(&cp).unwrap();
    let draw_b = s.sample(64).unwrap();
    assert_eq!(draw_a, draw_b);

    // Re-checkpointing and forking while pending_restore is active.
    s.restore(&cp).unwrap();
    let cp2 = s.checkpoint().unwrap();
    let mut forked = s.fork(Some(99)).unwrap();
    assert!(max_diff(&forked.state_vector().unwrap(), &expected_sv) < 1e-13);
    let mut from_cp2 = Session::from_checkpoint(&cp2, None).unwrap();
    assert!(max_diff(&from_cp2.state_vector().unwrap(), &expected_sv) < 1e-13);

    // Fused restore + single-qubit gate (both low target and high target).
    for target in [0usize, 7, 14] {
        let mut ref_s = Session::from_checkpoint(&cp, None).unwrap();
        ref_s.apply_gate(&Gate::Ry(0.61), &[target]).unwrap();
        let ref_sv = ref_s.state_vector().unwrap();

        s.restore(&cp).unwrap();
        s.apply_gate(&Gate::Ry(0.61), &[target]).unwrap();
        assert!(
            max_diff(&s.state_vector().unwrap(), &ref_sv) < 1e-12,
            "fused apply_gate target={target}"
        );
    }

    // Fused restore + circuit starting with a 1q gate followed by entangling gates.
    let suffix = CircuitBuilder::new(n)
        .ry(0.42, 0)
        .cx(0, 1)
        .rz(-0.33, 14)
        .build();
    let mut ref_s = Session::from_checkpoint(&cp, None).unwrap();
    ref_s.apply_circuit(&suffix).unwrap();
    let ref_sv = ref_s.state_vector().unwrap();

    s.restore(&cp).unwrap();
    s.apply_circuit(&suffix).unwrap();
    assert!(max_diff(&s.state_vector().unwrap(), &ref_sv) < 1e-12);

    // Non-1q first op (CX) materializes cleanly.
    let mut ref_cx = Session::from_checkpoint(&cp, None).unwrap();
    ref_cx.apply_gate(&Gate::Cx, &[0, 14]).unwrap();
    s.restore(&cp).unwrap();
    s.apply_gate(&Gate::Cx, &[0, 14]).unwrap();
    assert!(max_diff(&s.state_vector().unwrap(), &ref_cx.state_vector().unwrap()) < 1e-12);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_session_and_device_resident_checkpoints_match_cpu() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };

    // 1. StatevectorGpu session: gates, 3q unitary, project (norm & unnorm), normalize,
    //    measure, reset, D2D checkpoint/restore/fork/from_checkpoint.
    let n = 6usize;
    let prefix = CircuitBuilder::new(n)
        .h(0)
        .ry(0.45, 1)
        .cx(0, 1)
        .cx(1, 2)
        .rz(0.7, 3)
        .cx(2, 5)
        .build();
    let u3 = random_unitary(3, 555);
    let mut obs = PauliObservable::new();
    obs.add_term(
        1.0,
        vec![
            PauliTerm::new(0, PauliAxis::Z),
            PauliTerm::new(5, PauliAxis::Z),
        ],
    )
    .unwrap();
    obs.add_term(0.5, vec![PauliTerm::new(2, PauliAxis::X)])
        .unwrap();

    let mut cpu = Session::new(n, BackendKind::Statevector, 42).unwrap();
    let mut gpu = Session::new(
        n,
        BackendKind::StatevectorGpu {
            context: ctx.clone(),
        },
        42,
    )
    .unwrap();
    assert_eq!(gpu.memory_usage(), (1usize << n) * 16);

    cpu.apply_circuit(&prefix).unwrap();
    gpu.apply_circuit(&prefix).unwrap();
    cpu.apply_unitary(u3.clone(), &[0, 3, 5]).unwrap();
    gpu.apply_unitary(u3, &[0, 3, 5]).unwrap();
    assert!(max_diff(&gpu.state_vector().unwrap(), &cpu.state_vector().unwrap()) < 1e-11);
    assert!((gpu.expectation(&obs).unwrap() - cpu.expectation(&obs).unwrap()).abs() < 1e-11);

    // Device-resident checkpoint & D2D restore/fork.
    let cpu_cp = cpu.checkpoint().unwrap();
    let gpu_cp = gpu.checkpoint().unwrap();
    assert_eq!(gpu_cp.memory_usage(), (1usize << n) * 16);
    // Cross-placement restore into explicit GPU session is rejected safely.
    assert!(gpu.restore(&cpu_cp).is_err());

    let p_cpu = cpu.project(0, true, false).unwrap();
    let p_gpu = gpu.project(0, true, false).unwrap();
    assert!((p_gpu - p_cpu).abs() < 1e-12);
    assert!(!gpu.is_normalized());
    let norm_cpu = cpu.normalize().unwrap();
    let norm_gpu = gpu.normalize().unwrap();
    assert!((norm_gpu - norm_cpu).abs() < 1e-12);
    assert!(max_diff(&gpu.state_vector().unwrap(), &cpu.state_vector().unwrap()) < 1e-11);

    // Restore on device and verify fork + from_checkpoint match CPU.
    cpu.restore(&cpu_cp).unwrap();
    gpu.restore(&gpu_cp).unwrap();
    assert!(max_diff(&gpu.state_vector().unwrap(), &cpu.state_vector().unwrap()) < 1e-11);

    let mut gpu_fork = gpu.fork(Some(123)).unwrap();
    gpu_fork.apply_gate(&Gate::Ry(0.8), &[4]).unwrap();
    let mut cpu_fork = cpu.fork(Some(123)).unwrap();
    cpu_fork.apply_gate(&Gate::Ry(0.8), &[4]).unwrap();
    assert!(
        max_diff(
            &gpu_fork.state_vector().unwrap(),
            &cpu_fork.state_vector().unwrap()
        ) < 1e-11
    );

    let mut gpu_from_cp = Session::from_checkpoint(&gpu_cp, None).unwrap();
    assert!(
        max_diff(
            &gpu_from_cp.state_vector().unwrap(),
            &cpu.state_vector().unwrap()
        ) < 1e-11
    );
    let _bit = gpu_from_cp.measure(1).unwrap();
    gpu_from_cp.reset(1).unwrap();
    assert!((gpu_from_cp.project(1, false, true).unwrap() - 1.0).abs() < 1e-11);

    // 2. DensityMatrixGpu session: circuits, 1q/2q channels, project, normalize, reset,
    //    D2D checkpoint/restore/fork.
    let dn = 4usize;
    let dm_circuit = CircuitBuilder::new(dn)
        .h(0)
        .cx(0, 1)
        .ry(0.5, 2)
        .cx(2, 3)
        .build();
    let ch1 = NoiseChannel::AmplitudeDamping { gamma: 0.25 };
    let ch2 = NoiseChannel::TwoQubitDepolarizing { p: 0.15 };

    let mut dm_cpu = Session::new(dn, BackendKind::DensityMatrix, 42).unwrap();
    let mut dm_gpu = Session::new(dn, BackendKind::DensityMatrixGpu { context: ctx }, 42).unwrap();
    dm_cpu.apply_circuit(&dm_circuit).unwrap();
    dm_gpu.apply_circuit(&dm_circuit).unwrap();
    dm_cpu.apply_channel(&ch1, &[0]).unwrap();
    dm_gpu.apply_channel(&ch1, &[0]).unwrap();
    dm_cpu.apply_channel(&ch2, &[1, 2]).unwrap();
    dm_gpu.apply_channel(&ch2, &[1, 2]).unwrap();
    assert!(
        max_diff(
            &dm_gpu.density_matrix().unwrap(),
            &dm_cpu.density_matrix().unwrap()
        ) < 1e-11
    );

    let dm_cp = dm_gpu.checkpoint().unwrap();
    let dm_cpu_cp = dm_cpu.checkpoint().unwrap();

    let dp_cpu = dm_cpu.project(0, false, false).unwrap();
    let dp_gpu = dm_gpu.project(0, false, false).unwrap();
    assert!((dp_gpu - dp_cpu).abs() < 1e-12);
    let tr_cpu = dm_cpu.normalize().unwrap();
    let tr_gpu = dm_gpu.normalize().unwrap();
    assert!((tr_gpu - tr_cpu).abs() < 1e-12);
    assert!(
        max_diff(
            &dm_gpu.density_matrix().unwrap(),
            &dm_cpu.density_matrix().unwrap()
        ) < 1e-11
    );

    dm_cpu.restore(&dm_cpu_cp).unwrap();
    dm_gpu.restore(&dm_cp).unwrap();
    dm_cpu.reset(0).unwrap();
    dm_gpu.reset(0).unwrap();
    assert!(
        max_diff(
            &dm_gpu.density_matrix().unwrap(),
            &dm_cpu.density_matrix().unwrap()
        ) < 1e-11
    );

    let mut dm_fork = dm_gpu.fork(Some(7)).unwrap();
    assert!(
        max_diff(
            &dm_fork.density_matrix().unwrap(),
            &dm_cpu.density_matrix().unwrap()
        ) < 1e-11
    );
}

#[test]
#[should_panic(expected = "must be finite")]
fn circuit_add_gate_rejects_nan_angle() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Ry(f64::NAN), &[0]);
}

#[test]
#[should_panic(expected = "must be finite")]
fn circuit_add_pauli_rotation_rejects_inf_angle() {
    let mut c = Circuit::new(2, 0);
    c.add_pauli_rotation(
        f64::INFINITY,
        &[
            PauliTerm::new(0, PauliAxis::X),
            PauliTerm::new(1, PauliAxis::Z),
        ],
    );
}

#[test]
#[should_panic(expected = "not unitary")]
fn gate_cu_rejects_non_unitary_matrix() {
    let non_unitary = [[Complex64::new(2.0, 0.0), ZERO], [ZERO, ONE]];
    let _ = Gate::cu(non_unitary);
}

#[test]
#[should_panic(expected = "not unitary")]
fn gate_mcu_rejects_non_unitary_matrix() {
    let non_unitary = [[Complex64::new(0.5, 0.0), ZERO], [ZERO, ONE]];
    let _ = Gate::mcu(non_unitary, 2);
}

#[test]
#[should_panic(expected = "not finite")]
fn gate_cu_rejects_nan_matrix_entry() {
    let bad = [[Complex64::new(f64::NAN, 0.0), ZERO], [ZERO, ONE]];
    let _ = Gate::cu(bad);
}

#[test]
fn session_and_simulate_reject_non_finite_angles_cleanly() {
    let mut session = Session::new(2, BackendKind::Statevector, 42).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = session.apply_gate(&Gate::Rx(bad), &[0]).unwrap_err();
        assert!(matches!(err, PrismError::InvalidParameter { .. }));
    }

    // Even when a caller bypasses Circuit::add_gate and pushes directly onto
    // circuit.instructions, simulate() and Session::apply_circuit reject non-finite
    // angles cleanly instead of corrupting sampling or panicking in MPS SVD.
    let mut raw = Circuit::new(2, 2);
    raw.instructions.push(prism_q::circuit::Instruction::Gate {
        gate: Gate::Ry(f64::NAN),
        targets: prism_q::circuit::SmallVec::from_slice(&[0]),
    });
    raw.add_gate(Gate::Cx, &[0, 1]);
    raw.measure_all();

    for kind in [
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 16 },
    ] {
        let err = simulate(&raw).backend(kind).seed(42).shots(16).unwrap_err();
        assert!(matches!(err, PrismError::InvalidParameter { .. }));
    }

    let err = session.apply_circuit(&raw).unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));

    // Internal Gate::Fused preserves non-unitary finite matrix support.
    let mut fused_c = Circuit::new(1, 0);
    let non_unitary_finite = [
        [Complex64::new(0.3, 0.1), Complex64::new(-0.2, 0.4)],
        [Complex64::new(0.5, -0.3), Complex64::new(0.1, 0.2)],
    ];
    fused_c.add_gate(Gate::Fused(Box::new(non_unitary_finite)), &[0]);
    assert!(
        simulate(&fused_c)
            .backend(BackendKind::Statevector)
            .seed(42)
            .run()
            .is_ok()
    );
}
