#[cfg(target_arch = "x86_64")]
use super::gate1q::{
    apply_diagonal_loop_avx2fma, apply_diagonal_loop_avx512, apply_diagonal_loop_fma,
    apply_diagonal_scalar,
};
use super::gate1q::{apply_slices_scalar, sandwich_1q_blocked_scalar};
#[cfg(all(target_arch = "x86_64", feature = "distributed"))]
use super::slice::{
    combine_global_half_avx2fma, combine_global_half_avx512, combine_global_half_fma,
    combine_global_half_scalar,
};
#[cfg(target_arch = "x86_64")]
use super::slice::{
    negate_slice_avx2, negate_slice_avx512, norm_sqr_sum_avx2fma, norm_sqr_sum_avx512,
    norm_sqr_sum_scale_avx2fma, norm_sqr_sum_scale_avx512, norm_sqr_to_slice_avx2,
    norm_sqr_to_slice_avx512, scale_complex_slice_avx2fma, scale_complex_slice_avx512,
    scale_complex_to_slice_avx2fma, scale_complex_to_slice_avx512, swap_slices_avx2,
    swap_slices_avx512, zero_slice_avx512,
};
use super::walsh::walsh_blocked;
use super::*;
use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

const EPS: f64 = 1e-12;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn assert_complex_close(a: Complex64, b: Complex64) {
    assert!(
        (a.re - b.re).abs() < EPS && (a.im - b.im).abs() < EPS,
        "expected ({}, {}i), got ({}, {}i)",
        b.re,
        b.im,
        a.re,
        a.im,
    );
}

fn identity() -> [[Complex64; 2]; 2] {
    [[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(1.0, 0.0)]]
}

fn x_gate() -> [[Complex64; 2]; 2] {
    [[c(0.0, 0.0), c(1.0, 0.0)], [c(1.0, 0.0), c(0.0, 0.0)]]
}

fn h_gate() -> [[Complex64; 2]; 2] {
    let s = FRAC_1_SQRT_2;
    [[c(s, 0.0), c(s, 0.0)], [c(s, 0.0), c(-s, 0.0)]]
}

#[test]
fn test_identity_preserves_state() {
    let mut lo = vec![c(0.6, 0.2), c(0.1, -0.3)];
    let mut hi = vec![c(0.4, -0.1), c(-0.5, 0.7)];
    let lo_orig = lo.clone();
    let hi_orig = hi.clone();
    let prepared = PreparedGate1q::new(&identity());
    prepared.apply(&mut lo, &mut hi);
    for (a, b) in lo.iter().zip(lo_orig.iter()) {
        assert_complex_close(*a, *b);
    }
    for (a, b) in hi.iter().zip(hi_orig.iter()) {
        assert_complex_close(*a, *b);
    }
}

#[test]
fn test_x_gate_swaps() {
    let mut lo = vec![c(1.0, 0.0)];
    let mut hi = vec![c(0.0, 0.0)];
    let prepared = PreparedGate1q::new(&x_gate());
    prepared.apply(&mut lo, &mut hi);
    assert_complex_close(lo[0], c(0.0, 0.0));
    assert_complex_close(hi[0], c(1.0, 0.0));
}

#[test]
fn test_h_gate_creates_superposition() {
    let mut lo = vec![c(1.0, 0.0)];
    let mut hi = vec![c(0.0, 0.0)];
    let prepared = PreparedGate1q::new(&h_gate());
    prepared.apply(&mut lo, &mut hi);
    assert_complex_close(lo[0], c(FRAC_1_SQRT_2, 0.0));
    assert_complex_close(hi[0], c(FRAC_1_SQRT_2, 0.0));
}

#[test]
fn test_multi_element_slices() {
    let mut lo = vec![c(1.0, 0.0), c(0.0, 0.0), c(0.5, 0.5), c(0.0, 0.0)];
    let mut hi = vec![c(0.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.5, -0.5)];
    let mat = h_gate();

    let mut lo_ref = lo.clone();
    let mut hi_ref = hi.clone();
    apply_slices_scalar(&mut lo_ref, &mut hi_ref, &mat);

    let prepared = PreparedGate1q::new(&mat);
    prepared.apply(&mut lo, &mut hi);

    for i in 0..lo.len() {
        assert_complex_close(lo[i], lo_ref[i]);
        assert_complex_close(hi[i], hi_ref[i]);
    }
}

#[test]
fn test_complex_valued_matrix() {
    let mat = [[c(0.0, 1.0), c(0.5, -0.5)], [c(0.5, 0.5), c(0.0, -1.0)]];
    let mut lo = vec![c(1.0, 0.0), c(0.0, 1.0)];
    let mut hi = vec![c(0.0, 0.0), c(1.0, 0.0)];

    let mut lo_ref = lo.clone();
    let mut hi_ref = hi.clone();
    apply_slices_scalar(&mut lo_ref, &mut hi_ref, &mat);

    let prepared = PreparedGate1q::new(&mat);
    prepared.apply(&mut lo, &mut hi);

    for i in 0..lo.len() {
        assert_complex_close(lo[i], lo_ref[i]);
        assert_complex_close(hi[i], hi_ref[i]);
    }
}

#[test]
fn test_odd_length_slices() {
    let mut lo = vec![c(1.0, 0.0), c(0.5, 0.5), c(0.0, 1.0)];
    let mut hi = vec![c(0.0, 0.0), c(0.3, -0.2), c(0.7, 0.1)];
    let mat = h_gate();

    let mut lo_ref = lo.clone();
    let mut hi_ref = hi.clone();
    apply_slices_scalar(&mut lo_ref, &mut hi_ref, &mat);

    let prepared = PreparedGate1q::new(&mat);
    prepared.apply(&mut lo, &mut hi);

    for i in 0..lo.len() {
        assert_complex_close(lo[i], lo_ref[i]);
        assert_complex_close(hi[i], hi_ref[i]);
    }
}

#[test]
fn test_bulk_negate() {
    let mut slice = vec![c(1.0, 2.0), c(-3.0, 0.5), c(0.0, -1.0)];
    let expected = [c(-1.0, -2.0), c(3.0, -0.5), c(0.0, 1.0)];
    negate_slice(&mut slice);
    for (a, e) in slice.iter().zip(expected.iter()) {
        assert_complex_close(*a, *e);
    }
}

#[test]
fn test_bulk_swap() {
    let mut a = vec![c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0)];
    let mut b = vec![c(4.0, 0.0), c(5.0, 0.0), c(6.0, 0.0)];
    swap_slices(&mut a, &mut b);
    assert_complex_close(a[0], c(4.0, 0.0));
    assert_complex_close(b[0], c(1.0, 0.0));
    assert_complex_close(a[2], c(6.0, 0.0));
    assert_complex_close(b[2], c(3.0, 0.0));
}

#[test]
fn test_bulk_norm_sqr_sum() {
    let slice = vec![c(3.0, 4.0), c(1.0, 0.0), c(0.0, 2.0)];
    let result = norm_sqr_sum(&slice);
    let expected = 25.0 + 1.0 + 4.0;
    assert!((result - expected).abs() < EPS);
}

#[test]
fn norm_sqr_sum_scale_sums_as_norm_sqr_sum_then_scales() {
    for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 17, 37, 101] {
        let original: Vec<Complex64> = (0..n)
            .map(|i| c(0.07 * i as f64 - 1.0, 0.03 * i as f64 + 0.2))
            .collect();
        let mut scaled = original.clone();
        let sum = norm_sqr_sum_scale(&mut scaled, -0.37);
        assert_eq!(sum, norm_sqr_sum(&original), "n={n}");
        for (s, o) in scaled.iter().zip(&original) {
            assert_eq!(*s, o * -0.37, "n={n}");
        }
    }
}

#[test]
fn test_bulk_zero() {
    let mut slice = vec![c(1.0, 2.0), c(3.0, 4.0), c(5.0, 6.0)];
    zero_slice(&mut slice);
    for amp in &slice {
        assert_complex_close(*amp, c(0.0, 0.0));
    }
}

#[test]
fn test_scale_complex_slice() {
    let phase = c(0.0, 1.0);
    let mut slice = vec![c(1.0, 0.0), c(0.0, 1.0), c(3.0, 4.0)];
    scale_complex_slice(&mut slice, phase);
    assert_complex_close(slice[0], c(0.0, 1.0));
    assert_complex_close(slice[1], c(-1.0, 0.0));
    assert_complex_close(slice[2], c(-4.0, 3.0));
}

#[test]
fn test_scale_complex_slice_phase() {
    let phase = Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4);
    let mut slice = vec![c(1.0, 0.0), c(1.0, 0.0), c(0.0, 1.0), c(0.5, -0.3)];
    let expected: Vec<Complex64> = slice.iter().map(|&v| v * phase).collect();
    scale_complex_slice(&mut slice, phase);
    for (a, e) in slice.iter().zip(expected.iter()) {
        assert_complex_close(*a, *e);
    }
}

#[test]
fn test_scale_complex_slice_single_element() {
    let phase = c(0.0, -1.0);
    let mut slice = vec![c(2.0, 3.0)];
    let expected = slice[0] * phase;
    scale_complex_slice(&mut slice, phase);
    assert_complex_close(slice[0], expected);
}

#[test]
fn test_scale_complex_to_slice_lengths() {
    let factor = Complex64::from_polar(1.3, 0.7);
    for len in [1usize, 2, 3, 4, 5, 7, 8, 16, 17, 33] {
        let src: Vec<Complex64> = (0..len)
            .map(|i| c((i as f64) + 0.25, (i as f64) * 0.5 - 1.0))
            .collect();
        let mut dst = vec![c(99.0, 99.0); len];
        scale_complex_to_slice(&mut dst, &src, factor);
        for i in 0..len {
            assert_complex_close(dst[i], src[i] * factor);
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "distributed"))]
#[test]
fn combine_global_half_x86_tiers_match_scalar() {
    let c_self = c(0.3, -0.4);
    let c_remote = c(-0.2, 0.7);
    for len in [1usize, 2, 3, 4, 5, 7, 16, 17, 33] {
        let dst0: Vec<Complex64> = (0..len)
            .map(|i| c((i as f64) * 0.13 - 0.4, 0.2 - (i as f64) * 0.07))
            .collect();
        let remote: Vec<Complex64> = (0..len)
            .map(|i| c(0.5 - (i as f64) * 0.11, (i as f64) * 0.03 + 0.1))
            .collect();
        let mut expected = dst0.clone();
        combine_global_half_scalar(&mut expected, &remote, c_self, c_remote);

        if has_fma() {
            let mut actual = dst0.clone();
            // SAFETY: FMA checked above, and the slices have equal length.
            unsafe { combine_global_half_fma(&mut actual, &remote, c_self, c_remote) };
            assert_state_close(&actual, &expected, &format!("fma len={len}"));
        }

        if has_avx2_fma() {
            let mut actual = dst0.clone();
            // SAFETY: AVX2 and FMA checked above, and the slices have equal length.
            unsafe { combine_global_half_avx2fma(&mut actual, &remote, c_self, c_remote) };
            assert_state_close(&actual, &expected, &format!("avx2fma len={len}"));
        }

        if crate::backend::word_ops::avx512_test_host() {
            let mut actual = dst0.clone();
            // SAFETY: AVX-512F checked above, and the slices have equal length.
            unsafe { combine_global_half_avx512(&mut actual, &remote, c_self, c_remote) };
            assert_state_close(&actual, &expected, &format!("avx512 len={len}"));
        }

        let mut actual = dst0.clone();
        combine_global_half(&mut actual, &remote, c_self, c_remote);
        assert_state_close(&actual, &expected, &format!("dispatch len={len}"));
    }
}

fn identity_4x4() -> [[Complex64; 4]; 4] {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    [[o, z, z, z], [z, o, z, z], [z, z, o, z], [z, z, z, o]]
}

fn cx_4x4() -> [[Complex64; 4]; 4] {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    [[o, z, z, z], [z, o, z, z], [z, z, z, o], [z, z, o, z]]
}

fn cz_4x4() -> [[Complex64; 4]; 4] {
    let z = c(0.0, 0.0);
    let o = c(1.0, 0.0);
    let m = c(-1.0, 0.0);
    [[o, z, z, z], [z, o, z, z], [z, z, o, z], [z, z, z, m]]
}

fn apply_2q_reference(state: &mut [Complex64], mat: &[[Complex64; 4]; 4], q0: usize, q1: usize) {
    let mask0 = 1usize << q0;
    let mask1 = 1usize << q1;
    let (lo, hi) = if q0 < q1 { (q0, q1) } else { (q1, q0) };
    let n = state.len();
    let n_iter = n >> 2;
    for k in 0..n_iter {
        let idx = crate::backend::insert_zero_bit(crate::backend::insert_zero_bit(k, lo), hi);
        let i = [idx, idx | mask1, idx | mask0, idx | mask0 | mask1];
        let a = [state[i[0]], state[i[1]], state[i[2]], state[i[3]]];
        for (r, &ii) in i.iter().enumerate() {
            state[ii] = mat[r][0] * a[0] + mat[r][1] * a[1] + mat[r][2] * a[2] + mat[r][3] * a[3];
        }
    }
}

#[test]
fn test_prepared_2q_identity() {
    let mut state = vec![c(0.5, 0.1), c(0.3, -0.2), c(-0.1, 0.4), c(0.6, -0.3)];
    let orig = state.clone();
    let prepared = PreparedGate2q::new(&identity_4x4());
    prepared.apply_full(&mut state, 2, 0, 1);
    for (a, e) in state.iter().zip(orig.iter()) {
        assert_complex_close(*a, *e);
    }
}

#[test]
fn test_prepared_2q_cx_on_11() {
    // |11⟩ → CX → |10⟩ (target q1 flips when control q0=1)
    let mut state = vec![c(0.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(1.0, 0.0)];
    let mut ref_state = state.clone();
    let mat = cx_4x4();
    let prepared = PreparedGate2q::new(&mat);
    prepared.apply_full(&mut state, 2, 0, 1);
    apply_2q_reference(&mut ref_state, &mat, 0, 1);
    for (a, e) in state.iter().zip(ref_state.iter()) {
        assert_complex_close(*a, *e);
    }
}

#[test]
fn test_prepared_2q_cz_matches_reference() {
    let mut state = vec![c(0.5, 0.0), c(0.3, 0.1), c(-0.2, 0.4), c(0.6, -0.1)];
    let mut ref_state = state.clone();
    let mat = cz_4x4();
    let prepared = PreparedGate2q::new(&mat);
    prepared.apply_full(&mut state, 2, 0, 1);
    apply_2q_reference(&mut ref_state, &mat, 0, 1);
    for (a, e) in state.iter().zip(ref_state.iter()) {
        assert_complex_close(*a, *e);
    }
}

#[test]
fn test_prepared_2q_3qubit_system() {
    // 3-qubit system: apply CX on q0, q2 (non-adjacent)
    let mut state = vec![c(0.0, 0.0); 8];
    state[0] = c(FRAC_1_SQRT_2, 0.0);
    state[5] = c(FRAC_1_SQRT_2, 0.0); // |101⟩
    let mut ref_state = state.clone();
    let mat = cx_4x4();
    let prepared = PreparedGate2q::new(&mat);
    prepared.apply_full(&mut state, 3, 0, 2);
    apply_2q_reference(&mut ref_state, &mat, 0, 2);
    for (i, (a, e)) in state.iter().zip(ref_state.iter()).enumerate() {
        assert!((a - e).norm() < EPS, "state[{i}]: expected {e}, got {a}");
    }
}

/// A dense, asymmetric 4×4 matrix that exercises every coefficient slot.
/// Built from a non-special unitary so any indexing bug in the AVX2
/// paired-group kernel surfaces as a numerical mismatch.
fn dense_4x4() -> [[Complex64; 4]; 4] {
    let s = FRAC_1_SQRT_2;
    let h2 = [
        [c(0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0)],
        [c(0.5, 0.0), c(-0.5, 0.0), c(0.5, 0.0), c(-0.5, 0.0)],
        [c(0.5, 0.0), c(0.5, 0.0), c(-0.5, 0.0), c(-0.5, 0.0)],
        [c(0.5, 0.0), c(-0.5, 0.0), c(-0.5, 0.0), c(0.5, 0.0)],
    ];
    let phase = [
        [c(1.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.0, 0.0)],
        [c(0.0, 0.0), c(s, s), c(0.0, 0.0), c(0.0, 0.0)],
        [c(0.0, 0.0), c(0.0, 0.0), c(0.0, 1.0), c(0.0, 0.0)],
        [c(0.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(-s, s)],
    ];
    let mut out = [[c(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for col in 0..4 {
            let mut acc = c(0.0, 0.0);
            for k in 0..4 {
                acc += phase[r][k] * h2[k][col];
            }
            out[r][col] = acc;
        }
    }
    out
}

fn random_state(num_qubits: usize, seed: u64) -> Vec<Complex64> {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = 1usize << num_qubits;
    let mut s = Vec::with_capacity(n);
    let mut norm = 0.0;
    for _ in 0..n {
        let re: f64 = rng.random_range(-1.0..1.0);
        let im: f64 = rng.random_range(-1.0..1.0);
        norm += re * re + im * im;
        s.push(c(re, im));
    }
    let inv = norm.sqrt().recip();
    for v in &mut s {
        v.re *= inv;
        v.im *= inv;
    }
    s
}

fn assert_state_close(actual: &[Complex64], expected: &[Complex64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let d = (*a - *e).norm();
        assert!(
            d < 1e-10,
            "{label} state[{i}]: expected {e}, got {a} (diff {d:.2e})"
        );
    }
}

#[test]
fn sandwich_1q_blocked_tiers_match_scalar() {
    let mat = [[c(0.6, 0.1), c(-0.3, 0.7)], [c(0.2, -0.5), c(0.8, 0.4)]];
    let conj = [
        [mat[0][0].conj(), mat[0][1].conj()],
        [mat[1][0].conj(), mat[1][1].conj()],
    ];
    for n in 1..=5 {
        let rho = random_state(2 * n, 0xCAFE_F00D);
        for qubit in 0..n {
            let mut via_dispatch = rho.clone();
            apply_1q_sandwich_blocked(&mut via_dispatch, n, qubit, &mat);
            let mut via_scalar = rho.clone();
            sandwich_1q_blocked_scalar(&mut via_scalar, 1 << (qubit + n), 1 << qubit, &mat, &conj);
            assert_state_close(&via_dispatch, &via_scalar, &format!("n={n} qubit={qubit}"));
        }
    }
}

// Reference test: AVX2 paired-group kernel must agree with the 128-bit
// FMA per-group kernel across (q0, q1) configurations covering adjacent,
// non-adjacent, reversed-order, and the lo == 0 fallback path.
#[test]
fn test_prepared_2q_apply_tiled_matches_apply_full() {
    let mat = dense_4x4();
    let configs: &[(usize, usize, usize)] = &[
        (4, 0, 1),  // adjacent, lo == 0 (forces 128-bit fallback inside apply_tiled)
        (4, 1, 0),  // reversed, lo == 0
        (4, 1, 2),  // adjacent, lo > 0 (AVX2 path)
        (4, 2, 1),  // reversed, lo > 0
        (5, 0, 4),  // far apart, lo == 0
        (5, 4, 0),  // reversed, lo == 0
        (5, 1, 4),  // far apart, lo > 0
        (5, 4, 1),  // reversed, lo > 0
        (6, 2, 5),  // mid-range, lo > 0
        (8, 0, 7),  // 8-qubit, span entire register, lo == 0
        (8, 1, 7),  // 8-qubit, span entire register, lo > 0
        (8, 7, 1),  // reversed
        (10, 3, 6), // 10-qubit AVX2 path
    ];

    for &(nq, q0, q1) in configs {
        let state_init = random_state(nq, 0xCAFE_F00D);
        let prepared = PreparedGate2q::new(&mat);

        let mut via_full = state_init.clone();
        prepared.apply_full(&mut via_full, nq, q0, q1);

        let mut via_tiled = state_init.clone();
        prepared.apply_tiled(&mut via_tiled, nq, q0, q1);

        assert_state_close(
            &via_tiled,
            &via_full,
            &format!("nq={nq} q0={q0} q1={q1} apply_tiled vs apply_full"),
        );
    }
}

// PreparedKraus2q must agree with scalar evaluation of the same 16x16
// superoperator on scattered block slots, at a contiguous and a strided slot
// layout. Runs only where AVX2 and FMA are detected; the dispatcher never
// selects it elsewhere.
#[cfg(target_arch = "x86_64")]
#[test]
fn test_prepared_kraus_2q_matches_scalar_reference() {
    if !has_avx2_fma() {
        return;
    }
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut s = [[c(0.0, 0.0); 16]; 16];
    for row in s.iter_mut() {
        for e in row.iter_mut() {
            *e = c(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0));
        }
    }

    let flats_variants: [[usize; 16]; 2] =
        [std::array::from_fn(|j| j), std::array::from_fn(|j| 3 * j)];
    for flats in &flats_variants {
        let len = flats[15] + 1;
        let mut buf: Vec<Complex64> = (0..len)
            .map(|_| c(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
            .collect();
        let mut reference = buf.clone();

        let v: [Complex64; 16] = std::array::from_fn(|j| reference[flats[j]]);
        for (r, row) in s.iter().enumerate() {
            let mut acc = c(0.0, 0.0);
            for (coeff, val) in row.iter().zip(v.iter()) {
                acc += coeff * val;
            }
            reference[flats[r]] = acc;
        }

        // SAFETY: AVX2 and FMA checked above.
        let prepared = unsafe { PreparedKraus2q::new(&s) };
        if crate::backend::word_ops::avx512_test_host() {
            let mut wide = buf.clone();
            // SAFETY: AVX-512F checked above; every slot index is in bounds and no
            // other thread touches the buffer.
            unsafe {
                prepared.apply_block_ptr_avx512::<false>(wide.as_mut_ptr() as *mut f64, 0, flats)
            };
            assert_state_close(&wide, &reference, &format!("avx512 stride {}", flats[1]));
        }
        // SAFETY: AVX2 and FMA checked above; every slot index is in bounds
        // and no other thread touches the buffer.
        unsafe { prepared.apply_block_ptr::<false>(buf.as_mut_ptr() as *mut f64, 0, flats) };
        assert_state_close(&buf, &reference, &format!("stride {}", flats[1]));
    }
}

// Drive every SIMD tier the host supports against the scalar reference. The
// dispatcher runs only the best tier, so SSE2/FMA never execute on an AVX2 host
// without forcing them here.

#[cfg(target_arch = "x86_64")]
fn available_tiers() -> Vec<SimdTier> {
    let mut tiers = vec![SimdTier::Sse2];
    if has_fma() {
        tiers.push(SimdTier::Fma);
    }
    if has_avx2_fma() {
        tiers.push(SimdTier::Avx2Fma);
    }
    if crate::backend::word_ops::avx512_test_host() {
        tiers.push(SimdTier::Avx512);
    }
    tiers
}

#[cfg(target_arch = "x86_64")]
fn tier_name(tier: &SimdTier) -> &'static str {
    match tier {
        SimdTier::Avx512 => "avx512",
        SimdTier::Avx2Fma => "avx2fma",
        SimdTier::Fma => "fma",
        SimdTier::Sse2 => "sse2",
    }
}

/// All four entries distinct, so an indexing or sign bug cannot cancel out.
#[cfg(target_arch = "x86_64")]
fn asymmetric_gate() -> [[Complex64; 2]; 2] {
    [[c(0.3, 0.1), c(-0.2, 0.4)], [c(0.5, -0.3), c(0.1, 0.2)]]
}

#[cfg(target_arch = "x86_64")]
#[test]
fn apply_slices_every_tier_matches_scalar() {
    let mat = asymmetric_gate();
    // Length deliberately not a multiple of the widest tier's stride so the
    // scalar remainder loop is exercised too.
    let lo0: Vec<Complex64> = (0..37)
        .map(|i| c(0.11 * i as f64, -0.07 * i as f64))
        .collect();
    let hi0: Vec<Complex64> = (0..37)
        .map(|i| c(-0.05 * i as f64, 0.09 * i as f64))
        .collect();

    let mut lo_ref = lo0.clone();
    let mut hi_ref = hi0.clone();
    apply_slices_scalar(&mut lo_ref, &mut hi_ref, &mat);

    for tier in available_tiers() {
        let mut prepared = PreparedGate1q::new(&mat);
        let name = tier_name(&tier);
        prepared.tier = tier;
        let mut lo = lo0.clone();
        let mut hi = hi0.clone();
        prepared.apply(&mut lo, &mut hi);
        for i in 0..lo.len() {
            assert!(
                (lo[i] - lo_ref[i]).norm() < EPS && (hi[i] - hi_ref[i]).norm() < EPS,
                "tier {name} diverged from scalar at index {i}"
            );
        }
    }
}

/// Scalar reference for a full-state single-qubit apply.
#[cfg(target_arch = "x86_64")]
fn scalar_full_apply(state: &mut [Complex64], target: usize, mat: &[[Complex64; 2]; 2]) {
    let half = 1usize << target;
    let mut base = 0usize;
    while base < state.len() {
        for k in base..base + half {
            let v0 = state[k];
            let v1 = state[k + half];
            state[k] = mat[0][0] * v0 + mat[0][1] * v1;
            state[k + half] = mat[1][0] * v0 + mat[1][1] * v1;
        }
        base += half * 2;
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn apply_full_sequential_every_tier_matches_scalar() {
    let mat = asymmetric_gate();
    for nq in [1usize, 2, 3, 4, 5, 6, 8] {
        let dim = 1usize << nq;
        let state0: Vec<Complex64> = (0..dim)
            .map(|i| c(0.013 * i as f64 + 0.1, -0.017 * i as f64))
            .collect();
        for target in 0..nq {
            let mut reference = state0.clone();
            scalar_full_apply(&mut reference, target, &mat);

            for tier in available_tiers() {
                let mut prepared = PreparedGate1q::new(&mat);
                let name = tier_name(&tier);
                prepared.tier = tier;

                let mut state = state0.clone();
                prepared.apply_full_sequential(&mut state, target);
                for i in 0..dim {
                    assert!(
                        (state[i] - reference[i]).norm() < EPS,
                        "sequential tier {name} nq={nq} target={target} diverged at index {i}"
                    );
                }

                let mut tiled = state0.clone();
                prepared.apply_tiled(&mut tiled, target);
                for i in 0..dim {
                    assert!(
                        (tiled[i] - reference[i]).norm() < EPS,
                        "tiled tier {name} nq={nq} target={target} diverged at index {i}"
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn norm_sqr_sum_avx2fma_matches_scalar() {
    if !has_avx2_fma() {
        return;
    }
    let slice: Vec<Complex64> = (0..101)
        .map(|i| c(0.07 * i as f64 - 1.0, 0.03 * i as f64 + 0.2))
        .collect();
    let scalar: f64 = slice.iter().map(|z| z.norm_sqr()).sum();
    // SAFETY: guarded by has_avx2_fma() above.
    let simd = unsafe { norm_sqr_sum_avx2fma(&slice) };
    assert!(
        (simd - scalar).abs() < 1e-9,
        "avx2fma norm_sqr_sum={simd} vs scalar={scalar}"
    );
}

#[cfg(target_arch = "x86_64")]
fn random_amplitudes(rng: &mut rand_chacha::ChaCha8Rng, n: usize) -> Vec<Complex64> {
    use rand::RngExt;
    (0..n)
        .map(|_| c(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect()
}

// Lengths 4 to 13 leave every masked tail width, and 37 runs several full steps first.
#[cfg(target_arch = "x86_64")]
const AVX512_SLICE_LENGTHS: [usize; 11] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 37];

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_slice_ops_match_avx2() {
    use rand::SeedableRng;
    if !crate::backend::word_ops::avx512_test_host() {
        return;
    }
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    let factor = c(0.6, -0.8);
    for n in AVX512_SLICE_LENGTHS {
        let a0 = random_amplitudes(&mut rng, n);
        let b0 = random_amplitudes(&mut rng, n);
        // SAFETY: AVX-512F detected, which implies AVX2 and FMA; every slice holds `n`
        // amplitudes and `dst` at least as many.
        unsafe {
            let (mut want, mut got) = (a0.clone(), a0.clone());
            negate_slice_avx2(&mut want);
            negate_slice_avx512(&mut got);
            assert_eq!(got, want, "negate n={n}");

            let (mut want_a, mut want_b) = (a0.clone(), b0.clone());
            let (mut got_a, mut got_b) = (a0.clone(), b0.clone());
            swap_slices_avx2(&mut want_a, &mut want_b);
            swap_slices_avx512(&mut got_a, &mut got_b);
            assert_eq!((got_a, got_b), (want_a, want_b), "swap n={n}");

            let mut got = a0.clone();
            zero_slice_avx512(&mut got);
            assert_eq!(got, vec![c(0.0, 0.0); n], "zero n={n}");

            let (mut want, mut got) = (a0.clone(), a0.clone());
            scale_complex_slice_avx2fma(&mut want, factor);
            scale_complex_slice_avx512(&mut got, factor);
            assert_state_close(&got, &want, &format!("scale_complex n={n}"));

            let (mut want, mut got) = (b0.clone(), b0.clone());
            scale_complex_to_slice_avx2fma(&mut want, &a0, factor);
            scale_complex_to_slice_avx512(&mut got, &a0, factor);
            assert_state_close(&got, &want, &format!("scale_complex_to n={n}"));

            let (want, got) = (norm_sqr_sum_avx2fma(&a0), norm_sqr_sum_avx512(&a0));
            assert!(
                (got - want).abs() < 1e-9,
                "norm_sqr_sum n={n}: {got} vs {want}"
            );

            let (mut want, mut got) = (a0.clone(), a0.clone());
            let want_sum = norm_sqr_sum_scale_avx2fma(&mut want, -1.75);
            let got_sum = norm_sqr_sum_scale_avx512(&mut got, -1.75);
            assert!(
                (got_sum - want_sum).abs() < 1e-9,
                "norm_sqr_sum_scale n={n}: {got_sum} vs {want_sum}"
            );
            assert_state_close(&got, &want, &format!("norm_sqr_sum_scale n={n}"));

            let (mut want, mut got) = (vec![0.0; n], vec![0.0; n]);
            norm_sqr_to_slice_avx2::<false>(&a0, &mut want, 1.0);
            norm_sqr_to_slice_avx512::<false>(&a0, &mut got, 1.0);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < EPS, "norm_sqr_to_slice n={n}");
            }
            norm_sqr_to_slice_avx2::<true>(&a0, &mut want, 0.3);
            norm_sqr_to_slice_avx512::<true>(&a0, &mut got, 0.3);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < EPS, "norm_sqr_to_slice_scaled n={n}");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_prepared_1q_matches_avx2() {
    use rand::SeedableRng;
    if !crate::backend::word_ops::avx512_test_host() {
        return;
    }
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    let mat = asymmetric_gate();
    let with_tier = |tier| {
        let mut prepared = PreparedGate1q::new(&mat);
        prepared.tier = tier;
        prepared
    };
    let (narrow, wide) = (with_tier(SimdTier::Avx2Fma), with_tier(SimdTier::Avx512));
    for n in AVX512_SLICE_LENGTHS {
        let (lo0, hi0) = (
            random_amplitudes(&mut rng, n),
            random_amplitudes(&mut rng, n),
        );
        let (mut want_lo, mut want_hi) = (lo0.clone(), hi0.clone());
        let (mut got_lo, mut got_hi) = (lo0, hi0);
        narrow.apply(&mut want_lo, &mut want_hi);
        wide.apply(&mut got_lo, &mut got_hi);
        assert_state_close(&got_lo, &want_lo, &format!("apply lo n={n}"));
        assert_state_close(&got_hi, &want_hi, &format!("apply hi n={n}"));
    }
    for nq in [1usize, 2, 3, 6, 9] {
        let state0 = random_amplitudes(&mut rng, 1 << nq);
        for target in 0..nq {
            let (mut want, mut got) = (state0.clone(), state0.clone());
            narrow.apply_tiled(&mut want, target);
            wide.apply_tiled(&mut got, target);
            assert_state_close(&got, &want, &format!("tiled nq={nq} target={target}"));

            let (mut want_seq, mut got_seq) = (state0.clone(), state0.clone());
            narrow.apply_full_sequential(&mut want_seq, target);
            wide.apply_full_sequential(&mut got_seq, target);
            assert_state_close(&got_seq, &want_seq, &format!("seq nq={nq} target={target}"));
        }
    }
}

fn scalar_diagonal_apply(
    state: &mut [Complex64],
    target: usize,
    d0: Complex64,
    d1: Complex64,
    skip_lo: bool,
) {
    let half = 1usize << target;
    let mask = half - 1;
    let num_pairs = state.len() >> 1;
    for k in 0..num_pairs {
        let i0 = (k & !mask) << 1 | (k & mask);
        let i1 = i0 | half;
        if !skip_lo {
            state[i0] *= d0;
        }
        state[i1] *= d1;
    }
}

#[test]
fn apply_diagonal_sequential_every_tier_matches_scalar() {
    let gates = [
        ("Z", c(1.0, 0.0), c(-1.0, 0.0), true),
        ("S", c(1.0, 0.0), c(0.0, 1.0), true),
        (
            "T",
            c(1.0, 0.0),
            Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4),
            true,
        ),
        ("P", c(1.0, 0.0), Complex64::from_polar(1.0, 0.73), true),
        (
            "Rz",
            Complex64::from_polar(1.0, -0.615),
            Complex64::from_polar(1.0, 0.615),
            false,
        ),
        ("asym", c(0.7, -0.4), c(-0.3, 0.9), false),
    ];

    for nq in 1..=6 {
        let dim = 1usize << nq;
        let mut state0: Vec<Complex64> = (0..dim)
            .map(|i| c(0.013 * i as f64 + 0.1, -0.017 * i as f64))
            .collect();
        state0[0] = c(-0.0, 0.25);

        for target in 0..nq {
            let half = 1usize << target;
            for &(name, d0, d1, skip_lo) in &gates {
                let mut reference = state0.clone();
                scalar_diagonal_apply(&mut reference, target, d0, d1, skip_lo);

                let assert_diag = |got: &[Complex64], label: &str| {
                    assert_state_close(got, &reference, label);
                    if skip_lo {
                        for (i, (g, o)) in got.iter().zip(&state0).enumerate() {
                            if (i & half) == 0 {
                                assert_eq!(
                                    (g.re.to_bits(), g.im.to_bits()),
                                    (o.re.to_bits(), o.im.to_bits()),
                                    "{label} skip_lo modified lo amplitude at {i}"
                                );
                            }
                        }
                    }
                };

                let mut dispatched = state0.clone();
                apply_diagonal_sequential(&mut dispatched, target, d0, d1, skip_lo);
                assert_diag(
                    &dispatched,
                    &format!("dispatch {name} nq={nq} target={target}"),
                );

                #[cfg(target_arch = "x86_64")]
                {
                    let mut scalar = state0.clone();
                    apply_diagonal_scalar(&mut scalar, target, d0, d1, skip_lo);
                    assert_diag(&scalar, &format!("scalar {name} nq={nq} target={target}"));

                    if has_fma() {
                        let mut fma_state = state0.clone();
                        // SAFETY: FMA detected above, and state0.len() is 2^nq >= 2 << target.
                        unsafe {
                            let d0_rr = std::arch::x86_64::_mm_set1_pd(d0.re);
                            let d0_ii = std::arch::x86_64::_mm_set1_pd(d0.im);
                            let d1_rr = std::arch::x86_64::_mm_set1_pd(d1.re);
                            let d1_ii = std::arch::x86_64::_mm_set1_pd(d1.im);
                            apply_diagonal_loop_fma(
                                &mut fma_state,
                                target,
                                d0_rr,
                                d0_ii,
                                d1_rr,
                                d1_ii,
                                skip_lo,
                            );
                        }
                        assert_diag(&fma_state, &format!("fma {name} nq={nq} target={target}"));
                    }

                    if has_avx2_fma() {
                        let mut avx2_state = state0.clone();
                        // SAFETY: AVX2 and FMA detected above, and state0.len() is 2^nq >= 2 << target.
                        unsafe {
                            apply_diagonal_loop_avx2fma(&mut avx2_state, target, d0, d1, skip_lo);
                        }
                        assert_diag(
                            &avx2_state,
                            &format!("avx2fma {name} nq={nq} target={target}"),
                        );
                    }

                    if crate::backend::word_ops::avx512_test_host() {
                        let mut avx512_state = state0.clone();
                        // SAFETY: AVX-512F detected above, and state0.len() is 2^nq >= 2 << target.
                        unsafe {
                            apply_diagonal_loop_avx512(&mut avx512_state, target, d0, d1, skip_lo);
                        }
                        assert_diag(
                            &avx512_state,
                            &format!("avx512 {name} nq={nq} target={target}"),
                        );
                    }
                }
            }
        }
    }
}

// Lower targets 0 and 1 hand off to the AVX2 pair loop and 2 and up take the quad
// kernel, through both the tile entry point and the parallel run entry point.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_prepared_2q_matches_avx2() {
    if !crate::backend::word_ops::avx512_test_host() {
        return;
    }
    let mat = dense_4x4();
    let with_tier = |tier| {
        let mut prepared = PreparedGate2q::new(&mat);
        prepared.tier = tier;
        prepared
    };
    let (narrow, wide) = (with_tier(SimdTier::Avx2Fma), with_tier(SimdTier::Avx512));
    for &(nq, q0, q1) in &[
        (4, 0, 1),
        (4, 1, 2),
        (4, 2, 3),
        (5, 3, 2),
        (6, 1, 5),
        (6, 2, 5),
        (8, 7, 2),
        (8, 3, 6),
        (10, 4, 9),
    ] {
        let state0 = random_state(nq, 0xCAFE_F00D);
        let (mut want, mut got) = (state0.clone(), state0.clone());
        narrow.apply_tiled(&mut want, nq, q0, q1);
        wide.apply_tiled(&mut got, nq, q0, q1);
        assert_state_close(&got, &want, &format!("tiled nq={nq} q0={q0} q1={q1}"));

        #[cfg(feature = "parallel")]
        for run in [4usize, 16].into_iter().filter(|&run| run <= 1 << (nq - 2)) {
            let groups = 1usize << (nq - 2);
            let (mut want, mut got) = (state0.clone(), state0.clone());
            for first in (0..groups).step_by(run) {
                // SAFETY: each aligned run names in-bounds groups of this state, and no
                // other thread touches it.
                unsafe {
                    narrow.apply_groups_ptr(want.as_mut_ptr() as *mut f64, first, run, q0, q1);
                    wide.apply_groups_ptr(got.as_mut_ptr() as *mut f64, first, run, q0, q1);
                }
            }
            assert_state_close(
                &got,
                &want,
                &format!("runs of {run} nq={nq} q0={q0} q1={q1}"),
            );
        }
    }
}

fn assert_packs(index: usize, mask: u64, want: usize) {
    assert_eq!(
        pack_masked_bits_scalar(index, mask),
        want,
        "scalar {index:#x} {mask:#x}"
    );
    assert_eq!(
        pack_masked_bits(index, mask),
        want,
        "dispatch {index:#x} {mask:#x}"
    );
}

#[test]
fn pack_masked_bits_empty_mask_is_zero() {
    for index in [0usize, 1, 0xDEAD_BEEF, usize::MAX] {
        assert_packs(index, 0, 0);
    }
}

#[test]
fn pack_masked_bits_contiguous_mask_shifts_down() {
    let mask = 0xFu64 << 8;
    for index in [0usize, 0x0A00, 0x0F00, 0xFFFF, 0x1234_5678] {
        assert_packs(index, mask, (index >> 8) & 0xF);
    }
    assert_packs(0x1234_5678, 0xFFFF, 0x5678);
}

#[test]
fn pack_masked_bits_scattered_mask_keeps_bit_order() {
    let mask = (1u64 << 1) | (1 << 5) | (1 << 17) | (1 << 40);
    assert_packs(1 << 1, mask, 0b0001);
    assert_packs(1 << 5, mask, 0b0010);
    assert_packs(1 << 17, mask, 0b0100);
    assert_packs(1 << 40, mask, 0b1000);
    assert_packs((1 << 1) | (1 << 40), mask, 0b1001);
    assert_packs(!(mask as usize), mask, 0);
    assert_packs(usize::MAX, mask, 0b1111);
}

#[test]
fn pack_masked_bits_top_bit() {
    assert_packs(1 << 63, 1 << 63, 1);
    assert_packs(!(1usize << 63), 1 << 63, 0);
    assert_packs((1 << 63) | 1, (1 << 63) | 1, 0b11);
    assert_packs(1 << 63, (1 << 63) | (1 << 2), 0b10);
    assert_packs(0xDEAD_BEEF_0BAD_F00D, u64::MAX, 0xDEAD_BEEF_0BAD_F00D);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn pack_masked_bits_scalar_matches_pext() {
    if !has_bmi2() {
        return;
    }
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for _ in 0..4096 {
        let index: u64 = rng.random();
        let mask: u64 = rng.random::<u64>() & rng.random::<u64>();
        // SAFETY: BMI2 detected
        let want = unsafe { _pext_u64(index, mask) } as usize;
        assert_eq!(pack_masked_bits_scalar(index as usize, mask), want);
        assert_eq!(pack_masked_bits(index as usize, mask), want);
    }
}

#[test]
fn walsh_hadamard_tiers_agree_bit_for_bit() {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for r in [2, 3, 4, 11, 12, 14, 15, 17, 18] {
        let values: Vec<f64> = (0..1usize << r)
            .map(|_| rng.random::<f64>() - 0.5)
            .collect();
        let mut scalar = values.clone();
        // SAFETY: `AVX` is false and `scalar.len() == 1 << r` is a power of two.
        unsafe { walsh_blocked::<false>(&mut scalar) };
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            let mut avx = values.clone();
            // SAFETY: AVX2 detected above and `avx.len() == 1 << r >= 4` is a power of two.
            unsafe { walsh_blocked::<true>(&mut avx) };
            assert_eq!(avx, scalar, "2^{r} entries");
        }
        let mut dispatched = values;
        walsh_hadamard(&mut dispatched);
        assert_eq!(dispatched, scalar, "2^{r} entries");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn prepared_kraus_2q_pair_and_quad_match_scalar() {
    use rand::{RngExt, SeedableRng};
    if !has_avx2_fma() {
        return;
    }
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    let mut s = [[Complex64::new(0.0, 0.0); 16]; 16];
    for row in &mut s {
        for entry in row {
            *entry = Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5);
        }
    }
    // 4 qubits -> 4^4 = 256 amplitudes; (q0, q1) = (2, 3) has positions [2, 3, 6, 7],
    // giving 4 contiguous blocks starting at base = 0.
    let flats: [usize; 16] = std::array::from_fn(|i| {
        let (tr, tc) = (i >> 2, i & 3);
        ((tr >> 1) << 6) | ((tr & 1) << 7) | ((tc >> 1) << 2) | ((tc & 1) << 3)
    });
    let state: Vec<Complex64> = (0..256)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    // SAFETY: AVX2 and FMA checked above; AVX2 implies AVX.
    let prepared = unsafe { PreparedKraus2q::new(&s) };

    let mut expected = state.clone();
    for offset in 0..4 {
        // SAFETY: AVX2 and FMA checked above; all 16 slots are in bounds for 256 elements.
        unsafe {
            prepared.apply_block_ptr::<false>(expected.as_mut_ptr() as *mut f64, offset, &flats);
        }
    }

    let mut pair_out = state.clone();
    for offset in [0usize, 2] {
        // SAFETY: AVX2 and FMA checked above; 32 contiguous pair slots are in bounds.
        unsafe {
            prepared.apply_block_pair_ptr::<false>(
                pair_out.as_mut_ptr() as *mut f64,
                offset,
                &flats,
            );
        }
    }
    for (got, want) in pair_out.iter().zip(&expected) {
        assert!((got - want).norm() < 1e-12);
    }

    let mut quad_out = state.clone();
    // SAFETY: AVX2 and FMA checked above; 64 contiguous quad slots are in bounds.
    unsafe {
        prepared.apply_block_quad_ptr::<false>(quad_out.as_mut_ptr() as *mut f64, 0, &flats);
    }
    for (got, want) in quad_out.iter().zip(&expected) {
        assert!((got - want).norm() < 1e-12);
    }

    if is_x86_feature_detected!("avx512f") {
        let mut avx512_out = state.clone();
        // SAFETY: AVX-512F checked above; 64 contiguous quad slots are in bounds.
        unsafe {
            prepared.apply_block_quad_ptr_avx512::<false>(
                avx512_out.as_mut_ptr() as *mut f64,
                0,
                &flats,
            );
        }
        for (got, want) in avx512_out.iter().zip(&expected) {
            assert!((got - want).norm() < 1e-12);
        }
    }

    // Exercise REAL = true directly across single, pair, quad, and AVX-512 kernels.
    let s_real: [[Complex64; 16]; 16] =
        std::array::from_fn(|r| std::array::from_fn(|c| Complex64::new(s[r][c].re, 0.0)));
    // SAFETY: AVX2 and FMA checked above; AVX2 implies AVX.
    let prepared_real = unsafe { PreparedKraus2q::new(&s_real) };
    assert!(prepared_real.is_real());

    let mut real_expected = state.clone();
    for offset in 0..4 {
        // SAFETY: AVX2 and FMA checked above; all 16 slots are in bounds for 256 elements.
        unsafe {
            prepared_real.apply_block_ptr::<true>(
                real_expected.as_mut_ptr() as *mut f64,
                offset,
                &flats,
            );
        }
    }
    let mut real_ref = state.clone();
    for offset in 0..4 {
        // SAFETY: AVX2 and FMA checked above; all 16 slots are in bounds for 256 elements.
        unsafe {
            prepared_real.apply_block_ptr::<false>(
                real_ref.as_mut_ptr() as *mut f64,
                offset,
                &flats,
            );
        }
    }
    for (got, want) in real_expected.iter().zip(&real_ref) {
        assert!((got - want).norm() < 1e-12);
    }

    let mut real_pair = state.clone();
    for offset in [0usize, 2] {
        // SAFETY: AVX2 and FMA checked above; 32 contiguous pair slots are in bounds.
        unsafe {
            prepared_real.apply_block_pair_ptr::<true>(
                real_pair.as_mut_ptr() as *mut f64,
                offset,
                &flats,
            );
        }
    }
    for (got, want) in real_pair.iter().zip(&real_expected) {
        assert!((got - want).norm() < 1e-12);
    }

    let mut real_quad = state.clone();
    // SAFETY: AVX2 and FMA checked above; 64 contiguous quad slots are in bounds.
    unsafe {
        prepared_real.apply_block_quad_ptr::<true>(real_quad.as_mut_ptr() as *mut f64, 0, &flats);
    }
    for (got, want) in real_quad.iter().zip(&real_expected) {
        assert!((got - want).norm() < 1e-12);
    }

    if is_x86_feature_detected!("avx512f") {
        let mut real_avx512 = state;
        // SAFETY: AVX-512F checked above; 64 contiguous quad slots are in bounds.
        unsafe {
            prepared_real.apply_block_quad_ptr_avx512::<true>(
                real_avx512.as_mut_ptr() as *mut f64,
                0,
                &flats,
            );
        }
        for (got, want) in real_avx512.iter().zip(&real_expected) {
            assert!((got - want).norm() < 1e-12);
        }
    }
}

// Completeness tripwire: pin the count of `#[target_feature]` kernels so adding
// one without a paired per-tier test fails here. Reads source text only, so it
// runs on every arch.
#[test]
fn target_feature_kernel_count_is_pinned() {
    // Split the needle so this test's own source does not self-count.
    let needle = concat!("target_feature", "(enable");
    let root = env!("CARGO_MANIFEST_DIR");
    // Per-file expected counts; the breakdown makes a drift easy to localise.
    let expected: [(&str, usize); 23] = [
        ("src/backend/simd/mod.rs", 3),
        ("src/backend/simd/gate1q.rs", 18),
        ("src/backend/simd/gate2q.rs", 8),
        ("src/backend/simd/gate2q_structured.rs", 8),
        ("src/backend/simd/kraus.rs", 6),
        ("src/backend/simd/reg3q.rs", 1),
        ("src/backend/simd/slice.rs", 21),
        ("src/backend/simd/walsh.rs", 2),
        ("src/backend/word_ops.rs", 3),
        ("src/backend/stabilizer/kernels/simd.rs", 5),
        ("src/backend/statevector/kernels/mod.rs", 2),
        ("src/backend/statevector/kernels/batch_tables/mod.rs", 4),
        ("src/backend/statevector/kernels/pauli_rot.rs", 4),
        ("src/backend/statevector/kernels/qft/mod.rs", 0),
        ("src/backend/statevector/kernels/qft/bit_reverse.rs", 0),
        ("src/backend/statevector/kernels/qft/gather.rs", 6),
        ("src/backend/statevector/kernels/qft/radix2.rs", 8),
        ("src/backend/statevector/kernels/qft/radix4.rs", 13),
        ("src/backend/statevector/kernels/tiling.rs", 0),
        ("src/engines/compiled/accumulator.rs", 2),
        ("src/engines/compiled/bts.rs", 4),
        ("src/engines/compiled/propagation.rs", 14),
        ("src/rng/mod.rs", 4),
    ];
    for (file, want) in expected {
        let path = format!("{root}/{file}");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        let got = text.matches(needle).count();
        assert_eq!(
            got, want,
            "{file} has {got} `#[target_feature]` kernels, pinned at {want}. \
             If you added or removed a tiered kernel, add/adjust its per-tier \
             equivalence test and update this pin."
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn simd_tier_matches_word_tier() {
    let expected = if has_avx2_fma() && word_tier() == WordTier::Avx512 {
        SimdTier::Avx512
    } else if has_avx2_fma() {
        SimdTier::Avx2Fma
    } else if has_fma() {
        SimdTier::Fma
    } else {
        SimdTier::Sse2
    };
    assert_eq!(simd_tier(), expected);
    assert_eq!(
        simd_tier() == SimdTier::Avx512,
        has_avx2_fma() && word_tier() == WordTier::Avx512
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn structured_2q_kernels_match_reference_all_pairings_and_orientations() {
    use crate::gates::{Block2x2Pairing, Matrix4Structure, classify_4x4_structure};

    let z = c(0.0, 0.0);
    let p0 = Complex64::from_polar(1.0, 0.31);
    let p1 = Complex64::from_polar(1.0, -0.77);
    let p2 = Complex64::from_polar(1.0, 1.23);
    let p3 = Complex64::from_polar(1.0, -2.11);
    let diag = [[p0, z, z, z], [z, p1, z, z], [z, z, p2, z], [z, z, z, p3]];
    assert!(matches!(
        classify_4x4_structure(&diag),
        Matrix4Structure::Diagonal(_)
    ));

    let mono_phased = [[z, z, p0, z], [p1, z, z, z], [z, z, z, p2], [z, p3, z, z]];
    assert!(matches!(
        classify_4x4_structure(&mono_phased),
        Matrix4Structure::Monomial { .. }
    ));

    let b0 = [
        [c(0.6, 0.2), c(-0.3, 0.714142842854285)],
        [c(0.3, 0.714142842854285), c(0.6, -0.2)],
    ];
    let b1 = [
        [c(0.5, -0.4), c(0.4, 0.6557438524302)],
        [c(-0.4, 0.6557438524302), c(0.5, 0.4)],
    ];
    let build_block = |pairing: Block2x2Pairing| {
        let mut m = [[z; 4]; 4];
        let (pa, pb) = match pairing {
            Block2x2Pairing::Low => ([0, 1], [2, 3]),
            Block2x2Pairing::High => ([0, 2], [1, 3]),
            Block2x2Pairing::Fsim => ([0, 3], [1, 2]),
        };
        for r in 0..2 {
            for col in 0..2 {
                m[pa[r]][pa[col]] = b0[r][col];
                m[pb[r]][pb[col]] = b1[r][col];
            }
        }
        m
    };
    let block_low = build_block(Block2x2Pairing::Low);
    let block_high = build_block(Block2x2Pairing::High);
    let block_fsim = build_block(Block2x2Pairing::Fsim);
    assert!(matches!(
        classify_4x4_structure(&block_low),
        Matrix4Structure::Block2x2 {
            pairing: Block2x2Pairing::Low,
            ..
        }
    ));
    assert!(matches!(
        classify_4x4_structure(&block_high),
        Matrix4Structure::Block2x2 {
            pairing: Block2x2Pairing::High,
            ..
        }
    ));
    assert!(matches!(
        classify_4x4_structure(&block_fsim),
        Matrix4Structure::Block2x2 {
            pairing: Block2x2Pairing::Fsim,
            ..
        }
    ));

    let mats = [
        ("diag", diag),
        ("cx", cx_4x4()),
        ("mono_phased", mono_phased),
        ("block_low", block_low),
        ("block_high", block_high),
        ("block_fsim", block_fsim),
        ("dense", dense_4x4()),
    ];
    for n in [2usize, 4, 6] {
        let dim = 1usize << n;
        let base_state: Vec<Complex64> = (0..dim)
            .map(|i| {
                c(
                    ((i * 37 + 5) % 97) as f64 * 0.01 - 0.5,
                    ((i * 19 + 11) % 89) as f64 * 0.01 - 0.4,
                )
            })
            .collect();
        let pairs: Vec<(usize, usize)> = if n == 2 {
            vec![(0, 1), (1, 0)]
        } else {
            vec![
                (0, 1),
                (1, 0),
                (0, 3),
                (3, 0),
                (1, 3),
                (3, 1),
                (2, n - 1),
                (n - 1, 2),
            ]
        };
        for (name, mat) in &mats {
            let prepared = PreparedGate2q::new(mat);
            for &(q0, q1) in &pairs {
                let mut expected = base_state.clone();
                apply_2q_reference(&mut expected, mat, q0, q1);

                let mut got_full = base_state.clone();
                prepared.apply_full(&mut got_full, n, q0, q1);
                assert_state_close(
                    &got_full,
                    &expected,
                    &format!("{name} full n={n} ({q0},{q1})"),
                );

                let mut got_tiled = base_state.clone();
                prepared.apply_tiled(&mut got_tiled, n, q0, q1);
                assert_state_close(
                    &got_tiled,
                    &expected,
                    &format!("{name} tiled n={n} ({q0},{q1})"),
                );

                #[cfg(feature = "parallel")]
                {
                    let mut got_groups = base_state.clone();
                    let n_iter = dim >> 2;
                    let half = (n_iter / 2).max(1);
                    let mut first = 0;
                    while first < n_iter {
                        // SAFETY: disjoint aligned ranges covering `got_groups`.
                        unsafe {
                            prepared.apply_groups_ptr(
                                got_groups.as_mut_ptr() as *mut f64,
                                first,
                                half,
                                q0,
                                q1,
                            );
                        }
                        first += half;
                    }
                    assert_state_close(
                        &got_groups,
                        &expected,
                        &format!("{name} groups n={n} ({q0},{q1})"),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn reg3q_in_register_matches_scalar_all_ops() {
    use crate::gates::Gate;
    let m0 = Gate::Rx(0.41).matrix_2x2();
    let m1 = Gate::Ry(-0.73).matrix_2x2();
    let m2 = crate::gates::mat_mul_2x2(&Gate::Rz(0.55).matrix_2x2(), &Gate::H.matrix_2x2());
    let ops = vec![
        Reg3qOp::Gate1q { q: 0, m: m0 },
        Reg3qOp::Gate1q { q: 1, m: m1 },
        Reg3qOp::Gate1q { q: 2, m: m2 },
        Reg3qOp::Cx {
            control: 0,
            target: 1,
        },
        Reg3qOp::Cx {
            control: 1,
            target: 0,
        },
        Reg3qOp::Cx {
            control: 0,
            target: 2,
        },
        Reg3qOp::Cx {
            control: 2,
            target: 0,
        },
        Reg3qOp::Cx {
            control: 1,
            target: 2,
        },
        Reg3qOp::Cx {
            control: 2,
            target: 1,
        },
        Reg3qOp::Swap { lo: 0, hi: 1 },
        Reg3qOp::Swap { lo: 0, hi: 2 },
        Reg3qOp::Swap { lo: 1, hi: 2 },
        Reg3qOp::Gate1q { q: 0, m: m2 },
        Reg3qOp::Gate1q { q: 1, m: m0 },
        Reg3qOp::Gate1q { q: 2, m: m1 },
    ];
    for len in [8usize, 64, 256] {
        let base: Vec<Complex64> = (0..len)
            .map(|i| {
                c(
                    ((i * 29 + 3) % 71) as f64 * 0.02 - 0.7,
                    ((i * 13 + 7) % 67) as f64 * 0.02 - 0.6,
                )
            })
            .collect();
        let mut expected = base.clone();
        for op in &ops {
            match *op {
                Reg3qOp::Gate1q { q, m } => {
                    let bit = 1usize << q;
                    for blk in expected.as_chunks_mut::<8>().0 {
                        for i in 0..8 {
                            if i & bit == 0 {
                                let (a, b) = (blk[i], blk[i | bit]);
                                blk[i] = m[0][0] * a + m[0][1] * b;
                                blk[i | bit] = m[1][0] * a + m[1][1] * b;
                            }
                        }
                    }
                }
                Reg3qOp::Cx { control, target } => {
                    let cb = 1usize << control;
                    let tb = 1usize << target;
                    for blk in expected.as_chunks_mut::<8>().0 {
                        for i in 0..8 {
                            if (i & cb) != 0 && (i & tb) == 0 {
                                blk.swap(i, i | tb);
                            }
                        }
                    }
                }
                Reg3qOp::Swap { lo, hi } => {
                    let lb = 1usize << lo;
                    let hb = 1usize << hi;
                    for blk in expected.as_chunks_mut::<8>().0 {
                        for i in 0..8 {
                            if (i & lb) != 0 && (i & hb) == 0 {
                                blk.swap(i, i ^ lb ^ hb);
                            }
                        }
                    }
                }
            }
        }
        let mut got = base;
        apply_reg3q_tile(&mut got, &ops);
        assert_state_close(&got, &expected, &format!("reg3q len={len}"));
    }
}
