//! Structured x86_64 two-qubit gate kernels (`Diagonal`, `Monomial`, and `Block2x2`)
//! dispatched from [`super::gate2q::PreparedGate2q`].

use std::arch::x86_64::*;

use num_complex::Complex64;

use crate::gates::{Block2x2Pairing, Matrix4Structure};

use super::gate2q::for_each_2q_base;
use super::{SimdTier, avx2_2q_enabled, complex_mul_avx2fma, complex_mul_fma};

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn apply_2x2_block_avx2(
    a0: __m256d,
    a1: __m256d,
    r00: __m256d,
    i00: __m256d,
    r01: __m256d,
    i01: __m256d,
    r10: __m256d,
    i10: __m256d,
    r11: __m256d,
    i11: __m256d,
) -> (__m256d, __m256d) {
    let af0 = _mm256_permute_pd(a0, 0b0101);
    let af1 = _mm256_permute_pd(a1, 0b0101);
    let o0 = _mm256_addsub_pd(
        _mm256_fmadd_pd(r01, a1, _mm256_mul_pd(r00, a0)),
        _mm256_fmadd_pd(i01, af1, _mm256_mul_pd(i00, af0)),
    );
    let o1 = _mm256_addsub_pd(
        _mm256_fmadd_pd(r11, a1, _mm256_mul_pd(r10, a0)),
        _mm256_fmadd_pd(i11, af1, _mm256_mul_pd(i10, af0)),
    );
    (o0, o1)
}

#[inline]
#[target_feature(enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_2x2_block_fma(
    a0: __m128d,
    a1: __m128d,
    r00: __m128d,
    i00: __m128d,
    r01: __m128d,
    i01: __m128d,
    r10: __m128d,
    i10: __m128d,
    r11: __m128d,
    i11: __m128d,
) -> (__m128d, __m128d) {
    let af0 = _mm_shuffle_pd(a0, a0, 0b01);
    let af1 = _mm_shuffle_pd(a1, a1, 0b01);
    let o0 = _mm_addsub_pd(
        _mm_fmadd_pd(r01, a1, _mm_mul_pd(r00, a0)),
        _mm_fmadd_pd(i01, af1, _mm_mul_pd(i00, af0)),
    );
    let o1 = _mm_addsub_pd(
        _mm_fmadd_pd(r11, a1, _mm_mul_pd(r10, a0)),
        _mm_fmadd_pd(i11, af1, _mm_mul_pd(i10, af0)),
    );
    (o0, o1)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn apply_diag_2q_avx2(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    d: [Complex64; 4],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        if lo == 0 {
            let (p0, p1, p2, p3) = if mask0 < mask1 {
                (d[0], d[2], d[1], d[3])
            } else {
                (d[0], d[1], d[2], d[3])
            };
            let lo_rr = _mm256_set_pd(p1.re, p1.re, p0.re, p0.re);
            let lo_ii = _mm256_set_pd(p1.im, p1.im, p0.im, p0.im);
            let hi_rr = _mm256_set_pd(p3.re, p3.re, p2.re, p2.re);
            let hi_ii = _mm256_set_pd(p3.im, p3.im, p2.im, p2.im);
            let hi_off = mask0.max(mask1) * 2;
            for_each_2q_base(n_iter, lo, hi, 1, |base| {
                let p_lo = state.add(base * 2);
                let p_hi = p_lo.add(hi_off);
                let v_lo = _mm256_loadu_pd(p_lo);
                let v_hi = _mm256_loadu_pd(p_hi);
                _mm256_storeu_pd(p_lo, complex_mul_avx2fma(lo_rr, lo_ii, v_lo));
                _mm256_storeu_pd(p_hi, complex_mul_avx2fma(hi_rr, hi_ii, v_hi));
            });
            return;
        }
        let rr = [
            _mm256_set1_pd(d[0].re),
            _mm256_set1_pd(d[1].re),
            _mm256_set1_pd(d[2].re),
            _mm256_set1_pd(d[3].re),
        ];
        let ii = [
            _mm256_set1_pd(d[0].im),
            _mm256_set1_pd(d[1].im),
            _mm256_set1_pd(d[2].im),
            _mm256_set1_pd(d[3].im),
        ];
        for_each_2q_base(n_iter, lo, hi, 2, |base| {
            let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
            for r in 0..4 {
                let p = state.add(i[r] * 2);
                let v = _mm256_loadu_pd(p);
                _mm256_storeu_pd(p, complex_mul_avx2fma(rr[r], ii[r], v));
            }
        });
    }
}

#[target_feature(enable = "fma")]
unsafe fn apply_diag_2q_fma(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    d: [Complex64; 4],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let rr = [
            _mm_set1_pd(d[0].re),
            _mm_set1_pd(d[1].re),
            _mm_set1_pd(d[2].re),
            _mm_set1_pd(d[3].re),
        ];
        let ii = [
            _mm_set1_pd(d[0].im),
            _mm_set1_pd(d[1].im),
            _mm_set1_pd(d[2].im),
            _mm_set1_pd(d[3].im),
        ];
        for_each_2q_base(n_iter, lo, hi, 1, |base| {
            let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
            for r in 0..4 {
                let p = state.add(i[r] * 2);
                let v = _mm_loadu_pd(p);
                _mm_storeu_pd(p, complex_mul_fma(rr[r], ii[r], v));
            }
        });
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_mono_2q_avx2(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    src: [u8; 4],
    scale: [Complex64; 4],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let unit = scale
            .iter()
            .all(|c| (c.re - 1.0).abs() <= 1e-14 && c.im.abs() <= 1e-14);
        let s0i = src[0] as usize;
        let s1i = src[1] as usize;
        let s2i = src[2] as usize;
        let s3i = src[3] as usize;
        if lo == 0 {
            apply_mono_2q_fma(state, n_iter, lo, hi, mask0, mask1, src, scale);
            return;
        }
        if unit {
            for_each_2q_base(n_iter, lo, hi, 2, |base| {
                let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
                let v = [
                    _mm256_loadu_pd(state.add(i[0] * 2)),
                    _mm256_loadu_pd(state.add(i[1] * 2)),
                    _mm256_loadu_pd(state.add(i[2] * 2)),
                    _mm256_loadu_pd(state.add(i[3] * 2)),
                ];
                _mm256_storeu_pd(state.add(i[0] * 2), v[s0i]);
                _mm256_storeu_pd(state.add(i[1] * 2), v[s1i]);
                _mm256_storeu_pd(state.add(i[2] * 2), v[s2i]);
                _mm256_storeu_pd(state.add(i[3] * 2), v[s3i]);
            });
            return;
        }
        let rr = [
            _mm256_set1_pd(scale[0].re),
            _mm256_set1_pd(scale[1].re),
            _mm256_set1_pd(scale[2].re),
            _mm256_set1_pd(scale[3].re),
        ];
        let ii = [
            _mm256_set1_pd(scale[0].im),
            _mm256_set1_pd(scale[1].im),
            _mm256_set1_pd(scale[2].im),
            _mm256_set1_pd(scale[3].im),
        ];
        for_each_2q_base(n_iter, lo, hi, 2, |base| {
            let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
            let v = [
                _mm256_loadu_pd(state.add(i[0] * 2)),
                _mm256_loadu_pd(state.add(i[1] * 2)),
                _mm256_loadu_pd(state.add(i[2] * 2)),
                _mm256_loadu_pd(state.add(i[3] * 2)),
            ];
            _mm256_storeu_pd(
                state.add(i[0] * 2),
                complex_mul_avx2fma(rr[0], ii[0], v[s0i]),
            );
            _mm256_storeu_pd(
                state.add(i[1] * 2),
                complex_mul_avx2fma(rr[1], ii[1], v[s1i]),
            );
            _mm256_storeu_pd(
                state.add(i[2] * 2),
                complex_mul_avx2fma(rr[2], ii[2], v[s2i]),
            );
            _mm256_storeu_pd(
                state.add(i[3] * 2),
                complex_mul_avx2fma(rr[3], ii[3], v[s3i]),
            );
        });
    }
}

#[target_feature(enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_mono_2q_fma(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    src: [u8; 4],
    scale: [Complex64; 4],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let unit = scale
            .iter()
            .all(|c| (c.re - 1.0).abs() <= 1e-14 && c.im.abs() <= 1e-14);
        let s0i = src[0] as usize;
        let s1i = src[1] as usize;
        let s2i = src[2] as usize;
        let s3i = src[3] as usize;
        if unit {
            for_each_2q_base(n_iter, lo, hi, 1, |base| {
                let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
                let v = [
                    _mm_loadu_pd(state.add(i[0] * 2)),
                    _mm_loadu_pd(state.add(i[1] * 2)),
                    _mm_loadu_pd(state.add(i[2] * 2)),
                    _mm_loadu_pd(state.add(i[3] * 2)),
                ];
                _mm_storeu_pd(state.add(i[0] * 2), v[s0i]);
                _mm_storeu_pd(state.add(i[1] * 2), v[s1i]);
                _mm_storeu_pd(state.add(i[2] * 2), v[s2i]);
                _mm_storeu_pd(state.add(i[3] * 2), v[s3i]);
            });
            return;
        }
        let rr = [
            _mm_set1_pd(scale[0].re),
            _mm_set1_pd(scale[1].re),
            _mm_set1_pd(scale[2].re),
            _mm_set1_pd(scale[3].re),
        ];
        let ii = [
            _mm_set1_pd(scale[0].im),
            _mm_set1_pd(scale[1].im),
            _mm_set1_pd(scale[2].im),
            _mm_set1_pd(scale[3].im),
        ];
        for_each_2q_base(n_iter, lo, hi, 1, |base| {
            let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
            let v = [
                _mm_loadu_pd(state.add(i[0] * 2)),
                _mm_loadu_pd(state.add(i[1] * 2)),
                _mm_loadu_pd(state.add(i[2] * 2)),
                _mm_loadu_pd(state.add(i[3] * 2)),
            ];
            _mm_storeu_pd(state.add(i[0] * 2), complex_mul_fma(rr[0], ii[0], v[s0i]));
            _mm_storeu_pd(state.add(i[1] * 2), complex_mul_fma(rr[1], ii[1], v[s1i]));
            _mm_storeu_pd(state.add(i[2] * 2), complex_mul_fma(rr[2], ii[2], v[s2i]));
            _mm_storeu_pd(state.add(i[3] * 2), complex_mul_fma(rr[3], ii[3], v[s3i]));
        });
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_block2x2_2q_avx2(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    pairing: Block2x2Pairing,
    b0: [[Complex64; 2]; 2],
    b1: [[Complex64; 2]; 2],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        if lo == 0 && n_iter < 2 {
            apply_block2x2_2q_fma(state, n_iter, lo, hi, mask0, mask1, pairing, b0, b1);
            return;
        }
        let ((p0, p1), (q0_i, q1_i)) = match pairing {
            Block2x2Pairing::Low => ((0, 1), (2, 3)),
            Block2x2Pairing::High => ((0, 2), (1, 3)),
            Block2x2Pairing::Fsim => ((0, 3), (1, 2)),
        };
        let a_r00 = _mm256_set1_pd(b0[0][0].re);
        let a_i00 = _mm256_set1_pd(b0[0][0].im);
        let a_r01 = _mm256_set1_pd(b0[0][1].re);
        let a_i01 = _mm256_set1_pd(b0[0][1].im);
        let a_r10 = _mm256_set1_pd(b0[1][0].re);
        let a_i10 = _mm256_set1_pd(b0[1][0].im);
        let a_r11 = _mm256_set1_pd(b0[1][1].re);
        let a_i11 = _mm256_set1_pd(b0[1][1].im);

        let b_r00 = _mm256_set1_pd(b1[0][0].re);
        let b_i00 = _mm256_set1_pd(b1[0][0].im);
        let b_r01 = _mm256_set1_pd(b1[0][1].re);
        let b_i01 = _mm256_set1_pd(b1[0][1].im);
        let b_r10 = _mm256_set1_pd(b1[1][0].re);
        let b_i10 = _mm256_set1_pd(b1[1][0].im);
        let b_r11 = _mm256_set1_pd(b1[1][1].re);
        let b_i11 = _mm256_set1_pd(b1[1][1].im);

        if lo == 0 {
            let q0_is_lo = mask0 < mask1;
            let mask_hi = mask0.max(mask1);
            let run_pair = |pa_lo: *mut f64, pb_lo: *mut f64, pa_hi: *mut f64, pb_hi: *mut f64| {
                let va_lo = _mm256_loadu_pd(pa_lo);
                let vb_lo = _mm256_loadu_pd(pb_lo);
                let va_hi = _mm256_loadu_pd(pa_hi);
                let vb_hi = _mm256_loadu_pd(pb_hi);
                let x_00 = _mm256_permute2f128_pd(va_lo, vb_lo, 0x20);
                let x_10 = _mm256_permute2f128_pd(va_lo, vb_lo, 0x31);
                let x_01 = _mm256_permute2f128_pd(va_hi, vb_hi, 0x20);
                let x_11 = _mm256_permute2f128_pd(va_hi, vb_hi, 0x31);
                let mut s = if q0_is_lo {
                    [x_00, x_01, x_10, x_11]
                } else {
                    [x_00, x_10, x_01, x_11]
                };
                let (o0, o1) = apply_2x2_block_avx2(
                    s[p0], s[p1], a_r00, a_i00, a_r01, a_i01, a_r10, a_i10, a_r11, a_i11,
                );
                let (o2, o3) = apply_2x2_block_avx2(
                    s[q0_i], s[q1_i], b_r00, b_i00, b_r01, b_i01, b_r10, b_i10, b_r11, b_i11,
                );
                s[p0] = o0;
                s[p1] = o1;
                s[q0_i] = o2;
                s[q1_i] = o3;
                let (o_00, o_10, o_01, o_11) = if q0_is_lo {
                    (s[0], s[2], s[1], s[3])
                } else {
                    (s[0], s[1], s[2], s[3])
                };
                _mm256_storeu_pd(pa_lo, _mm256_permute2f128_pd(o_00, o_10, 0x20));
                _mm256_storeu_pd(pb_lo, _mm256_permute2f128_pd(o_00, o_10, 0x31));
                _mm256_storeu_pd(pa_hi, _mm256_permute2f128_pd(o_01, o_11, 0x20));
                _mm256_storeu_pd(pb_hi, _mm256_permute2f128_pd(o_01, o_11, 0x31));
            };
            if hi == 1 {
                let mut k = 0;
                while k < n_iter {
                    let p = state.add(k * 8);
                    run_pair(p, p.add(8), p.add(4), p.add(12));
                    k += 2;
                }
            } else {
                let b_len = 1usize << (hi - 1);
                let c_len = n_iter / b_len;
                let hi_off = mask_hi * 2;
                for c in 0..c_len {
                    let cbase = c << (hi + 1);
                    let mut b = 0;
                    while b < b_len {
                        let p_lo = state.add((cbase + (b << 1)) * 2);
                        let p_hi = p_lo.add(hi_off);
                        run_pair(p_lo, p_lo.add(4), p_hi, p_hi.add(4));
                        b += 2;
                    }
                }
            }
            return;
        }
        for_each_2q_base(n_iter, lo, hi, 2, |base| {
            let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
            let v0 = _mm256_loadu_pd(state.add(i[p0] * 2));
            let v1 = _mm256_loadu_pd(state.add(i[p1] * 2));
            let (o0, o1) = apply_2x2_block_avx2(
                v0, v1, a_r00, a_i00, a_r01, a_i01, a_r10, a_i10, a_r11, a_i11,
            );
            _mm256_storeu_pd(state.add(i[p0] * 2), o0);
            _mm256_storeu_pd(state.add(i[p1] * 2), o1);

            let v2 = _mm256_loadu_pd(state.add(i[q0_i] * 2));
            let v3 = _mm256_loadu_pd(state.add(i[q1_i] * 2));
            let (o2, o3) = apply_2x2_block_avx2(
                v2, v3, b_r00, b_i00, b_r01, b_i01, b_r10, b_i10, b_r11, b_i11,
            );
            _mm256_storeu_pd(state.add(i[q0_i] * 2), o2);
            _mm256_storeu_pd(state.add(i[q1_i] * 2), o3);
        });
    }
}

#[target_feature(enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_block2x2_2q_fma(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    pairing: Block2x2Pairing,
    b0: [[Complex64; 2]; 2],
    b1: [[Complex64; 2]; 2],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ((p0, p1), (q0_i, q1_i)) = match pairing {
            Block2x2Pairing::Low => ((0, 1), (2, 3)),
            Block2x2Pairing::High => ((0, 2), (1, 3)),
            Block2x2Pairing::Fsim => ((0, 3), (1, 2)),
        };
        let a_r00 = _mm_set1_pd(b0[0][0].re);
        let a_i00 = _mm_set1_pd(b0[0][0].im);
        let a_r01 = _mm_set1_pd(b0[0][1].re);
        let a_i01 = _mm_set1_pd(b0[0][1].im);
        let a_r10 = _mm_set1_pd(b0[1][0].re);
        let a_i10 = _mm_set1_pd(b0[1][0].im);
        let a_r11 = _mm_set1_pd(b0[1][1].re);
        let a_i11 = _mm_set1_pd(b0[1][1].im);

        let b_r00 = _mm_set1_pd(b1[0][0].re);
        let b_i00 = _mm_set1_pd(b1[0][0].im);
        let b_r01 = _mm_set1_pd(b1[0][1].re);
        let b_i01 = _mm_set1_pd(b1[0][1].im);
        let b_r10 = _mm_set1_pd(b1[1][0].re);
        let b_i10 = _mm_set1_pd(b1[1][0].im);
        let b_r11 = _mm_set1_pd(b1[1][1].re);
        let b_i11 = _mm_set1_pd(b1[1][1].im);

        for_each_2q_base(n_iter, lo, hi, 1, |base| {
            let i = [base, base + mask1, base + mask0, base + mask0 + mask1];
            let v0 = _mm_loadu_pd(state.add(i[p0] * 2));
            let v1 = _mm_loadu_pd(state.add(i[p1] * 2));
            let (o0, o1) = apply_2x2_block_fma(
                v0, v1, a_r00, a_i00, a_r01, a_i01, a_r10, a_i10, a_r11, a_i11,
            );
            _mm_storeu_pd(state.add(i[p0] * 2), o0);
            _mm_storeu_pd(state.add(i[p1] * 2), o1);

            let v2 = _mm_loadu_pd(state.add(i[q0_i] * 2));
            let v3 = _mm_loadu_pd(state.add(i[q1_i] * 2));
            let (o2, o3) = apply_2x2_block_fma(
                v2, v3, b_r00, b_i00, b_r01, b_i01, b_r10, b_i10, b_r11, b_i11,
            );
            _mm_storeu_pd(state.add(i[q0_i] * 2), o2);
            _mm_storeu_pd(state.add(i[q1_i] * 2), o3);
        });
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_apply_structured_x86(
    structure: Matrix4Structure,
    tier: SimdTier,
    base: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    prefer_wide: bool,
) -> bool {
    if matches!(structure, Matrix4Structure::Dense) || matches!(tier, SimdTier::Sse2) {
        return false;
    }
    let use_avx2 =
        prefer_wide && avx2_2q_enabled() && matches!(tier, SimdTier::Avx512 | SimdTier::Avx2Fma);
    // SAFETY: same contract as the enclosing unsafe fn; tier was checked at construction.
    unsafe {
        match structure {
            Matrix4Structure::Diagonal(d) => {
                if use_avx2 {
                    apply_diag_2q_avx2(base, n_iter, lo, hi, mask0, mask1, d);
                } else {
                    apply_diag_2q_fma(base, n_iter, lo, hi, mask0, mask1, d);
                }
                true
            }
            Matrix4Structure::Monomial { src, scale } => {
                if use_avx2 {
                    apply_mono_2q_avx2(base, n_iter, lo, hi, mask0, mask1, src, scale);
                } else {
                    apply_mono_2q_fma(base, n_iter, lo, hi, mask0, mask1, src, scale);
                }
                true
            }
            Matrix4Structure::Block2x2 { pairing, b0, b1 } => {
                if use_avx2 {
                    apply_block2x2_2q_avx2(base, n_iter, lo, hi, mask0, mask1, pairing, b0, b1);
                } else {
                    apply_block2x2_2q_fma(base, n_iter, lo, hi, mask0, mask1, pairing, b0, b1);
                }
                true
            }
            Matrix4Structure::Dense => false,
        }
    }
}
