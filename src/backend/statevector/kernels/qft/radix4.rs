//! Radix-4 DIF butterfly kernels (scalar, FMA, AVX2, AVX-512, NEON) and paired-stage runners.

use super::*;

/// Scalar radix-4 butterfly math. Twiddles include the `1/sqrt(2)` factor.
#[inline(always)]
pub(super) fn radix4_butterfly_values(
    a: Complex64,
    b: Complex64,
    c: Complex64,
    d: Complex64,
    w_2s_k: Complex64,
    w_2s_kps: Complex64,
    w_s_k: Complex64,
) -> (Complex64, Complex64, Complex64, Complex64) {
    let t_ac_sum = Complex64::new((a.re + c.re) * INV_SQRT2, (a.im + c.im) * INV_SQRT2);
    let t_ac_diff = (a - c) * w_2s_k;
    let t_bd_sum = Complex64::new((b.re + d.re) * INV_SQRT2, (b.im + d.im) * INV_SQRT2);
    let t_bd_diff = (b - d) * w_2s_kps;

    let oa = Complex64::new(
        (t_ac_sum.re + t_bd_sum.re) * INV_SQRT2,
        (t_ac_sum.im + t_bd_sum.im) * INV_SQRT2,
    );
    let ob = (t_ac_sum - t_bd_sum) * w_s_k;
    let oc = Complex64::new(
        (t_ac_diff.re + t_bd_diff.re) * INV_SQRT2,
        (t_ac_diff.im + t_bd_diff.im) * INV_SQRT2,
    );
    let od = (t_ac_diff - t_bd_diff) * w_s_k;
    (oa, ob, oc, od)
}

/// Apply one fused radix-4 butterfly at state index `i`.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(super) fn radix4_butterfly_scalar(
    state: &mut [Complex64],
    i: usize,
    inner_stride: usize,
    w_2s_k: Complex64,
    w_2s_kps: Complex64,
    w_s_k: Complex64,
) {
    let s = inner_stride;
    let (oa, ob, oc, od) = radix4_butterfly_values(
        state[i],
        state[i + s],
        state[i + 2 * s],
        state[i + 3 * s],
        w_2s_k,
        w_2s_kps,
        w_s_k,
    );
    state[i] = oa;
    state[i + s] = ob;
    state[i + 2 * s] = oc;
    state[i + 3 * s] = od;
}

/// Three radix-4 butterfly twiddles for one offset.
#[derive(Clone, Copy)]
#[cfg_attr(
    any(target_arch = "aarch64", not(feature = "parallel")),
    allow(dead_code)
)]
pub(super) struct Radix4Twiddles {
    pub(super) w_2s_k: Complex64,
    pub(super) w_2s_kps: Complex64,
    pub(super) w_s_k: Complex64,
}

/// Apply one radix-4 butterfly across four disjoint quarter slices.
#[inline(always)]
#[cfg_attr(
    any(target_arch = "aarch64", not(feature = "parallel")),
    allow(dead_code)
)]
pub(super) fn radix4_butterfly_quartet_scalar(
    qa: &mut [Complex64],
    qb: &mut [Complex64],
    qc: &mut [Complex64],
    qd: &mut [Complex64],
    j: usize,
    w: Radix4Twiddles,
) {
    let (oa, ob, oc, od) =
        radix4_butterfly_values(qa[j], qb[j], qc[j], qd[j], w.w_2s_k, w.w_2s_kps, w.w_s_k);
    qa[j] = oa;
    qb[j] = ob;
    qc[j] = oc;
    qd[j] = od;
}

/// FMA variant for one radix-4 butterfly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn radix4_butterfly_fma(
    base_ptr: *mut f64,
    inner_stride: usize,
    w_2s_k: Complex64,
    w_2s_kps: Complex64,
    w_s_k: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm_add_pd, _mm_loadu_pd, _mm_mul_pd, _mm_set1_pd, _mm_storeu_pd, _mm_sub_pd,
        };
        let s = inner_stride;
        let inv_sqrt2_v = _mm_set1_pd(std::f64::consts::FRAC_1_SQRT_2);

        let a_ptr = base_ptr;
        let b_ptr = base_ptr.add(s * 2);
        let c_ptr = base_ptr.add(2 * s * 2);
        let d_ptr = base_ptr.add(3 * s * 2);

        let a = _mm_loadu_pd(a_ptr);
        let b = _mm_loadu_pd(b_ptr);
        let c = _mm_loadu_pd(c_ptr);
        let d = _mm_loadu_pd(d_ptr);

        let w_2s_k_rr = _mm_set1_pd(w_2s_k.re);
        let w_2s_k_ii = _mm_set1_pd(w_2s_k.im);
        let w_2s_kps_rr = _mm_set1_pd(w_2s_kps.re);
        let w_2s_kps_ii = _mm_set1_pd(w_2s_kps.im);
        let w_s_k_rr = _mm_set1_pd(w_s_k.re);
        let w_s_k_ii = _mm_set1_pd(w_s_k.im);

        let t_ac_sum = _mm_mul_pd(_mm_add_pd(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_fma(w_2s_k_rr, w_2s_k_ii, _mm_sub_pd(a, c));
        let t_bd_sum = _mm_mul_pd(_mm_add_pd(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_fma(w_2s_kps_rr, w_2s_kps_ii, _mm_sub_pd(b, d));

        _mm_storeu_pd(
            a_ptr,
            _mm_mul_pd(_mm_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
        );
        _mm_storeu_pd(
            b_ptr,
            simd::complex_mul_fma(w_s_k_rr, w_s_k_ii, _mm_sub_pd(t_ac_sum, t_bd_sum)),
        );
        _mm_storeu_pd(
            c_ptr,
            _mm_mul_pd(_mm_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        _mm_storeu_pd(
            d_ptr,
            simd::complex_mul_fma(w_s_k_rr, w_s_k_ii, _mm_sub_pd(t_ac_diff, t_bd_diff)),
        );
    }
}

/// Twiddle pair for two adjacent radix-4 butterflies in AVX2 tests.
#[cfg(all(target_arch = "x86_64", test))]
#[derive(Clone, Copy)]
pub(super) struct Radix4TwiddlePair {
    pub(super) w_2s_k: [Complex64; 2],
    pub(super) w_2s_kps: [Complex64; 2],
    pub(super) w_s_k: [Complex64; 2],
}

/// AVX2-256 SIMD variant: processes TWO radix-4 butterflies per call (at
/// consecutive `k` and `k+1`, four complex amplitudes each, eight elements
/// total). Each load/store is one 256-bit op covering two adjacent complex
/// values (which are 32 bytes contiguous in memory). Twiddles are loaded
/// scalar-by-scalar since the inner twiddle step is 2.
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix4_butterfly_pair_avx2fma(
    base_ptr: *mut f64,
    inner_stride: usize,
    w: Radix4TwiddlePair,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set_pd, _mm256_set1_pd,
            _mm256_storeu_pd, _mm256_sub_pd,
        };
        let s = inner_stride;
        let inv_sqrt2_v = _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2);

        let a_ptr = base_ptr;
        let b_ptr = base_ptr.add(s * 2);
        let c_ptr = base_ptr.add(2 * s * 2);
        let d_ptr = base_ptr.add(3 * s * 2);

        let a = _mm256_loadu_pd(a_ptr);
        let b = _mm256_loadu_pd(b_ptr);
        let c = _mm256_loadu_pd(c_ptr);
        let d = _mm256_loadu_pd(d_ptr);

        // c_rr layout: [w0.re, w0.re, w1.re, w1.re], broadcasts each twiddle's
        // real part to the two lanes corresponding to that butterfly's complex.
        let [w_2s_k0, w_2s_k1] = w.w_2s_k;
        let [w_2s_kps0, w_2s_kps1] = w.w_2s_kps;
        let [w_s_k0, w_s_k1] = w.w_s_k;
        let w_2s_k_rr = _mm256_set_pd(w_2s_k1.re, w_2s_k1.re, w_2s_k0.re, w_2s_k0.re);
        let w_2s_k_ii = _mm256_set_pd(w_2s_k1.im, w_2s_k1.im, w_2s_k0.im, w_2s_k0.im);
        let w_2s_kps_rr = _mm256_set_pd(w_2s_kps1.re, w_2s_kps1.re, w_2s_kps0.re, w_2s_kps0.re);
        let w_2s_kps_ii = _mm256_set_pd(w_2s_kps1.im, w_2s_kps1.im, w_2s_kps0.im, w_2s_kps0.im);
        let w_s_k_rr = _mm256_set_pd(w_s_k1.re, w_s_k1.re, w_s_k0.re, w_s_k0.re);
        let w_s_k_ii = _mm256_set_pd(w_s_k1.im, w_s_k1.im, w_s_k0.im, w_s_k0.im);

        let t_ac_sum = _mm256_mul_pd(_mm256_add_pd(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_avx2fma(w_2s_k_rr, w_2s_k_ii, _mm256_sub_pd(a, c));
        let t_bd_sum = _mm256_mul_pd(_mm256_add_pd(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_avx2fma(w_2s_kps_rr, w_2s_kps_ii, _mm256_sub_pd(b, d));

        _mm256_storeu_pd(
            a_ptr,
            _mm256_mul_pd(_mm256_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
        );
        _mm256_storeu_pd(
            b_ptr,
            simd::complex_mul_avx2fma(w_s_k_rr, w_s_k_ii, _mm256_sub_pd(t_ac_sum, t_bd_sum)),
        );
        _mm256_storeu_pd(
            c_ptr,
            _mm256_mul_pd(_mm256_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        _mm256_storeu_pd(
            d_ptr,
            simd::complex_mul_avx2fma(w_s_k_rr, w_s_k_ii, _mm256_sub_pd(t_ac_diff, t_bd_diff)),
        );
    }
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix4_butterfly_pair_slices_avx2fma(
    a_ptr: *mut f64,
    b_ptr: *mut f64,
    c_ptr: *mut f64,
    d_ptr: *mut f64,
    w: Radix4TwiddlePair,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set_pd, _mm256_set1_pd,
            _mm256_storeu_pd, _mm256_sub_pd,
        };
        let inv_sqrt2_v = _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2);

        let a = _mm256_loadu_pd(a_ptr);
        let b = _mm256_loadu_pd(b_ptr);
        let c = _mm256_loadu_pd(c_ptr);
        let d = _mm256_loadu_pd(d_ptr);

        let [w_2s_k0, w_2s_k1] = w.w_2s_k;
        let [w_2s_kps0, w_2s_kps1] = w.w_2s_kps;
        let [w_s_k0, w_s_k1] = w.w_s_k;
        let w_2s_k_rr = _mm256_set_pd(w_2s_k1.re, w_2s_k1.re, w_2s_k0.re, w_2s_k0.re);
        let w_2s_k_ii = _mm256_set_pd(w_2s_k1.im, w_2s_k1.im, w_2s_k0.im, w_2s_k0.im);
        let w_2s_kps_rr = _mm256_set_pd(w_2s_kps1.re, w_2s_kps1.re, w_2s_kps0.re, w_2s_kps0.re);
        let w_2s_kps_ii = _mm256_set_pd(w_2s_kps1.im, w_2s_kps1.im, w_2s_kps0.im, w_2s_kps0.im);
        let w_s_k_rr = _mm256_set_pd(w_s_k1.re, w_s_k1.re, w_s_k0.re, w_s_k0.re);
        let w_s_k_ii = _mm256_set_pd(w_s_k1.im, w_s_k1.im, w_s_k0.im, w_s_k0.im);

        let t_ac_sum = _mm256_mul_pd(_mm256_add_pd(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_avx2fma(w_2s_k_rr, w_2s_k_ii, _mm256_sub_pd(a, c));
        let t_bd_sum = _mm256_mul_pd(_mm256_add_pd(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_avx2fma(w_2s_kps_rr, w_2s_kps_ii, _mm256_sub_pd(b, d));

        _mm256_storeu_pd(
            a_ptr,
            _mm256_mul_pd(_mm256_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
        );
        _mm256_storeu_pd(
            b_ptr,
            simd::complex_mul_avx2fma(w_s_k_rr, w_s_k_ii, _mm256_sub_pd(t_ac_sum, t_bd_sum)),
        );
        _mm256_storeu_pd(
            c_ptr,
            _mm256_mul_pd(_mm256_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        _mm256_storeu_pd(
            d_ptr,
            simd::complex_mul_avx2fma(w_s_k_rr, w_s_k_ii, _mm256_sub_pd(t_ac_diff, t_bd_diff)),
        );
    }
}

/// Radix-4 DIF butterflies at two consecutive offsets with each twiddle pair packed in one
/// register, as [`twiddle_pair_avx2`] returns it.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn radix4_butterfly_pair_packed_avx2fma(
    a_ptr: *mut f64,
    b_ptr: *mut f64,
    c_ptr: *mut f64,
    d_ptr: *mut f64,
    w_2s_k: std::arch::x86_64::__m256d,
    w_2s_kps: std::arch::x86_64::__m256d,
    w_s_k: std::arch::x86_64::__m256d,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_movedup_pd, _mm256_mul_pd, _mm256_permute_pd,
            _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
        };
        macro_rules! parts {
            ($w:expr) => {
                (_mm256_movedup_pd($w), _mm256_permute_pd($w, 0b1111))
            };
        }
        let inv_sqrt2_v = _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
        let (w_2s_k_rr, w_2s_k_ii) = parts!(w_2s_k);
        let (w_2s_kps_rr, w_2s_kps_ii) = parts!(w_2s_kps);
        let (w_s_k_rr, w_s_k_ii) = parts!(w_s_k);

        let a = _mm256_loadu_pd(a_ptr);
        let b = _mm256_loadu_pd(b_ptr);
        let c = _mm256_loadu_pd(c_ptr);
        let d = _mm256_loadu_pd(d_ptr);

        let t_ac_sum = _mm256_mul_pd(_mm256_add_pd(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_avx2fma(w_2s_k_rr, w_2s_k_ii, _mm256_sub_pd(a, c));
        let t_bd_sum = _mm256_mul_pd(_mm256_add_pd(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_avx2fma(w_2s_kps_rr, w_2s_kps_ii, _mm256_sub_pd(b, d));

        _mm256_storeu_pd(
            a_ptr,
            _mm256_mul_pd(_mm256_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
        );
        _mm256_storeu_pd(
            b_ptr,
            simd::complex_mul_avx2fma(w_s_k_rr, w_s_k_ii, _mm256_sub_pd(t_ac_sum, t_bd_sum)),
        );
        _mm256_storeu_pd(
            c_ptr,
            _mm256_mul_pd(_mm256_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        _mm256_storeu_pd(
            d_ptr,
            simd::complex_mul_avx2fma(w_s_k_rr, w_s_k_ii, _mm256_sub_pd(t_ac_diff, t_bd_diff)),
        );
    }
}

/// Pack twiddles `k * step` and `(k + 1) * step` into one 256-bit register.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn twiddle_pair_avx2(
    twiddles: *const Complex64,
    k: usize,
    step: usize,
) -> std::arch::x86_64::__m256d {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{_mm_loadu_pd, _mm256_loadu_pd, _mm256_set_m128d};
        if step == 1 {
            _mm256_loadu_pd(twiddles.add(k).cast())
        } else {
            _mm256_set_m128d(
                _mm_loadu_pd(twiddles.add((k + 1) * step).cast()),
                _mm_loadu_pd(twiddles.add(k * step).cast()),
            )
        }
    }
}

/// The pair loop of [`apply_radix4_groups`] over `groups` radix-4 groups of `s` offsets
/// starting at `base`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix4_groups_avx2fma(
    base: *mut f64,
    groups: usize,
    s: usize,
    k_base: usize,
    twiddles_scaled: &[Complex64],
    step_outer: usize,
    step_inner: usize,
) {
    assert!(s >= 2 && s.is_multiple_of(2));
    if groups == 0 {
        return;
    }
    let len = twiddles_scaled.len();
    assert!((k_base + 2 * s - 1) * step_outer < len && (k_base + s - 1) * step_inner < len);
    let twiddles = twiddles_scaled.as_ptr();
    // SAFETY: the amplitudes follow the enclosing unsafe fn's contract, and the last pair
    // reads twiddles `(k_base + 2s - 1) * step_outer` and `(k_base + s - 1) * step_inner`,
    // which the assertion bounds.
    unsafe {
        for g in 0..groups {
            let group_off = g * s * 4;
            for k_offset in (0..s).step_by(2) {
                let k = k_base + k_offset;
                let a = base.add((group_off + k_offset) * 2);
                radix4_butterfly_pair_packed_avx2fma(
                    a,
                    a.add(s * 2),
                    a.add(2 * s * 2),
                    a.add(3 * s * 2),
                    twiddle_pair_avx2(twiddles, k, step_outer),
                    twiddle_pair_avx2(twiddles, k + s, step_outer),
                    twiddle_pair_avx2(twiddles, k, step_inner),
                );
            }
        }
    }
}

/// The quad loop of [`apply_radix4_groups`] over `groups` radix-4 groups of `s` offsets
/// starting at `base`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix4_groups_avx512(
    base: *mut f64,
    groups: usize,
    s: usize,
    k_base: usize,
    twiddles_scaled: &[Complex64],
    step_outer: usize,
    step_inner: usize,
) {
    let len = twiddles_scaled.len();
    assert!((k_base + 2 * s - 1) * step_outer < len && (k_base + s - 1) * step_inner < len);
    let twiddles = twiddles_scaled.as_ptr();
    // SAFETY: the amplitudes follow the enclosing unsafe fn's contract, and the last quad
    // reads twiddles `(k_base + 2s - 1) * step_outer` and `(k_base + s - 1) * step_inner`,
    // which the assertion bounds. A checked per-element gather took 31% of a profiled
    // 22-qubit AVX-512 QFT.
    unsafe {
        for g in 0..groups {
            let group_off = g * s * 4;
            for k_offset in (0..s).step_by(4) {
                let k = k_base + k_offset;
                let a = base.add((group_off + k_offset) * 2);
                radix4_butterfly_quad_packed_avx512(
                    a,
                    a.add(s * 2),
                    a.add(2 * s * 2),
                    a.add(3 * s * 2),
                    twiddle_quad_avx512(twiddles, k, step_outer),
                    twiddle_quad_avx512(twiddles, k + s, step_outer),
                    twiddle_quad_avx512(twiddles, k, step_inner),
                );
            }
        }
    }
}

/// Pack twiddles `(k + j) * step` for `j < 4` one per lane pair. Step 1 is one load, step
/// 2 two loads and a shuffle, and a wider step four separate reads.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn twiddle_quad_avx512(
    twiddles: *const Complex64,
    k: usize,
    step: usize,
) -> std::arch::x86_64::__m512d {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{_mm512_loadu_pd, _mm512_setr_pd, _mm512_shuffle_f64x2};
        match step {
            1 => _mm512_loadu_pd(twiddles.add(k).cast()),
            2 => _mm512_shuffle_f64x2::<0xD8>(
                _mm512_loadu_pd(twiddles.add(2 * k).cast()),
                _mm512_loadu_pd(twiddles.add(2 * k + 3).cast()),
            ),
            _ => {
                let (w0, w1) = (*twiddles.add(k * step), *twiddles.add((k + 1) * step));
                let (w2, w3) = (*twiddles.add((k + 2) * step), *twiddles.add((k + 3) * step));
                _mm512_setr_pd(w0.re, w0.im, w1.re, w1.im, w2.re, w2.im, w3.re, w3.im)
            }
        }
    }
}

/// Radix-4 DIF butterflies at four consecutive offsets of four rows, `a` to `d`. Twiddle
/// `j` of each array belongs to offset `j`. Each lane runs the AVX2 pair kernel's
/// arithmetic, so the two agree bitwise.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(super) unsafe fn radix4_butterfly_quad_avx512(
    a_ptr: *mut f64,
    b_ptr: *mut f64,
    c_ptr: *mut f64,
    d_ptr: *mut f64,
    w_2s_k: &[Complex64; 4],
    w_2s_kps: &[Complex64; 4],
    w_s_k: &[Complex64; 4],
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::_mm512_loadu_pd;
        radix4_butterfly_quad_packed_avx512(
            a_ptr,
            b_ptr,
            c_ptr,
            d_ptr,
            _mm512_loadu_pd(w_2s_k.as_ptr() as *const f64),
            _mm512_loadu_pd(w_2s_kps.as_ptr() as *const f64),
            _mm512_loadu_pd(w_s_k.as_ptr() as *const f64),
        );
    }
}

/// [`radix4_butterfly_quad_avx512`] with each twiddle quad packed in one register, as
/// [`twiddle_quad_avx512`] returns it.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn radix4_butterfly_quad_packed_avx512(
    a_ptr: *mut f64,
    b_ptr: *mut f64,
    c_ptr: *mut f64,
    d_ptr: *mut f64,
    w_2s_k: std::arch::x86_64::__m512d,
    w_2s_kps: std::arch::x86_64::__m512d,
    w_s_k: std::arch::x86_64::__m512d,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm512_add_pd, _mm512_loadu_pd, _mm512_movedup_pd, _mm512_mul_pd, _mm512_permute_pd,
            _mm512_set1_pd, _mm512_storeu_pd, _mm512_sub_pd,
        };
        macro_rules! parts {
            ($w:expr) => {
                (_mm512_movedup_pd($w), _mm512_permute_pd::<0xFF>($w))
            };
        }
        let inv_sqrt2_v = _mm512_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
        let (w_2s_k_rr, w_2s_k_ii) = parts!(w_2s_k);
        let (w_2s_kps_rr, w_2s_kps_ii) = parts!(w_2s_kps);
        let (w_s_k_rr, w_s_k_ii) = parts!(w_s_k);

        let a = _mm512_loadu_pd(a_ptr);
        let b = _mm512_loadu_pd(b_ptr);
        let c = _mm512_loadu_pd(c_ptr);
        let d = _mm512_loadu_pd(d_ptr);

        let t_ac_sum = _mm512_mul_pd(_mm512_add_pd(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_avx512(w_2s_k_rr, w_2s_k_ii, _mm512_sub_pd(a, c));
        let t_bd_sum = _mm512_mul_pd(_mm512_add_pd(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_avx512(w_2s_kps_rr, w_2s_kps_ii, _mm512_sub_pd(b, d));

        _mm512_storeu_pd(
            a_ptr,
            _mm512_mul_pd(_mm512_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
        );
        _mm512_storeu_pd(
            b_ptr,
            simd::complex_mul_avx512(w_s_k_rr, w_s_k_ii, _mm512_sub_pd(t_ac_sum, t_bd_sum)),
        );
        _mm512_storeu_pd(
            c_ptr,
            _mm512_mul_pd(_mm512_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        _mm512_storeu_pd(
            d_ptr,
            simd::complex_mul_avx512(w_s_k_rr, w_s_k_ii, _mm512_sub_pd(t_ac_diff, t_bd_diff)),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_twiddle_parts(
    w: Complex64,
) -> (
    std::arch::aarch64::float64x2_t,
    std::arch::aarch64::float64x2_t,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::aarch64::{vcombine_f64, vdup_n_f64, vdupq_n_f64};
        (
            vdupq_n_f64(w.re),
            vcombine_f64(vdup_n_f64(-w.im), vdup_n_f64(w.im)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn radix4_butterfly_neon(
    base_ptr: *mut f64,
    inner_stride: usize,
    w_2s_k: Complex64,
    w_2s_kps: Complex64,
    w_s_k: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::aarch64::{
            vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64, vsubq_f64,
        };
        let s = inner_stride;
        let inv_sqrt2_v = vdupq_n_f64(std::f64::consts::FRAC_1_SQRT_2);

        let a_ptr = base_ptr;
        let b_ptr = base_ptr.add(s * 2);
        let c_ptr = base_ptr.add(2 * s * 2);
        let d_ptr = base_ptr.add(3 * s * 2);

        let a = vld1q_f64(a_ptr);
        let b = vld1q_f64(b_ptr);
        let c = vld1q_f64(c_ptr);
        let d = vld1q_f64(d_ptr);

        let (w_2s_k_rr, w_2s_k_ii_as) = neon_twiddle_parts(w_2s_k);
        let (w_2s_kps_rr, w_2s_kps_ii_as) = neon_twiddle_parts(w_2s_kps);
        let (w_s_k_rr, w_s_k_ii_as) = neon_twiddle_parts(w_s_k);

        let t_ac_sum = vmulq_f64(vaddq_f64(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_neon(w_2s_k_rr, w_2s_k_ii_as, vsubq_f64(a, c));
        let t_bd_sum = vmulq_f64(vaddq_f64(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_neon(w_2s_kps_rr, w_2s_kps_ii_as, vsubq_f64(b, d));

        vst1q_f64(a_ptr, vmulq_f64(vaddq_f64(t_ac_sum, t_bd_sum), inv_sqrt2_v));
        vst1q_f64(
            b_ptr,
            simd::complex_mul_neon(w_s_k_rr, w_s_k_ii_as, vsubq_f64(t_ac_sum, t_bd_sum)),
        );
        vst1q_f64(
            c_ptr,
            vmulq_f64(vaddq_f64(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        vst1q_f64(
            d_ptr,
            simd::complex_mul_neon(w_s_k_rr, w_s_k_ii_as, vsubq_f64(t_ac_diff, t_bd_diff)),
        );
    }
}

// Memory safety only: at stride one the butterfly touches the four amplitudes of an
// eight-double group and nothing outside it. Inputs are bounded to the unit interval
// so the solver is not asked to find an overflow or NaN in the arithmetic.
#[cfg(all(target_arch = "aarch64", kani))]
mod radix4_butterfly_neon_proofs {
    use num_complex::Complex64;

    fn any_unit() -> f64 {
        let x: f64 = kani::any();
        kani::assume(x.is_finite() && x.abs() <= 1.0);
        x
    }

    fn any_complex() -> Complex64 {
        Complex64::new(any_unit(), any_unit())
    }

    #[kani::proof]
    #[kani::unwind(9)]
    #[kani::stub(core::arch::aarch64::vfmaq_f64, crate::backend::neon_model::fmaq_f64)]
    #[kani::stub(core::arch::aarch64::vaddq_f64, crate::backend::neon_model::addq_f64)]
    #[kani::stub(core::arch::aarch64::vsubq_f64, crate::backend::neon_model::subq_f64)]
    #[kani::stub(core::arch::aarch64::vmulq_f64, crate::backend::neon_model::mulq_f64)]
    fn radix4_butterfly_neon_stays_in_bounds() {
        let mut group: [f64; 8] = std::array::from_fn(|_| any_unit());
        // SAFETY: the group holds four complex amplitudes at stride one, the shape the
        // kernel reads and writes; NEON is baseline on aarch64.
        unsafe {
            super::radix4_butterfly_neon(
                group.as_mut_ptr(),
                1,
                any_complex(),
                any_complex(),
                any_complex(),
            )
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(super) unsafe fn radix4_butterfly_slices_neon(
    a_ptr: *mut f64,
    b_ptr: *mut f64,
    c_ptr: *mut f64,
    d_ptr: *mut f64,
    w_2s_k: Complex64,
    w_2s_kps: Complex64,
    w_s_k: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::aarch64::{
            vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64, vsubq_f64,
        };
        let inv_sqrt2_v = vdupq_n_f64(std::f64::consts::FRAC_1_SQRT_2);

        let a = vld1q_f64(a_ptr);
        let b = vld1q_f64(b_ptr);
        let c = vld1q_f64(c_ptr);
        let d = vld1q_f64(d_ptr);

        let (w_2s_k_rr, w_2s_k_ii_as) = neon_twiddle_parts(w_2s_k);
        let (w_2s_kps_rr, w_2s_kps_ii_as) = neon_twiddle_parts(w_2s_kps);
        let (w_s_k_rr, w_s_k_ii_as) = neon_twiddle_parts(w_s_k);

        let t_ac_sum = vmulq_f64(vaddq_f64(a, c), inv_sqrt2_v);
        let t_ac_diff = simd::complex_mul_neon(w_2s_k_rr, w_2s_k_ii_as, vsubq_f64(a, c));
        let t_bd_sum = vmulq_f64(vaddq_f64(b, d), inv_sqrt2_v);
        let t_bd_diff = simd::complex_mul_neon(w_2s_kps_rr, w_2s_kps_ii_as, vsubq_f64(b, d));

        vst1q_f64(a_ptr, vmulq_f64(vaddq_f64(t_ac_sum, t_bd_sum), inv_sqrt2_v));
        vst1q_f64(
            b_ptr,
            simd::complex_mul_neon(w_s_k_rr, w_s_k_ii_as, vsubq_f64(t_ac_sum, t_bd_sum)),
        );
        vst1q_f64(
            c_ptr,
            vmulq_f64(vaddq_f64(t_ac_diff, t_bd_diff), inv_sqrt2_v),
        );
        vst1q_f64(
            d_ptr,
            simd::complex_mul_neon(w_s_k_rr, w_s_k_ii_as, vsubq_f64(t_ac_diff, t_bd_diff)),
        );
    }
}

#[inline]
pub(super) fn apply_radix4_groups(
    group: &mut [Complex64],
    s: usize,
    k_base: usize,
    step_outer: usize,
    step_inner: usize,
    twiddles_scaled: &[Complex64],
) {
    debug_assert_eq!(group.len() % (s * 4), 0);
    let groups = group.len() / (s * 4);

    #[cfg(target_arch = "x86_64")]
    {
        let tier = simd::simd_tier();
        if tier == simd::SimdTier::Avx512 && s >= 4 {
            // SAFETY: AVX-512F detected. Quads of adjacent offsets stay inside the same
            // radix-4 group because s is a power of two of at least four. The safe
            // alternative is the scalar radix-4 loop below, which the AVX2 path already
            // replaces for the measured QFT speedup.
            unsafe {
                radix4_groups_avx512(
                    group.as_mut_ptr() as *mut f64,
                    groups,
                    s,
                    k_base,
                    twiddles_scaled,
                    step_outer,
                    step_inner,
                )
            };
            return;
        }
        if matches!(tier, simd::SimdTier::Avx512 | simd::SimdTier::Avx2Fma) && s >= 2 {
            // SAFETY: AVX2 and FMA detected. Adjacent pairs stay inside the same radix-4
            // group because s is a power of two of at least two. The safe alternative is
            // the scalar radix-4 loop below; this SIMD path is kept because the measured
            // QFT speedup depends on avoiding scalar Complex64 arithmetic and per-pair
            // bounds checks in the fused stage-pair hot loop.
            unsafe {
                radix4_groups_avx2fma(
                    group.as_mut_ptr() as *mut f64,
                    groups,
                    s,
                    k_base,
                    twiddles_scaled,
                    step_outer,
                    step_inner,
                );
            }
            return;
        }
        if simd::has_fma() {
            // SAFETY: has_fma() is runtime checked. The safe alternative is
            // the scalar radix-4 loop below; this SIMD path is kept because the
            // measured QFT speedup depends on avoiding scalar Complex64
            // arithmetic in the fused stage-pair hot loop.
            unsafe {
                let base_ptr = group.as_mut_ptr() as *mut f64;
                for g in 0..groups {
                    let group_off = g * s * 4;
                    for k_offset in 0..s {
                        let k = k_base + k_offset;
                        let w_2s_k = twiddles_scaled[k * step_outer];
                        let w_2s_kps = twiddles_scaled[(k + s) * step_outer];
                        let w_s_k = twiddles_scaled[k * step_inner];
                        let pair_base = base_ptr.add((group_off + k_offset) * 2);
                        radix4_butterfly_fma(pair_base, s, w_2s_k, w_2s_kps, w_s_k);
                    }
                }
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64. The loop maps each radix-4
        // butterfly to four in-bounds amplitudes inside `group`; the safe
        // alternative is the scalar fallback below. This SIMD counterpart is
        // required so Apple Silicon does not pay scalar Complex64 overhead in
        // the same measured QFT hot loop as x86.
        unsafe {
            let base_ptr = group.as_mut_ptr() as *mut f64;
            for g in 0..groups {
                let group_off = g * s * 4;
                for k_offset in 0..s {
                    let k = k_base + k_offset;
                    let w_2s_k = twiddles_scaled[k * step_outer];
                    let w_2s_kps = twiddles_scaled[(k + s) * step_outer];
                    let w_s_k = twiddles_scaled[k * step_inner];
                    let pair_base = base_ptr.add((group_off + k_offset) * 2);
                    radix4_butterfly_neon(pair_base, s, w_2s_k, w_2s_kps, w_s_k);
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for g in 0..groups {
            let base = g * s * 4;
            for k_offset in 0..s {
                let k = k_base + k_offset;
                let w_2s_k = twiddles_scaled[k * step_outer];
                let w_2s_kps = twiddles_scaled[(k + s) * step_outer];
                let w_s_k = twiddles_scaled[k * step_inner];
                radix4_butterfly_scalar(group, base + k_offset, s, w_2s_k, w_2s_kps, w_s_k);
            }
        }
    }
}

/// Run two DIF stages at inner stride `s` within `slice`, reading [`qft_compact_twiddles`].
#[inline]
pub(super) fn fft_stage_pair_in_slice(slice: &mut [Complex64], s: usize, compact: &[Complex64]) {
    apply_radix4_groups(slice, s, 0, 1, 2, &compact[s << 1..s << 2]);
}

/// Offsets per quarter that one task of [`fft_stage_pair_chunked`] covers.
#[cfg(feature = "parallel")]
const QFT_PAIR_CHUNK: usize = 1024;
/// Radix-4 groups that share one gathered twiddle chunk within a task.
#[cfg(feature = "parallel")]
const QFT_PAIR_GROUPS_PER_TASK: usize = 16;

/// Run a radix-4 stage pair as tasks of one twiddle chunk over a batch of groups.
///
/// Below the top pair a stride's twiddles sit `step_outer` and `step_inner` entries
/// apart in the whole-state table, up to a page each. A task gathers its chunk once
/// and reuses it across the batch, and splitting by chunk keeps every thread busy when
/// a stage has fewer groups than threads. `s` must be a multiple of the chunk.
#[cfg(feature = "parallel")]
fn fft_stage_pair_chunked(
    state: &mut [Complex64],
    s: usize,
    step_outer: usize,
    step_inner: usize,
    twiddles_scaled: &[Complex64],
) {
    const CHUNK: usize = QFT_PAIR_CHUNK;
    debug_assert_eq!(s % CHUNK, 0);
    let chunks = s / CHUNK;
    let groups = state.len() / (s << 2);
    let batch = QFT_PAIR_GROUPS_PER_TASK.min(groups);
    let batches = groups / batch;
    let ptr = SendPtr(state.as_mut_ptr());
    (0..chunks * batches).into_par_iter().for_each(move |task| {
        let k0 = task / batches * CHUNK;
        let first_group = task % batches * batch;
        // SAFETY: a task owns offsets `[k0, k0 + CHUNK)` of the four quarters of each
        // group in its batch. Tasks differ in chunk or batch, so no two share a run.
        unsafe {
            fft_stage_pair_chunk(
                ptr.as_complex_ptr(),
                s,
                k0,
                first_group..first_group + batch,
                step_outer,
                step_inner,
                twiddles_scaled,
            );
        }
    });
}

/// Gather the twiddles for offsets `[k0, k0 + QFT_PAIR_CHUNK)` and apply them to
/// `groups`. Out of line, so its 48 KiB of twiddles live only while a task runs
/// instead of in every frame of Rayon's recursive split.
///
/// # Safety
///
/// `state` must be valid for every group in `groups`, and no other thread may access
/// those offsets of any quarter of these groups during the call.
#[cfg(feature = "parallel")]
#[inline(never)]
unsafe fn fft_stage_pair_chunk(
    state: *mut Complex64,
    s: usize,
    k0: usize,
    groups: std::ops::Range<usize>,
    step_outer: usize,
    step_inner: usize,
    twiddles_scaled: &[Complex64],
) {
    const CHUNK: usize = QFT_PAIR_CHUNK;
    let w_outer: [Complex64; CHUNK] =
        std::array::from_fn(|j| twiddles_scaled[(k0 + j) * step_outer]);
    let w_outer_s: [Complex64; CHUNK] =
        std::array::from_fn(|j| twiddles_scaled[(k0 + j + s) * step_outer]);
    let w_inner: [Complex64; CHUNK] =
        std::array::from_fn(|j| twiddles_scaled[(k0 + j) * step_inner]);
    for g in groups {
        let base = g * (s << 2) + k0;
        // SAFETY: same contract as the enclosing unsafe fn.
        let (qa, qb, qc, qd) = unsafe {
            (
                std::slice::from_raw_parts_mut(state.add(base), CHUNK),
                std::slice::from_raw_parts_mut(state.add(base + s), CHUNK),
                std::slice::from_raw_parts_mut(state.add(base + 2 * s), CHUNK),
                std::slice::from_raw_parts_mut(state.add(base + 3 * s), CHUNK),
            )
        };
        radix4_runs(qa, qb, qc, qd, &w_outer, &w_outer_s, &w_inner);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
#[derive(Clone, Copy)]
struct Radix4QuarterPtrs {
    a: *mut f64,
    b: *mut f64,
    c: *mut f64,
    d: *mut f64,
}

#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
#[derive(Clone, Copy)]
struct Radix4TwiddlePtrs {
    outer: *const Complex64,
    outer_s: *const Complex64,
    inner: *const Complex64,
}

#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn radix4_runs_avx2fma(
    ptrs: Radix4QuarterPtrs,
    start: usize,
    end: usize,
    twiddles: Radix4TwiddlePtrs,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::_mm256_loadu_pd;
        for j in (start..end).step_by(2) {
            radix4_butterfly_pair_packed_avx2fma(
                ptrs.a.add(j * 2),
                ptrs.b.add(j * 2),
                ptrs.c.add(j * 2),
                ptrs.d.add(j * 2),
                _mm256_loadu_pd(twiddles.outer.add(j).cast()),
                _mm256_loadu_pd(twiddles.outer_s.add(j).cast()),
                _mm256_loadu_pd(twiddles.inner.add(j).cast()),
            );
        }
    }
}

/// Apply radix-4 butterflies at matching offsets of four quarter slices, with offset
/// `j` taking index `j` of each twiddle slice.
#[cfg(feature = "parallel")]
#[inline(always)]
pub(super) fn radix4_runs(
    qa: &mut [Complex64],
    qb: &mut [Complex64],
    qc: &mut [Complex64],
    qd: &mut [Complex64],
    w_outer: &[Complex64],
    w_outer_s: &[Complex64],
    w_inner: &[Complex64],
) {
    let n = qa.len();

    #[cfg(target_arch = "x86_64")]
    let tier = simd::simd_tier();
    #[cfg(target_arch = "x86_64")]
    if matches!(tier, simd::SimdTier::Avx512 | simd::SimdTier::Avx2Fma) && n >= 2 {
        assert!(
            qb.len() >= n
                && qc.len() >= n
                && qd.len() >= n
                && w_outer.len() >= n
                && w_outer_s.len() >= n
                && w_inner.len() >= n
        );
        let mut j = 0usize;
        // SAFETY: AVX2, and AVX-512F for the quad loop, detected. Each call reads and
        // writes four or two adjacent amplitudes and twiddles at offset `j` of disjoint
        // slices of length at least `n`, bounded by the assertion above.
        unsafe {
            let (pa, pb, pc, pd) = (
                qa.as_mut_ptr() as *mut f64,
                qb.as_mut_ptr() as *mut f64,
                qc.as_mut_ptr() as *mut f64,
                qd.as_mut_ptr() as *mut f64,
            );
            if tier == simd::SimdTier::Avx512 {
                while j + 4 <= n {
                    radix4_butterfly_quad_avx512(
                        pa.add(j * 2),
                        pb.add(j * 2),
                        pc.add(j * 2),
                        pd.add(j * 2),
                        w_outer[j..].first_chunk().expect("four twiddles"),
                        w_outer_s[j..].first_chunk().expect("four twiddles"),
                        w_inner[j..].first_chunk().expect("four twiddles"),
                    );
                    j += 4;
                }
            }
            let end_pair = n & !1;
            if j < end_pair {
                radix4_runs_avx2fma(
                    Radix4QuarterPtrs {
                        a: pa,
                        b: pb,
                        c: pc,
                        d: pd,
                    },
                    j,
                    end_pair,
                    Radix4TwiddlePtrs {
                        outer: w_outer.as_ptr(),
                        outer_s: w_outer_s.as_ptr(),
                        inner: w_inner.as_ptr(),
                    },
                );
                j = end_pair;
            }
        }
        if j < n {
            radix4_butterfly_quartet_scalar(
                qa,
                qb,
                qc,
                qd,
                j,
                Radix4Twiddles {
                    w_2s_k: w_outer[j],
                    w_2s_kps: w_outer_s[j],
                    w_s_k: w_inner[j],
                },
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64. Each call reads and writes the amplitude at
    // offset `j < n` of four disjoint slices of length `n`.
    unsafe {
        let (pa, pb, pc, pd) = (
            qa.as_mut_ptr() as *mut f64,
            qb.as_mut_ptr() as *mut f64,
            qc.as_mut_ptr() as *mut f64,
            qd.as_mut_ptr() as *mut f64,
        );
        for j in 0..n {
            radix4_butterfly_slices_neon(
                pa.add(j * 2),
                pb.add(j * 2),
                pc.add(j * 2),
                pd.add(j * 2),
                w_outer[j],
                w_outer_s[j],
                w_inner[j],
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    for j in 0..n {
        radix4_butterfly_quartet_scalar(
            qa,
            qb,
            qc,
            qd,
            j,
            Radix4Twiddles {
                w_2s_k: w_outer[j],
                w_2s_kps: w_outer_s[j],
                w_s_k: w_inner[j],
            },
        );
    }
}

/// Run two DIF FFT stages as one radix-4 pass over every `2 * twiddles_scaled.len()`
/// amplitude chunk of `state`.
///
/// `inner_stride = 2^(outer_stage - 1)`. Falls back to a sequential loop when
/// the `parallel` feature is off.
#[inline]
pub(super) fn fft_stage_pair_par(
    state: &mut [Complex64],
    inner_stride: usize,
    twiddles_scaled: &[Complex64],
) {
    let s = inner_stride;
    let fft_len = 2 * twiddles_scaled.len();
    let step_outer = fft_len / (s << 2);
    let step_inner = fft_len / (s << 1);

    #[cfg(feature = "parallel")]
    fft_stage_pair_chunked(state, s, step_outer, step_inner, twiddles_scaled);

    #[cfg(not(feature = "parallel"))]
    apply_radix4_groups(state, s, 0, step_outer, step_inner, twiddles_scaled);
}
