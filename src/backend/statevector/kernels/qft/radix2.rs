//! Radix-2 DIF butterfly kernels and single-stage runners for the QFT.

#[cfg(target_arch = "x86_64")]
use super::radix4::{twiddle_pair_avx2, twiddle_quad_avx512};
use super::*;

/// Run one FFT stage in parallel.
///
/// Large group counts split by group. High-stride stages split inside each
/// group so all cores still get work.
#[cfg(feature = "parallel")]
#[inline]
pub(super) fn fft_stage_par(
    state: &mut [Complex64],
    stride: usize,
    block_size: usize,
    twiddle_step: usize,
    twiddles_scaled: &[Complex64],
) {
    let total = state.len();
    let num_groups = total / block_size;

    if num_groups >= 4 && block_size >= MIN_PAR_ELEMS {
        // Many large groups: split state by group.
        state.par_chunks_mut(block_size).for_each(|group| {
            let (lo, hi) = group.split_at_mut(stride);
            apply_radix2_span(lo, hi, 0, twiddle_step, twiddles_scaled);
        });
    } else if block_size < MIN_PAR_ELEMS {
        // Small groups: bundle work so each Rayon job has enough elements.
        let task_size = MIN_PAR_ELEMS;
        state.par_chunks_mut(task_size).for_each(|task_chunk| {
            let usable = task_chunk.len() - (task_chunk.len() % block_size);
            run_radix2_stage_seq(
                &mut task_chunk[..usable],
                stride,
                twiddles_scaled,
                twiddle_step,
            );
        });
    } else {
        // Few groups: split each large group into zipped chunks.
        const MIN_PAR_PAIRS: usize = MIN_PAR_ELEMS / 2;
        for group_start in (0..total).step_by(block_size) {
            let group = &mut state[group_start..group_start + block_size];
            let (lo, hi) = group.split_at_mut(stride);
            let sub = MIN_PAR_PAIRS.min(stride).max(1);
            lo.par_chunks_mut(sub)
                .zip(hi.par_chunks_mut(sub))
                .enumerate()
                .for_each(|(chunk_idx, (lo_c, hi_c))| {
                    let k_base = chunk_idx * sub;
                    apply_radix2_span(lo_c, hi_c, k_base, twiddle_step, twiddles_scaled);
                });
        }
    }
}

/// Scalar radix-2 DIF butterfly. `w` includes the `1/sqrt(2)` factor.
#[inline(always)]
pub(super) fn radix2_butterfly_values(
    a: Complex64,
    b: Complex64,
    w: Complex64,
) -> (Complex64, Complex64) {
    let lo = Complex64::new((a.re + b.re) * INV_SQRT2, (a.im + b.im) * INV_SQRT2);
    let hi = (a - b) * w;
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix2_span_avx512(
    pl: *mut f64,
    ph: *mut f64,
    pairs: usize,
    k_base: usize,
    twiddles: *const Complex64,
    twiddle_step: usize,
) -> usize {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm512_add_pd, _mm512_loadu_pd, _mm512_movedup_pd, _mm512_mul_pd, _mm512_permute_pd,
            _mm512_set1_pd, _mm512_storeu_pd, _mm512_sub_pd,
        };
        let inv_sqrt2_v = _mm512_set1_pd(INV_SQRT2);
        let end = pairs & !3;
        for off in (0..end).step_by(4) {
            let a = _mm512_loadu_pd(pl.add(off * 2));
            let b = _mm512_loadu_pd(ph.add(off * 2));
            let w = twiddle_quad_avx512(twiddles, k_base + off, twiddle_step);
            let w_rr = _mm512_movedup_pd(w);
            let w_ii = _mm512_permute_pd::<0xFF>(w);
            _mm512_storeu_pd(
                pl.add(off * 2),
                _mm512_mul_pd(_mm512_add_pd(a, b), inv_sqrt2_v),
            );
            _mm512_storeu_pd(
                ph.add(off * 2),
                simd::complex_mul_avx512(w_rr, w_ii, _mm512_sub_pd(a, b)),
            );
        }
        end
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix2_span_avx2fma(
    pl: *mut f64,
    ph: *mut f64,
    start: usize,
    pairs: usize,
    k_base: usize,
    twiddles: *const Complex64,
    twiddle_step: usize,
) -> usize {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_movedup_pd, _mm256_mul_pd, _mm256_permute_pd,
            _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
        };
        let end = pairs & !1;
        if start >= end {
            return start;
        }
        let inv_sqrt2_v = _mm256_set1_pd(INV_SQRT2);
        for off in (start..end).step_by(2) {
            let a = _mm256_loadu_pd(pl.add(off * 2));
            let b = _mm256_loadu_pd(ph.add(off * 2));
            let w = twiddle_pair_avx2(twiddles, k_base + off, twiddle_step);
            let w_rr = _mm256_movedup_pd(w);
            let w_ii = _mm256_permute_pd(w, 0b1111);
            _mm256_storeu_pd(
                pl.add(off * 2),
                _mm256_mul_pd(_mm256_add_pd(a, b), inv_sqrt2_v),
            );
            _mm256_storeu_pd(
                ph.add(off * 2),
                simd::complex_mul_avx2fma(w_rr, w_ii, _mm256_sub_pd(a, b)),
            );
        }
        end
    }
}

#[cfg(any(feature = "parallel", test))]
#[inline]
pub(super) fn apply_radix2_span(
    lo: &mut [Complex64],
    hi: &mut [Complex64],
    k_base: usize,
    twiddle_step: usize,
    twiddles_scaled: &[Complex64],
) {
    let pairs = lo.len();
    assert_eq!(pairs, hi.len());
    if pairs == 0 {
        return;
    }
    assert!((k_base + pairs - 1) * twiddle_step < twiddles_scaled.len());

    #[allow(unused_mut)]
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        let tier = simd::simd_tier();
        let pl = lo.as_mut_ptr() as *mut f64;
        let ph = hi.as_mut_ptr() as *mut f64;
        let twiddles = twiddles_scaled.as_ptr();
        if tier == simd::SimdTier::Avx512 && pairs >= 4 {
            // SAFETY: AVX-512F detected. `lo` and `hi` hold `pairs` disjoint amplitudes, and
            // `twiddles` is bounded by the assertion above.
            done = unsafe { radix2_span_avx512(pl, ph, pairs, k_base, twiddles, twiddle_step) };
        }
        if matches!(tier, simd::SimdTier::Avx512 | simd::SimdTier::Avx2Fma) && pairs - done >= 2 {
            // SAFETY: AVX2 and FMA detected. `lo` and `hi` hold `pairs` disjoint amplitudes,
            // and `twiddles` is bounded by the assertion above.
            done =
                unsafe { radix2_span_avx2fma(pl, ph, done, pairs, k_base, twiddles, twiddle_step) };
        }
    }
    for j in done..pairs {
        let w = twiddles_scaled[(k_base + j) * twiddle_step];
        let (out_lo, out_hi) = radix2_butterfly_values(lo[j], hi[j], w);
        lo[j] = out_lo;
        hi[j] = out_hi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix2_stride1_avx512(base: *mut f64, groups: usize, w: Complex64) -> usize {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm512_add_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_shuffle_f64x2,
            _mm512_storeu_pd, _mm512_sub_pd,
        };
        let inv_sqrt2_v = _mm512_set1_pd(INV_SQRT2);
        let (w_rr, w_ii) = (_mm512_set1_pd(w.re), _mm512_set1_pd(w.im));
        let end = groups & !3;
        for g in (0..end).step_by(4) {
            let p = base.add(g * 4);
            let v0 = _mm512_loadu_pd(p);
            let v1 = _mm512_loadu_pd(p.add(8));
            let a = _mm512_shuffle_f64x2::<0x88>(v0, v1);
            let b = _mm512_shuffle_f64x2::<0xDD>(v0, v1);
            let out_lo = _mm512_mul_pd(_mm512_add_pd(a, b), inv_sqrt2_v);
            let out_hi = simd::complex_mul_avx512(w_rr, w_ii, _mm512_sub_pd(a, b));
            let t0 = _mm512_shuffle_f64x2::<0x44>(out_lo, out_hi);
            let t1 = _mm512_shuffle_f64x2::<0xEE>(out_lo, out_hi);
            _mm512_storeu_pd(p, _mm512_shuffle_f64x2::<0xD8>(t0, t0));
            _mm512_storeu_pd(p.add(8), _mm512_shuffle_f64x2::<0xD8>(t1, t1));
        }
        end
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix2_stride1_avx2fma(
    base: *mut f64,
    start: usize,
    groups: usize,
    w: Complex64,
) -> usize {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set1_pd,
            _mm256_storeu_pd, _mm256_sub_pd,
        };
        let end = groups & !1;
        if start >= end {
            return start;
        }
        let inv_sqrt2_v = _mm256_set1_pd(INV_SQRT2);
        let (w_rr, w_ii) = (_mm256_set1_pd(w.re), _mm256_set1_pd(w.im));
        for g in (start..end).step_by(2) {
            let p = base.add(g * 4);
            let v0 = _mm256_loadu_pd(p);
            let v1 = _mm256_loadu_pd(p.add(4));
            let a = _mm256_permute2f128_pd::<0x20>(v0, v1);
            let b = _mm256_permute2f128_pd::<0x31>(v0, v1);
            let out_lo = _mm256_mul_pd(_mm256_add_pd(a, b), inv_sqrt2_v);
            let out_hi = simd::complex_mul_avx2fma(w_rr, w_ii, _mm256_sub_pd(a, b));
            _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(out_lo, out_hi));
            _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd::<0x31>(out_lo, out_hi));
        }
        end
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix2_stride2_avx512(
    base: *mut f64,
    groups: usize,
    w0: Complex64,
    w1: Complex64,
) -> usize {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm512_add_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_setr_pd,
            _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_sub_pd,
        };
        let inv_sqrt2_v = _mm512_set1_pd(INV_SQRT2);
        let w_rr = _mm512_setr_pd(w0.re, w0.re, w1.re, w1.re, w0.re, w0.re, w1.re, w1.re);
        let w_ii = _mm512_setr_pd(w0.im, w0.im, w1.im, w1.im, w0.im, w0.im, w1.im, w1.im);
        let end = groups & !1;
        for g in (0..end).step_by(2) {
            let p = base.add(g * 8);
            let v0 = _mm512_loadu_pd(p);
            let v1 = _mm512_loadu_pd(p.add(8));
            let a = _mm512_shuffle_f64x2::<0x44>(v0, v1);
            let b = _mm512_shuffle_f64x2::<0xEE>(v0, v1);
            let out_lo = _mm512_mul_pd(_mm512_add_pd(a, b), inv_sqrt2_v);
            let out_hi = simd::complex_mul_avx512(w_rr, w_ii, _mm512_sub_pd(a, b));
            _mm512_storeu_pd(p, _mm512_shuffle_f64x2::<0x44>(out_lo, out_hi));
            _mm512_storeu_pd(p.add(8), _mm512_shuffle_f64x2::<0xEE>(out_lo, out_hi));
        }
        end
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix2_stride2_avx2fma(
    base: *mut f64,
    start: usize,
    groups: usize,
    w0: Complex64,
    w1: Complex64,
) -> usize {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set_pd, _mm256_set1_pd,
            _mm256_storeu_pd, _mm256_sub_pd,
        };
        let inv_sqrt2_v = _mm256_set1_pd(INV_SQRT2);
        let w_rr = _mm256_set_pd(w1.re, w1.re, w0.re, w0.re);
        let w_ii = _mm256_set_pd(w1.im, w1.im, w0.im, w0.im);
        for g in start..groups {
            let p = base.add(g * 8);
            let a = _mm256_loadu_pd(p);
            let b = _mm256_loadu_pd(p.add(4));
            _mm256_storeu_pd(p, _mm256_mul_pd(_mm256_add_pd(a, b), inv_sqrt2_v));
            _mm256_storeu_pd(
                p.add(4),
                simd::complex_mul_avx2fma(w_rr, w_ii, _mm256_sub_pd(a, b)),
            );
        }
        groups
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix2_groups_avx512(
    base: *mut f64,
    groups: usize,
    stride: usize,
    twiddles_scaled: &[Complex64],
    twiddle_step: usize,
) {
    assert!(stride >= 4);
    if groups == 0 {
        return;
    }
    assert!((stride - 1) * twiddle_step < twiddles_scaled.len());
    let twiddles = twiddles_scaled.as_ptr();
    // SAFETY: same contract as the enclosing unsafe fn; twiddle bounds are asserted above.
    unsafe {
        for g in 0..groups {
            let pl = base.add(g * stride * 4);
            let ph = pl.add(stride * 2);
            let done = radix2_span_avx512(pl, ph, stride, 0, twiddles, twiddle_step);
            let pl_c = pl as *mut Complex64;
            let ph_c = ph as *mut Complex64;
            for k in done..stride {
                let w = *twiddles.add(k * twiddle_step);
                let (lo, hi) = radix2_butterfly_values(*pl_c.add(k), *ph_c.add(k), w);
                *pl_c.add(k) = lo;
                *ph_c.add(k) = hi;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix2_groups_avx2fma(
    base: *mut f64,
    groups: usize,
    stride: usize,
    twiddles_scaled: &[Complex64],
    twiddle_step: usize,
) {
    assert!(stride >= 2);
    if groups == 0 {
        return;
    }
    assert!((stride - 1) * twiddle_step < twiddles_scaled.len());
    let twiddles = twiddles_scaled.as_ptr();
    // SAFETY: same contract as the enclosing unsafe fn; twiddle bounds are asserted above.
    unsafe {
        for g in 0..groups {
            let pl = base.add(g * stride * 4);
            let ph = pl.add(stride * 2);
            let done = radix2_span_avx2fma(pl, ph, 0, stride, 0, twiddles, twiddle_step);
            let pl_c = pl as *mut Complex64;
            let ph_c = ph as *mut Complex64;
            for k in done..stride {
                let w = *twiddles.add(k * twiddle_step);
                let (lo, hi) = radix2_butterfly_values(*pl_c.add(k), *ph_c.add(k), w);
                *pl_c.add(k) = lo;
                *ph_c.add(k) = hi;
            }
        }
    }
}

/// Apply one full radix-2 DIF stage in place to `state` at the given stride.
/// Butterfly `k` takes `twiddles_scaled[k * twiddle_step]`: step `total / (2 * stride)`
/// on the whole-state table, 1 on a per-stride run.
#[inline]
pub(super) fn run_radix2_stage_seq(
    state: &mut [Complex64],
    stride: usize,
    twiddles_scaled: &[Complex64],
    twiddle_step: usize,
) {
    if state.is_empty() || stride == 0 {
        return;
    }
    let block_size = stride << 1;
    let total = state.len();
    debug_assert_eq!(total % block_size, 0);
    let groups = total / block_size;
    if groups == 0 {
        return;
    }
    assert!((stride - 1) * twiddle_step < twiddles_scaled.len());

    if stride == 1 {
        #[allow(unused_mut)]
        let mut g = 0usize;
        let w = twiddles_scaled[0];
        #[cfg(target_arch = "x86_64")]
        {
            let tier = simd::simd_tier();
            let base = state.as_mut_ptr() as *mut f64;
            if tier == simd::SimdTier::Avx512 && groups >= 4 {
                // SAFETY: AVX-512F detected. `state` holds `groups` pairs of amplitudes.
                g = unsafe { radix2_stride1_avx512(base, groups, w) };
            }
            if matches!(tier, simd::SimdTier::Avx512 | simd::SimdTier::Avx2Fma) && groups - g >= 2 {
                // SAFETY: AVX2 and FMA detected. `state` holds `groups` pairs of amplitudes.
                g = unsafe { radix2_stride1_avx2fma(base, g, groups, w) };
            }
        }
        while g < groups {
            let i0 = g << 1;
            let (lo, hi) = radix2_butterfly_values(state[i0], state[i0 + 1], w);
            state[i0] = lo;
            state[i0 + 1] = hi;
            g += 1;
        }
        return;
    }

    if stride == 2 {
        #[allow(unused_mut)]
        let mut g = 0usize;
        let (w0, w1) = (twiddles_scaled[0], twiddles_scaled[twiddle_step]);
        #[cfg(target_arch = "x86_64")]
        {
            let tier = simd::simd_tier();
            let base = state.as_mut_ptr() as *mut f64;
            if tier == simd::SimdTier::Avx512 && groups >= 2 {
                // SAFETY: AVX-512F detected. `state` holds `groups` 4-amplitude groups.
                g = unsafe { radix2_stride2_avx512(base, groups, w0, w1) };
            }
            if matches!(tier, simd::SimdTier::Avx512 | simd::SimdTier::Avx2Fma) && g < groups {
                // SAFETY: AVX2 and FMA detected. `state` holds `groups` 4-amplitude groups.
                g = unsafe { radix2_stride2_avx2fma(base, g, groups, w0, w1) };
            }
        }
        while g < groups {
            let i0 = g << 2;
            let (lo0, hi0) = radix2_butterfly_values(state[i0], state[i0 + 2], w0);
            state[i0] = lo0;
            state[i0 + 2] = hi0;
            let (lo1, hi1) = radix2_butterfly_values(state[i0 + 1], state[i0 + 3], w1);
            state[i0 + 1] = lo1;
            state[i0 + 3] = hi1;
            g += 1;
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let tier = simd::simd_tier();
        if tier == simd::SimdTier::Avx512 && stride >= 4 {
            // SAFETY: AVX-512F detected. `state` holds `groups` contiguous blocks of `2 * stride`
            // amplitudes, and twiddle bounds are asserted above and inside `radix2_groups_avx512`.
            unsafe {
                radix2_groups_avx512(
                    state.as_mut_ptr() as *mut f64,
                    groups,
                    stride,
                    twiddles_scaled,
                    twiddle_step,
                );
            }
            return;
        }
        if matches!(tier, simd::SimdTier::Avx512 | simd::SimdTier::Avx2Fma) {
            // SAFETY: AVX2 and FMA detected. `state` holds `groups` contiguous blocks of
            // `2 * stride` amplitudes, and twiddle bounds are asserted above and inside
            // `radix2_groups_avx2fma`.
            unsafe {
                radix2_groups_avx2fma(
                    state.as_mut_ptr() as *mut f64,
                    groups,
                    stride,
                    twiddles_scaled,
                    twiddle_step,
                );
            }
            return;
        }
    }

    let mut group_start = 0;
    while group_start < total {
        for k in 0..stride {
            let i0 = group_start + k;
            let i1 = i0 + stride;
            let w = twiddles_scaled[k * twiddle_step];
            let (lo, hi) = radix2_butterfly_values(state[i0], state[i1], w);
            state[i0] = lo;
            state[i1] = hi;
        }
        group_start += block_size;
    }
}
