//! Vectorized and parallel dense kernels for the Clifford register: Pauli rotations,
//! diagonalizing register Cliffords, marginal table folds, anchor Kronecker products,
//! and XOR-index permutations.

use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{RegisterGate, RegisterPauli};
use crate::backend::simd::{
    norm_sqr_to_slice, scale_complex_slice, scale_complex_to_slice, swap_slices,
};
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ELEMS, SendMutPtr, SendPtr, chunk_min_len, kernel_parallel_qubits};

#[cfg(all(feature = "parallel", not(miri)))]
const REGISTER_PAR_MIN_QUBITS: usize = 18;
#[cfg(all(feature = "parallel", miri))]
const REGISTER_PAR_MIN_QUBITS: usize = 8;

#[cfg(feature = "parallel")]
#[inline(always)]
fn should_parallelize(len: usize) -> bool {
    let thresh = kernel_parallel_qubits();
    thresh < usize::BITS as usize && len >= (1usize << thresh.max(REGISTER_PAR_MIN_QUBITS))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma_popcnt() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("popcnt")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| is_x86_feature_detected!("avx2"))
}

// ---------------------------------------------------------------------------
// Pauli rotation: phi <- cos(theta) phi - i sin(theta) P phi
// ---------------------------------------------------------------------------

/// `phi <- cos theta phi - i sin theta P phi`, with
/// `P|b> = i^(phase4 + #Y) (-1)^|b & z| |b ^ x>`.
pub(super) fn apply_rotation(amps: &mut [Complex64], p: RegisterPauli, theta: f64) {
    if amps.is_empty() {
        return;
    }
    let quarter = (u32::from(p.phase4) + (p.x & p.z).count_ones()) & 3;
    let (sin, cos) = theta.sin_cos();
    let coeff = Complex64::new(0.0, -sin) * Complex64::i().powu(quarter);

    if p.x == 0 {
        let even = cos + coeff;
        let odd = cos - coeff;
        let zmask = p.z as usize;
        apply_diagonal_rotation(amps, zmask, even, odd);
        return;
    }

    let x = p.x as usize;
    let z = p.z as usize;
    let pivot = usize::BITS as usize - 1 - x.leading_zeros() as usize;
    let xlow = x ^ (1usize << pivot);
    let m_hi = coeff;
    let m_lo = if (p.x & p.z).count_ones() & 1 == 0 {
        coeff
    } else {
        -coeff
    };

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        apply_rotation_pairs_par(amps, pivot, xlow, z, cos, m_lo, m_hi);
        return;
    }

    if pivot == 0 {
        apply_rot_pivot0_slice(amps, 0, z, cos, m_lo, m_hi);
        return;
    }

    let half = 1usize << pivot;
    let block = half << 1;

    #[cfg(target_arch = "x86_64")]
    {
        let imag = m_hi.re == 0.0 && m_lo == m_hi;
        let real = m_hi.im == 0.0 && m_lo == -m_hi;
        if half >= 2 && (imag || real) && has_avx2_fma_popcnt() {
            // SAFETY: AVX2 detected (along with FMA and POPCNT); `half >= 2` is a power of
            // two dividing `amps.len()` and `xlow < half`.
            unsafe {
                apply_rot_blocks_avx2fma(amps, half, xlow, z, cos, m_lo, m_hi, imag);
            }
            return;
        }
    }

    for (chunk_idx, chunk) in amps.chunks_exact_mut(block).enumerate() {
        let (lo, hi) = chunk.split_at_mut(half);
        apply_rot_pair_halves(lo, hi, chunk_idx * block, xlow, z, cos, m_lo, m_hi);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_rot_blocks_avx2fma(
    amps: &mut [Complex64],
    half: usize,
    xlow: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
    imag: bool,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let block = half << 1;
        let run = 1usize << (((xlow | zmask) & (half - 1)) | half).trailing_zeros();
        let x0 = (xlow & 1) != 0;
        for (chunk_idx, chunk) in amps.chunks_exact_mut(block).enumerate() {
            let (lo, hi) = chunk.split_at_mut(half);
            let base = chunk_idx * block;
            if run >= 4 {
                if imag {
                    apply_rot_runs_avx2fma::<true>(lo, hi, base, xlow, zmask, run, cos, m_lo, m_hi);
                } else {
                    apply_rot_runs_avx2fma::<false>(
                        lo, hi, base, xlow, zmask, run, cos, m_lo, m_hi,
                    );
                }
            } else {
                match (x0, imag) {
                    (false, false) => rot_pair_halves_avx2fma::<false, false>(
                        lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                    ),
                    (false, true) => rot_pair_halves_avx2fma::<false, true>(
                        lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                    ),
                    (true, false) => rot_pair_halves_avx2fma::<true, false>(
                        lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                    ),
                    (true, true) => rot_pair_halves_avx2fma::<true, true>(
                        lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                    ),
                }
            }
        }
    }
}

fn apply_diagonal_rotation(amps: &mut [Complex64], zmask: usize, even: Complex64, odd: Complex64) {
    let conjugate_pair = even.re == odd.re && even.im == -odd.im;

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        amps.par_chunks_mut(MIN_PAR_ELEMS)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base = chunk_idx * MIN_PAR_ELEMS;
                if conjugate_pair {
                    apply_parity_phase_slice(chunk, base, zmask, even, odd);
                } else {
                    apply_general_parity_phase_scalar(chunk, base, zmask, even, odd);
                }
            });
        return;
    }

    if conjugate_pair {
        apply_parity_phase_slice(amps, 0, zmask, even, odd);
    } else {
        apply_general_parity_phase_scalar(amps, 0, zmask, even, odd);
    }
}

#[inline(always)]
fn apply_general_parity_phase_scalar(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    even: Complex64,
    odd: Complex64,
) {
    let phases = [even, odd];
    for (j, amp) in slice.iter_mut().enumerate() {
        *amp *= phases[(((base + j) & zmask).count_ones() & 1) as usize];
    }
}

#[inline(always)]
fn apply_parity_phase_slice(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    even: Complex64,
    odd: Complex64,
) {
    debug_assert!(slice.len().is_power_of_two() && base.is_multiple_of(slice.len()));
    if slice.len() < 4 {
        apply_general_parity_phase_scalar(slice, base, zmask, even, odd);
        return;
    }
    if zmask == 0 {
        scale_complex_slice(slice, even);
        return;
    }
    let run = 1usize << zmask.trailing_zeros();
    if run >= slice.len() {
        let phase = if ((base & zmask).count_ones() & 1) == 0 {
            even
        } else {
            odd
        };
        scale_complex_slice(slice, phase);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_popcnt() {
        // SAFETY: AVX2 detected (along with FMA and POPCNT); `slice` has power-of-two length >= 4.
        unsafe { apply_parity_phase_avx2fma(slice, base, zmask, run, even, odd) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; `slice` has power-of-two length >= 4.
        unsafe { apply_parity_phase_neon(slice, base, zmask, run, even, odd) };
    }

    #[cfg(not(target_arch = "aarch64"))]
    apply_general_parity_phase_scalar(slice, base, zmask, even, odd);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
unsafe fn apply_parity_phase_avx2fma(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    run: usize,
    even: Complex64,
    odd: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = slice.len();
        let ptr = slice.as_mut_ptr() as *mut f64;
        let c_rr = _mm256_set1_pd(even.re);

        if run >= 4 {
            let mut j = 0;
            while j < len {
                let p = ((base + j) & zmask).count_ones() & 1;
                let ii = _mm256_set1_pd(if p == 0 { even.im } else { odd.im });
                let mut k = j;
                while k < j + run {
                    let off = k * 2;
                    let v0 = _mm256_loadu_pd(ptr.add(off));
                    let v1 = _mm256_loadu_pd(ptr.add(off + 4));
                    let v0_sw = _mm256_permute_pd(v0, 0b0101);
                    let v1_sw = _mm256_permute_pd(v1, 0b0101);
                    let r0 = _mm256_fmaddsub_pd(c_rr, v0, _mm256_mul_pd(ii, v0_sw));
                    let r1 = _mm256_fmaddsub_pd(c_rr, v1, _mm256_mul_pd(ii, v1_sw));
                    _mm256_storeu_pd(ptr.add(off), r0);
                    _mm256_storeu_pd(ptr.add(off + 4), r1);
                    k += 4;
                }
                j += run;
            }
        } else {
            let ii_base = if (zmask & 1) != 0 {
                _mm256_setr_pd(even.im, even.im, odd.im, odd.im)
            } else {
                _mm256_set1_pd(even.im)
            };
            let z1_bit = (zmask >> 1) & 1;
            let mut j = 0;
            while j < len {
                let p0 = ((base + j) & zmask).count_ones() & 1;
                let p2 = p0 ^ (z1_bit as u32);
                let m0 = _mm256_castsi256_pd(_mm256_set1_epi64x((p0 as i64) << 63));
                let m2 = _mm256_castsi256_pd(_mm256_set1_epi64x((p2 as i64) << 63));
                let ii0 = _mm256_xor_pd(ii_base, m0);
                let ii1 = _mm256_xor_pd(ii_base, m2);
                let off = j * 2;
                let v0 = _mm256_loadu_pd(ptr.add(off));
                let v1 = _mm256_loadu_pd(ptr.add(off + 4));
                let v0_sw = _mm256_permute_pd(v0, 0b0101);
                let v1_sw = _mm256_permute_pd(v1, 0b0101);
                let r0 = _mm256_fmaddsub_pd(c_rr, v0, _mm256_mul_pd(ii0, v0_sw));
                let r1 = _mm256_fmaddsub_pd(c_rr, v1, _mm256_mul_pd(ii1, v1_sw));
                _mm256_storeu_pd(ptr.add(off), r0);
                _mm256_storeu_pd(ptr.add(off + 4), r1);
                j += 4;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_parity_phase_neon(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    run: usize,
    even: Complex64,
    odd: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = slice.len();
        let ptr = slice.as_mut_ptr() as *mut f64;
        let c_rr = vdupq_n_f64(even.re);
        let ii_even = vcombine_f64(vdup_n_f64(-even.im), vdup_n_f64(even.im));
        let ii_odd = vcombine_f64(vdup_n_f64(-odd.im), vdup_n_f64(odd.im));

        if run >= 2 {
            let mut j = 0;
            while j < len {
                let p = ((base + j) & zmask).count_ones() & 1;
                let ii = if p == 0 { ii_even } else { ii_odd };
                let mut k = j;
                while k < j + run {
                    let p0 = ptr.add(k * 2);
                    let v = vld1q_f64(p0);
                    let v_sw = vextq_f64(v, v, 1);
                    vst1q_f64(p0, vfmaq_f64(vmulq_f64(c_rr, v), ii, v_sw));
                    k += 1;
                }
                j += run;
            }
        } else {
            let mut j = 0;
            while j < len {
                let p = ((base + j) & zmask).count_ones() & 1;
                let (ii0, ii1) = if p == 0 {
                    (ii_even, ii_odd)
                } else {
                    (ii_odd, ii_even)
                };
                let p0 = ptr.add(j * 2);
                let v0 = vld1q_f64(p0);
                let v1 = vld1q_f64(p0.add(2));
                vst1q_f64(
                    p0,
                    vfmaq_f64(vmulq_f64(c_rr, v0), ii0, vextq_f64(v0, v0, 1)),
                );
                vst1q_f64(
                    p0.add(2),
                    vfmaq_f64(vmulq_f64(c_rr, v1), ii1, vextq_f64(v1, v1, 1)),
                );
                j += 2;
            }
        }
    }
}

#[cfg(feature = "parallel")]
fn apply_rotation_pairs_par(
    amps: &mut [Complex64],
    pivot: usize,
    xlow: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
) {
    if pivot == 0 {
        amps.par_chunks_mut(MIN_PAR_ELEMS)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                apply_rot_pivot0_slice(chunk, chunk_idx * MIN_PAR_ELEMS, zmask, cos, m_lo, m_hi);
            });
        return;
    }

    let half = 1usize << pivot;
    let block = half << 1;
    let num_blocks = amps.len() / block;

    if num_blocks >= 4 {
        amps.par_chunks_mut(block)
            .with_min_len(chunk_min_len(block))
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let (lo, hi) = chunk.split_at_mut(half);
                apply_rot_pair_halves(lo, hi, chunk_idx * block, xlow, zmask, cos, m_lo, m_hi);
            });
        return;
    }

    let tile = MIN_PAR_ELEMS.min(half);
    let x_lo = xlow & (tile - 1);
    let x_hi = xlow & !(tile - 1);
    let num_tiles = half / tile;

    for (chunk_idx, chunk) in amps.chunks_exact_mut(block).enumerate() {
        let chunk_base = chunk_idx * block;
        let (lo, hi) = chunk.split_at_mut(half);
        let lo_ptr = SendPtr(lo.as_mut_ptr());
        let hi_ptr = SendPtr(hi.as_mut_ptr());
        (0..num_tiles).into_par_iter().for_each(|t| {
            let start = t * tile;
            let k_start = start ^ x_hi;
            // SAFETY: `lo` and `hi` come from `split_at_mut(half)` so they are disjoint.
            // `start = t * tile` spans disjoint aligned `tile`-element slices of `lo`, and
            // `k_start = start ^ x_hi` is a bijection on aligned `tile`-element slices of
            // `hi` because `x_hi` is a multiple of `tile` strictly below `half`.
            let (lo_t, hi_t) = unsafe {
                (
                    std::slice::from_raw_parts_mut(lo_ptr.as_complex_ptr().add(start), tile),
                    std::slice::from_raw_parts_mut(hi_ptr.as_complex_ptr().add(k_start), tile),
                )
            };
            apply_rot_pair_halves(lo_t, hi_t, chunk_base + start, x_lo, zmask, cos, m_lo, m_hi);
        });
    }
}

#[inline(always)]
fn apply_rot_pivot0_slice(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
) {
    debug_assert!(slice.len().is_multiple_of(2) && base.is_multiple_of(2));
    let imag = m_hi.re == 0.0 && m_lo == m_hi;
    let real = m_hi.im == 0.0 && m_lo == -m_hi;

    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 2 && (imag || real) && has_avx2_fma_popcnt() {
        // SAFETY: AVX2 detected (along with FMA and POPCNT); `slice.len() >= 2` is even.
        unsafe {
            if imag {
                apply_rot_pivot0_avx2fma::<true>(slice, base, zmask, cos, m_lo, m_hi);
            } else {
                apply_rot_pivot0_avx2fma::<false>(slice, base, zmask, cos, m_lo, m_hi);
            }
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if slice.len() >= 2 && (imag || real) {
        // SAFETY: NEON is baseline on aarch64; `slice.len() >= 2` is even.
        unsafe { apply_rot_pivot0_neon(slice, base, zmask, cos, m_lo, m_hi, imag) };
        return;
    }

    let (chunks, _) = slice.as_chunks_mut::<2>();
    for (j, [amp_a, amp_b]) in chunks.iter_mut().enumerate() {
        let (a, b) = (*amp_a, *amp_b);
        if ((base + j * 2) & zmask).count_ones() & 1 == 0 {
            *amp_a = a * cos + b * m_lo;
            *amp_b = b * cos + a * m_hi;
        } else {
            *amp_a = a * cos - b * m_lo;
            *amp_b = b * cos - a * m_hi;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
unsafe fn apply_rot_pivot0_avx2fma<const IMAG: bool>(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = slice.len();
        let ptr = slice.as_mut_ptr() as *mut f64;
        let c_vec = _mm256_set1_pd(cos);
        let i_mask = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
        let im_s_vec = _mm256_set1_pd(m_hi.im);
        let m_vec = _mm256_setr_pd(m_lo.re, m_lo.re, m_hi.re, m_hi.re);

        let mut j = 0;
        while j < len {
            let p = ptr.add(j * 2);
            let v = _mm256_loadu_pd(p);
            let swap_ab = _mm256_permute2f128_pd(v, v, 0x01);
            let parity = ((base + j) & zmask).count_ones() & 1;
            let s_all = _mm256_castsi256_pd(_mm256_set1_epi64x((parity as i64) << 63));
            let new_v = if IMAG {
                let swap_rot = _mm256_permute_pd(swap_ab, 0b0101);
                _mm256_fmadd_pd(
                    im_s_vec,
                    _mm256_xor_pd(swap_rot, _mm256_xor_pd(s_all, i_mask)),
                    _mm256_mul_pd(c_vec, v),
                )
            } else {
                _mm256_fmadd_pd(
                    m_vec,
                    _mm256_xor_pd(swap_ab, s_all),
                    _mm256_mul_pd(c_vec, v),
                )
            };
            _mm256_storeu_pd(p, new_v);
            j += 2;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_rot_pivot0_neon(
    slice: &mut [Complex64],
    base: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
    imag: bool,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = slice.len();
        let ptr = slice.as_mut_ptr() as *mut f64;
        let c_vec = vdupq_n_f64(cos);
        let s_pos = vcombine_f64(vdup_n_f64(-m_hi.im), vdup_n_f64(m_hi.im));
        let s_neg = vnegq_f64(s_pos);
        let m_lo_pos = vdupq_n_f64(m_lo.re);
        let m_hi_pos = vdupq_n_f64(m_hi.re);
        let m_lo_neg = vnegq_f64(m_lo_pos);
        let m_hi_neg = vnegq_f64(m_hi_pos);

        let mut j = 0;
        while j < len {
            let p0 = ptr.add(j * 2);
            let p1 = p0.add(2);
            let a = vld1q_f64(p0);
            let b = vld1q_f64(p1);
            let even = ((base + j) & zmask).count_ones() & 1 == 0;
            let (new_a, new_b) = if imag {
                let sv = if even { s_pos } else { s_neg };
                (
                    vfmaq_f64(vmulq_f64(c_vec, a), sv, vextq_f64(b, b, 1)),
                    vfmaq_f64(vmulq_f64(c_vec, b), sv, vextq_f64(a, a, 1)),
                )
            } else {
                let (ml, mh) = if even {
                    (m_lo_pos, m_hi_pos)
                } else {
                    (m_lo_neg, m_hi_neg)
                };
                (
                    vfmaq_f64(vmulq_f64(c_vec, a), ml, b),
                    vfmaq_f64(vmulq_f64(c_vec, b), mh, a),
                )
            };
            vst1q_f64(p0, new_a);
            vst1q_f64(p1, new_b);
            j += 2;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn apply_rot_pair_halves(
    lo: &mut [Complex64],
    hi: &mut [Complex64],
    base: usize,
    xlow: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
) {
    debug_assert_eq!(lo.len(), hi.len());
    let imag = m_hi.re == 0.0 && m_lo == m_hi;
    let real = m_hi.im == 0.0 && m_lo == -m_hi;

    #[cfg(target_arch = "x86_64")]
    if lo.len() >= 2 && (imag || real) && has_avx2_fma_popcnt() {
        let run = 1usize << (((xlow | zmask) & (lo.len() - 1)) | lo.len()).trailing_zeros();
        if run >= 4 {
            // SAFETY: AVX2 detected (along with FMA and POPCNT); `lo` and `hi` have equal
            // power-of-two lengths, and `run >= 4` divides `lo.len()`.
            unsafe {
                if imag {
                    apply_rot_runs_avx2fma::<true>(lo, hi, base, xlow, zmask, run, cos, m_lo, m_hi);
                } else {
                    apply_rot_runs_avx2fma::<false>(
                        lo, hi, base, xlow, zmask, run, cos, m_lo, m_hi,
                    );
                }
            }
            return;
        }
        let x0 = (xlow & 1) != 0;
        // SAFETY: AVX2 detected (along with FMA and POPCNT); `lo.len() >= 2` is a power of two
        // matching `hi.len()` with `xlow < lo.len()`.
        unsafe {
            match (x0, imag) {
                (false, false) => rot_pair_halves_avx2fma::<false, false>(
                    lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                ),
                (false, true) => rot_pair_halves_avx2fma::<false, true>(
                    lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                ),
                (true, false) => rot_pair_halves_avx2fma::<true, false>(
                    lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                ),
                (true, true) => rot_pair_halves_avx2fma::<true, true>(
                    lo, hi, base, xlow, zmask, cos, m_lo, m_hi,
                ),
            }
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if lo.len() >= 2 && (imag || real) {
        // SAFETY: NEON is baseline on aarch64; `lo.len() == hi.len() >= 2` with `xlow < lo.len()`.
        unsafe {
            rot_pair_halves_neon(lo, hi, base, xlow, zmask, cos, m_lo, m_hi, imag);
        }
        return;
    }

    for (i, amp_lo) in lo.iter_mut().enumerate() {
        let k = i ^ xlow;
        let a = *amp_lo;
        let b = hi[k];
        if ((base + i) & zmask).count_ones() & 1 == 0 {
            *amp_lo = a * cos + b * m_lo;
            hi[k] = b * cos + a * m_hi;
        } else {
            *amp_lo = a * cos - b * m_lo;
            hi[k] = b * cos - a * m_hi;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,popcnt")]
unsafe fn apply_rot_runs_avx2fma<const IMAG: bool>(
    lo: &mut [Complex64],
    hi: &mut [Complex64],
    base: usize,
    xlow: usize,
    zmask: usize,
    run: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = lo.len();
        let lo_ptr = lo.as_mut_ptr() as *mut f64;
        let hi_ptr = hi.as_mut_ptr() as *mut f64;
        let c_vec = _mm256_set1_pd(cos);
        let i_mask = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);

        let mut start = 0;
        while start < len {
            let k_start = start ^ xlow;
            let odd = ((base + start) & zmask).count_ones() & 1 == 1;
            let im_s = _mm256_set1_pd(if odd { -m_hi.im } else { m_hi.im });
            let ml = _mm256_set1_pd(if odd { -m_lo.re } else { m_lo.re });
            let mh = _mm256_set1_pd(if odd { -m_hi.re } else { m_hi.re });

            let mut j = 0;
            while j < run {
                let p_lo = lo_ptr.add((start + j) * 2);
                let p_hi = hi_ptr.add((k_start + j) * 2);
                let a = _mm256_loadu_pd(p_lo);
                let b = _mm256_loadu_pd(p_hi);
                let (new_a, new_b) = if IMAG {
                    let b_rot = _mm256_xor_pd(_mm256_permute_pd(b, 0b0101), i_mask);
                    let a_rot = _mm256_xor_pd(_mm256_permute_pd(a, 0b0101), i_mask);
                    (
                        _mm256_fmadd_pd(im_s, b_rot, _mm256_mul_pd(c_vec, a)),
                        _mm256_fmadd_pd(im_s, a_rot, _mm256_mul_pd(c_vec, b)),
                    )
                } else {
                    (
                        _mm256_fmadd_pd(ml, b, _mm256_mul_pd(c_vec, a)),
                        _mm256_fmadd_pd(mh, a, _mm256_mul_pd(c_vec, b)),
                    )
                };
                _mm256_storeu_pd(p_lo, new_a);
                _mm256_storeu_pd(p_hi, new_b);
                j += 2;
            }
            start += run;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,popcnt")]
unsafe fn rot_pair_halves_avx2fma<const X0: bool, const IMAG: bool>(
    lo: &mut [Complex64],
    hi: &mut [Complex64],
    base: usize,
    xlow: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = lo.len();
        let lo_ptr = lo.as_mut_ptr() as *mut f64;
        let hi_ptr = hi.as_mut_ptr() as *mut f64;
        let x_hi = xlow & !1;
        let z0 = (zmask & 1) != 0;

        let c_vec = _mm256_set1_pd(cos);
        let z0_flip = if z0 {
            _mm256_setr_pd(0.0, 0.0, -0.0, -0.0)
        } else {
            _mm256_setzero_pd()
        };
        let z0_flip_hi = if X0 && z0 {
            _mm256_setr_pd(-0.0, -0.0, 0.0, 0.0)
        } else {
            z0_flip
        };

        let i_mask = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
        let im_s_vec = _mm256_set1_pd(m_hi.im);
        let m_lo_vec = _mm256_set1_pd(m_lo.re);
        let m_hi_vec = _mm256_set1_pd(m_hi.re);

        let mut i = 0;
        while i < len {
            let k_base = i ^ x_hi;
            let p_lo = lo_ptr.add(i * 2);
            let p_hi = hi_ptr.add(k_base * 2);

            let a = _mm256_loadu_pd(p_lo);
            let b_raw = _mm256_loadu_pd(p_hi);
            let (b, a_for_hi) = if X0 {
                (
                    _mm256_permute2f128_pd(b_raw, b_raw, 0x01),
                    _mm256_permute2f128_pd(a, a, 0x01),
                )
            } else {
                (b_raw, a)
            };

            let p0 = ((base + i) & zmask).count_ones() & 1;
            let s0_all = _mm256_castsi256_pd(_mm256_set1_epi64x((p0 as i64) << 63));
            let sign_lo = _mm256_xor_pd(s0_all, z0_flip);
            let sign_hi = _mm256_xor_pd(s0_all, z0_flip_hi);

            let (new_a, new_b) = if IMAG {
                let b_swap = _mm256_permute_pd(b, 0b0101);
                let a_swap = _mm256_permute_pd(a_for_hi, 0b0101);
                (
                    _mm256_fmadd_pd(
                        im_s_vec,
                        _mm256_xor_pd(b_swap, _mm256_xor_pd(sign_lo, i_mask)),
                        _mm256_mul_pd(c_vec, a),
                    ),
                    _mm256_fmadd_pd(
                        im_s_vec,
                        _mm256_xor_pd(a_swap, _mm256_xor_pd(sign_hi, i_mask)),
                        _mm256_mul_pd(c_vec, b_raw),
                    ),
                )
            } else {
                (
                    _mm256_fmadd_pd(m_lo_vec, _mm256_xor_pd(b, sign_lo), _mm256_mul_pd(c_vec, a)),
                    _mm256_fmadd_pd(
                        m_hi_vec,
                        _mm256_xor_pd(a_for_hi, sign_hi),
                        _mm256_mul_pd(c_vec, b_raw),
                    ),
                )
            };

            _mm256_storeu_pd(p_lo, new_a);
            _mm256_storeu_pd(p_hi, new_b);
            i += 2;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn rot_pair_halves_neon(
    lo: &mut [Complex64],
    hi: &mut [Complex64],
    base: usize,
    xlow: usize,
    zmask: usize,
    cos: f64,
    m_lo: Complex64,
    m_hi: Complex64,
    imag: bool,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = lo.len();
        let lo_ptr = lo.as_mut_ptr() as *mut f64;
        let hi_ptr = hi.as_mut_ptr() as *mut f64;
        let c_vec = vdupq_n_f64(cos);
        let s_pos = vcombine_f64(vdup_n_f64(-m_hi.im), vdup_n_f64(m_hi.im));
        let s_neg = vnegq_f64(s_pos);
        let m_lo_pos = vdupq_n_f64(m_lo.re);
        let m_hi_pos = vdupq_n_f64(m_hi.re);
        let m_lo_neg = vnegq_f64(m_lo_pos);
        let m_hi_neg = vnegq_f64(m_hi_pos);

        for i in 0..len {
            let k = i ^ xlow;
            let p_lo = lo_ptr.add(i * 2);
            let p_hi = hi_ptr.add(k * 2);
            let a = vld1q_f64(p_lo);
            let b = vld1q_f64(p_hi);
            let even = ((base + i) & zmask).count_ones() & 1 == 0;
            let (new_a, new_b) = if imag {
                let sv = if even { s_pos } else { s_neg };
                (
                    vfmaq_f64(vmulq_f64(c_vec, a), sv, vextq_f64(b, b, 1)),
                    vfmaq_f64(vmulq_f64(c_vec, b), sv, vextq_f64(a, a, 1)),
                )
            } else {
                let (ml, mh) = if even {
                    (m_lo_pos, m_hi_pos)
                } else {
                    (m_lo_neg, m_hi_neg)
                };
                (
                    vfmaq_f64(vmulq_f64(c_vec, a), ml, b),
                    vfmaq_f64(vmulq_f64(c_vec, b), mh, a),
                )
            };
            vst1q_f64(p_lo, new_a);
            vst1q_f64(p_hi, new_b);
        }
    }
}

// ---------------------------------------------------------------------------
// Register Clifford gates: H, Sdg, CxFan
// ---------------------------------------------------------------------------

pub(super) fn apply_to_amps(amps: &mut [Complex64], gate: &RegisterGate) {
    match *gate {
        RegisterGate::H(m) => apply_h(amps, m),
        RegisterGate::Sdg(m) => apply_sdg(amps, m),
        RegisterGate::CxFan { controls, target } => apply_cx_fan(amps, controls, target),
    }
}

fn apply_h(amps: &mut [Complex64], bit: usize) {
    let half = 1usize << bit;
    let block = half << 1;

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        if bit == 0 {
            amps.par_chunks_mut(MIN_PAR_ELEMS)
                .for_each(apply_h_bit0_slice);
        } else if amps.len() / block >= 4 {
            amps.par_chunks_mut(block)
                .with_min_len(chunk_min_len(block))
                .for_each(|blk| {
                    let (lo, hi) = blk.split_at_mut(half);
                    apply_h_halves(lo, hi);
                });
        } else {
            for blk in amps.chunks_exact_mut(block) {
                let (lo, hi) = blk.split_at_mut(half);
                lo.par_chunks_mut(MIN_PAR_ELEMS)
                    .zip(hi.par_chunks_mut(MIN_PAR_ELEMS))
                    .for_each(|(l, r)| apply_h_halves(l, r));
            }
        }
        return;
    }

    if bit == 0 {
        apply_h_bit0_slice(amps);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if half >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `half >= 2` divides `amps.len()`.
        unsafe { apply_h_blocks_avx2(amps, half) };
        return;
    }
    for blk in amps.chunks_exact_mut(block) {
        let (lo, hi) = blk.split_at_mut(half);
        apply_h_halves(lo, hi);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_h_blocks_avx2(amps: &mut [Complex64], half: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let block = half << 1;
        for blk in amps.chunks_exact_mut(block) {
            let (lo, hi) = blk.split_at_mut(half);
            apply_h_halves_avx2(lo, hi);
        }
    }
}

#[inline(always)]
fn apply_h_bit0_slice(slice: &mut [Complex64]) {
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 4 && has_avx2() {
        // SAFETY: AVX2 detected; `slice.len() >= 4` is a multiple of 2 (power of two).
        unsafe { apply_h_bit0_avx2(slice) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if slice.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `slice.len() >= 2` is even.
        unsafe { apply_h_bit0_neon(slice) };
        return;
    }
    let (chunks, _) = slice.as_chunks_mut::<2>();
    for [a0, a1] in chunks {
        let (x, y) = (*a0, *a1);
        *a0 = (x + y) * FRAC_1_SQRT_2;
        *a1 = (x - y) * FRAC_1_SQRT_2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_h_bit0_avx2(slice: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr() as *mut f64;
        let scale = _mm256_set1_pd(FRAC_1_SQRT_2);
        let quads = slice.len() / 4;
        for i in 0..quads {
            let p = ptr.add(i * 8);
            let v0 = _mm256_loadu_pd(p);
            let v1 = _mm256_loadu_pd(p.add(4));
            let a = _mm256_permute2f128_pd(v0, v1, 0x20);
            let b = _mm256_permute2f128_pd(v0, v1, 0x31);
            let sum = _mm256_mul_pd(_mm256_add_pd(a, b), scale);
            let diff = _mm256_mul_pd(_mm256_sub_pd(a, b), scale);
            _mm256_storeu_pd(p, _mm256_permute2f128_pd(sum, diff, 0x20));
            _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd(sum, diff, 0x31));
        }
        for [a0, a1] in slice[quads * 4..].as_chunks_mut::<2>().0 {
            let (x, y) = (*a0, *a1);
            *a0 = (x + y) * FRAC_1_SQRT_2;
            *a1 = (x - y) * FRAC_1_SQRT_2;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_h_bit0_neon(slice: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr() as *mut f64;
        let scale = vdupq_n_f64(FRAC_1_SQRT_2);
        let mut i = 0;
        while i < slice.len() {
            let p = ptr.add(i * 2);
            let a = vld1q_f64(p);
            let b = vld1q_f64(p.add(2));
            vst1q_f64(p, vmulq_f64(vaddq_f64(a, b), scale));
            vst1q_f64(p.add(2), vmulq_f64(vsubq_f64(a, b), scale));
            i += 2;
        }
    }
}

#[inline(always)]
fn apply_h_halves(lo: &mut [Complex64], hi: &mut [Complex64]) {
    debug_assert_eq!(lo.len(), hi.len());
    #[cfg(target_arch = "x86_64")]
    if lo.len() >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `lo` and `hi` are disjoint equal-length slices.
        unsafe { apply_h_halves_avx2(lo, hi) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if lo.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `lo` and `hi` are disjoint equal-length slices.
        unsafe { apply_h_halves_neon(lo, hi) };
        return;
    }
    for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
        let (x, y) = (*a0, *a1);
        *a0 = (x + y) * FRAC_1_SQRT_2;
        *a1 = (x - y) * FRAC_1_SQRT_2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_h_halves_avx2(lo: &mut [Complex64], hi: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let lp = lo.as_mut_ptr() as *mut f64;
        let hp = hi.as_mut_ptr() as *mut f64;
        let scale = _mm256_set1_pd(FRAC_1_SQRT_2);
        let pairs = lo.len() / 2;
        for i in 0..pairs {
            let off = i * 4;
            let a = _mm256_loadu_pd(lp.add(off));
            let b = _mm256_loadu_pd(hp.add(off));
            _mm256_storeu_pd(lp.add(off), _mm256_mul_pd(_mm256_add_pd(a, b), scale));
            _mm256_storeu_pd(hp.add(off), _mm256_mul_pd(_mm256_sub_pd(a, b), scale));
        }
        if !lo.len().is_multiple_of(2) {
            let last = lo.len() - 1;
            let (x, y) = (lo[last], hi[last]);
            lo[last] = (x + y) * FRAC_1_SQRT_2;
            hi[last] = (x - y) * FRAC_1_SQRT_2;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_h_halves_neon(lo: &mut [Complex64], hi: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let lp = lo.as_mut_ptr() as *mut f64;
        let hp = hi.as_mut_ptr() as *mut f64;
        let scale = vdupq_n_f64(FRAC_1_SQRT_2);
        for i in 0..lo.len() {
            let off = i * 2;
            let a = vld1q_f64(lp.add(off));
            let b = vld1q_f64(hp.add(off));
            vst1q_f64(lp.add(off), vmulq_f64(vaddq_f64(a, b), scale));
            vst1q_f64(hp.add(off), vmulq_f64(vsubq_f64(a, b), scale));
        }
    }
}

fn apply_sdg(amps: &mut [Complex64], bit: usize) {
    let half = 1usize << bit;
    let block = half << 1;

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        if bit == 0 {
            amps.par_chunks_mut(MIN_PAR_ELEMS)
                .for_each(apply_sdg_bit0_slice);
        } else if amps.len() / block >= 4 {
            amps.par_chunks_mut(block)
                .with_min_len(chunk_min_len(block))
                .for_each(|blk| apply_sdg_slice(&mut blk[half..]));
        } else {
            for blk in amps.chunks_exact_mut(block) {
                blk[half..]
                    .par_chunks_mut(MIN_PAR_ELEMS)
                    .for_each(apply_sdg_slice);
            }
        }
        return;
    }

    if bit == 0 {
        apply_sdg_bit0_slice(amps);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if half >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `half >= 2` divides `amps.len()`.
        unsafe { apply_sdg_blocks_avx2(amps, half) };
        return;
    }
    for blk in amps.chunks_exact_mut(block) {
        apply_sdg_slice(&mut blk[half..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_sdg_blocks_avx2(amps: &mut [Complex64], half: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let block = half << 1;
        for blk in amps.chunks_exact_mut(block) {
            apply_sdg_slice_avx2(&mut blk[half..]);
        }
    }
}

#[inline(always)]
fn apply_sdg_bit0_slice(slice: &mut [Complex64]) {
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `slice.len() >= 2` is even.
        unsafe { apply_sdg_bit0_avx2(slice) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if slice.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `slice.len() >= 2` is even.
        unsafe { apply_sdg_bit0_neon(slice) };
        return;
    }
    let (chunks, _) = slice.as_chunks_mut::<2>();
    for [_, a1] in chunks {
        *a1 = Complex64::new(a1.im, -a1.re);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_sdg_bit0_avx2(slice: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr() as *mut f64;
        let sign = _mm256_setr_pd(0.0, 0.0, 0.0, -0.0);
        let pairs = slice.len() / 2;
        for i in 0..pairs {
            let p = ptr.add(i * 4);
            let v = _mm256_loadu_pd(p);
            let sw = _mm256_permute_pd(v, 0b0110);
            _mm256_storeu_pd(p, _mm256_xor_pd(sw, sign));
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_sdg_bit0_neon(slice: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr() as *mut f64;
        let sign = vcombine_u64(vdup_n_u64(0), vdup_n_u64(1u64 << 63));
        let mut i = 1;
        while i < slice.len() {
            let p = ptr.add(i * 2);
            let v = vld1q_f64(p);
            let sw = vextq_f64(v, v, 1);
            let res = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sw), sign));
            vst1q_f64(p, res);
            i += 2;
        }
    }
}

#[inline(always)]
fn apply_sdg_slice(slice: &mut [Complex64]) {
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `slice` is a valid mutable slice.
        unsafe { apply_sdg_slice_avx2(slice) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if slice.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `slice` is a valid mutable slice.
        unsafe { apply_sdg_slice_neon(slice) };
        return;
    }
    for a in slice {
        *a = Complex64::new(a.im, -a.re);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_sdg_slice_avx2(slice: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr() as *mut f64;
        let sign = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
        let pairs = slice.len() / 2;
        for i in 0..pairs {
            let p = ptr.add(i * 4);
            let v = _mm256_loadu_pd(p);
            let sw = _mm256_permute_pd(v, 0b0101);
            _mm256_storeu_pd(p, _mm256_xor_pd(sw, sign));
        }
        if !slice.len().is_multiple_of(2) {
            let last = &mut slice[slice.len() - 1];
            *last = Complex64::new(last.im, -last.re);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_sdg_slice_neon(slice: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr() as *mut f64;
        let sign = vcombine_u64(vdup_n_u64(0), vdup_n_u64(1u64 << 63));
        for i in 0..slice.len() {
            let p = ptr.add(i * 2);
            let v = vld1q_f64(p);
            let sw = vextq_f64(v, v, 1);
            let res = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sw), sign));
            vst1q_f64(p, res);
        }
    }
}

fn apply_cx_fan(amps: &mut [Complex64], controls: usize, target: usize) {
    if controls == 0 {
        return;
    }
    let half = 1usize << target;
    let block = half << 1;

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        if target == 0 {
            amps.par_chunks_mut(MIN_PAR_ELEMS)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    apply_cx_fan_bit0_slice(chunk, chunk_idx * MIN_PAR_ELEMS, controls);
                });
        } else if amps.len() / block >= 4 {
            amps.par_chunks_mut(block)
                .with_min_len(chunk_min_len(block))
                .enumerate()
                .for_each(|(chunk_idx, blk)| {
                    let (lo, hi) = blk.split_at_mut(half);
                    apply_cx_fan_halves(lo, hi, chunk_idx * block, controls);
                });
        } else {
            for (chunk_idx, blk) in amps.chunks_exact_mut(block).enumerate() {
                let chunk_base = chunk_idx * block;
                let (lo, hi) = blk.split_at_mut(half);
                lo.par_chunks_mut(MIN_PAR_ELEMS)
                    .zip(hi.par_chunks_mut(MIN_PAR_ELEMS))
                    .enumerate()
                    .for_each(|(t, (l, r))| {
                        apply_cx_fan_halves(l, r, chunk_base + t * MIN_PAR_ELEMS, controls);
                    });
            }
        }
        return;
    }

    if target == 0 {
        apply_cx_fan_bit0_slice(amps, 0, controls);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if half >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `half >= 2` is a power of two dividing `amps.len()`.
        unsafe { apply_cx_fan_blocks_avx2(amps, half, controls) };
        return;
    }
    for (chunk_idx, blk) in amps.chunks_exact_mut(block).enumerate() {
        let (lo, hi) = blk.split_at_mut(half);
        apply_cx_fan_halves(lo, hi, chunk_idx * block, controls);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_cx_fan_blocks_avx2(amps: &mut [Complex64], half: usize, controls: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let block = half << 1;
        let c_low = controls & (half - 1);
        if c_low == 0 {
            for (chunk_idx, blk) in amps.chunks_exact_mut(block).enumerate() {
                if ((chunk_idx * block) & controls).count_ones() & 1 == 1 {
                    let (lo, hi) = blk.split_at_mut(half);
                    swap_complex_avx2_inline(lo, hi);
                }
            }
            return;
        }
        let run = 1usize << c_low.trailing_zeros();
        if run >= 4 {
            for (chunk_idx, blk) in amps.chunks_exact_mut(block).enumerate() {
                let base = chunk_idx * block;
                let (lo, hi) = blk.split_at_mut(half);
                for start in (0..half).step_by(run) {
                    if ((base + start) & controls).count_ones() & 1 == 1 {
                        swap_complex_avx2_inline(
                            &mut lo[start..start + run],
                            &mut hi[start..start + run],
                        );
                    }
                }
            }
        } else if run == 2 {
            for (chunk_idx, blk) in amps.chunks_exact_mut(block).enumerate() {
                let (lo, hi) = blk.split_at_mut(half);
                apply_cx_fan_run2_avx2(lo, hi, chunk_idx * block, controls);
            }
        } else {
            for (chunk_idx, blk) in amps.chunks_exact_mut(block).enumerate() {
                let base = chunk_idx * block;
                let (lo, hi) = blk.split_at_mut(half);
                let mut s = 0;
                while s < half {
                    let p0 = ((base + s) & controls).count_ones() & 1;
                    let idx = s + (1 - p0 as usize);
                    std::mem::swap(&mut lo[idx], &mut hi[idx]);
                    s += 2;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn swap_complex_avx2_inline(lo: &mut [Complex64], hi: &mut [Complex64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let lp = lo.as_mut_ptr() as *mut f64;
        let hp = hi.as_mut_ptr() as *mut f64;
        let pairs = lo.len() / 2;
        for i in 0..pairs {
            let off = i * 4;
            let a = _mm256_loadu_pd(lp.add(off));
            let b = _mm256_loadu_pd(hp.add(off));
            _mm256_storeu_pd(lp.add(off), b);
            _mm256_storeu_pd(hp.add(off), a);
        }
        if !lo.len().is_multiple_of(2) {
            let last = lo.len() - 1;
            std::mem::swap(&mut lo[last], &mut hi[last]);
        }
    }
}

#[inline(always)]
fn apply_cx_fan_bit0_slice(slice: &mut [Complex64], base: usize, controls: usize) {
    debug_assert_eq!(controls & 1, 0);
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 4 && has_avx2() {
        // SAFETY: AVX2 detected; `slice.len() >= 4` is a power of two.
        unsafe { apply_cx_fan_bit0_avx2(slice, base, controls) };
        return;
    }
    let c_low = controls & (slice.len() - 1);
    let run = if c_low == 0 {
        slice.len()
    } else {
        1usize << c_low.trailing_zeros()
    };
    for start in (0..slice.len()).step_by(run) {
        if ((base + start) & controls).count_ones() & 1 == 1 {
            let (chunks, _) = slice[start..start + run].as_chunks_mut::<2>();
            for [a0, a1] in chunks {
                std::mem::swap(a0, a1);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_cx_fan_bit0_avx2(slice: &mut [Complex64], base: usize, controls: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = slice.len();
        let ptr = slice.as_mut_ptr() as *mut f64;
        let c_low = controls & (len - 1);
        let run = if c_low == 0 {
            len
        } else {
            1usize << c_low.trailing_zeros()
        };
        if run >= 4 {
            let mut start = 0;
            while start < len {
                if ((base + start) & controls).count_ones() & 1 == 1 {
                    let mut j = start;
                    while j < start + run {
                        let p = ptr.add(j * 2);
                        let v = _mm256_loadu_pd(p);
                        _mm256_storeu_pd(p, _mm256_permute2f128_pd(v, v, 0x01));
                        j += 2;
                    }
                }
                start += run;
            }
        } else {
            // `run == 2` (bit 1 is in `controls`): in every 4-amplitude group, exactly
            // one pair has odd parity.
            let mut j = 0;
            while j < len {
                let p0 = ((base + j) & controls).count_ones() & 1;
                let off = (j + if p0 == 1 { 0 } else { 2 }) * 2;
                let p = ptr.add(off);
                let v = _mm256_loadu_pd(p);
                _mm256_storeu_pd(p, _mm256_permute2f128_pd(v, v, 0x01));
                j += 4;
            }
        }
    }
}

#[inline(always)]
fn apply_cx_fan_halves(lo: &mut [Complex64], hi: &mut [Complex64], base: usize, controls: usize) {
    let len = lo.len();
    debug_assert_eq!(len, hi.len());
    let c_low = controls & (len - 1);
    if c_low == 0 {
        if (base & controls).count_ones() & 1 == 1 {
            swap_slices(lo, hi);
        }
        return;
    }
    let run = 1usize << c_low.trailing_zeros();
    if run >= 4 {
        for start in (0..len).step_by(run) {
            if ((base + start) & controls).count_ones() & 1 == 1 {
                swap_slices(&mut lo[start..start + run], &mut hi[start..start + run]);
            }
        }
    } else if run == 2 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 detected; `len >= 4` is a power of two and `lo.len() == hi.len()`.
            unsafe { apply_cx_fan_run2_avx2(lo, hi, base, controls) };
            return;
        }
        let mut s = 0;
        while s < len {
            let p0 = ((base + s) & controls).count_ones() & 1;
            let idx = s + if p0 == 1 { 0 } else { 2 };
            std::mem::swap(&mut lo[idx], &mut hi[idx]);
            std::mem::swap(&mut lo[idx + 1], &mut hi[idx + 1]);
            s += 4;
        }
    } else {
        // `run == 1`: bit 0 is in `controls`, so parity alternates every element.
        let mut s = 0;
        while s < len {
            let p0 = ((base + s) & controls).count_ones() & 1;
            let idx = s + (1 - p0 as usize);
            std::mem::swap(&mut lo[idx], &mut hi[idx]);
            s += 2;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_cx_fan_run2_avx2(
    lo: &mut [Complex64],
    hi: &mut [Complex64],
    base: usize,
    controls: usize,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let len = lo.len();
        let lp = lo.as_mut_ptr() as *mut f64;
        let hp = hi.as_mut_ptr() as *mut f64;
        let mut s = 0;
        while s < len {
            let p0 = ((base + s) & controls).count_ones() & 1;
            let off = (s + if p0 == 1 { 0 } else { 2 }) * 2;
            let a = _mm256_loadu_pd(lp.add(off));
            let b = _mm256_loadu_pd(hp.add(off));
            _mm256_storeu_pd(lp.add(off), b);
            _mm256_storeu_pd(hp.add(off), a);
            s += 4;
        }
    }
}

// ---------------------------------------------------------------------------
// Marginal table fold: table[gather(b)] += |amps[b]|^2 in increasing b order
// ---------------------------------------------------------------------------

/// Sum `|amps[b]|^2` into `table[i]` over every `b` whose bit `pivots[j]` is bit `j` of
/// `i`, adding in increasing `b`.
pub(super) fn fold_table(amps: &[Complex64], pivots: &[usize], width: usize) -> Vec<f64> {
    let gather = |b: usize| {
        pivots
            .iter()
            .enumerate()
            .fold(0, |acc, (i, &c)| acc | (((b >> c) & 1) << i))
    };
    let lead = pivots
        .iter()
        .enumerate()
        .take_while(|&(i, &c)| i == c)
        .count();
    let mut table = vec![0.0f64; 1 << pivots.len()];

    if pivots.is_empty() {
        table[0] = amps.iter().map(Complex64::norm_sqr).sum();
        return table;
    }

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        fold_table_par(amps, pivots, width, lead, &mut table);
        return table;
    }

    if lead >= width.min(8) {
        for (h, block) in amps.chunks(1 << lead).enumerate() {
            let start = gather(h << lead);
            let run = &mut table[start..start + block.len()];
            if pivots.len() == width {
                norm_sqr_to_slice(block, run);
            } else {
                norm_sqr_add_to_slice(block, run);
            }
        }
    } else {
        let mut low = [0usize; 256];
        for (j, offset) in low.iter_mut().enumerate() {
            *offset = gather(j);
        }
        let mut norms = [0.0f64; 256];
        for (h, block) in amps.chunks(256).enumerate() {
            let base = gather(h << 8);
            norm_sqr_to_slice(block, &mut norms[..block.len()]);
            for (&norm, &offset) in norms[..block.len()].iter().zip(&low) {
                table[base | offset] += norm;
            }
        }
    }
    table
}

#[cfg(feature = "parallel")]
fn fold_table_par(
    amps: &[Complex64],
    pivots: &[usize],
    width: usize,
    lead: usize,
    table: &mut [f64],
) {
    let gather = |b: usize| {
        pivots
            .iter()
            .enumerate()
            .fold(0, |acc, (i, &c)| acc | (((b >> c) & 1) << i))
    };

    if pivots.len() == width {
        if lead == width {
            amps.par_chunks(MIN_PAR_ELEMS)
                .zip(table.par_chunks_mut(MIN_PAR_ELEMS))
                .for_each(|(src, dst)| norm_sqr_to_slice(src, dst));
            return;
        }
        if lead >= width.min(8) {
            let block_len = 1usize << lead;
            let table_ptr = SendMutPtr(table.as_mut_ptr());
            amps.par_chunks(block_len)
                .with_min_len(chunk_min_len(block_len))
                .enumerate()
                .for_each(|(h, block)| {
                    let start = gather(h << lead);
                    // SAFETY: `pivots.len() == width`, so `gather` is a bijection and each
                    // `h` maps to a distinct aligned `block_len`-element slice of `table`.
                    let run = unsafe {
                        std::slice::from_raw_parts_mut(table_ptr.ptr().add(start), block.len())
                    };
                    norm_sqr_to_slice(block, run);
                });
            return;
        }
        let mut low = [0usize; 256];
        for (j, offset) in low.iter_mut().enumerate() {
            *offset = gather(j);
        }
        let table_ptr = SendMutPtr(table.as_mut_ptr());
        amps.par_chunks(MIN_PAR_ELEMS)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let mut norms = [0.0f64; 256];
                let chunk_base = chunk_idx * MIN_PAR_ELEMS;
                for (sub, block) in chunk.chunks(256).enumerate() {
                    let base = gather(chunk_base + sub * 256);
                    norm_sqr_to_slice(block, &mut norms[..block.len()]);
                    for (&norm, &offset) in norms[..block.len()].iter().zip(&low) {
                        // SAFETY: `pivots.len() == width`, so `base | offset` is a unique
                        // index in `0..table.len()` across every `b` in `0..amps.len()`.
                        unsafe { table_ptr.store(base | offset, norm) };
                    }
                }
            });
        return;
    }

    // Partial rank (`pivots.len() < width`): output-partitioned accumulation preserves
    // strictly increasing `b` addition order and avoids write contention.
    let mut is_pivot = [false; 64];
    for &c in pivots {
        is_pivot[c] = true;
    }
    let free_bits: Vec<usize> = (0..width).filter(|&b| !is_pivot[b]).collect();

    if lead >= width.min(8) {
        let block_len = 1usize << lead;
        let strip = block_len.min(MIN_PAR_ELEMS);
        let hi_pivots = &pivots[lead..];
        let hi_groups = 1usize << hi_pivots.len();
        let free_count = 1usize << free_bits.len();

        let scatter_hi_pivots = |g: usize| -> usize {
            hi_pivots
                .iter()
                .enumerate()
                .fold(0usize, |acc, (i, &c)| acc | (((g >> i) & 1) << c))
        };
        let scatter_free = |u: usize| -> usize {
            free_bits
                .iter()
                .enumerate()
                .fold(0usize, |acc, (i, &c)| acc | (((u >> i) & 1) << c))
        };

        table
            .par_chunks_mut(strip)
            .enumerate()
            .for_each(|(strip_idx, dst)| {
                let strips_per_group = block_len / strip;
                let g = strip_idx / strips_per_group;
                let offset = (strip_idx % strips_per_group) * strip;
                let base_g = scatter_hi_pivots(g);
                debug_assert!(g < hi_groups);
                for u in 0..free_count {
                    let b = base_g | scatter_free(u) | offset;
                    norm_sqr_add_to_slice(&amps[b..b + strip], dst);
                }
            });
        return;
    }

    // General partial-rank scatter tables: partition `table` across workers and sum over
    // `free_bits` in ascending order, which visits `b` strictly ascending.
    let pivot_scatter = byte_scatter_lut(pivots);
    let free_scatter = byte_scatter_lut(&free_bits);
    let free_count = 1usize << free_bits.len();
    let chunk_t = (table.len() / (rayon::current_num_threads() * 4).max(1)).clamp(1, MIN_PAR_ELEMS);

    table
        .par_chunks_mut(chunk_t)
        .enumerate()
        .for_each(|(chunk_idx, dst)| {
            let t_base = chunk_idx * chunk_t;
            for (dt, out) in dst.iter_mut().enumerate() {
                let b_pivot = eval_scatter(&pivot_scatter, t_base + dt);
                let mut sum = 0.0;
                for u in 0..free_count {
                    let b = b_pivot | eval_scatter(&free_scatter, u);
                    sum += amps[b].norm_sqr();
                }
                *out = sum;
            }
        });
}

#[cfg(feature = "parallel")]
fn byte_scatter_lut(bits: &[usize]) -> Vec<[usize; 256]> {
    let bytes = bits.len().div_ceil(8);
    let mut lut = vec![[0usize; 256]; bytes];
    for (byte, table) in lut.iter_mut().enumerate() {
        for (val, entry) in table.iter_mut().enumerate() {
            *entry = (0..8)
                .filter(|&j| (val >> j) & 1 == 1 && 8 * byte + j < bits.len())
                .fold(0usize, |m, j| m | (1usize << bits[8 * byte + j]));
        }
    }
    lut
}

#[cfg(feature = "parallel")]
#[inline(always)]
fn eval_scatter(lut: &[[usize; 256]], value: usize) -> usize {
    let mut out = 0usize;
    for (byte, table) in lut.iter().enumerate() {
        out |= table[(value >> (8 * byte)) & 255];
    }
    out
}

/// `dst[i] += src[i].norm_sqr()`, bit-identical to scalar `re * re + im * im` accumulation.
#[inline(always)]
fn norm_sqr_add_to_slice(src: &[Complex64], dst: &mut [f64]) {
    debug_assert!(dst.len() >= src.len());
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 4 && has_avx2() {
        // SAFETY: AVX2 detected; `dst.len() >= src.len()`.
        unsafe { norm_sqr_add_to_slice_avx2(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if src.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `dst.len() >= src.len()`.
        unsafe { norm_sqr_add_to_slice_neon(src, dst) };
        return;
    }
    for (t, amp) in dst.iter_mut().zip(src) {
        *t += amp.norm_sqr();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn norm_sqr_add_to_slice_avx2(src: &[Complex64], dst: &mut [f64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let inp = src.as_ptr() as *const f64;
        let out = dst.as_mut_ptr();
        let quads = src.len() / 4;
        for i in 0..quads {
            let base_in = i * 8;
            let base_out = i * 4;
            let v0 = _mm256_loadu_pd(inp.add(base_in));
            let v1 = _mm256_loadu_pd(inp.add(base_in + 4));
            let sq0 = _mm256_mul_pd(v0, v0);
            let sq1 = _mm256_mul_pd(v1, v1);
            let h = _mm256_hadd_pd(sq0, sq1);
            let ordered = _mm256_permute4x64_pd(h, 0b11_01_10_00);
            let prev = _mm256_loadu_pd(out.add(base_out));
            _mm256_storeu_pd(out.add(base_out), _mm256_add_pd(prev, ordered));
        }
        let tail = quads * 4;
        for (j, c) in src[tail..].iter().enumerate() {
            *out.add(tail + j) += c.norm_sqr();
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn norm_sqr_add_to_slice_neon(src: &[Complex64], dst: &mut [f64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let inp = src.as_ptr() as *const f64;
        let out = dst.as_mut_ptr();
        let pairs = src.len() / 2;
        for i in 0..pairs {
            let base = i * 4;
            let v0 = vld1q_f64(inp.add(base));
            let v1 = vld1q_f64(inp.add(base + 2));
            let ns = vpaddq_f64(vmulq_f64(v0, v0), vmulq_f64(v1, v1));
            let prev = vld1q_f64(out.add(i * 2));
            vst1q_f64(out.add(i * 2), vaddq_f64(prev, ns));
        }
        if !src.len().is_multiple_of(2) {
            let last = src.len() - 1;
            *out.add(last) += src[last].norm_sqr();
        }
    }
}

// ---------------------------------------------------------------------------
// Anchor Kronecker product for ProductGauge::part_state
// ---------------------------------------------------------------------------

/// Build `⊗_b [a0_b, a1_b]` with bit `b` corresponding to `anchors[b]`.
///
/// For widths past 12, splits into an L1-resident 10-qubit low tensor product and a high
/// factor vector, filling the output in one parallel SIMD pass without intermediate copies.
pub(super) fn kron_anchors(anchors: &[[Complex64; 2]]) -> Vec<Complex64> {
    let width = anchors.len();
    if width == 0 {
        return vec![Complex64::new(1.0, 0.0)];
    }
    if width <= 12 {
        return build_small_kron(anchors);
    }

    let lo_bits = 10;
    let lo_len = 1usize << lo_bits;
    let lo = build_small_kron(&anchors[..lo_bits]);
    let hi = build_small_kron(&anchors[lo_bits..]);
    let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << width];

    #[cfg(feature = "parallel")]
    if should_parallelize(amps.len()) {
        amps.par_chunks_mut(lo_len)
            .enumerate()
            .for_each(|(c, chunk)| {
                scale_complex_to_slice(chunk, &lo, hi[c]);
            });
        return amps;
    }

    for (c, chunk) in amps.chunks_exact_mut(lo_len).enumerate() {
        scale_complex_to_slice(chunk, &lo, hi[c]);
    }
    amps
}

fn build_small_kron(anchors: &[[Complex64; 2]]) -> Vec<Complex64> {
    let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << anchors.len()];
    amps[0] = Complex64::new(1.0, 0.0);
    let mut len = 1usize;
    for &[a0, a1] in anchors {
        let (lo, hi) = amps[..2 * len].split_at_mut(len);
        scale_complex_to_slice(hi, lo, a1);
        scale_complex_slice(lo, a0);
        len *= 2;
    }
    amps
}

// ---------------------------------------------------------------------------
// Dense Pauli expectation value: <phi| P |phi>
// ---------------------------------------------------------------------------

/// `<phi| P |phi>` for the letter string `(x, z)` with no phase, using
/// `P|b> = i^#Y (-1)^|b & z| |b ^ x>`.
pub(super) fn dense_value(amps: &[Complex64], x: usize, z: usize) -> f64 {
    if x == 0 {
        let sum: f64 = {
            #[cfg(feature = "parallel")]
            if should_parallelize(amps.len()) {
                amps.par_chunks(MIN_PAR_ELEMS)
                    .enumerate()
                    .map(|(c, chunk)| dense_z_chunk(chunk, c * MIN_PAR_ELEMS, z))
                    .sum()
            } else {
                dense_z_chunk(amps, 0, z)
            }
            #[cfg(not(feature = "parallel"))]
            dense_z_chunk(amps, 0, z)
        };
        return sum;
    }

    let sum: Complex64 = {
        #[cfg(feature = "parallel")]
        if should_parallelize(amps.len()) {
            amps.par_chunks(MIN_PAR_ELEMS)
                .enumerate()
                .map(|(c, chunk)| dense_xz_chunk(amps, chunk, c * MIN_PAR_ELEMS, x, z))
                .sum()
        } else {
            dense_xz_chunk(amps, amps, 0, x, z)
        }
        #[cfg(not(feature = "parallel"))]
        dense_xz_chunk(amps, amps, 0, x, z)
    };
    (sum * Complex64::i().powu((x & z).count_ones())).re
}

#[inline(always)]
fn dense_z_chunk(chunk: &[Complex64], base: usize, z: usize) -> f64 {
    let mut sum = 0.0;
    for (j, &amp) in chunk.iter().enumerate() {
        let n = amp.norm_sqr();
        if ((base + j) & z).count_ones() & 1 == 1 {
            sum -= n;
        } else {
            sum += n;
        }
    }
    sum
}

#[inline(always)]
fn dense_xz_chunk(
    amps: &[Complex64],
    chunk: &[Complex64],
    base: usize,
    x: usize,
    z: usize,
) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    for (j, &amp) in chunk.iter().enumerate() {
        let b = base + j;
        let term = amps[b ^ x].conj() * amp;
        if (b & z).count_ones() & 1 == 1 {
            sum -= term;
        } else {
            sum += term;
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// XOR-index permutation on f64 tables for SplitPlan::dense_table
// ---------------------------------------------------------------------------

/// Permute `table` in place by swapping `table[t]` with `table[t ^ mask]` for all `t`.
pub(super) fn xor_permute_f64(table: &mut [f64], mask: usize) {
    if mask == 0 || table.len() < 2 {
        return;
    }
    let pivot = usize::BITS as usize - 1 - mask.leading_zeros() as usize;
    let half = 1usize << pivot;
    let block = half << 1;
    let xlow = mask ^ half;

    #[cfg(feature = "parallel")]
    if should_parallelize(table.len()) {
        if pivot == 0 {
            table
                .par_chunks_mut(MIN_PAR_ELEMS)
                .for_each(xor_permute_bit0_slice);
            return;
        }
        let num_blocks = table.len() / block;
        if num_blocks >= 4 {
            table
                .par_chunks_mut(block)
                .with_min_len(chunk_min_len(block))
                .for_each(|blk| {
                    let (lo, hi) = blk.split_at_mut(half);
                    xor_permute_halves_f64(lo, hi, xlow);
                });
            return;
        }
        let tile = MIN_PAR_ELEMS.min(half);
        let x_lo = xlow & (tile - 1);
        let x_hi = xlow & !(tile - 1);
        let num_tiles = half / tile;
        for blk in table.chunks_exact_mut(block) {
            let (lo, hi) = blk.split_at_mut(half);
            let lo_ptr = SendMutPtr(lo.as_mut_ptr());
            let hi_ptr = SendMutPtr(hi.as_mut_ptr());
            (0..num_tiles).into_par_iter().for_each(|t| {
                let start = t * tile;
                let k_start = start ^ x_hi;
                // SAFETY: `lo` and `hi` are disjoint halves of `blk`; `start` and
                // `k_start = start ^ x_hi` each biject aligned `tile`-element slices.
                let (lo_t, hi_t) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(lo_ptr.ptr().add(start), tile),
                        std::slice::from_raw_parts_mut(hi_ptr.ptr().add(k_start), tile),
                    )
                };
                xor_permute_halves_f64(lo_t, hi_t, x_lo);
            });
        }
        return;
    }

    if pivot == 0 {
        xor_permute_bit0_slice(table);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if half >= 2 && has_avx2() {
        // SAFETY: AVX2 detected; `half >= 2` is a power of two dividing `table.len()`.
        unsafe { xor_permute_blocks_avx2(table, half, xlow) };
        return;
    }
    for blk in table.chunks_exact_mut(block) {
        let (lo, hi) = blk.split_at_mut(half);
        xor_permute_halves_f64(lo, hi, xlow);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_permute_blocks_avx2(table: &mut [f64], half: usize, xlow: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let block = half << 1;
        if xlow == 0 {
            if half >= 4 {
                for blk in table.chunks_exact_mut(block) {
                    let (lo, hi) = blk.split_at_mut(half);
                    swap_f64_slices_avx2(lo, hi);
                }
            } else {
                for blk in table.chunks_exact_mut(block) {
                    let (lo, hi) = blk.split_at_mut(half);
                    lo.swap_with_slice(hi);
                }
            }
            return;
        }
        let run = 1usize << xlow.trailing_zeros();
        if run >= 4 {
            for blk in table.chunks_exact_mut(block) {
                let (lo, hi) = blk.split_at_mut(half);
                for start in (0..half).step_by(run) {
                    let k = start ^ xlow;
                    swap_f64_slices_avx2(&mut lo[start..start + run], &mut hi[k..k + run]);
                }
            }
        } else if run == 2 {
            for blk in table.chunks_exact_mut(block) {
                let (lo, hi) = blk.split_at_mut(half);
                let mut s = 0;
                while s < half {
                    let k = s ^ xlow;
                    std::mem::swap(&mut lo[s], &mut hi[k]);
                    std::mem::swap(&mut lo[s + 1], &mut hi[k + 1]);
                    s += 2;
                }
            }
        } else {
            for blk in table.chunks_exact_mut(block) {
                let (lo, hi) = blk.split_at_mut(half);
                xor_permute_run1_f64_sse(lo, hi, xlow);
            }
        }
    }
}

#[inline(always)]
fn xor_permute_bit0_slice(slice: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 4 && has_avx2() {
        // SAFETY: AVX2 detected; `slice.len() >= 4` is a power of two.
        unsafe { xor_permute_bit0_avx2(slice) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if slice.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `slice.len() >= 2` is even.
        unsafe { xor_permute_bit0_neon(slice) };
        return;
    }
    let (chunks, _) = slice.as_chunks_mut::<2>();
    for [a, b] in chunks {
        std::mem::swap(a, b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_permute_bit0_avx2(slice: &mut [f64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr();
        let quads = slice.len() / 4;
        for i in 0..quads {
            let p = ptr.add(i * 4);
            let v = _mm256_loadu_pd(p);
            _mm256_storeu_pd(p, _mm256_permute_pd(v, 0b0101));
        }
        for [a, b] in slice[quads * 4..].as_chunks_mut::<2>().0 {
            std::mem::swap(a, b);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn xor_permute_bit0_neon(slice: &mut [f64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ptr = slice.as_mut_ptr();
        let pairs = slice.len() / 2;
        for i in 0..pairs {
            let p = ptr.add(i * 2);
            let v = vld1q_f64(p);
            vst1q_f64(p, vextq_f64(v, v, 1));
        }
    }
}

#[inline(always)]
fn xor_permute_halves_f64(lo: &mut [f64], hi: &mut [f64], xlow: usize) {
    debug_assert_eq!(lo.len(), hi.len());
    if xlow == 0 {
        swap_f64_slices(lo, hi);
        return;
    }
    let run = 1usize << xlow.trailing_zeros();
    if run >= 4 {
        for start in (0..lo.len()).step_by(run) {
            let k = start ^ xlow;
            swap_f64_slices(&mut lo[start..start + run], &mut hi[k..k + run]);
        }
    } else if run == 2 {
        let mut s = 0;
        while s < lo.len() {
            let k = s ^ xlow;
            std::mem::swap(&mut lo[s], &mut hi[k]);
            std::mem::swap(&mut lo[s + 1], &mut hi[k + 1]);
            s += 2;
        }
    } else {
        #[cfg(target_arch = "x86_64")]
        if lo.len() >= 2 && has_avx2() {
            // SAFETY: AVX2 detected; `lo` and `hi` have equal even lengths and `xlow < lo.len()`.
            unsafe { xor_permute_run1_f64_sse(lo, hi, xlow) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if lo.len() >= 2 {
            // SAFETY: NEON is baseline on aarch64; `lo` and `hi` have equal even lengths.
            unsafe { xor_permute_run1_f64_neon(lo, hi, xlow) };
            return;
        }
        for (i, a) in lo.iter_mut().enumerate() {
            std::mem::swap(a, &mut hi[i ^ xlow]);
        }
    }
}

#[inline(always)]
fn swap_f64_slices(a: &mut [f64], b: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 4 && has_avx2() {
        // SAFETY: AVX2 detected; `a` and `b` are disjoint equal-length slices.
        unsafe { swap_f64_slices_avx2(a, b) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if a.len() >= 2 {
        // SAFETY: NEON is baseline on aarch64; `a` and `b` are disjoint equal-length slices.
        unsafe { swap_f64_slices_neon(a, b) };
        return;
    }
    a.swap_with_slice(b);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn swap_f64_slices_avx2(a: &mut [f64], b: &mut [f64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ap = a.as_mut_ptr();
        let bp = b.as_mut_ptr();
        let quads = a.len() / 4;
        for i in 0..quads {
            let off = i * 4;
            let va = _mm256_loadu_pd(ap.add(off));
            let vb = _mm256_loadu_pd(bp.add(off));
            _mm256_storeu_pd(ap.add(off), vb);
            _mm256_storeu_pd(bp.add(off), va);
        }
        let tail = quads * 4;
        if tail < a.len() {
            a[tail..].swap_with_slice(&mut b[tail..]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn swap_f64_slices_neon(a: &mut [f64], b: &mut [f64]) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let ap = a.as_mut_ptr();
        let bp = b.as_mut_ptr();
        let pairs = a.len() / 2;
        for i in 0..pairs {
            let off = i * 2;
            let va = vld1q_f64(ap.add(off));
            let vb = vld1q_f64(bp.add(off));
            vst1q_f64(ap.add(off), vb);
            vst1q_f64(bp.add(off), va);
        }
        if !a.len().is_multiple_of(2) {
            let last = a.len() - 1;
            std::mem::swap(&mut a[last], &mut b[last]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_permute_run1_f64_sse(lo: &mut [f64], hi: &mut [f64], xlow: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let lp = lo.as_mut_ptr();
        let hp = hi.as_mut_ptr();
        let x_hi = xlow & !1;
        let mut i = 0;
        while i < lo.len() {
            let k = i ^ x_hi;
            let va = _mm_loadu_pd(lp.add(i));
            let vb = _mm_loadu_pd(hp.add(k));
            _mm_storeu_pd(lp.add(i), _mm_shuffle_pd(vb, vb, 0b01));
            _mm_storeu_pd(hp.add(k), _mm_shuffle_pd(va, va, 0b01));
            i += 2;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn xor_permute_run1_f64_neon(lo: &mut [f64], hi: &mut [f64], xlow: usize) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let lp = lo.as_mut_ptr();
        let hp = hi.as_mut_ptr();
        let x_hi = xlow & !1;
        let mut i = 0;
        while i < lo.len() {
            let k = i ^ x_hi;
            let va = vld1q_f64(lp.add(i));
            let vb = vld1q_f64(hp.add(k));
            vst1q_f64(lp.add(i), vextq_f64(vb, vb, 1));
            vst1q_f64(hp.add(k), vextq_f64(va, va, 1));
            i += 2;
        }
    }
}
