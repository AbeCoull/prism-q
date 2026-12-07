//! AVX2+FMA and scalar kernels, parallel sweeps, and 15-bit L2 subcube tiling for
//! [`super::RealStatevectorBackend`].

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use smallvec::SmallVec;

use crate::backend::reserve_dense_output;
use crate::error::Result;

#[cfg(feature = "parallel")]
use crate::backend::{SendMutPtr, kernel_parallel_qubits};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Qubit count from which initialization zeroes the buffer in parallel.
#[cfg(feature = "parallel")]
pub(super) const PARALLEL_INIT_QUBITS: usize = 20;

/// Chunk size for parallel initialization (2 MiB of f64 = 2^18 amplitudes).
#[cfg(feature = "parallel")]
const INIT_ZERO_CHUNK: usize = 1 << 18;

/// 15-bit tile holds 2^15 f64 amplitudes = 256 KiB (matching L2 cache budget).
pub(super) const REAL_TILE_BITS: usize = 15;

/// Contiguous run length in subcube gather (2^7 = 128 f64 = 1 KiB per run).
pub(super) const REAL_SUBCUBE_LOW_BITS: usize = 7;

/// Maximum distinct high qubits (`>= REAL_SUBCUBE_LOW_BITS`) gathered into a 15-bit tile.
pub(super) const REAL_SUBCUBE_HIGH_BUDGET: usize = REAL_TILE_BITS - REAL_SUBCUBE_LOW_BITS;

#[inline]
pub(super) fn init_zero_state(amps: &mut Vec<f64>, num_qubits: usize, backend: &str) -> Result<()> {
    let len = 1usize << num_qubits;
    let reuse = amps.len() == len;
    if !reuse {
        amps.clear();
        amps.shrink_to(0);
        reserve_dense_output(amps, len, backend, "init")?;
    }
    #[cfg(feature = "parallel")]
    if num_qubits >= PARALLEL_INIT_QUBITS && num_qubits >= kernel_parallel_qubits() {
        let ptr = SendMutPtr(amps.as_mut_ptr());
        (0..len / INIT_ZERO_CHUNK).into_par_iter().for_each(|c| {
            // SAFETY: `amps` has capacity for `len` elements and each chunk index
            // addresses its own `INIT_ZERO_CHUNK` slice. Streaming `write_bytes` avoids
            // serial first-touch page faults and cache write allocation traffic, matching
            // `StatevectorBackend::init`.
            unsafe {
                std::ptr::write_bytes(ptr.ptr().add(c * INIT_ZERO_CHUNK), 0, INIT_ZERO_CHUNK);
            }
        });
        // SAFETY: every element below `len` was written above, and all-zero bytes are
        // the IEEE-754 value `0.0_f64`.
        unsafe { amps.set_len(len) };
        amps[0] = 1.0;
        return Ok(());
    }
    if reuse {
        amps.fill(0.0);
    } else {
        amps.resize(len, 0.0);
    }
    amps[0] = 1.0;
    Ok(())
}

/// Apply a real 2x2 matrix to qubit `q` across `amps`.
pub(super) fn apply_1q_real(amps: &mut [f64], num_qubits: usize, q: usize, m: &[[f64; 2]; 2]) {
    assert!(
        q < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector 1q gate target {q} out of bounds for {num_qubits} qubits"
    );
    let len = amps.len();
    let step = 1usize << q;
    let block = step << 1;
    let n_blocks = len / block;

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        let ptr = SendMutPtr(amps.as_mut_ptr());
        if n_blocks >= 16 {
            (0..n_blocks).into_par_iter().for_each(|b| {
                // SAFETY: Each block `b` owns disjoint `[b * block, (b + 1) * block)`.
                unsafe {
                    apply_1q_block(ptr.ptr().add(b * block), q, 0, step, m);
                }
            });
            return;
        }
        let chunk = (step / 32).max(8);
        let n_chunks = step.div_ceil(chunk);
        for b in 0..n_blocks {
            let base = b * block;
            (0..n_chunks).into_par_iter().for_each(|ci| {
                let start = ci * chunk;
                let end = (start + chunk).min(step);
                // SAFETY: Disjoint `[start, end)` offset ranges inside block `b`.
                unsafe {
                    apply_1q_block(ptr.ptr().add(base), q, start, end, m);
                }
            });
        }
        return;
    }

    let _ = num_qubits;
    let base_ptr = amps.as_mut_ptr();
    for b in 0..n_blocks {
        // SAFETY: `b * block + block <= amps.len()`.
        unsafe {
            apply_1q_block(base_ptr.add(b * block), q, 0, step, m);
        }
    }
}

/// Apply a real 2x2 matrix to qubit `q` inside a single L2 tile without parallel dispatch.
#[inline]
pub(super) fn apply_1q_real_in_tile(tile: &mut [f64], q: usize, m: &[[f64; 2]; 2]) {
    let len = tile.len();
    assert!(
        q + 1 < usize::BITS as usize,
        "real_statevector 1q tile target {q} overflows shift width"
    );
    let step = 1usize << q;
    let block = step << 1;
    assert!(
        block <= len && len.is_multiple_of(block),
        "real_statevector 1q tile target {q} out of bounds for len {len}"
    );
    let ptr = tile.as_mut_ptr();
    let mut base = 0;
    while base < len {
        // SAFETY: `base + block <= tile.len()` by the assertion above.
        unsafe {
            apply_1q_block(ptr.add(base), q, 0, step, m);
        }
        base += block;
    }
}

#[inline]
unsafe fn apply_1q_block(
    base_ptr: *mut f64,
    q: usize,
    start: usize,
    end: usize,
    m: &[[f64; 2]; 2],
) {
    #[cfg(target_arch = "x86_64")]
    if q >= 2 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected; same contract as the enclosing unsafe fn.
        unsafe {
            apply_1q_block_avx2_ge2(base_ptr, 1usize << q, start, end, m);
        }
        return;
    }

    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let step = 1usize << q;
        let m00 = m[0][0];
        let m01 = m[0][1];
        let m10 = m[1][0];
        let m11 = m[1][1];
        for off in start..end {
            let p0 = base_ptr.add(off);
            let p1 = base_ptr.add(off + step);
            let a = *p0;
            let b = *p1;
            *p0 = m00 * a + m01 * b;
            *p1 = m10 * a + m11 * b;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_1q_block_avx2_ge2(
    base_ptr: *mut f64,
    step: usize,
    start: usize,
    end: usize,
    m: &[[f64; 2]; 2],
) {
    let m00 = _mm256_set1_pd(m[0][0]);
    let m01 = _mm256_set1_pd(m[0][1]);
    let m10 = _mm256_set1_pd(m[1][0]);
    let m11 = _mm256_set1_pd(m[1][1]);
    let mut off = start;
    while off + 4 <= end {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let p0 = base_ptr.add(off);
            let p1 = base_ptr.add(off + step);
            let a = _mm256_loadu_pd(p0);
            let b = _mm256_loadu_pd(p1);
            let o0 = _mm256_fmadd_pd(m01, b, _mm256_mul_pd(m00, a));
            let o1 = _mm256_fmadd_pd(m11, b, _mm256_mul_pd(m10, a));
            _mm256_storeu_pd(p0, o0);
            _mm256_storeu_pd(p1, o1);
        }
        off += 4;
    }
    while off < end {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let p0 = base_ptr.add(off);
            let p1 = base_ptr.add(off + step);
            let a = *p0;
            let b = *p1;
            *p0 = m[0][0] * a + m[0][1] * b;
            *p1 = m[1][0] * a + m[1][1] * b;
        }
        off += 1;
    }
}

/// Apply a real 2x2 gate on qubit 0 or qubit 1 inside a tile using vectorized deinterleaving.
pub(super) fn apply_1q_low_avx2(amps: &mut [f64], q: usize, m: &[[f64; 2]; 2]) {
    assert!(
        q <= 1 && amps.len().is_power_of_two() && (1usize << (q + 1)) <= amps.len(),
        "real_statevector low qubit 1q target {q} invalid for len {}",
        amps.len()
    );
    #[cfg(target_arch = "x86_64")]
    if amps.len() >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected; `amps.len()` is a power of two >= 8.
        unsafe {
            if q == 0 {
                apply_1q_q0_avx2(amps, m);
            } else {
                apply_1q_q1_avx2(amps, m);
            }
        }
        return;
    }
    apply_1q_real_in_tile(amps, q, m);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_1q_q0_avx2(amps: &mut [f64], m: &[[f64; 2]; 2]) {
    let m00 = _mm256_set1_pd(m[0][0]);
    let m01 = _mm256_set1_pd(m[0][1]);
    let m10 = _mm256_set1_pd(m[1][0]);
    let m11 = _mm256_set1_pd(m[1][1]);
    let ptr = amps.as_mut_ptr();
    let len = amps.len();
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let pa = ptr.add(i);
            let pb = ptr.add(i + 4);
            let va = _mm256_loadu_pd(pa);
            let vb = _mm256_loadu_pd(pb);
            let e = _mm256_unpacklo_pd(va, vb);
            let o = _mm256_unpackhi_pd(va, vb);
            let ne = _mm256_fmadd_pd(m01, o, _mm256_mul_pd(m00, e));
            let no = _mm256_fmadd_pd(m11, o, _mm256_mul_pd(m10, e));
            _mm256_storeu_pd(pa, _mm256_unpacklo_pd(ne, no));
            _mm256_storeu_pd(pb, _mm256_unpackhi_pd(ne, no));
        }
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_1q_q1_avx2(amps: &mut [f64], m: &[[f64; 2]; 2]) {
    let m00 = _mm256_set1_pd(m[0][0]);
    let m01 = _mm256_set1_pd(m[0][1]);
    let m10 = _mm256_set1_pd(m[1][0]);
    let m11 = _mm256_set1_pd(m[1][1]);
    let ptr = amps.as_mut_ptr();
    let len = amps.len();
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let pa = ptr.add(i);
            let pb = ptr.add(i + 4);
            let va = _mm256_loadu_pd(pa);
            let vb = _mm256_loadu_pd(pb);
            // va = [e0, e1, o0, o1], vb = [e2, e3, o2, o3]
            let e = _mm256_permute2f128_pd(va, vb, 0x20);
            let o = _mm256_permute2f128_pd(va, vb, 0x31);
            let ne = _mm256_fmadd_pd(m01, o, _mm256_mul_pd(m00, e));
            let no = _mm256_fmadd_pd(m11, o, _mm256_mul_pd(m10, e));
            _mm256_storeu_pd(pa, _mm256_permute2f128_pd(ne, no, 0x20));
            _mm256_storeu_pd(pb, _mm256_permute2f128_pd(ne, no, 0x31));
        }
        i += 8;
    }
}

/// Apply a real 4x4 matrix on `(q0, q1)` (high bit `q0`, low bit `q1`) across `amps`.
pub(super) fn apply_2q_real(
    amps: &mut [f64],
    num_qubits: usize,
    q0: usize,
    q1: usize,
    m: &[[f64; 4]; 4],
) {
    assert!(
        q0 != q1 && q0 < num_qubits && q1 < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector 2q gate targets ({q0}, {q1}) invalid for {num_qubits} qubits"
    );
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    let m0 = 1usize << q0;
    let m1 = 1usize << q1;
    let len = amps.len();
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;
    let n_hi = len / hi_block;

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        let lo_block = 1usize << (lo + 1);
        let ptr = SendMutPtr(amps.as_mut_ptr());
        if n_hi >= 16 {
            (0..n_hi).into_par_iter().for_each(|hb| {
                // SAFETY: Each `hb` owns disjoint `[hb * hi_block, (hb + 1) * hi_block)`.
                unsafe {
                    apply_2q_range(ptr.ptr().add(hb * hi_block), 0, hi_step, lo, hi, m0, m1, m);
                }
            });
            return;
        }
        let min_step = lo_block.max(8);
        let raw_chunk = (hi_step / 32).max(min_step);
        let chunk = raw_chunk.div_ceil(min_step) * min_step;
        let n_chunks = hi_step.div_ceil(chunk);
        for hb in 0..n_hi {
            let h_base = hb * hi_block;
            (0..n_chunks).into_par_iter().for_each(|ci| {
                let start = ci * chunk;
                let end = (start + chunk).min(hi_step);
                // SAFETY: Disjoint `m_base` ranges inside block `hb`.
                unsafe {
                    apply_2q_range(ptr.ptr().add(h_base), start, end, lo, hi, m0, m1, m);
                }
            });
        }
        return;
    }

    let _ = num_qubits;
    let base_ptr = amps.as_mut_ptr();
    for hb in 0..n_hi {
        // SAFETY: `hb * hi_block + hi_block <= amps.len()`.
        unsafe {
            apply_2q_range(base_ptr.add(hb * hi_block), 0, hi_step, lo, hi, m0, m1, m);
        }
    }
}

/// Apply a real 4x4 matrix on `(q0, q1)` inside a single L2 tile without parallel dispatch.
#[inline]
pub(super) fn apply_2q_real_in_tile(tile: &mut [f64], q0: usize, q1: usize, m: &[[f64; 4]; 4]) {
    assert!(
        q0 != q1,
        "real_statevector 2q tile targets ({q0}, {q1}) must be distinct"
    );
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    assert!(
        hi + 1 < usize::BITS as usize,
        "real_statevector 2q tile target {hi} overflows shift width"
    );
    let m0 = 1usize << q0;
    let m1 = 1usize << q1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;
    let len = tile.len();
    assert!(
        hi_block <= len && len.is_multiple_of(hi_block),
        "real_statevector 2q tile targets ({q0}, {q1}) out of bounds for len {len}"
    );
    let ptr = tile.as_mut_ptr();
    let mut hb = 0;
    while hb < len {
        // SAFETY: `hb + hi_block <= tile.len()` by the assertion above.
        unsafe {
            apply_2q_range(ptr.add(hb), 0, hi_step, lo, hi, m0, m1, m);
        }
        hb += hi_block;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn apply_2q_range(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    lo: usize,
    hi: usize,
    m0: usize,
    m1: usize,
    m: &[[f64; 4]; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if hi >= 2 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected; same contract as the enclosing unsafe fn.
        unsafe {
            apply_2q_range_avx2(base_ptr, m_start, m_end, lo, hi, m0, m1, m);
        }
        return;
    }

    let _ = hi;
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        apply_2q_range_scalar(base_ptr, m_start, m_end, lo, m0, m1, m);
    }
}

unsafe fn apply_2q_range_scalar(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    lo: usize,
    m0: usize,
    m1: usize,
    m: &[[f64; 4]; 4],
) {
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let mut m_base = m_start;
    while m_base < m_end {
        for l_off in 0..lo_step {
            let b = m_base + l_off;
            let idx = [b, b + m1, b + m0, b + m0 + m1];
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                let s0 = *base_ptr.add(idx[0]);
                let s1 = *base_ptr.add(idx[1]);
                let s2 = *base_ptr.add(idx[2]);
                let s3 = *base_ptr.add(idx[3]);
                for r in 0..4 {
                    *base_ptr.add(idx[r]) =
                        m[r][0] * s0 + m[r][1] * s1 + m[r][2] * s2 + m[r][3] * s3;
                }
            }
        }
        m_base += lo_block;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_2q_range_avx2(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    lo: usize,
    hi: usize,
    m0: usize,
    m1: usize,
    m: &[[f64; 4]; 4],
) {
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;

    let mut mb = [_mm256_setzero_pd(); 16];
    for r in 0..4 {
        for c in 0..4 {
            mb[r * 4 + c] = _mm256_set1_pd(m[r][c]);
        }
    }

    if lo >= 2 {
        let mut m_base = m_start;
        while m_base < m_end {
            let mut l_off = 0;
            while l_off < lo_step {
                let b = m_base + l_off;
                // SAFETY: same contract as the enclosing unsafe fn.
                unsafe {
                    let p0 = base_ptr.add(b);
                    let p1 = base_ptr.add(b + m1);
                    let p2 = base_ptr.add(b + m0);
                    let p3 = base_ptr.add(b + m0 + m1);
                    let s0 = _mm256_loadu_pd(p0);
                    let s1 = _mm256_loadu_pd(p1);
                    let s2 = _mm256_loadu_pd(p2);
                    let s3 = _mm256_loadu_pd(p3);
                    macro_rules! row4 {
                        ($r:expr, $p:expr) => {{
                            let o = $r * 4;
                            let mut acc = _mm256_mul_pd(mb[o], s0);
                            acc = _mm256_fmadd_pd(mb[o + 1], s1, acc);
                            acc = _mm256_fmadd_pd(mb[o + 2], s2, acc);
                            acc = _mm256_fmadd_pd(mb[o + 3], s3, acc);
                            _mm256_storeu_pd($p, acc);
                        }};
                    }
                    row4!(0, p0);
                    row4!(1, p1);
                    row4!(2, p2);
                    row4!(3, p3);
                }
                l_off += 4;
            }
            m_base += lo_block;
        }
        return;
    }

    let q0_is_lo = m0 < m1;
    let m_base = if lo == 0 {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { sweep_low_2q_avx2::<true>(base_ptr, m_start, m_end, hi_step, q0_is_lo, &mb) }
    } else {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { sweep_low_2q_avx2::<false>(base_ptr, m_start, m_end, hi_step, q0_is_lo, &mb) }
    };

    if m_base < m_end {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            apply_2q_range_scalar(base_ptr, m_base, m_end, lo, m0, m1, m);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sweep_low_2q_avx2<const LO_IS_ZERO: bool>(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    hi_step: usize,
    q0_is_lo: bool,
    mb: &[__m256d; 16],
) -> usize {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn split_pair<const LO_IS_ZERO: bool>(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        if LO_IS_ZERO {
            (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
        } else {
            (
                _mm256_permute2f128_pd(a, b, 0x20),
                _mm256_permute2f128_pd(a, b, 0x31),
            )
        }
    }

    let mut m_base = m_start;
    while m_base + 8 <= m_end {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let p_lo_a = base_ptr.add(m_base);
            let p_lo_b = base_ptr.add(m_base + 4);
            let p_hi_a = base_ptr.add(m_base + hi_step);
            let p_hi_b = base_ptr.add(m_base + hi_step + 4);

            let (e_l, o_l) =
                split_pair::<LO_IS_ZERO>(_mm256_loadu_pd(p_lo_a), _mm256_loadu_pd(p_lo_b));
            let (e_h, o_h) =
                split_pair::<LO_IS_ZERO>(_mm256_loadu_pd(p_hi_a), _mm256_loadu_pd(p_hi_b));

            let (s0, s1, s2, s3) = if q0_is_lo {
                (e_l, e_h, o_l, o_h)
            } else {
                (e_l, o_l, e_h, o_h)
            };

            macro_rules! row4 {
                ($r:expr) => {{
                    let o = $r * 4;
                    let mut acc = _mm256_mul_pd(mb[o], s0);
                    acc = _mm256_fmadd_pd(mb[o + 1], s1, acc);
                    acc = _mm256_fmadd_pd(mb[o + 2], s2, acc);
                    _mm256_fmadd_pd(mb[o + 3], s3, acc)
                }};
            }
            let (r_el, r_ol, r_eh, r_oh) = if q0_is_lo {
                (row4!(0), row4!(2), row4!(1), row4!(3))
            } else {
                (row4!(0), row4!(1), row4!(2), row4!(3))
            };

            let (out_la, out_lb) = split_pair::<LO_IS_ZERO>(r_el, r_ol);
            let (out_ha, out_hb) = split_pair::<LO_IS_ZERO>(r_eh, r_oh);
            _mm256_storeu_pd(p_lo_a, out_la);
            _mm256_storeu_pd(p_lo_b, out_lb);
            _mm256_storeu_pd(p_hi_a, out_ha);
            _mm256_storeu_pd(p_hi_b, out_hb);
        }
        m_base += 8;
    }
    m_base
}

/// Apply `X` on qubit `q` (pure swap, zero FLOPs).
pub(super) fn apply_x_real(amps: &mut [f64], num_qubits: usize, q: usize) {
    assert!(
        q < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector X target {q} out of bounds for {num_qubits} qubits"
    );
    let step = 1usize << q;
    let block = step << 1;
    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        amps.par_chunks_exact_mut(block).for_each(|blk| {
            let (lo, hi) = blk.split_at_mut(step);
            lo.swap_with_slice(hi);
        });
        return;
    }
    let _ = num_qubits;
    for blk in amps.chunks_exact_mut(block) {
        let (lo, hi) = blk.split_at_mut(step);
        lo.swap_with_slice(hi);
    }
}

/// Apply `Z` on qubit `q` (pure sign flip, zero FLOPs).
pub(super) fn apply_z_real(amps: &mut [f64], num_qubits: usize, q: usize) {
    assert!(
        q < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector Z target {q} out of bounds for {num_qubits} qubits"
    );
    let step = 1usize << q;
    let block = step << 1;
    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        amps.par_chunks_exact_mut(block).for_each(|blk| {
            for a in &mut blk[step..block] {
                *a = -*a;
            }
        });
        return;
    }
    let _ = num_qubits;
    for blk in amps.chunks_exact_mut(block) {
        for a in &mut blk[step..block] {
            *a = -*a;
        }
    }
}

/// Apply `CX(ctrl, tgt)` (pure swap of controlled half, zero FLOPs).
pub(super) fn apply_cx_real(amps: &mut [f64], num_qubits: usize, ctrl: usize, tgt: usize) {
    assert!(
        ctrl != tgt
            && ctrl < num_qubits
            && tgt < num_qubits
            && amps.len() == (1usize << num_qubits),
        "real_statevector CX targets ({ctrl}, {tgt}) invalid for {num_qubits} qubits"
    );
    let lo = ctrl.min(tgt);
    let hi = ctrl.max(tgt);
    let mc = 1usize << ctrl;
    let mt = 1usize << tgt;
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;

    let sweep_block = |blk: &mut [f64]| {
        let mut m_base = 0;
        while m_base < hi_step {
            if tgt < ctrl {
                let base = m_base + mc;
                let (lo_s, hi_s) = blk[base..base + lo_block].split_at_mut(lo_step);
                lo_s.swap_with_slice(hi_s);
            } else {
                let i0 = m_base + mc;
                let i1 = i0 + mt;
                for off in 0..lo_step {
                    blk.swap(i0 + off, i1 + off);
                }
            }
            m_base += lo_block;
        }
    };

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() && amps.len() / hi_block >= 8 {
        amps.par_chunks_exact_mut(hi_block).for_each(sweep_block);
        return;
    }
    let _ = num_qubits;
    for blk in amps.chunks_exact_mut(hi_block) {
        sweep_block(blk);
    }
}

/// Apply `CZ(q0, q1)` (pure sign flip on `|11>` entries, zero FLOPs).
pub(super) fn apply_cz_real(amps: &mut [f64], num_qubits: usize, q0: usize, q1: usize) {
    assert!(
        q0 != q1 && q0 < num_qubits && q1 < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector CZ targets ({q0}, {q1}) invalid for {num_qubits} qubits"
    );
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;

    let sweep_block = |blk: &mut [f64]| {
        let hi_half = &mut blk[hi_step..hi_block];
        for pair in hi_half.chunks_exact_mut(lo_block) {
            for a in &mut pair[lo_step..lo_block] {
                *a = -*a;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() && amps.len() / hi_block >= 8 {
        amps.par_chunks_exact_mut(hi_block).for_each(sweep_block);
        return;
    }
    let _ = num_qubits;
    for blk in amps.chunks_exact_mut(hi_block) {
        sweep_block(blk);
    }
}

/// Apply `SWAP(q0, q1)` (pure swap of `|01>` and `|10>` entries).
pub(super) fn apply_swap_real(amps: &mut [f64], num_qubits: usize, q0: usize, q1: usize) {
    assert!(
        q0 != q1 && q0 < num_qubits && q1 < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector SWAP targets ({q0}, {q1}) invalid for {num_qubits} qubits"
    );
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;

    let sweep_block = |blk: &mut [f64]| {
        let (h0, h1) = blk.split_at_mut(hi_step);
        for (p0, p1) in h0
            .chunks_exact_mut(lo_block)
            .zip(h1.chunks_exact_mut(lo_block))
        {
            p0[lo_step..lo_block].swap_with_slice(&mut p1[0..lo_step]);
        }
    };

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() && amps.len() / hi_block >= 8 {
        amps.par_chunks_exact_mut(hi_block).for_each(sweep_block);
        return;
    }
    let _ = num_qubits;
    for blk in amps.chunks_exact_mut(hi_block) {
        sweep_block(blk);
    }
}

/// Geometry of a 15-bit real L2 subcube tile.
pub(super) struct RealSubcubePlan {
    pub(super) tile_bits: usize,
    pub(super) low: usize,
    pub(super) high: SmallVec<[usize; REAL_SUBCUBE_HIGH_BUDGET]>,
    pub(super) map: Vec<usize>,
}

impl RealSubcubePlan {
    pub(super) fn rest(&self, num_qubits: usize) -> Vec<usize> {
        (self.low..num_qubits)
            .filter(|q| !self.high.contains(q))
            .collect()
    }
}

pub(super) fn plan_real_subcube(
    qubits: impl Iterator<Item = usize>,
    num_qubits: usize,
) -> Option<RealSubcubePlan> {
    if num_qubits <= REAL_TILE_BITS {
        return None;
    }
    let low = REAL_SUBCUBE_LOW_BITS.min(num_qubits);
    let mut high: SmallVec<[usize; REAL_SUBCUBE_HIGH_BUDGET]> = SmallVec::new();
    let mut all_below_tile = true;
    for q in qubits {
        if q >= REAL_TILE_BITS {
            all_below_tile = false;
        }
        if q >= low && !high.contains(&q) {
            if high.len() == REAL_SUBCUBE_HIGH_BUDGET {
                return None;
            }
            high.push(q);
        }
    }
    if all_below_tile {
        return None;
    }
    high.sort_unstable();
    let mut map = vec![0usize; num_qubits];
    for (q, slot) in map.iter_mut().enumerate().take(low) {
        *slot = q;
    }
    for (j, &h) in high.iter().enumerate() {
        map[h] = low + j;
    }
    Some(RealSubcubePlan {
        tile_bits: low + high.len(),
        low,
        high,
        map,
    })
}

thread_local! {
    static REAL_SUBCUBE_TILE: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn with_real_subcube_tile<R>(tile_bits: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    REAL_SUBCUBE_TILE.with(|cell| {
        let mut tile = cell.borrow_mut();
        let len = 1usize << tile_bits;
        if tile.len() != len {
            tile.resize(len, 0.0);
        }
        f(&mut tile)
    })
}

#[inline(always)]
fn subcube_base(rest: &[usize], outer: usize) -> usize {
    let mut base = 0usize;
    for (j, &p) in rest.iter().enumerate() {
        base |= ((outer >> j) & 1) << p;
    }
    base
}

#[inline(always)]
fn subcube_run_offset(plan: &RealSubcubePlan, base: usize, c: usize) -> usize {
    let mut off = base;
    for (j, &h) in plan.high.iter().enumerate() {
        off |= ((c >> j) & 1) << h;
    }
    off
}

/// Apply a batch of real 2q gates using direct 15-bit L2 tiles, subcube gather with
/// empty subcube skip, or single gate fallback when the active qubit set exceeds the budget.
pub(super) fn apply_multi_2q_real(
    amps: &mut [f64],
    num_qubits: usize,
    gates: &[(usize, usize, [[f64; 4]; 4])],
) {
    if gates.is_empty() {
        return;
    }
    assert!(
        amps.len() == (1usize << num_qubits),
        "real_statevector buffer len {} != 2^{num_qubits}",
        amps.len()
    );
    for &(q0, q1, _) in gates {
        assert!(
            q0 != q1 && q0 < num_qubits && q1 < num_qubits,
            "real_statevector multi_2q targets ({q0}, {q1}) invalid for {num_qubits} qubits"
        );
    }
    let tile_bits = REAL_TILE_BITS.min(num_qubits);
    let all_in_tile = gates
        .iter()
        .all(|&(q0, q1, _)| q0 < tile_bits && q1 < tile_bits);
    if all_in_tile {
        let tile_len = 1usize << tile_bits;
        let run_tile = |tile: &mut [f64]| {
            if tile.iter().all(|&a| a == 0.0) {
                return;
            }
            for &(q0, q1, ref m) in gates {
                apply_2q_real_in_tile(tile, q0, q1, m);
            }
        };
        #[cfg(feature = "parallel")]
        if num_qubits >= kernel_parallel_qubits() && amps.len() > tile_len {
            amps.par_chunks_exact_mut(tile_len).for_each(run_tile);
            return;
        }
        for tile in amps.chunks_exact_mut(tile_len) {
            run_tile(tile);
        }
        return;
    }

    // Split into ordered runs that each fit either a direct tile or one subcube plan.
    let mut idx = 0;
    while idx < gates.len() {
        let start = idx;
        let mut high: SmallVec<[usize; REAL_SUBCUBE_HIGH_BUDGET]> = SmallVec::new();
        let mut in_tile = true;
        while idx < gates.len() {
            let (q0, q1, _) = gates[idx];
            let next_in_tile = in_tile && q0 < tile_bits && q1 < tile_bits;
            let mut over = false;
            let mut added = 0usize;
            for q in [q0, q1] {
                if q >= REAL_SUBCUBE_LOW_BITS && !high.contains(&q) {
                    if high.len() == REAL_SUBCUBE_HIGH_BUDGET {
                        over = true;
                    } else {
                        high.push(q);
                        added += 1;
                    }
                }
            }
            if over && !next_in_tile {
                for _ in 0..added {
                    high.pop();
                }
                break;
            }
            in_tile = next_in_tile;
            idx += 1;
        }
        if idx == start {
            let (q0, q1, ref m) = gates[idx];
            apply_2q_real(amps, num_qubits, q0, q1, m);
            idx += 1;
            continue;
        }
        let slice = &gates[start..idx];
        if slice
            .iter()
            .all(|&(q0, q1, _)| q0 < tile_bits && q1 < tile_bits)
        {
            apply_multi_2q_real(amps, num_qubits, slice);
        } else if let Some(plan) =
            plan_real_subcube(slice.iter().flat_map(|&(q0, q1, _)| [q0, q1]), num_qubits)
        {
            apply_multi_2q_subcube(amps, num_qubits, slice, &plan);
        } else {
            for &(q0, q1, ref m) in slice {
                apply_2q_real(amps, num_qubits, q0, q1, m);
            }
        }
    }
}

fn apply_multi_2q_subcube(
    amps: &mut [f64],
    num_qubits: usize,
    gates: &[(usize, usize, [[f64; 4]; 4])],
    plan: &RealSubcubePlan,
) {
    let rest = plan.rest(num_qubits);
    let n_outer = 1usize << rest.len();
    let run = 1usize << plan.low;
    let runs = 1usize << plan.high.len();
    let mapped: Vec<(usize, usize, [[f64; 4]; 4])> = gates
        .iter()
        .map(|&(q0, q1, m)| (plan.map[q0], plan.map[q1], m))
        .collect();

    let run_one = |base: usize, state_ptr: *mut f64| {
        with_real_subcube_tile(plan.tile_bits, |tile| {
            let active_len = runs << plan.low;
            for c in 0..runs {
                // SAFETY: `subcube_run_offset(plan, base, c) + run <= amps.len()` and
                // distinct `outer` indices select provably disjoint subcubes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        state_ptr.add(subcube_run_offset(plan, base, c)),
                        tile.as_mut_ptr().add(c << plan.low),
                        run,
                    );
                }
            }
            if tile[..active_len].iter().all(|&a| a == 0.0) {
                return;
            }
            for &(q0, q1, ref m) in &mapped {
                apply_2q_real_in_tile(&mut tile[..active_len], q0, q1, m);
            }
            for c in 0..runs {
                // SAFETY: same disjoint subcube invariant as the gather loop above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile.as_ptr().add(c << plan.low),
                        state_ptr.add(subcube_run_offset(plan, base, c)),
                        run,
                    );
                }
            }
        });
    };

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() && n_outer >= 4 {
        let ptr = SendMutPtr(amps.as_mut_ptr());
        (0..n_outer).into_par_iter().for_each(|outer| {
            run_one(subcube_base(&rest, outer), ptr.ptr());
        });
        return;
    }

    let ptr = amps.as_mut_ptr();
    for outer in 0..n_outer {
        run_one(subcube_base(&rest, outer), ptr);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn real_subcube_offsets_in_bounds() {
        let n: usize = kani::any();
        kani::assume((16..=20).contains(&n));
        let dim = 1usize << n;
        let h0: usize = kani::any();
        let h1: usize = kani::any();
        kani::assume(h0 >= REAL_SUBCUBE_LOW_BITS && h0 < n);
        kani::assume(h1 > h0 && h1 < n);

        let plan = plan_real_subcube([0, h0, h1].into_iter(), n).unwrap();
        let rest = plan.rest(n);
        let outer: usize = kani::any();
        kani::assume(outer < (1usize << rest.len()));
        let c: usize = kani::any();
        kani::assume(c < (1usize << plan.high.len()));

        let off = subcube_run_offset(&plan, subcube_base(&rest, outer), c);
        let run = 1usize << plan.low;
        kani::assert(off + run <= dim, "subcube run stays within 2^n amps");
    }
}
