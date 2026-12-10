//! AVX2+FMA and scalar kernels, parallel sweeps, and L2 subcube tiling for
//! [`super::RealStatevectorBackend`].

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use smallvec::SmallVec;

use crate::backend::{insert_zero_bit, reserve_dense_output};
use crate::error::Result;

#[cfg(feature = "parallel")]
use crate::backend::{SendMutPtr, kernel_parallel_qubits};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Qubit count from which initialization zeroes the buffer in parallel.
#[cfg(feature = "parallel")]
pub(super) const PARALLEL_INIT_QUBITS: usize = 20;

/// Chunk size for parallel initialization (512 KiB of f64 = 2^16 amplitudes).
#[cfg(feature = "parallel")]
const INIT_ZERO_CHUNK: usize = 1 << 16;

/// Widest real tile width supported (2^19 f64 = 4 MiB).
pub(super) const REAL_MAX_TILE_BITS: usize = 19;

/// Narrowest real tile width (2^14 f64 = 128 KiB, matching complex `MULTI_2Q_MIN_TILE_BITS = 13`).
pub(super) const REAL_MIN_TILE_BITS: usize = 14;

/// Contiguous run length in subcube gather (2^7 = 128 f64 = 1 KiB = 16 cache lines per run,
/// matching complex statevector's 1 KiB run length for DRAM burst and DTLB efficiency).
pub(super) const REAL_SUBCUBE_LOW_BITS: usize = 7;

/// Upper bound on distinct high qubits gathered into a real tile across all platforms.
pub(super) const REAL_MAX_HIGH_BUDGET: usize = REAL_MAX_TILE_BITS - REAL_SUBCUBE_LOW_BITS;

/// Log2 of the real L2 tile in amplitudes (2^15 f64 = 256 KiB on 256 KiB L2 cores).
#[inline]
pub(super) fn real_tile_bits() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        (crate::platform::cache::tile_budget_bytes() / size_of::<f64>())
            .ilog2()
            .clamp(REAL_MIN_TILE_BITS as u32, REAL_MAX_TILE_BITS as u32) as usize
    })
}

/// Real L2 tile width for a `num_qubits` state, shrunk down to [`REAL_MIN_TILE_BITS`] when
/// parallel so workers receive at least `cache::min_parallel_tiles` subcubes.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
#[inline]
pub(super) fn real_tile_bits_for(num_qubits: usize) -> usize {
    let bits = real_tile_bits();
    #[cfg(feature = "parallel")]
    if num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
        let pool_bits = num_qubits
            .saturating_sub(crate::platform::cache::min_parallel_tiles().ilog2() as usize);
        return bits.min(pool_bits).max(REAL_MIN_TILE_BITS);
    }
    bits
}

/// Maximum distinct high qubits (`>= REAL_SUBCUBE_LOW_BITS`) gathered into a real tile.
#[inline]
pub(super) fn real_high_budget_for(num_qubits: usize) -> usize {
    real_tile_bits_for(num_qubits) - REAL_SUBCUBE_LOW_BITS
}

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

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        let len = amps.len();
        let step = 1usize << q;
        let block = step << 1;
        let n_blocks = len / block;
        let tile_len = (1usize << real_tile_bits_for(num_qubits)).max(block);
        if q <= 1 && len >= 8 {
            let chunk = (1usize << real_tile_bits_for(num_qubits))
                .min(len / 8)
                .max(8)
                .min(len);
            amps.par_chunks_exact_mut(chunk).for_each(|c| {
                apply_1q_low_avx2(c, q, m);
            });
            return;
        }
        if n_blocks >= 16 && tile_len <= len {
            amps.par_chunks_exact_mut(tile_len).for_each(|chunk| {
                apply_1q_real_in_tile(chunk, q, m);
            });
            return;
        }
        let ptr = SendMutPtr(amps.as_mut_ptr());
        let chunk = (step / 32).max(16).next_multiple_of(4);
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
    apply_1q_real_in_tile(amps, q, m);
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
    if q <= 1 {
        apply_1q_low_avx2(tile, q, m);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected; `block <= len` and `len % block == 0`.
        unsafe {
            apply_1q_tile_avx2_ge2(tile.as_mut_ptr(), len, step, m);
        }
        return;
    }
    apply_1q_tile_scalar(tile, q, m);
}

#[inline]
fn apply_1q_tile_scalar(tile: &mut [f64], q: usize, m: &[[f64; 2]; 2]) {
    let step = 1usize << q;
    let block = step << 1;
    let m00 = m[0][0];
    let m01 = m[0][1];
    let m10 = m[1][0];
    let m11 = m[1][1];
    for blk in tile.chunks_exact_mut(block) {
        let (lo, hi) = blk.split_at_mut(step);
        for (p0, p1) in lo.iter_mut().zip(hi.iter_mut()) {
            let a = *p0;
            let b = *p1;
            *p0 = m00 * a + m01 * b;
            *p1 = m10 * a + m11 * b;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_1q_tile_avx2_ge2(ptr: *mut f64, len: usize, step: usize, m: &[[f64; 2]; 2]) {
    let m00 = _mm256_set1_pd(m[0][0]);
    let m01 = _mm256_set1_pd(m[0][1]);
    let m10 = _mm256_set1_pd(m[1][0]);
    let m11 = _mm256_set1_pd(m[1][1]);
    let block = step << 1;
    let mut base = 0;
    while base < len {
        let mut off = 0;
        while off < step {
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                let p0 = ptr.add(base + off);
                let p1 = p0.add(step);
                let a = _mm256_loadu_pd(p0);
                let b = _mm256_loadu_pd(p1);
                let o0 = _mm256_fmadd_pd(m01, b, _mm256_mul_pd(m00, a));
                let o1 = _mm256_fmadd_pd(m11, b, _mm256_mul_pd(m10, a));
                _mm256_storeu_pd(p0, o0);
                _mm256_storeu_pd(p1, o1);
            }
            off += 4;
        }
        base += block;
    }
}

#[cfg(feature = "parallel")]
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

#[cfg(all(feature = "parallel", target_arch = "x86_64"))]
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
#[inline]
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
    apply_1q_tile_scalar(amps, q, m);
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

/// Reorder rows and columns `1 <-> 2` when `q0 < q1` so bit `hi` is always the MSB and bit
/// `lo` is always the LSB in the canonical 4x4 matrix.
#[inline(always)]
pub(super) fn canonicalize_2q_matrix(q0: usize, q1: usize, m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    if q0 > q1 {
        *m
    } else {
        const P: [usize; 4] = [0, 2, 1, 3];
        let mut out = [[0.0; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = m[P[r]][P[c]];
            }
        }
        out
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
    let cm = canonicalize_2q_matrix(q0, q1, m);

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        let len = amps.len();
        let hi_step = 1usize << hi;
        let hi_block = hi_step << 1;
        let n_hi = len / hi_block;
        let tile_len = (1usize << real_tile_bits_for(num_qubits)).max(hi_block);
        if n_hi >= 16 && tile_len <= len {
            amps.par_chunks_exact_mut(tile_len).for_each(|chunk| {
                apply_2q_canonical_in_tile(chunk, lo, hi, &cm);
            });
            return;
        }
        let lo_block = 1usize << (lo + 1);
        let ptr = SendMutPtr(amps.as_mut_ptr());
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
                    apply_2q_range_canonical(ptr.ptr().add(h_base), start, end, lo, hi, &cm);
                }
            });
        }
        return;
    }

    let _ = num_qubits;
    apply_2q_canonical_in_tile(amps, lo, hi, &cm);
}

/// Apply a real 4x4 matrix on `(q0, q1)` inside a single L2 tile without parallel dispatch.
#[cfg(test)]
#[inline]
pub(super) fn apply_2q_real_in_tile(tile: &mut [f64], q0: usize, q1: usize, m: &[[f64; 4]; 4]) {
    assert!(
        q0 != q1,
        "real_statevector 2q tile targets ({q0}, {q1}) must be distinct"
    );
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    let cm = canonicalize_2q_matrix(q0, q1, m);
    apply_2q_canonical_in_tile(tile, lo, hi, &cm);
}

/// Apply a canonicalized 4x4 matrix (`lo < hi`, `hi` as MSB) across an entire L2 tile with a
/// single SIMD dispatch and zero register spills.
#[inline]
pub(super) fn apply_2q_canonical_in_tile(
    tile: &mut [f64],
    lo: usize,
    hi: usize,
    cm: &[[f64; 4]; 4],
) {
    assert!(
        lo < hi && hi + 1 < usize::BITS as usize,
        "real_statevector 2q tile targets ({lo}, {hi}) invalid"
    );
    let hi_block = 1usize << (hi + 1);
    let len = tile.len();
    assert!(
        hi_block <= len && len.is_multiple_of(hi_block),
        "real_statevector 2q tile targets ({lo}, {hi}) out of bounds for len {len}"
    );
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected; `hi_block <= len` and `len % hi_block == 0`.
        unsafe {
            apply_2q_tile_avx2(tile.as_mut_ptr(), len, lo, hi, cm);
        }
        return;
    }
    // SAFETY: `hi_block <= len` and `len % hi_block == 0`.
    unsafe {
        apply_2q_tile_scalar(tile.as_mut_ptr(), 0, len, lo, hi, cm);
    }
}

#[cfg(feature = "parallel")]
#[inline]
unsafe fn apply_2q_range_canonical(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    lo: usize,
    hi: usize,
    cm: &[[f64; 4]; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if hi >= 3 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected; same contract as the enclosing unsafe fn.
        unsafe {
            apply_2q_range_avx2_canonical(base_ptr, m_start, m_end, lo, hi, cm);
        }
        return;
    }
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        apply_2q_range_scalar_canonical(base_ptr, m_start, m_end, lo, 1usize << hi, cm);
    }
}

unsafe fn apply_2q_tile_scalar(
    ptr: *mut f64,
    hb_start: usize,
    len: usize,
    lo: usize,
    hi: usize,
    cm: &[[f64; 4]; 4],
) {
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;
    let mut hb = hb_start;
    while hb < len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            apply_2q_range_scalar_canonical(ptr.add(hb), 0, hi_step, lo, hi_step, cm);
        }
        hb += hi_block;
    }
}

unsafe fn apply_2q_range_scalar_canonical(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    lo: usize,
    hi_step: usize,
    cm: &[[f64; 4]; 4],
) {
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let mut m_base = m_start;
    while m_base < m_end {
        for l_off in 0..lo_step {
            let b = m_base + l_off;
            let idx = [b, b + lo_step, b + hi_step, b + hi_step + lo_step];
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                let s0 = *base_ptr.add(idx[0]);
                let s1 = *base_ptr.add(idx[1]);
                let s2 = *base_ptr.add(idx[2]);
                let s3 = *base_ptr.add(idx[3]);
                for r in 0..4 {
                    *base_ptr.add(idx[r]) =
                        cm[r][0] * s0 + cm[r][1] * s1 + cm[r][2] * s2 + cm[r][3] * s3;
                }
            }
        }
        m_base += lo_block;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn mat4_mul_4lanes(
    cm: &[[f64; 4]; 4],
    s0: __m256d,
    s1: __m256d,
    s2: __m256d,
    s3: __m256d,
) -> (__m256d, __m256d, __m256d, __m256d) {
    macro_rules! row4 {
        ($r:expr) => {{
            let mut acc = _mm256_mul_pd(_mm256_set1_pd(cm[$r][0]), s0);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(cm[$r][1]), s1, acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(cm[$r][2]), s2, acc);
            _mm256_fmadd_pd(_mm256_set1_pd(cm[$r][3]), s3, acc)
        }};
    }
    (row4!(0), row4!(1), row4!(2), row4!(3))
}

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_2q_tile_avx2(ptr: *mut f64, len: usize, lo: usize, hi: usize, cm: &[[f64; 4]; 4]) {
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;

    if lo >= 2 {
        let mut hb = 0;
        while hb < len {
            // SAFETY: same contract as the enclosing unsafe fn.
            let base_ptr = unsafe { ptr.add(hb) };
            let mut m_base = 0;
            while m_base < hi_step {
                let mut l_off = 0;
                while l_off < lo_step {
                    let b = m_base + l_off;
                    // SAFETY: same contract as the enclosing unsafe fn.
                    unsafe {
                        let p0 = base_ptr.add(b);
                        let p1 = p0.add(lo_step);
                        let p2 = p0.add(hi_step);
                        let p3 = p2.add(lo_step);
                        let (o0, o1, o2, o3) = mat4_mul_4lanes(
                            cm,
                            _mm256_loadu_pd(p0),
                            _mm256_loadu_pd(p1),
                            _mm256_loadu_pd(p2),
                            _mm256_loadu_pd(p3),
                        );
                        _mm256_storeu_pd(p0, o0);
                        _mm256_storeu_pd(p1, o1);
                        _mm256_storeu_pd(p2, o2);
                        _mm256_storeu_pd(p3, o3);
                    }
                    l_off += 4;
                }
                m_base += lo_block;
            }
            hb += hi_block;
        }
        return;
    }

    if hi >= 3 {
        if lo == 0 {
            let mut hb = 0;
            while hb < len {
                // SAFETY: same contract as the enclosing unsafe fn.
                unsafe {
                    sweep_low_2q_avx2::<true>(ptr.add(hb), 0, hi_step, hi_step, cm);
                }
                hb += hi_block;
            }
        } else {
            let mut hb = 0;
            while hb < len {
                // SAFETY: same contract as the enclosing unsafe fn.
                unsafe {
                    sweep_low_2q_avx2::<false>(ptr.add(hb), 0, hi_step, hi_step, cm);
                }
                hb += hi_block;
            }
        }
        return;
    }

    if hi == 2 {
        let mut hb = 0;
        if lo == 0 {
            while hb + 16 <= len {
                // SAFETY: same contract as the enclosing unsafe fn.
                unsafe {
                    let p0 = ptr.add(hb);
                    let p1 = ptr.add(hb + 4);
                    let p2 = ptr.add(hb + 8);
                    let p3 = ptr.add(hb + 12);
                    let (s0, s1) = split_pair::<true>(_mm256_loadu_pd(p0), _mm256_loadu_pd(p2));
                    let (s2, s3) = split_pair::<true>(_mm256_loadu_pd(p1), _mm256_loadu_pd(p3));
                    let (o0, o1, o2, o3) = mat4_mul_4lanes(cm, s0, s1, s2, s3);
                    let (out0, out2) = split_pair::<true>(o0, o1);
                    let (out1, out3) = split_pair::<true>(o2, o3);
                    _mm256_storeu_pd(p0, out0);
                    _mm256_storeu_pd(p1, out1);
                    _mm256_storeu_pd(p2, out2);
                    _mm256_storeu_pd(p3, out3);
                }
                hb += 16;
            }
        } else {
            while hb + 16 <= len {
                // SAFETY: same contract as the enclosing unsafe fn.
                unsafe {
                    let p0 = ptr.add(hb);
                    let p1 = ptr.add(hb + 4);
                    let p2 = ptr.add(hb + 8);
                    let p3 = ptr.add(hb + 12);
                    let (s0, s1) = split_pair::<false>(_mm256_loadu_pd(p0), _mm256_loadu_pd(p2));
                    let (s2, s3) = split_pair::<false>(_mm256_loadu_pd(p1), _mm256_loadu_pd(p3));
                    let (o0, o1, o2, o3) = mat4_mul_4lanes(cm, s0, s1, s2, s3);
                    let (out0, out2) = split_pair::<false>(o0, o1);
                    let (out1, out3) = split_pair::<false>(o2, o3);
                    _mm256_storeu_pd(p0, out0);
                    _mm256_storeu_pd(p1, out1);
                    _mm256_storeu_pd(p2, out2);
                    _mm256_storeu_pd(p3, out3);
                }
                hb += 16;
            }
        }
        if hb < len {
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                apply_2q_tile_scalar(ptr, hb, len, lo, hi, cm);
            }
        }
        return;
    }

    // lo == 0, hi == 1: 4x4 transpose over four consecutive 4-element blocks (16 f64/iter).
    let mut hb = 0;
    while hb + 16 <= len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let p0 = ptr.add(hb);
            let p1 = ptr.add(hb + 4);
            let p2 = ptr.add(hb + 8);
            let p3 = ptr.add(hb + 12);
            let r0 = _mm256_loadu_pd(p0);
            let r1 = _mm256_loadu_pd(p1);
            let r2 = _mm256_loadu_pd(p2);
            let r3 = _mm256_loadu_pd(p3);
            let t0 = _mm256_unpacklo_pd(r0, r1);
            let t1 = _mm256_unpackhi_pd(r0, r1);
            let t2 = _mm256_unpacklo_pd(r2, r3);
            let t3 = _mm256_unpackhi_pd(r2, r3);
            let s0 = _mm256_permute2f128_pd(t0, t2, 0x20);
            let s1 = _mm256_permute2f128_pd(t1, t3, 0x20);
            let s2 = _mm256_permute2f128_pd(t0, t2, 0x31);
            let s3 = _mm256_permute2f128_pd(t1, t3, 0x31);
            let (o0, o1, o2, o3) = mat4_mul_4lanes(cm, s0, s1, s2, s3);
            let u0 = _mm256_unpacklo_pd(o0, o1);
            let u1 = _mm256_unpackhi_pd(o0, o1);
            let u2 = _mm256_unpacklo_pd(o2, o3);
            let u3 = _mm256_unpackhi_pd(o2, o3);
            _mm256_storeu_pd(p0, _mm256_permute2f128_pd(u0, u2, 0x20));
            _mm256_storeu_pd(p1, _mm256_permute2f128_pd(u1, u3, 0x20));
            _mm256_storeu_pd(p2, _mm256_permute2f128_pd(u0, u2, 0x31));
            _mm256_storeu_pd(p3, _mm256_permute2f128_pd(u1, u3, 0x31));
        }
        hb += 16;
    }
    if hb < len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            apply_2q_tile_scalar(ptr, hb, len, lo, hi, cm);
        }
    }
}

#[cfg(all(feature = "parallel", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_2q_range_avx2_canonical(
    base_ptr: *mut f64,
    m_start: usize,
    m_end: usize,
    lo: usize,
    hi: usize,
    cm: &[[f64; 4]; 4],
) {
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;

    if lo >= 2 {
        let mut m_base = m_start;
        while m_base < m_end {
            let mut l_off = 0;
            while l_off < lo_step {
                let b = m_base + l_off;
                // SAFETY: same contract as the enclosing unsafe fn.
                unsafe {
                    let p0 = base_ptr.add(b);
                    let p1 = p0.add(lo_step);
                    let p2 = p0.add(hi_step);
                    let p3 = p2.add(lo_step);
                    let (o0, o1, o2, o3) = mat4_mul_4lanes(
                        cm,
                        _mm256_loadu_pd(p0),
                        _mm256_loadu_pd(p1),
                        _mm256_loadu_pd(p2),
                        _mm256_loadu_pd(p3),
                    );
                    _mm256_storeu_pd(p0, o0);
                    _mm256_storeu_pd(p1, o1);
                    _mm256_storeu_pd(p2, o2);
                    _mm256_storeu_pd(p3, o3);
                }
                l_off += 4;
            }
            m_base += lo_block;
        }
        return;
    }

    let m_base = if lo == 0 {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { sweep_low_2q_avx2::<true>(base_ptr, m_start, m_end, hi_step, cm) }
    } else {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { sweep_low_2q_avx2::<false>(base_ptr, m_start, m_end, hi_step, cm) }
    };

    if m_base < m_end {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            apply_2q_range_scalar_canonical(base_ptr, m_base, m_end, lo, hi_step, cm);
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
    cm: &[[f64; 4]; 4],
) -> usize {
    let mut m_base = m_start;
    while m_base + 8 <= m_end {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let p_lo_a = base_ptr.add(m_base);
            let p_lo_b = base_ptr.add(m_base + 4);
            let p_hi_a = base_ptr.add(m_base + hi_step);
            let p_hi_b = base_ptr.add(m_base + hi_step + 4);

            let (s0, s1) =
                split_pair::<LO_IS_ZERO>(_mm256_loadu_pd(p_lo_a), _mm256_loadu_pd(p_lo_b));
            let (s2, s3) =
                split_pair::<LO_IS_ZERO>(_mm256_loadu_pd(p_hi_a), _mm256_loadu_pd(p_hi_b));

            let (o0, o1, o2, o3) = mat4_mul_4lanes(cm, s0, s1, s2, s3);

            let (out_la, out_lb) = split_pair::<LO_IS_ZERO>(o0, o1);
            let (out_ha, out_hb) = split_pair::<LO_IS_ZERO>(o2, o3);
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
        let n_blocks = amps.len() / block;
        if n_blocks >= 8 {
            amps.par_chunks_exact_mut(block).for_each(|blk| {
                let (lo, hi) = blk.split_at_mut(step);
                lo.swap_with_slice(hi);
            });
        } else {
            let chunk = (step / 32).max(1024);
            for blk in amps.chunks_exact_mut(block) {
                let (lo, hi) = blk.split_at_mut(step);
                lo.par_chunks_mut(chunk)
                    .zip(hi.par_chunks_mut(chunk))
                    .for_each(|(a, b)| a.swap_with_slice(b));
            }
        }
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
        let n_blocks = amps.len() / block;
        if n_blocks >= 8 {
            amps.par_chunks_exact_mut(block).for_each(|blk| {
                for a in &mut blk[step..block] {
                    *a = -*a;
                }
            });
        } else {
            let chunk = (step / 32).max(1024);
            for blk in amps.chunks_exact_mut(block) {
                blk[step..block].par_chunks_mut(chunk).for_each(|c| {
                    for a in c {
                        *a = -*a;
                    }
                });
            }
        }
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
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;

    let sweep_block = |blk: &mut [f64]| {
        if tgt < ctrl {
            for pair in blk[hi_step..hi_block].chunks_exact_mut(lo_block) {
                let (a, b) = pair.split_at_mut(lo_step);
                a.swap_with_slice(b);
            }
        } else {
            let (h0, h1) = blk.split_at_mut(hi_step);
            for (p0, p1) in h0
                .chunks_exact_mut(lo_block)
                .zip(h1.chunks_exact_mut(lo_block))
            {
                p0[lo_step..lo_block].swap_with_slice(&mut p1[lo_step..lo_block]);
            }
        }
    };

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        if amps.len() / hi_block >= 8 {
            amps.par_chunks_exact_mut(hi_block).for_each(sweep_block);
        } else {
            let chunk = (hi_step / 32).max(lo_block).div_ceil(lo_block) * lo_block;
            for blk in amps.chunks_exact_mut(hi_block) {
                if tgt < ctrl {
                    blk[hi_step..hi_block].par_chunks_mut(chunk).for_each(|c| {
                        for pair in c.chunks_exact_mut(lo_block) {
                            let (a, b) = pair.split_at_mut(lo_step);
                            a.swap_with_slice(b);
                        }
                    });
                } else {
                    let (h0, h1) = blk.split_at_mut(hi_step);
                    h0.par_chunks_mut(chunk)
                        .zip(h1.par_chunks_mut(chunk))
                        .for_each(|(c0, c1)| {
                            for (p0, p1) in c0
                                .chunks_exact_mut(lo_block)
                                .zip(c1.chunks_exact_mut(lo_block))
                            {
                                p0[lo_step..lo_block].swap_with_slice(&mut p1[lo_step..lo_block]);
                            }
                        });
                }
            }
        }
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
    if num_qubits >= kernel_parallel_qubits() {
        if amps.len() / hi_block >= 8 {
            amps.par_chunks_exact_mut(hi_block).for_each(sweep_block);
        } else {
            let chunk = (hi_step / 32).max(lo_block).div_ceil(lo_block) * lo_block;
            for blk in amps.chunks_exact_mut(hi_block) {
                blk[hi_step..hi_block].par_chunks_mut(chunk).for_each(|c| {
                    for pair in c.chunks_exact_mut(lo_block) {
                        for a in &mut pair[lo_step..lo_block] {
                            *a = -*a;
                        }
                    }
                });
            }
        }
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
    if num_qubits >= kernel_parallel_qubits() {
        if amps.len() / hi_block >= 8 {
            amps.par_chunks_exact_mut(hi_block).for_each(sweep_block);
        } else {
            let chunk = (hi_step / 32).max(lo_block).div_ceil(lo_block) * lo_block;
            for blk in amps.chunks_exact_mut(hi_block) {
                let (h0, h1) = blk.split_at_mut(hi_step);
                h0.par_chunks_mut(chunk)
                    .zip(h1.par_chunks_mut(chunk))
                    .for_each(|(c0, c1)| {
                        for (p0, p1) in c0
                            .chunks_exact_mut(lo_block)
                            .zip(c1.chunks_exact_mut(lo_block))
                        {
                            p0[lo_step..lo_block].swap_with_slice(&mut p1[0..lo_step]);
                        }
                    });
            }
        }
        return;
    }
    let _ = num_qubits;
    for blk in amps.chunks_exact_mut(hi_block) {
        sweep_block(blk);
    }
}

/// Apply `MCU` on `controls` + `target` by iterating only the `2^(n - k)` free basis indices.
pub(super) fn apply_mcu_real_fast(
    amps: &mut [f64],
    num_qubits: usize,
    controls: &[usize],
    target: usize,
    m: &[[f64; 2]; 2],
) {
    assert!(
        target < num_qubits && amps.len() == (1usize << num_qubits),
        "real_statevector mcu target {target} or buffer len {} invalid for {num_qubits} qubits",
        amps.len()
    );
    let mut ctrl_mask = 0usize;
    let mut fixed: SmallVec<[usize; 16]> = SmallVec::with_capacity(controls.len() + 1);
    for &c in controls {
        assert!(
            c < num_qubits && c != target && (ctrl_mask & (1usize << c)) == 0,
            "real_statevector mcu control {c} invalid for target {target} and {num_qubits} qubits"
        );
        ctrl_mask |= 1usize << c;
        fixed.push(c);
    }
    fixed.push(target);
    fixed.sort_unstable();

    let t_bit = 1usize << target;
    let free_bits = num_qubits - fixed.len();
    let n_free = 1usize << free_bits;
    let m00 = m[0][0];
    let m01 = m[0][1];
    let m10 = m[1][0];
    let m11 = m[1][1];

    #[cfg(feature = "parallel")]
    if free_bits >= 14 && num_qubits >= kernel_parallel_qubits() {
        let ptr = SendMutPtr(amps.as_mut_ptr());
        (0..n_free).into_par_iter().for_each(|free_idx| {
            let mut idx = free_idx;
            for &pos in &fixed {
                idx = insert_zero_bit(idx, pos);
            }
            let i0 = idx | ctrl_mask;
            let i1 = i0 | t_bit;
            // SAFETY: distinct `free_idx` map injectively to disjoint `(i0, i1)` pairs
            // inside `0..2^num_qubits` because every `fixed` bit is inserted cleanly.
            unsafe {
                let p0 = ptr.ptr().add(i0);
                let p1 = ptr.ptr().add(i1);
                let a = *p0;
                let b = *p1;
                *p0 = m00 * a + m01 * b;
                *p1 = m10 * a + m11 * b;
            }
        });
        return;
    }

    for free_idx in 0..n_free {
        let mut idx = free_idx;
        for &pos in &fixed {
            idx = insert_zero_bit(idx, pos);
        }
        let i0 = idx | ctrl_mask;
        let i1 = i0 | t_bit;
        let a = amps[i0];
        let b = amps[i1];
        amps[i0] = m00 * a + m01 * b;
        amps[i1] = m10 * a + m11 * b;
    }
}

/// Apply `CX` inside a single L2 tile (`ctrl_in_tile` is `Some(bit)` or `None` when controlled
/// by an outer qubit whose mask is `outer_ctrl_mask`).
#[inline]
pub(super) fn apply_cx_real_in_tile(
    tile: &mut [f64],
    ctrl_in_tile: Option<usize>,
    outer_ctrl_mask: usize,
    tgt_bit: usize,
    base: usize,
) {
    match ctrl_in_tile {
        None => {
            if (base & outer_ctrl_mask) == 0 {
                return;
            }
            let step = 1usize << tgt_bit;
            let block = step << 1;
            for blk in tile.chunks_exact_mut(block) {
                let (lo, hi) = blk.split_at_mut(step);
                lo.swap_with_slice(hi);
            }
        }
        Some(ctrl_bit) => {
            let lo = ctrl_bit.min(tgt_bit);
            let hi = ctrl_bit.max(tgt_bit);
            let lo_step = 1usize << lo;
            let lo_block = lo_step << 1;
            let hi_step = 1usize << hi;
            let hi_block = hi_step << 1;
            for blk in tile.chunks_exact_mut(hi_block) {
                if tgt_bit < ctrl_bit {
                    for pair in blk[hi_step..hi_block].chunks_exact_mut(lo_block) {
                        let (a, b) = pair.split_at_mut(lo_step);
                        a.swap_with_slice(b);
                    }
                } else {
                    let (h0, h1) = blk.split_at_mut(hi_step);
                    for (p0, p1) in h0
                        .chunks_exact_mut(lo_block)
                        .zip(h1.chunks_exact_mut(lo_block))
                    {
                        p0[lo_step..lo_block].swap_with_slice(&mut p1[lo_step..lo_block]);
                    }
                }
            }
        }
    }
}

/// Apply `SWAP` on two qubit bits `(a, b)` inside the tile.
#[inline]
pub(super) fn apply_swap_real_in_tile(tile: &mut [f64], a: usize, b: usize) {
    let lo = a.min(b);
    let hi = a.max(b);
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;
    for blk in tile.chunks_exact_mut(hi_block) {
        let (h0, h1) = blk.split_at_mut(hi_step);
        for (p0, p1) in h0
            .chunks_exact_mut(lo_block)
            .zip(h1.chunks_exact_mut(lo_block))
        {
            p0[lo_step..lo_block].swap_with_slice(&mut p1[0..lo_step]);
        }
    }
}

/// Apply a real 1q or 2q diagonal gate inside a tile, factoring out any outer qubit bits.
#[inline]
pub(super) fn apply_diag_real_in_tile(
    tile: &mut [f64],
    a_mask: usize,
    b_mask: usize,
    outer_a: usize,
    outer_b: usize,
    phases: &[f64; 4],
    base: usize,
) {
    let fixed = (usize::from((base & outer_a) != 0) << 1) | usize::from((base & outer_b) != 0);
    if a_mask == 0 && b_mask == 0 {
        let p = phases[fixed];
        if p == -1.0 {
            for v in tile {
                *v = -*v;
            }
        } else if p != 1.0 {
            for v in tile {
                *v *= p;
            }
        }
        return;
    }
    if a_mask == b_mask {
        let step = a_mask;
        let block = step << 1;
        let p0 = phases[0];
        let p1 = phases[3];
        if p0 == 1.0 && p1 == -1.0 {
            for blk in tile.chunks_exact_mut(block) {
                for v in &mut blk[step..block] {
                    *v = -*v;
                }
            }
            return;
        }
        for blk in tile.chunks_exact_mut(block) {
            if p0 != 1.0 {
                for v in &mut blk[..step] {
                    *v *= p0;
                }
            }
            if p1 != 1.0 {
                for v in &mut blk[step..block] {
                    *v *= p1;
                }
            }
        }
        return;
    }
    for (i, value) in tile.iter_mut().enumerate() {
        let idx = fixed | (usize::from((i & a_mask) != 0) << 1) | usize::from((i & b_mask) != 0);
        *value *= phases[idx];
    }
}

/// Apply an odd-Y real Pauli rotation inside a tile (`x_in_tile != 0`).
#[inline]
pub(super) fn apply_pauli_real_in_tile(
    tile: &mut [f64],
    x_in_tile: usize,
    z_in_tile: usize,
    z_outer: usize,
    cos: f64,
    coeff: f64,
    base: usize,
) {
    let k_base = if (base & z_outer).count_ones().is_multiple_of(2) {
        coeff
    } else {
        -coeff
    };
    let pivot = 1usize << (usize::BITS as usize - 1 - x_in_tile.leading_zeros() as usize);
    let block = pivot << 1;
    let mut base_t = 0;
    while base_t < tile.len() {
        for off in 0..pivot {
            let t = base_t + off;
            let u = t ^ x_in_tile;
            let s_u = if (u & z_in_tile).count_ones().is_multiple_of(2) {
                k_base
            } else {
                -k_base
            };
            let a = tile[t];
            let b = tile[u];
            tile[t] = cos * a + s_u * b;
            tile[u] = cos * b - s_u * a;
        }
        base_t += block;
    }
}

/// Geometry of a real L2 subcube tile, with precomputed run offsets.
pub(super) struct RealSubcubePlan {
    pub(super) tile_bits: usize,
    pub(super) low: usize,
    pub(super) high: SmallVec<[usize; REAL_MAX_HIGH_BUDGET]>,
    pub(super) map: Vec<usize>,
    pub(super) run_offsets: SmallVec<[usize; 256]>,
}

impl RealSubcubePlan {
    pub(super) fn rest(&self, num_qubits: usize) -> Vec<usize> {
        (self.low..num_qubits)
            .filter(|q| !self.high.contains(q))
            .collect()
    }
}

pub(super) fn plan_real_subcube(
    qubits: impl Iterator<Item = usize> + Clone,
    num_qubits: usize,
) -> Option<RealSubcubePlan> {
    plan_real_subcube_with(
        qubits,
        num_qubits,
        real_tile_bits_for(num_qubits),
        REAL_SUBCUBE_LOW_BITS,
    )
}

fn plan_real_subcube_with(
    qubits: impl Iterator<Item = usize> + Clone,
    num_qubits: usize,
    tile_bits: usize,
    low_bits: usize,
) -> Option<RealSubcubePlan> {
    if num_qubits <= tile_bits || tile_bits <= low_bits {
        return None;
    }
    let max_q = qubits.clone().max()?;
    if max_q < tile_bits {
        return None;
    }
    let budget = (tile_bits - low_bits).min(REAL_MAX_HIGH_BUDGET);
    let mut high: SmallVec<[usize; REAL_MAX_HIGH_BUDGET]> = SmallVec::new();
    for q in qubits {
        if q >= low_bits && !high.contains(&q) {
            if high.len() == budget {
                return None;
            }
            high.push(q);
        }
    }
    // Expand contiguous run length to a fixed point whenever fewer than `budget` high bits
    // are used, matching `statevector::kernels::tiling::qubit_subcube_plan_with`.
    let mut low = tile_bits - high.len();
    loop {
        let before = high.len();
        high.retain(|&mut q| q >= low);
        if high.len() == before {
            break;
        }
        low = tile_bits - high.len();
    }
    for i in 1..high.len() {
        let key = high[i];
        let mut j = i;
        while j > 0 && high[j - 1] > key {
            high[j] = high[j - 1];
            j -= 1;
        }
        high[j] = key;
    }
    let mut map = vec![usize::MAX; num_qubits];
    for (q, slot) in map.iter_mut().enumerate().take(low) {
        *slot = q;
    }
    for (j, &h) in high.iter().enumerate() {
        map[h] = low + j;
    }
    let runs = 1usize << high.len();
    let mut run_offsets: SmallVec<[usize; 256]> = SmallVec::with_capacity(runs);
    for c in 0..runs {
        run_offsets.push(subcube_run_offset(&high, c));
    }
    Some(RealSubcubePlan {
        tile_bits,
        low,
        high,
        map,
        run_offsets,
    })
}

thread_local! {
    static REAL_SUBCUBE_TILE: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn with_real_subcube_tile<R>(tile_bits: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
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
fn subcube_run_offset(high: &[usize], c: usize) -> usize {
    let mut off = 0usize;
    for (j, &h) in high.iter().enumerate() {
        off |= ((c >> j) & 1) << h;
    }
    off
}

#[inline(always)]
pub(super) fn subcube_base(rest: &[usize], outer: usize) -> usize {
    let mut base = 0usize;
    for (j, &p) in rest.iter().enumerate() {
        base |= ((outer >> j) & 1) << p;
    }
    base
}

/// Apply a batch of real 1q gates (`MultiFused`) in tiled L2 passes instead of one full DRAM
/// sweep per qubit.
pub(super) fn apply_multi_1q_real(
    amps: &mut [f64],
    num_qubits: usize,
    gates: &[(usize, [[f64; 2]; 2])],
) {
    if gates.is_empty() {
        return;
    }
    assert!(
        amps.len() == (1usize << num_qubits),
        "real_statevector buffer len {} != 2^{num_qubits}",
        amps.len()
    );
    for &(q, _) in gates {
        assert!(
            q < num_qubits,
            "real_statevector multi_1q target {q} out of bounds for {num_qubits} qubits"
        );
    }
    let tile_bits = real_tile_bits_for(num_qubits).min(num_qubits);
    let mut low_gates: SmallVec<[(usize, [[f64; 2]; 2]); 16]> = SmallVec::new();
    let mut high_gates: SmallVec<[(usize, [[f64; 2]; 2]); 16]> = SmallVec::new();
    for &g in gates {
        if g.0 < tile_bits {
            low_gates.push(g);
        } else {
            high_gates.push(g);
        }
    }

    if !low_gates.is_empty() {
        let tile_len = 1usize << tile_bits;
        let run_tile = |tile: &mut [f64]| {
            if tile.iter().all(|&a| a == 0.0) {
                return;
            }
            for &(q, ref m) in &low_gates {
                apply_1q_real_in_tile(tile, q, m);
            }
        };
        #[cfg(feature = "parallel")]
        if num_qubits >= kernel_parallel_qubits() && amps.len() > tile_len {
            amps.par_chunks_exact_mut(tile_len).for_each(run_tile);
        } else {
            for tile in amps.chunks_exact_mut(tile_len) {
                run_tile(tile);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for tile in amps.chunks_exact_mut(tile_len) {
            run_tile(tile);
        }
    }

    if high_gates.is_empty() {
        return;
    }
    let budget = real_high_budget_for(num_qubits);
    let mut idx = 0;
    while idx < high_gates.len() {
        let end = (idx + budget).min(high_gates.len());
        let chunk = &high_gates[idx..end];
        if chunk.len() > 1
            && let Some(plan) = plan_real_subcube(chunk.iter().map(|&(q, _)| q), num_qubits)
        {
            apply_multi_1q_subcube(amps, num_qubits, chunk, &plan);
        } else {
            for &(q, ref m) in chunk {
                apply_1q_real(amps, num_qubits, q, m);
            }
        }
        idx = end;
    }
}

fn apply_multi_1q_subcube(
    amps: &mut [f64],
    num_qubits: usize,
    gates: &[(usize, [[f64; 2]; 2])],
    plan: &RealSubcubePlan,
) {
    let rest = plan.rest(num_qubits);
    let n_outer = 1usize << rest.len();
    let run = 1usize << plan.low;
    let active_len = plan.run_offsets.len() << plan.low;
    let mapped: SmallVec<[(usize, [[f64; 2]; 2]); 16]> =
        gates.iter().map(|&(q, m)| (plan.map[q], m)).collect();

    let run_one = |base: usize, state_ptr: *mut f64| {
        with_real_subcube_tile(plan.tile_bits, |tile| {
            for (c, &off) in plan.run_offsets.iter().enumerate() {
                // SAFETY: `base | off + run <= amps.len()` and distinct `outer` indices
                // address provably disjoint subcubes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        state_ptr.add(base | off),
                        tile.as_mut_ptr().add(c << plan.low),
                        run,
                    );
                }
            }
            if tile[..active_len].iter().all(|&a| a == 0.0) {
                return;
            }
            for &(q, ref m) in &mapped {
                apply_1q_real_in_tile(&mut tile[..active_len], q, m);
            }
            for (c, &off) in plan.run_offsets.iter().enumerate() {
                // SAFETY: same disjoint subcube invariant as the gather loop above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile.as_ptr().add(c << plan.low),
                        state_ptr.add(base | off),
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

/// Apply a batch of real 2q gates using direct L2 tiles, subcube gather with empty subcube
/// skip, or single gate fallback when the active qubit set exceeds the budget.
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
    let tile_bits = real_tile_bits_for(num_qubits).min(num_qubits);
    let budget = real_high_budget_for(num_qubits);
    let all_in_tile = gates
        .iter()
        .all(|&(q0, q1, _)| q0 < tile_bits && q1 < tile_bits);
    if all_in_tile {
        let tile_len = 1usize << tile_bits;
        let canonical: Vec<(usize, usize, [[f64; 4]; 4])> = gates
            .iter()
            .map(|&(q0, q1, ref m)| (q0.min(q1), q0.max(q1), canonicalize_2q_matrix(q0, q1, m)))
            .collect();
        let run_tile = |tile: &mut [f64]| {
            if tile.iter().all(|&a| a == 0.0) {
                return;
            }
            for &(lo, hi, ref cm) in &canonical {
                apply_2q_canonical_in_tile(tile, lo, hi, cm);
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
        let mut high: SmallVec<[usize; REAL_MAX_HIGH_BUDGET]> = SmallVec::new();
        let mut in_tile = true;
        while idx < gates.len() {
            let (q0, q1, _) = gates[idx];
            let next_in_tile = in_tile && q0 < tile_bits && q1 < tile_bits;
            let mut over = false;
            let mut added = 0usize;
            for q in [q0, q1] {
                if q >= REAL_SUBCUBE_LOW_BITS && !high.contains(&q) {
                    if high.len() == budget {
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
    let active_len = plan.run_offsets.len() << plan.low;
    let mapped: Vec<(usize, usize, [[f64; 4]; 4])> = gates
        .iter()
        .map(|&(q0, q1, ref m)| {
            let m0 = plan.map[q0];
            let m1 = plan.map[q1];
            (m0.min(m1), m0.max(m1), canonicalize_2q_matrix(m0, m1, m))
        })
        .collect();

    let run_one = |base: usize, state_ptr: *mut f64| {
        with_real_subcube_tile(plan.tile_bits, |tile| {
            for (c, &off) in plan.run_offsets.iter().enumerate() {
                // SAFETY: `base | off + run <= amps.len()` and distinct `outer` indices
                // select provably disjoint subcubes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        state_ptr.add(base | off),
                        tile.as_mut_ptr().add(c << plan.low),
                        run,
                    );
                }
            }
            if tile[..active_len].iter().all(|&a| a == 0.0) {
                return;
            }
            for &(lo, hi, ref cm) in &mapped {
                apply_2q_canonical_in_tile(&mut tile[..active_len], lo, hi, cm);
            }
            for (c, &off) in plan.run_offsets.iter().enumerate() {
                // SAFETY: same disjoint subcube invariant as the gather loop above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile.as_ptr().add(c << plan.low),
                        state_ptr.add(base | off),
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
    #[kani::unwind(10)]
    fn real_subcube_offsets_in_bounds() {
        const MAX_QUBITS: usize = 8;
        let n: usize = kani::any();
        kani::assume((3..=MAX_QUBITS).contains(&n));
        let low: usize = kani::any();
        kani::assume((1..=(n - 2)).contains(&low));

        let low_mask = (1usize << low) - 1;
        let upper_mask = ((1usize << n) - 1) & !low_mask;
        let high_mask: usize = kani::any();
        kani::assume((high_mask & !upper_mask) == 0);
        kani::assume(high_mask != 0 && high_mask != upper_mask);
        let rest_mask = upper_mask & !high_mask;

        let mut high_buf = [0usize; MAX_QUBITS];
        let mut high_len = 0usize;
        let mut rest_buf = [0usize; MAX_QUBITS];
        let mut rest_len = 0usize;
        for q in low..n {
            if (high_mask >> q) & 1 != 0 {
                high_buf[high_len] = q;
                high_len += 1;
            } else {
                rest_buf[rest_len] = q;
                rest_len += 1;
            }
        }

        let high = &high_buf[..high_len];
        let rest = &rest_buf[..rest_len];
        let outer: usize = kani::any();
        kani::assume(outer < (1usize << rest_len));
        let c: usize = kani::any();
        kani::assume(c < (1usize << high_len));

        let base = subcube_base(rest, outer);
        let run_off = subcube_run_offset(high, c);
        kani::assert((base & !rest_mask) == 0, "outer base uses only rest bits");
        kani::assert(
            (run_off & !high_mask) == 0,
            "run offset uses only high bits",
        );
        kani::assert(
            (base & run_off) == 0,
            "outer base and run offset occupy disjoint bit positions",
        );

        let off = base | run_off;
        let run = 1usize << low;
        let dim = 1usize << n;
        kani::assert((off & (run - 1)) == 0, "subcube offset is run aligned");
        kani::assert(off + run <= dim, "subcube run stays within 2^n amps");
    }
}

#[cfg(test)]
mod subcube_plan_tests {
    use super::*;

    #[test]
    fn real_subcube_offsets_in_bounds_exhaustive() {
        for n in 4..=8 {
            let dim = 1usize << n;
            for low_bits in 1..=2 {
                for tile_bits in (low_bits + 2)..n {
                    for h0 in low_bits..n {
                        for h1 in (h0 + 1).max(tile_bits)..n {
                            let plan = plan_real_subcube_with(
                                [0, h0, h1].into_iter(),
                                n,
                                tile_bits,
                                low_bits,
                            )
                            .expect("valid subcube plan");
                            assert_eq!(plan.low + plan.high.len(), plan.tile_bits);
                            let rest = plan.rest(n);
                            let run = 1usize << plan.low;
                            for outer in 0..(1usize << rest.len()) {
                                let base = subcube_base(&rest, outer);
                                for &run_off in &plan.run_offsets {
                                    assert_eq!(base & run_off, 0);
                                    let off = base | run_off;
                                    assert_eq!(off & (run - 1), 0);
                                    assert!(off + run <= dim);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
