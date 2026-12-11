//! Combinadic indexing tables and SIMD row kernels for subspace statevectors.

use num_complex::Complex64;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Maximum qubits in one active factorized sector (bitmasks fit in `u32`).
pub(super) const MAX_SECTOR_QUBITS: usize = 32;

/// Checked binomial coefficient `C(n, k)` in `u128` for safe sizing up to 63 qubits.
pub(super) fn binom_u128(n: usize, k: usize) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 0..k {
        acc = acc.checked_mul((n - i) as u128)?;
        acc /= (i + 1) as u128;
    }
    Some(acc)
}

/// Pascal's triangle up to [`MAX_SECTOR_QUBITS`] for zero-hash combinadic ranking.
#[derive(Debug, Clone)]
pub(super) struct CombinadicTable {
    binom: Vec<usize>,
    stride: usize,
}

impl CombinadicTable {
    pub(super) fn new(max_n: usize, max_k: usize) -> Self {
        let stride = max_k + 1;
        let mut binom = vec![0usize; (max_n + 1) * stride];
        for n in 0..=max_n {
            binom[n * stride] = 1;
            let limit = n.min(max_k);
            for k in 1..=limit {
                binom[n * stride + k] =
                    binom[(n - 1) * stride + (k - 1)].saturating_add(binom[(n - 1) * stride + k]);
            }
        }
        Self { binom, stride }
    }

    #[inline(always)]
    pub(super) fn choose(&self, n: usize, k: usize) -> usize {
        if k > n {
            0
        } else {
            self.binom[n * self.stride + k]
        }
    }

    /// Co-lexicographical rank of `mask` among all masks with `k` set bits.
    #[inline(always)]
    pub(super) fn rank(&self, mut mask: u32, _k: usize) -> usize {
        let mut idx = 0usize;
        let mut j = 1usize;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            idx += self.choose(bit, j);
            mask &= mask - 1;
            j += 1;
        }
        debug_assert_eq!(j - 1, _k);
        idx
    }
}

/// Enumerate all `m`-bit masks with Hamming weight `k` in ascending integer order,
/// which matches [`CombinadicTable::rank`] identically.
pub(super) fn generate_masks(m: usize, k: usize) -> Vec<u32> {
    if k > m {
        return Vec::new();
    }
    if k == 0 {
        return vec![0u32];
    }
    let count = binom_u128(m, k).expect("sector dimension fits in usize") as usize;
    let mut out = Vec::with_capacity(count);
    let mut x: u64 = (1u64 << k) - 1;
    let limit: u64 = 1u64 << m;
    while x < limit {
        out.push(x as u32);
        let c = x & x.wrapping_neg();
        let r = x + c;
        x = (((r ^ x) >> 2) / c) | r;
    }
    debug_assert_eq!(out.len(), count);
    out
}

/// Pair indices `(i01, i10)` in a sector `(m, k)` where `i01` has `(bit_p=0, bit_q=1)`
/// and `i10` has `(bit_p=1, bit_q=0)`.
pub(super) fn build_pair_table(
    masks: &[u32],
    table: &CombinadicTable,
    k: usize,
    p: usize,
    q: usize,
) -> Vec<(u32, u32)> {
    let bp = 1u32 << p;
    let bq = 1u32 << q;
    let flip = bp | bq;
    let mut pairs = Vec::with_capacity(masks.len() / 4);
    for (idx, &mask) in masks.iter().enumerate() {
        if (mask & flip) == bq {
            let partner = table.rank(mask ^ flip, k);
            pairs.push((idx as u32, partner as u32));
        }
    }
    pairs
}

/// Pairs `(i_lo, i_hi)` mapping every mask in `masks_lo` (weight `k_lo`) with `bit == 0`
/// to its partner with `bit == 1` in weight `k_lo + 1`.
pub(super) fn build_insert_pairs(
    masks_lo: &[u32],
    table: &CombinadicTable,
    k_lo: usize,
    bit: usize,
) -> Vec<(u32, u32)> {
    let mask_bit = 1u32 << bit;
    let mut pairs = Vec::with_capacity(masks_lo.len() / 2);
    for (idx, &m) in masks_lo.iter().enumerate() {
        if (m & mask_bit) == 0 {
            let partner = table.rank(m | mask_bit, k_lo + 1);
            pairs.push((idx as u32, partner as u32));
        }
    }
    pairs
}

/// Pairs `(i_hi, i_lo)` mapping every mask in `masks_hi` (weight `k_hi`) with `bit == 1`
/// to its partner with `bit == 0` in weight `k_hi - 1`.
pub(super) fn build_remove_pairs(
    masks_hi: &[u32],
    table: &CombinadicTable,
    k_hi: usize,
    bit: usize,
) -> Vec<(u32, u32)> {
    let mask_bit = 1u32 << bit;
    let mut pairs = Vec::with_capacity(masks_hi.len() / 2);
    for (idx, &m) in masks_hi.iter().enumerate() {
        if (m & mask_bit) != 0 {
            let partner = table.rank(m & !mask_bit, k_hi - 1);
            pairs.push((idx as u32, partner as u32));
        }
    }
    pairs
}

/// Negate the off-diagonal entries of a 2x2 matrix (used for odd Jordan-Wigner Z parity).
#[inline(always)]
pub(super) fn negate_off_diag(u: [[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [[u[0][0], -u[0][1]], [-u[1][0], u[1][1]]]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn cmul_avx2(c_rr: __m256d, c_ii: __m256d, z: __m256d) -> __m256d {
    let z_swap = _mm256_permute_pd(z, 0b0101);
    let t = _mm256_mul_pd(c_ii, z_swap);
    _mm256_fmaddsub_pd(c_rr, z, t)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_2x2_rows_avx2fma(
    row0: &mut [Complex64],
    row1: &mut [Complex64],
    u: [[Complex64; 2]; 2],
) {
    let len = row0.len();
    let u00_r = _mm256_set1_pd(u[0][0].re);
    let u00_i = _mm256_set1_pd(u[0][0].im);
    let u01_r = _mm256_set1_pd(u[0][1].re);
    let u01_i = _mm256_set1_pd(u[0][1].im);
    let u10_r = _mm256_set1_pd(u[1][0].re);
    let u10_i = _mm256_set1_pd(u[1][0].im);
    let u11_r = _mm256_set1_pd(u[1][1].re);
    let u11_i = _mm256_set1_pd(u[1][1].im);

    let p0 = row0.as_mut_ptr() as *mut f64;
    let p1 = row1.as_mut_ptr() as *mut f64;

    let mut i = 0usize;
    while i + 2 <= len {
        // SAFETY: i + 2 <= len and row0, row1 are disjoint slices of Complex64 (2 f64 each).
        unsafe {
            let z0 = _mm256_loadu_pd(p0.add(2 * i));
            let z1 = _mm256_loadu_pd(p1.add(2 * i));
            let out0 = _mm256_add_pd(cmul_avx2(u00_r, u00_i, z0), cmul_avx2(u01_r, u01_i, z1));
            let out1 = _mm256_add_pd(cmul_avx2(u10_r, u10_i, z0), cmul_avx2(u11_r, u11_i, z1));
            _mm256_storeu_pd(p0.add(2 * i), out0);
            _mm256_storeu_pd(p1.add(2 * i), out1);
        }
        i += 2;
    }
    if i < len {
        let a = row0[i];
        let b = row1[i];
        row0[i] = u[0][0] * a + u[0][1] * b;
        row1[i] = u[1][0] * a + u[1][1] * b;
    }
}

#[inline(always)]
fn apply_2x2_rows_scalar(row0: &mut [Complex64], row1: &mut [Complex64], u: [[Complex64; 2]; 2]) {
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    for (a, b) in row0.iter_mut().zip(row1.iter_mut()) {
        let x = *a;
        let y = *b;
        *a = u00 * x + u01 * y;
        *b = u10 * x + u11 * y;
    }
}

/// Apply a 2x2 unitary across two contiguous equal-length amplitude slices.
#[inline(always)]
pub(super) fn apply_2x2_contiguous_rows(
    row0: &mut [Complex64],
    row1: &mut [Complex64],
    u: [[Complex64; 2]; 2],
) {
    debug_assert_eq!(row0.len(), row1.len());
    #[cfg(target_arch = "x86_64")]
    if row0.len() >= 2 && crate::backend::simd::has_avx2_fma() {
        // SAFETY: AVX2 detected, along with FMA; row0 and row1 have equal length and do not alias.
        unsafe {
            apply_2x2_rows_avx2fma(row0, row1, u);
        }
        return;
    }
    apply_2x2_rows_scalar(row0, row1, u);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_2x2_two_rows_pairs_avx2fma(
    row_a: &mut [Complex64],
    row_b: &mut [Complex64],
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    let u00_r = _mm256_set1_pd(u[0][0].re);
    let u00_i = _mm256_set1_pd(u[0][0].im);
    let u01_r = _mm256_set1_pd(u[0][1].re);
    let u01_i = _mm256_set1_pd(u[0][1].im);
    let u10_r = _mm256_set1_pd(u[1][0].re);
    let u10_i = _mm256_set1_pd(u[1][0].im);
    let u11_r = _mm256_set1_pd(u[1][1].re);
    let u11_i = _mm256_set1_pd(u[1][1].im);

    let pa = row_a.as_mut_ptr() as *mut f64;
    let pb = row_b.as_mut_ptr() as *mut f64;

    for &(i0, i1) in pairs {
        let i0 = i0 as usize;
        let i1 = i1 as usize;
        debug_assert!(i0 < row_a.len() && i1 < row_a.len());
        // SAFETY: pair indices are strictly in bounds of row_a and row_b (equal length) and disjoint.
        unsafe {
            let z0 = _mm256_set_m128d(_mm_loadu_pd(pb.add(2 * i0)), _mm_loadu_pd(pa.add(2 * i0)));
            let z1 = _mm256_set_m128d(_mm_loadu_pd(pb.add(2 * i1)), _mm_loadu_pd(pa.add(2 * i1)));
            let out0 = _mm256_add_pd(cmul_avx2(u00_r, u00_i, z0), cmul_avx2(u01_r, u01_i, z1));
            let out1 = _mm256_add_pd(cmul_avx2(u10_r, u10_i, z0), cmul_avx2(u11_r, u11_i, z1));
            _mm_storeu_pd(pa.add(2 * i0), _mm256_castpd256_pd128(out0));
            _mm_storeu_pd(pb.add(2 * i0), _mm256_extractf128_pd::<1>(out0));
            _mm_storeu_pd(pa.add(2 * i1), _mm256_castpd256_pd128(out1));
            _mm_storeu_pd(pb.add(2 * i1), _mm256_extractf128_pd::<1>(out1));
        }
    }
}

/// Apply a 2x2 unitary to paired indices `(i0, i1)` across two rows in lockstep.
#[inline(always)]
pub(super) fn apply_2x2_two_rows_pairs(
    row_a: &mut [Complex64],
    row_b: &mut [Complex64],
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    debug_assert_eq!(row_a.len(), row_b.len());
    #[cfg(target_arch = "x86_64")]
    if !pairs.is_empty() && crate::backend::simd::has_avx2_fma() {
        // SAFETY: AVX2 detected, along with FMA; row_a and row_b have equal length and pair indices are in bounds.
        unsafe {
            apply_2x2_two_rows_pairs_avx2fma(row_a, row_b, pairs, u);
        }
        return;
    }
    apply_2x2_single_row_pairs(row_a, pairs, u);
    apply_2x2_single_row_pairs(row_b, pairs, u);
}

/// Apply a 2x2 unitary to paired indices `(i0, i1)` within a single row.
#[inline(always)]
pub(super) fn apply_2x2_single_row_pairs(
    row: &mut [Complex64],
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    for &(i0, i1) in pairs {
        let i0 = i0 as usize;
        let i1 = i1 as usize;
        let a = row[i0];
        let b = row[i1];
        row[i0] = u00 * a + u01 * b;
        row[i1] = u10 * a + u11 * b;
    }
}

/// Apply a 2x2 unitary to paired columns `(d0, d1)` across two distinct rows `row0` and `row1`.
#[inline(always)]
pub(super) fn apply_2x2_cross_rows_pairs(
    row0: &mut [Complex64],
    row1: &mut [Complex64],
    r_pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    for &(d0, d1) in r_pairs {
        let d0 = d0 as usize;
        let d1 = d1 as usize;
        let a = row0[d0];
        let b = row1[d1];
        row0[d0] = u00 * a + u01 * b;
        row1[d1] = u10 * a + u11 * b;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_slice_avx2fma(slice: &mut [Complex64], factor: Complex64) {
    let len = slice.len();
    let f_r = _mm256_set1_pd(factor.re);
    let f_i = _mm256_set1_pd(factor.im);
    let p = slice.as_mut_ptr() as *mut f64;
    let mut i = 0usize;
    while i + 2 <= len {
        // SAFETY: i + 2 <= len for slice of Complex64 (2 f64 per element).
        unsafe {
            let z = _mm256_loadu_pd(p.add(2 * i));
            let out = cmul_avx2(f_r, f_i, z);
            _mm256_storeu_pd(p.add(2 * i), out);
        }
        i += 2;
    }
    if i < len {
        slice[i] *= factor;
    }
}

/// Scale every amplitude in `slice` by `factor`.
#[inline(always)]
pub(super) fn scale_slice_complex(slice: &mut [Complex64], factor: Complex64) {
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 2 && crate::backend::simd::has_avx2_fma() {
        // SAFETY: AVX2 detected, along with FMA.
        unsafe {
            scale_slice_avx2fma(slice, factor);
        }
        return;
    }
    for amp in slice.iter_mut() {
        *amp *= factor;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mul_slices_avx2fma(dst: &mut [Complex64], phases: &[Complex64], scale: Complex64) {
    let len = dst.len();
    let s_r = _mm256_set1_pd(scale.re);
    let s_i = _mm256_set1_pd(scale.im);
    let pd = dst.as_mut_ptr() as *mut f64;
    let pp = phases.as_ptr() as *const f64;
    let mut i = 0usize;
    while i + 2 <= len {
        // SAFETY: i + 2 <= len for dst and phases of equal length.
        unsafe {
            let z = _mm256_loadu_pd(pd.add(2 * i));
            let ph = _mm256_loadu_pd(pp.add(2 * i));
            let ph_s = cmul_avx2(s_r, s_i, ph);
            let ph_rr = _mm256_movedup_pd(ph_s);
            let ph_ii = _mm256_permute_pd(ph_s, 0b1111);
            let out = cmul_avx2(ph_rr, ph_ii, z);
            _mm256_storeu_pd(pd.add(2 * i), out);
        }
        i += 2;
    }
    if i < len {
        dst[i] *= phases[i] * scale;
    }
}

/// Multiply `dst[i] *= phases[i] * scale` across equal-length slices.
#[inline(always)]
pub(super) fn mul_slices_complex(dst: &mut [Complex64], phases: &[Complex64], scale: Complex64) {
    debug_assert_eq!(dst.len(), phases.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 2 && crate::backend::simd::has_avx2_fma() {
        // SAFETY: AVX2 detected, along with FMA; dst and phases have equal length.
        unsafe {
            mul_slices_avx2fma(dst, phases, scale);
        }
        return;
    }
    for (amp, &ph) in dst.iter_mut().zip(phases.iter()) {
        *amp *= ph * scale;
    }
}

/// Inner product `sum_i row_a[i].conj() * row_b[i]`.
#[inline(always)]
pub(super) fn dot_rows(row_a: &[Complex64], row_b: &[Complex64]) -> Complex64 {
    debug_assert_eq!(row_a.len(), row_b.len());
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for (a, b) in row_a.iter().zip(row_b.iter()) {
        re += a.re * b.re + a.im * b.im;
        im += a.re * b.im - a.im * b.re;
    }
    Complex64::new(re, im)
}

/// Build a 2^k phase lookup table from per-qubit phases `q_phases[0..k]` where
/// `lut[mask] = prod_{b in mask} q_phases[b]`.
#[inline]
pub(super) fn fill_phase_lut(q_phases: &[Complex64], lut: &mut [Complex64]) {
    lut[0] = Complex64::new(1.0, 0.0);
    for (bit, &ph) in q_phases.iter().enumerate() {
        let half = 1usize << bit;
        for i in 0..half {
            lut[half + i] = lut[i] * ph;
        }
    }
}
