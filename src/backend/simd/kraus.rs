//! The dense two-qubit Kraus sweep for the density matrix, as a 16x16 block superoperator.

#[cfg(target_arch = "x86_64")]
use num_complex::Complex64;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Precomputed 16x16 block superoperator for the dense two-qubit Kraus sweep,
/// in 256-bit broadcast form.
///
/// Row `r` is stored as eight register pairs covering its 16 coefficients, two
/// consecutive `j` slots per register: `rr[r][k]` holds
/// `[re(s[r][2k]); 2, re(s[r][2k + 1]); 2]` and `ii[r][k]` the imaginary
/// parts. Callers hoist [`PreparedKraus2q::is_real`] outside the sweep loop so
/// purely real superoperators skip the imaginary FMAs and permute/addsub steps.
#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
pub(crate) struct PreparedKraus2q {
    rr: [[__m256d; 8]; 16],
    ii: [[__m256d; 8]; 16],
    raw: [[Complex64; 16]; 16],
    is_real: bool,
}

#[cfg(target_arch = "x86_64")]
impl PreparedKraus2q {
    #[inline(always)]
    pub(crate) fn is_real(&self) -> bool {
        self.is_real
    }

    /// # Safety
    ///
    /// Requires AVX, implied by a detected AVX2 feature.
    #[inline]
    #[target_feature(enable = "avx")]
    pub(crate) unsafe fn new(s: &[[Complex64; 16]; 16]) -> Self {
        let is_real = s.iter().all(|row| row.iter().all(|e| e.im == 0.0));
        let mut rr = [[_mm256_setzero_pd(); 8]; 16];
        let mut ii = [[_mm256_setzero_pd(); 8]; 16];
        for (r, row) in s.iter().enumerate() {
            for k in 0..8 {
                let (a, b) = (row[2 * k], row[2 * k + 1]);
                rr[r][k] = _mm256_setr_pd(a.re, a.re, b.re, b.re);
                if !is_real {
                    ii[r][k] = _mm256_setr_pd(a.im, a.im, b.im, b.im);
                }
            }
        }
        Self {
            rr,
            ii,
            raw: *s,
            is_real,
        }
    }

    /// Apply the superoperator to the 16-amplitude block at `base | flats[j]`,
    /// reading all 16 slots before the first store.
    ///
    /// # Safety
    ///
    /// AVX2 and FMA must be detected, every `base | flats[j]` must be in
    /// bounds for `state` viewed as interleaved `Complex64`, and no other
    /// thread may access those 16 slots.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn apply_block_ptr<const REAL: bool>(
        &self,
        state: *mut f64,
        base: usize,
        flats: &[usize; 16],
    ) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let mut v = [_mm256_setzero_pd(); 8];
            for (k, pair) in v.iter_mut().enumerate() {
                let lo = _mm_loadu_pd(state.add((base | flats[2 * k]) * 2));
                let hi = _mm_loadu_pd(state.add((base | flats[2 * k + 1]) * 2));
                *pair = _mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1);
            }
            if REAL {
                for (r, &out) in flats.iter().enumerate() {
                    let rr = &self.rr[r];
                    let mut acc = _mm256_mul_pd(rr[0], v[0]);
                    for k in 1..8 {
                        acc = _mm256_fmadd_pd(rr[k], v[k], acc);
                    }
                    let sum =
                        _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
                    _mm_storeu_pd(state.add((base | out) * 2), sum);
                }
            } else {
                for (r, &out) in flats.iter().enumerate() {
                    let rr = &self.rr[r];
                    let ii = &self.ii[r];
                    let mut accx = _mm256_mul_pd(rr[0], v[0]);
                    let mut accy = _mm256_mul_pd(ii[0], v[0]);
                    for k in 1..8 {
                        accx = _mm256_fmadd_pd(rr[k], v[k], accx);
                        accy = _mm256_fmadd_pd(ii[k], v[k], accy);
                    }
                    let acc = _mm256_addsub_pd(accx, _mm256_shuffle_pd(accy, accy, 0b0101));
                    let sum =
                        _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
                    _mm_storeu_pd(state.add((base | out) * 2), sum);
                }
            }
        }
    }

    /// Apply the superoperator to two contiguous blocks (`base` and `base + 1`)
    /// when `min(q0, q1) >= 1`, loading and storing one 256-bit pair per slot
    /// with no gather shuffles or horizontal reductions.
    ///
    /// # Safety
    ///
    /// AVX2 and FMA must be detected, every `(base | flats[j]) + {0, 1}` must
    /// be in bounds for `state` viewed as interleaved `Complex64`, and no other
    /// thread may access those 32 slots.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn apply_block_pair_ptr<const REAL: bool>(
        &self,
        state: *mut f64,
        base: usize,
        flats: &[usize; 16],
    ) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let mut v = [_mm256_setzero_pd(); 16];
            for (slot, &off) in v.iter_mut().zip(flats.iter()) {
                *slot = _mm256_loadu_pd(state.add((base | off) * 2));
            }
            if REAL {
                for (row, &out) in self.raw.iter().zip(flats.iter()) {
                    let mut acc = _mm256_mul_pd(_mm256_broadcast_sd(&row[0].re), v[0]);
                    for j in 1..16 {
                        acc = _mm256_fmadd_pd(_mm256_broadcast_sd(&row[j].re), v[j], acc);
                    }
                    _mm256_storeu_pd(state.add((base | out) * 2), acc);
                }
            } else {
                for (row, &out) in self.raw.iter().zip(flats.iter()) {
                    let mut accx = _mm256_mul_pd(_mm256_broadcast_sd(&row[0].re), v[0]);
                    let mut accy = _mm256_mul_pd(_mm256_broadcast_sd(&row[0].im), v[0]);
                    for j in 1..16 {
                        accx = _mm256_fmadd_pd(_mm256_broadcast_sd(&row[j].re), v[j], accx);
                        accy = _mm256_fmadd_pd(_mm256_broadcast_sd(&row[j].im), v[j], accy);
                    }
                    let res = _mm256_addsub_pd(accx, _mm256_permute_pd(accy, 0b0101));
                    _mm256_storeu_pd(state.add((base | out) * 2), res);
                }
            }
        }
    }

    /// Apply the superoperator to four contiguous blocks (`base..base + 4`)
    /// when `min(q0, q1) >= 2`, streaming one 64-byte cache line per slot and
    /// reusing each broadcast superoperator coefficient across both halves.
    ///
    /// # Safety
    ///
    /// AVX2 and FMA must be detected, every `(base | flats[j]) + 0..4` must
    /// be in bounds for `state` viewed as interleaved `Complex64`, and no other
    /// thread may access those 64 slots.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn apply_block_quad_ptr<const REAL: bool>(
        &self,
        state: *mut f64,
        base: usize,
        flats: &[usize; 16],
    ) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let mut v0 = [_mm256_setzero_pd(); 16];
            let mut v1 = [_mm256_setzero_pd(); 16];
            for j in 0..16 {
                let p = state.add((base | flats[j]) * 2);
                v0[j] = _mm256_loadu_pd(p);
                v1[j] = _mm256_loadu_pd(p.add(4));
            }
            if REAL {
                for (row, &out) in self.raw.iter().zip(flats.iter()) {
                    let sr0 = _mm256_broadcast_sd(&row[0].re);
                    let mut acc0 = _mm256_mul_pd(sr0, v0[0]);
                    let mut acc1 = _mm256_mul_pd(sr0, v1[0]);
                    for j in 1..16 {
                        let sr = _mm256_broadcast_sd(&row[j].re);
                        acc0 = _mm256_fmadd_pd(sr, v0[j], acc0);
                        acc1 = _mm256_fmadd_pd(sr, v1[j], acc1);
                    }
                    let dst = state.add((base | out) * 2);
                    _mm256_storeu_pd(dst, acc0);
                    _mm256_storeu_pd(dst.add(4), acc1);
                }
            } else {
                for (row, &out) in self.raw.iter().zip(flats.iter()) {
                    let sr0 = _mm256_broadcast_sd(&row[0].re);
                    let si0 = _mm256_broadcast_sd(&row[0].im);
                    let mut accx0 = _mm256_mul_pd(sr0, v0[0]);
                    let mut accy0 = _mm256_mul_pd(si0, v0[0]);
                    let mut accx1 = _mm256_mul_pd(sr0, v1[0]);
                    let mut accy1 = _mm256_mul_pd(si0, v1[0]);
                    for j in 1..16 {
                        let sr = _mm256_broadcast_sd(&row[j].re);
                        let si = _mm256_broadcast_sd(&row[j].im);
                        accx0 = _mm256_fmadd_pd(sr, v0[j], accx0);
                        accy0 = _mm256_fmadd_pd(si, v0[j], accy0);
                        accx1 = _mm256_fmadd_pd(sr, v1[j], accx1);
                        accy1 = _mm256_fmadd_pd(si, v1[j], accy1);
                    }
                    let res0 = _mm256_addsub_pd(accx0, _mm256_permute_pd(accy0, 0b0101));
                    let res1 = _mm256_addsub_pd(accx1, _mm256_permute_pd(accy1, 0b0101));
                    let dst = state.add((base | out) * 2);
                    _mm256_storeu_pd(dst, res0);
                    _mm256_storeu_pd(dst.add(4), res1);
                }
            }
        }
    }

    /// AVX-512 variant of [`Self::apply_block_quad_ptr`], four complex
    /// amplitudes in one 512-bit register per slot.
    ///
    /// # Safety
    ///
    /// AVX-512F must be detected; the slot contract is that of
    /// [`Self::apply_block_quad_ptr`].
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn apply_block_quad_ptr_avx512<const REAL: bool>(
        &self,
        state: *mut f64,
        base: usize,
        flats: &[usize; 16],
    ) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let mut v = [_mm512_setzero_pd(); 16];
            for (slot, &off) in v.iter_mut().zip(flats.iter()) {
                *slot = _mm512_loadu_pd(state.add((base | off) * 2));
            }
            if REAL {
                for (row, &out) in self.raw.iter().zip(flats.iter()) {
                    let mut acc = _mm512_mul_pd(_mm512_set1_pd(row[0].re), v[0]);
                    for j in 1..16 {
                        acc = _mm512_fmadd_pd(_mm512_set1_pd(row[j].re), v[j], acc);
                    }
                    _mm512_storeu_pd(state.add((base | out) * 2), acc);
                }
            } else {
                let one = _mm512_set1_pd(1.0);
                for (row, &out) in self.raw.iter().zip(flats.iter()) {
                    let mut accx = _mm512_mul_pd(_mm512_set1_pd(row[0].re), v[0]);
                    let mut accy = _mm512_mul_pd(_mm512_set1_pd(row[0].im), v[0]);
                    for j in 1..16 {
                        accx = _mm512_fmadd_pd(_mm512_set1_pd(row[j].re), v[j], accx);
                        accy = _mm512_fmadd_pd(_mm512_set1_pd(row[j].im), v[j], accy);
                    }
                    let res = _mm512_fmaddsub_pd(one, accx, _mm512_permute_pd::<0b0101_0101>(accy));
                    _mm512_storeu_pd(state.add((base | out) * 2), res);
                }
            }
        }
    }

    /// [`Self::apply_block_ptr`] four complex terms per FMA. Register pairs
    /// `rr[r][2m..2m + 2]` lie side by side, so one 512-bit load of them covers
    /// coefficients `4m..4m + 4` against slots `4m..4m + 4` gathered into one register.
    ///
    /// # Safety
    ///
    /// AVX-512F must be detected; the slot contract is that of
    /// [`Self::apply_block_ptr`].
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn apply_block_ptr_avx512<const REAL: bool>(
        &self,
        state: *mut f64,
        base: usize,
        flats: &[usize; 16],
    ) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let slot = |j: usize| state.add((base | flats[j]) * 2);
            let mut v = [_mm512_setzero_pd(); 4];
            for (m, quad) in v.iter_mut().enumerate() {
                let lo = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(slot(4 * m))),
                    _mm_loadu_pd(slot(4 * m + 1)),
                    1,
                );
                let hi = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(slot(4 * m + 2))),
                    _mm_loadu_pd(slot(4 * m + 3)),
                    1,
                );
                *quad = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(lo), hi);
            }
            if REAL {
                for (r, &out) in flats.iter().enumerate() {
                    let rr = self.rr[r].as_ptr() as *const f64;
                    let mut acc = _mm512_mul_pd(_mm512_loadu_pd(rr), v[0]);
                    for (m, quad) in v.iter().enumerate().skip(1) {
                        acc = _mm512_fmadd_pd(_mm512_loadu_pd(rr.add(8 * m)), *quad, acc);
                    }
                    let half = _mm256_add_pd(
                        _mm512_castpd512_pd256(acc),
                        _mm512_extractf64x4_pd::<1>(acc),
                    );
                    let sum =
                        _mm_add_pd(_mm256_castpd256_pd128(half), _mm256_extractf128_pd(half, 1));
                    _mm_storeu_pd(state.add((base | out) * 2), sum);
                }
                return;
            }
            let one = _mm512_set1_pd(1.0);
            for (r, &out) in flats.iter().enumerate() {
                let rr = self.rr[r].as_ptr() as *const f64;
                let ii = self.ii[r].as_ptr() as *const f64;
                let mut accx = _mm512_mul_pd(_mm512_loadu_pd(rr), v[0]);
                let mut accy = _mm512_mul_pd(_mm512_loadu_pd(ii), v[0]);
                for (m, quad) in v.iter().enumerate().skip(1) {
                    accx = _mm512_fmadd_pd(_mm512_loadu_pd(rr.add(8 * m)), *quad, accx);
                    accy = _mm512_fmadd_pd(_mm512_loadu_pd(ii.add(8 * m)), *quad, accy);
                }
                let acc = _mm512_fmaddsub_pd(one, accx, _mm512_permute_pd::<0b0101_0101>(accy));
                let half = _mm256_add_pd(
                    _mm512_castpd512_pd256(acc),
                    _mm512_extractf64x4_pd::<1>(acc),
                );
                let sum = _mm_add_pd(_mm256_castpd256_pd128(half), _mm256_extractf128_pd(half, 1));
                _mm_storeu_pd(state.add((base | out) * 2), sum);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
// SAFETY: PreparedKraus2q contains immutable SIMD broadcast data and no raw pointers.
unsafe impl Send for PreparedKraus2q {}
#[cfg(target_arch = "x86_64")]
// SAFETY: PreparedKraus2q contains immutable SIMD broadcast data and no raw pointers.
unsafe impl Sync for PreparedKraus2q {}
