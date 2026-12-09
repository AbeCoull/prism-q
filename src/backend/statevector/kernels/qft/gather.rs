//! Gathered high-stage QFT passes, phase tables, and row-oriented SIMD butterfly kernels.

use super::radix2::radix2_butterfly_values;
#[cfg(target_arch = "aarch64")]
use super::radix4::radix4_butterfly_slices_neon;
#[cfg(not(target_arch = "aarch64"))]
use super::radix4::{Radix4Twiddles, radix4_butterfly_quartet_scalar};
use super::*;

/// Smallest QFT the gathered high-stage passes run on, where a whole-register transform
/// on an 8-thread host first leaves [`QFT_GATHER_MIN_STAGES`] stages above its tile.
/// Provisional until swept.
pub(crate) const QFT_GATHER_MIN_QUBITS: usize = 16;

/// Fewest stages above the tile that take the gathered passes. From three, one gathered
/// pass replaces at least two radix-2 or radix-4 passes; at two or fewer both take one.
pub(crate) const QFT_GATHER_MIN_STAGES: usize = 3;

/// Fewest amplitudes per gathered row: four cache lines, so a strided row read is a
/// burst rather than a lone line.
const QFT_GATHER_MIN_ROW: usize = 16;

/// Amplitudes one gathered group holds: half the tile budget, so the buffers of two SMT
/// siblings share one L2.
#[inline(always)]
fn qft_gather_len() -> usize {
    cache::tile_budget_bytes() / 2 / size_of::<Complex64>()
}

/// Most stages one gathered pass runs: 9 on a 256 KiB tile budget.
#[inline(always)]
pub(crate) fn qft_gather_max_bits() -> usize {
    (qft_gather_len() / QFT_GATHER_MIN_ROW).ilog2() as usize
}

/// Unit phases `exp(2 pi i x / 2^total_bits)` for `x < 2^total_bits`, conjugated for
/// `inverse`, as a product of three tables. The low table spans a gathered group, so a
/// phase below that length is one read.
pub(super) struct QftGatherPhases {
    pub(super) low: Box<[Complex64]>,
    mid: Box<[Complex64]>,
    high: Box<[Complex64]>,
    low_bits: usize,
    mid_bits: usize,
}

impl QftGatherPhases {
    fn new(total_bits: usize, inverse: bool) -> Self {
        let low_bits = (qft_gather_len().ilog2() as usize).min(total_bits);
        let rest = total_bits - low_bits;
        let mid_bits = rest.div_ceil(2);
        let scale = std::f64::consts::TAU / (1u64 << total_bits) as f64;
        let table = |bits: usize, shift: usize| -> Box<[Complex64]> {
            (0..1usize << bits)
                .map(|x| {
                    let w = Complex64::from_polar(1.0, (x << shift) as f64 * scale);
                    if inverse { w.conj() } else { w }
                })
                .collect()
        };
        Self {
            low: table(low_bits, 0),
            mid: table(mid_bits, low_bits),
            high: table(rest - mid_bits, low_bits + mid_bits),
            low_bits,
            mid_bits,
        }
    }

    #[inline(always)]
    pub(super) fn phase(&self, x: usize) -> Complex64 {
        let mid = (x >> self.low_bits) & ((1 << self.mid_bits) - 1);
        self.low[x & (self.low.len() - 1)]
            * self.mid[mid]
            * self.high[x >> (self.low_bits + self.mid_bits)]
    }
}

pub(super) fn qft_gather_phases(total_bits: usize, inverse: bool) -> &'static QftGatherPhases {
    const WIDTHS: usize = usize::BITS as usize;
    static FORWARD: [OnceLock<QftGatherPhases>; WIDTHS] = [const { OnceLock::new() }; WIDTHS];
    static INVERSE: [OnceLock<QftGatherPhases>; WIDTHS] = [const { OnceLock::new() }; WIDTHS];
    let slots = if inverse { &INVERSE } else { &FORWARD };
    slots[total_bits].get_or_init(|| QftGatherPhases::new(total_bits, inverse))
}

/// Run the DIF stages above `tile_bits` of every `2^n` chunk as gathered passes of at
/// most [`qft_gather_max_bits`] stages each, split evenly.
pub(super) fn qft_gather_high_stages(
    state: &mut [Complex64],
    n: usize,
    tile_bits: usize,
    inverse: bool,
) {
    let passes = (n - tile_bits).div_ceil(qft_gather_max_bits());
    let mut top = n;
    for left in (1..=passes).rev() {
        let bits = (top - tile_bits).div_ceil(left);
        qft_gather_pass(state, QftGatherPass::new(top - bits, bits, inverse));
        top -= bits;
    }
}

thread_local! {
    static QFT_GATHER_BUF: std::cell::RefCell<Vec<Complex64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn with_qft_gather_buf<R>(len: usize, f: impl FnOnce(&mut [Complex64]) -> R) -> R {
    QFT_GATHER_BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        if buf.len() < len {
            buf.resize(len, Complex64::new(0.0, 0.0));
        }
        f(&mut buf[..len])
    })
}

pub(super) fn qft_gather_pass(state: &mut [Complex64], pass: QftGatherPass) {
    #[cfg(test)]
    crate::backend::statevector::sweeps::tick();
    let groups = state.len() >> (pass.bits + pass.row_len.ilog2() as usize);
    let len = pass.row_len << pass.bits;

    #[cfg(feature = "parallel")]
    if state.len() >= 1usize << kernel_parallel_qubits() {
        let ptr = SendPtr(state.as_mut_ptr());
        (0..groups).into_par_iter().for_each(move |g| {
            with_qft_gather_buf(len, |buf| {
                // SAFETY: a group owns `row_len` offsets of each of its rows, and the
                // groups tile the state, so no two tasks share an amplitude.
                unsafe { pass.run_group(ptr.as_complex_ptr(), g, buf) }
            });
        });
        return;
    }

    let ptr = state.as_mut_ptr();
    with_qft_gather_buf(len, |buf| {
        for g in 0..groups {
            // SAFETY: `ptr` spans the whole state, borrowed mutably for this loop alone.
            unsafe { pass.run_group(ptr, g, buf) }
        }
    });
}

/// One gathered pass of the QFT's DIF network: stages `lo..lo + bits` of every
/// `2^(lo + bits)` chunk, a group of `2^bits` rows at a time.
///
/// A group copies, for `row_len` consecutive offsets `L` below `lo`, the amplitudes at
/// every value of the pass bits into a row each. The stage at local stride `2^u`
/// twiddles position `k 2^lo + L` by `exp(2 pi i (k 2^lo + L) / 2^(lo + u + 1))`, the
/// local DIF twiddle for `k` times a factor in `L` alone. Both inputs of every later
/// butterfly carry the same factor, so the rows run a plain `2^bits`-point DIF on
/// [`qft_compact_twiddles`] and the factors collect into one phase
/// `exp(2 pi i L rev(r) / 2^(lo + bits))` on output row `r`, applied on the way back.
#[derive(Clone, Copy)]
pub(super) struct QftGatherPass {
    lo: usize,
    bits: usize,
    row_len: usize,
    compact: &'static [Complex64],
    phases: &'static QftGatherPhases,
}

impl QftGatherPass {
    pub(super) fn new(lo: usize, bits: usize, inverse: bool) -> Self {
        Self {
            lo,
            bits,
            row_len: (qft_gather_len() >> bits).min(1 << lo),
            compact: qft_compact_twiddles(inverse),
            phases: qft_gather_phases(lo + bits, inverse),
        }
    }

    /// Gather group `g` into `buf`, run its stages, and scatter it back phased.
    ///
    /// # Safety
    ///
    /// `state` must be valid for every amplitude of group `g`, and no other thread may
    /// access them during the call.
    #[inline]
    unsafe fn run_group(&self, state: *mut Complex64, g: usize, buf: &mut [Complex64]) {
        let blocks_log2 = self.lo - self.row_len.ilog2() as usize;
        let col0 = (g & ((1 << blocks_log2) - 1)) * self.row_len;
        let base = ((g >> blocks_log2) << (self.lo + self.bits)) + col0;
        for (r, row) in buf.chunks_exact_mut(self.row_len).enumerate() {
            // SAFETY: same contract as the enclosing unsafe fn.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    state.add(base + (r << self.lo)),
                    row.as_mut_ptr(),
                    self.row_len,
                );
            }
        }
        qft_dif_rows(buf, self.row_len, self.bits, self.compact);
        for (r, row) in buf.chunks_exact(self.row_len).enumerate() {
            let rev = reverse_low_bits(r, self.bits);
            // SAFETY: same contract as the enclosing unsafe fn.
            let out = unsafe {
                std::slice::from_raw_parts_mut(state.add(base + (r << self.lo)), self.row_len)
            };
            qft_scatter_row(
                out,
                row,
                self.phases.phase(col0 * rev),
                &self.phases.low,
                rev,
            );
        }
    }
}

/// Run a `2^bits`-point DIF down the rows of `buf`, every column of `row_len` an
/// independent transform, in the stage order of the in-tile stages.
fn qft_dif_rows(buf: &mut [Complex64], row_len: usize, bits: usize, compact: &[Complex64]) {
    let mut top = bits;
    if bits % 2 == 1 {
        top -= 1;
        let s = 1usize << top;
        for block in buf.chunks_exact_mut(2 * s * row_len) {
            let (a, b) = block.split_at_mut(s * row_len);
            for (k, (ra, rb)) in a
                .chunks_exact_mut(row_len)
                .zip(b.chunks_exact_mut(row_len))
                .enumerate()
            {
                radix2_rows(ra, rb, compact[s + k]);
            }
        }
    }
    while top > 0 {
        let s = 1usize << (top - 2);
        let quarter = s * row_len;
        for block in buf.chunks_exact_mut(4 * quarter) {
            let (a, rest) = block.split_at_mut(quarter);
            let (b, rest) = rest.split_at_mut(quarter);
            let (c, d) = rest.split_at_mut(quarter);
            let rows = a
                .chunks_exact_mut(row_len)
                .zip(b.chunks_exact_mut(row_len))
                .zip(c.chunks_exact_mut(row_len))
                .zip(d.chunks_exact_mut(row_len));
            for (k, (((ra, rb), rc), rd)) in rows.enumerate() {
                radix4_rows(
                    ra,
                    rb,
                    rc,
                    rd,
                    compact[2 * s + k],
                    compact[3 * s + k],
                    compact[s + k],
                );
            }
        }
        top -= 2;
    }
}

/// Radix-2 DIF butterflies between two rows of one even length sharing twiddle `w`.
#[inline(always)]
fn radix2_rows(lo: &mut [Complex64], hi: &mut [Complex64], w: Complex64) {
    debug_assert_eq!(lo.len(), hi.len());
    #[cfg(target_arch = "x86_64")]
    match simd::simd_tier() {
        simd::SimdTier::Avx512 => {
            // SAFETY: AVX-512F detected. The rows share one even length.
            unsafe { radix2_rows_avx512(lo, hi, w) };
            return;
        }
        simd::SimdTier::Avx2Fma => {
            // SAFETY: AVX2 detected. The rows share one even length.
            unsafe { radix2_rows_avx2fma(lo, hi, w) };
            return;
        }
        simd::SimdTier::Fma | simd::SimdTier::Sse2 => {}
    }
    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
        (*a, *b) = radix2_butterfly_values(*a, *b, w);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix2_rows_avx2fma(lo: &mut [Complex64], hi: &mut [Complex64], w: Complex64) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
            _mm256_sub_pd,
        };
        let inv_sqrt2_v = _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
        let (w_rr, w_ii) = (_mm256_set1_pd(w.re), _mm256_set1_pd(w.im));
        let (pl, ph) = (lo.as_mut_ptr() as *mut f64, hi.as_mut_ptr() as *mut f64);
        for off in (0..2 * lo.len()).step_by(4) {
            let a = _mm256_loadu_pd(pl.add(off));
            let b = _mm256_loadu_pd(ph.add(off));
            _mm256_storeu_pd(pl.add(off), _mm256_mul_pd(_mm256_add_pd(a, b), inv_sqrt2_v));
            _mm256_storeu_pd(
                ph.add(off),
                simd::complex_mul_avx2fma(w_rr, w_ii, _mm256_sub_pd(a, b)),
            );
        }
    }
}

/// Four amplitudes per step; a row length that leaves two runs one masked step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix2_rows_avx512(lo: &mut [Complex64], hi: &mut [Complex64], w: Complex64) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use simd::{load_pd, store_pd};
        use std::arch::x86_64::{
            __mmask8, _mm512_add_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_sub_pd,
        };
        let inv_sqrt2_v = _mm512_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
        let (w_rr, w_ii) = (_mm512_set1_pd(w.re), _mm512_set1_pd(w.im));
        let (pl, ph) = (lo.as_mut_ptr() as *mut f64, hi.as_mut_ptr() as *mut f64);
        simd::for_each_quad!(lo.len(), |off, k| {
            let a = load_pd(pl.add(off), k);
            let b = load_pd(ph.add(off), k);
            store_pd(
                pl.add(off),
                k,
                _mm512_mul_pd(_mm512_add_pd(a, b), inv_sqrt2_v),
            );
            store_pd(
                ph.add(off),
                k,
                simd::complex_mul_avx512(w_rr, w_ii, _mm512_sub_pd(a, b)),
            );
        });
    }
}

/// Radix-4 DIF butterflies across four rows of one even length sharing one twiddle
/// triple, in the argument order of [`super::radix4::radix4_butterfly_values`].
#[inline(always)]
fn radix4_rows(
    qa: &mut [Complex64],
    qb: &mut [Complex64],
    qc: &mut [Complex64],
    qd: &mut [Complex64],
    w_outer: Complex64,
    w_outer_s: Complex64,
    w_inner: Complex64,
) {
    let n = qa.len();
    debug_assert!(qb.len() == n && qc.len() == n && qd.len() == n);

    #[cfg(target_arch = "x86_64")]
    match simd::simd_tier() {
        simd::SimdTier::Avx512 => {
            // SAFETY: AVX-512F detected. The four rows share one even length.
            unsafe { radix4_rows_avx512(qa, qb, qc, qd, w_outer, w_outer_s, w_inner) };
            return;
        }
        simd::SimdTier::Avx2Fma => {
            // SAFETY: AVX2 detected. The four rows share one even length.
            unsafe { radix4_rows_avx2fma(qa, qb, qc, qd, w_outer, w_outer_s, w_inner) };
            return;
        }
        simd::SimdTier::Fma | simd::SimdTier::Sse2 => {}
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64. Each call reads and writes the amplitude at
    // offset `j < n` of four disjoint rows of length `n`.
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
                w_outer,
                w_outer_s,
                w_inner,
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
                w_2s_k: w_outer,
                w_2s_kps: w_outer_s,
                w_s_k: w_inner,
            },
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn radix4_rows_avx2fma(
    qa: &mut [Complex64],
    qb: &mut [Complex64],
    qc: &mut [Complex64],
    qd: &mut [Complex64],
    w_outer: Complex64,
    w_outer_s: Complex64,
    w_inner: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
            _mm256_sub_pd,
        };
        let inv_sqrt2_v = _mm256_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
        let (wo_rr, wo_ii) = (_mm256_set1_pd(w_outer.re), _mm256_set1_pd(w_outer.im));
        let (ws_rr, ws_ii) = (_mm256_set1_pd(w_outer_s.re), _mm256_set1_pd(w_outer_s.im));
        let (wi_rr, wi_ii) = (_mm256_set1_pd(w_inner.re), _mm256_set1_pd(w_inner.im));
        let (pa, pb, pc, pd) = (
            qa.as_mut_ptr() as *mut f64,
            qb.as_mut_ptr() as *mut f64,
            qc.as_mut_ptr() as *mut f64,
            qd.as_mut_ptr() as *mut f64,
        );
        for off in (0..2 * qa.len()).step_by(4) {
            let a = _mm256_loadu_pd(pa.add(off));
            let b = _mm256_loadu_pd(pb.add(off));
            let c = _mm256_loadu_pd(pc.add(off));
            let d = _mm256_loadu_pd(pd.add(off));

            let t_ac_sum = _mm256_mul_pd(_mm256_add_pd(a, c), inv_sqrt2_v);
            let t_ac_diff = simd::complex_mul_avx2fma(wo_rr, wo_ii, _mm256_sub_pd(a, c));
            let t_bd_sum = _mm256_mul_pd(_mm256_add_pd(b, d), inv_sqrt2_v);
            let t_bd_diff = simd::complex_mul_avx2fma(ws_rr, ws_ii, _mm256_sub_pd(b, d));

            _mm256_storeu_pd(
                pa.add(off),
                _mm256_mul_pd(_mm256_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
            );
            _mm256_storeu_pd(
                pb.add(off),
                simd::complex_mul_avx2fma(wi_rr, wi_ii, _mm256_sub_pd(t_ac_sum, t_bd_sum)),
            );
            _mm256_storeu_pd(
                pc.add(off),
                _mm256_mul_pd(_mm256_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
            );
            _mm256_storeu_pd(
                pd.add(off),
                simd::complex_mul_avx2fma(wi_rr, wi_ii, _mm256_sub_pd(t_ac_diff, t_bd_diff)),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn radix4_rows_avx512(
    qa: &mut [Complex64],
    qb: &mut [Complex64],
    qc: &mut [Complex64],
    qd: &mut [Complex64],
    w_outer: Complex64,
    w_outer_s: Complex64,
    w_inner: Complex64,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use simd::{load_pd, store_pd};
        use std::arch::x86_64::{
            __mmask8, _mm512_add_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_sub_pd,
        };
        let inv_sqrt2_v = _mm512_set1_pd(std::f64::consts::FRAC_1_SQRT_2);
        let (wo_rr, wo_ii) = (_mm512_set1_pd(w_outer.re), _mm512_set1_pd(w_outer.im));
        let (ws_rr, ws_ii) = (_mm512_set1_pd(w_outer_s.re), _mm512_set1_pd(w_outer_s.im));
        let (wi_rr, wi_ii) = (_mm512_set1_pd(w_inner.re), _mm512_set1_pd(w_inner.im));
        let (pa, pb, pc, pd) = (
            qa.as_mut_ptr() as *mut f64,
            qb.as_mut_ptr() as *mut f64,
            qc.as_mut_ptr() as *mut f64,
            qd.as_mut_ptr() as *mut f64,
        );
        simd::for_each_quad!(qa.len(), |off, k| {
            let a = load_pd(pa.add(off), k);
            let b = load_pd(pb.add(off), k);
            let c = load_pd(pc.add(off), k);
            let d = load_pd(pd.add(off), k);

            let t_ac_sum = _mm512_mul_pd(_mm512_add_pd(a, c), inv_sqrt2_v);
            let t_ac_diff = simd::complex_mul_avx512(wo_rr, wo_ii, _mm512_sub_pd(a, c));
            let t_bd_sum = _mm512_mul_pd(_mm512_add_pd(b, d), inv_sqrt2_v);
            let t_bd_diff = simd::complex_mul_avx512(ws_rr, ws_ii, _mm512_sub_pd(b, d));

            store_pd(
                pa.add(off),
                k,
                _mm512_mul_pd(_mm512_add_pd(t_ac_sum, t_bd_sum), inv_sqrt2_v),
            );
            store_pd(
                pb.add(off),
                k,
                simd::complex_mul_avx512(wi_rr, wi_ii, _mm512_sub_pd(t_ac_sum, t_bd_sum)),
            );
            store_pd(
                pc.add(off),
                k,
                _mm512_mul_pd(_mm512_add_pd(t_ac_diff, t_bd_diff), inv_sqrt2_v),
            );
            store_pd(
                pd.add(off),
                k,
                simd::complex_mul_avx512(wi_rr, wi_ii, _mm512_sub_pd(t_ac_diff, t_bd_diff)),
            );
        });
    }
}

/// Write `row` into `out` with amplitude `j` times `anchor * low[j * step]`.
#[inline(always)]
fn qft_scatter_row(
    out: &mut [Complex64],
    row: &[Complex64],
    anchor: Complex64,
    low: &[Complex64],
    step: usize,
) {
    debug_assert_eq!(out.len(), row.len());
    #[cfg(target_arch = "x86_64")]
    match simd::simd_tier() {
        simd::SimdTier::Avx512 => {
            // SAFETY: AVX-512F detected. `out` and `row` share one even length.
            unsafe { qft_scatter_row_avx512(out, row, anchor, low, step) };
            return;
        }
        simd::SimdTier::Avx2Fma => {
            // SAFETY: AVX2 detected. `out` and `row` share one even length.
            unsafe { qft_scatter_row_avx2fma(out, row, anchor, low, step) };
            return;
        }
        simd::SimdTier::Fma | simd::SimdTier::Sse2 => {}
    }
    for (j, (o, &a)) in out.iter_mut().zip(row).enumerate() {
        *o = a * (anchor * low[j * step]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn qft_scatter_row_avx2fma(
    out: &mut [Complex64],
    row: &[Complex64],
    anchor: Complex64,
    low: &[Complex64],
    step: usize,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use std::arch::x86_64::{
            _mm256_loadu_pd, _mm256_movedup_pd, _mm256_permute_pd, _mm256_set_pd, _mm256_set1_pd,
            _mm256_storeu_pd,
        };
        let (a_rr, a_ii) = (_mm256_set1_pd(anchor.re), _mm256_set1_pd(anchor.im));
        let (src, dst) = (row.as_ptr() as *const f64, out.as_mut_ptr() as *mut f64);
        let mut x = 0;
        for off in (0..2 * row.len()).step_by(4) {
            let (p0, p1) = (low[x], low[x + step]);
            let w =
                simd::complex_mul_avx2fma(a_rr, a_ii, _mm256_set_pd(p1.im, p1.re, p0.im, p0.re));
            let v = _mm256_loadu_pd(src.add(off));
            _mm256_storeu_pd(
                dst.add(off),
                simd::complex_mul_avx2fma(_mm256_movedup_pd(w), _mm256_permute_pd(w, 0b1111), v),
            );
            x += 2 * step;
        }
    }
}

/// Four amplitudes per step. A two-amplitude tail reads only the two phases it needs
/// and stores under a lane mask.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn qft_scatter_row_avx512(
    out: &mut [Complex64],
    row: &[Complex64],
    anchor: Complex64,
    low: &[Complex64],
    step: usize,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        use simd::{load_pd, store_pd};
        use std::arch::x86_64::{
            __mmask8, _mm512_movedup_pd, _mm512_permute_pd, _mm512_set_pd, _mm512_set1_pd,
        };
        let (a_rr, a_ii) = (_mm512_set1_pd(anchor.re), _mm512_set1_pd(anchor.im));
        let (src, dst) = (row.as_ptr() as *const f64, out.as_mut_ptr() as *mut f64);
        let zero = Complex64::new(0.0, 0.0);
        simd::for_each_quad!(row.len(), |off, k| {
            let x = off / 2 * step;
            let (p0, p1) = (low[x], low[x + step]);
            let (p2, p3) = if k == 0xFF {
                (low[x + 2 * step], low[x + 3 * step])
            } else {
                (zero, zero)
            };
            let w = simd::complex_mul_avx512(
                a_rr,
                a_ii,
                _mm512_set_pd(p3.im, p3.re, p2.im, p2.re, p1.im, p1.re, p0.im, p0.re),
            );
            let v = load_pd(src.add(off), k);
            store_pd(
                dst.add(off),
                k,
                simd::complex_mul_avx512(_mm512_movedup_pd(w), _mm512_permute_pd::<0xFF>(w), v),
            );
        });
    }
}
