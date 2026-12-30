//! AVX2 kernel for a 4x4 in the shape the statevector wire gauge leaves: `[1][0]` and `[2][0]`
//! zero, `[0][0]`, `[3][0]` and `[1][1]` real.

use num_complex::Complex64;
use std::arch::x86_64::*;

use super::gate2q::{Mat4x4Broadcast256, for_each_2q_base};

pub(super) fn is_gauged(m: &[[Complex64; 4]; 4]) -> bool {
    let zero = |z: Complex64| z.re == 0.0 && z.im == 0.0;
    zero(m[1][0]) && zero(m[2][0]) && m[0][0].im == 0.0 && m[3][0].im == 0.0 && m[1][1].im == 0.0
}

/// The four output rows for inputs `s`, 25 multiplies against 32 for a dense 4x4.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn rows(s: [__m256d; 4], m: &Mat4x4Broadcast256) -> [__m256d; 4] {
    let [s0, s1, s2, s3] = s;
    let f1 = _mm256_shuffle_pd(s1, s1, 0b0101);
    let f2 = _mm256_shuffle_pd(s2, s2, 0b0101);
    let f3 = _mm256_shuffle_pd(s3, s3, 0b0101);
    macro_rules! re {
        ($r:expr, $first:expr) => {
            _mm256_fmadd_pd(
                m.rr[$r * 4 + 3],
                s3,
                _mm256_fmadd_pd(m.rr[$r * 4 + 2], s2, $first),
            )
        };
    }
    macro_rules! im {
        ($r:expr) => {
            _mm256_fmadd_pd(
                m.ii[$r * 4 + 3],
                f3,
                _mm256_fmadd_pd(m.ii[$r * 4 + 2], f2, _mm256_mul_pd(m.ii[$r * 4 + 1], f1)),
            )
        };
    }
    let r0 = _mm256_fmadd_pd(m.rr[1], s1, _mm256_mul_pd(m.rr[0], s0));
    let r3 = _mm256_fmadd_pd(m.rr[13], s1, _mm256_mul_pd(m.rr[12], s0));
    let i1 = _mm256_fmadd_pd(m.ii[7], f3, _mm256_mul_pd(m.ii[6], f2));
    [
        _mm256_addsub_pd(re!(0, r0), im!(0)),
        _mm256_addsub_pd(re!(1, _mm256_mul_pd(m.rr[5], s1)), i1),
        _mm256_addsub_pd(re!(2, _mm256_mul_pd(m.rr[9], s1)), im!(2)),
        _mm256_addsub_pd(re!(3, r3), im!(3)),
    ]
}

/// Two groups for `lo == 0`, transposed in and out as the dense kernel does.
///
/// # Safety
/// `lo` and `hi` must each address eight `f64` no other thread touches.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_lo0<const Q0_IS_LO: bool>(lo: *mut f64, hi: *mut f64, m: &Mat4x4Broadcast256) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        let (al, bl) = (_mm256_loadu_pd(lo), _mm256_loadu_pd(lo.add(4)));
        let (ah, bh) = (_mm256_loadu_pd(hi), _mm256_loadu_pd(hi.add(4)));
        let p00 = _mm256_permute2f128_pd(al, bl, 0x20);
        let p10 = _mm256_permute2f128_pd(al, bl, 0x31);
        let p01 = _mm256_permute2f128_pd(ah, bh, 0x20);
        let p11 = _mm256_permute2f128_pd(ah, bh, 0x31);
        let s = if Q0_IS_LO {
            [p00, p01, p10, p11]
        } else {
            [p00, p10, p01, p11]
        };
        let o = rows(s, m);
        let (o10, o01) = if Q0_IS_LO { (o[2], o[1]) } else { (o[1], o[2]) };
        _mm256_storeu_pd(lo, _mm256_permute2f128_pd(o[0], o10, 0x20));
        _mm256_storeu_pd(lo.add(4), _mm256_permute2f128_pd(o[0], o10, 0x31));
        _mm256_storeu_pd(hi, _mm256_permute2f128_pd(o01, o[3], 0x20));
        _mm256_storeu_pd(hi.add(4), _mm256_permute2f128_pd(o01, o[3], 0x31));
    }
}

/// Sweep `n_iter >= 2` groups.
///
/// # Safety
/// `state` must cover every group the masks address, with no other thread touching them.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn apply_gauged_loop_avx2(
    state: *mut f64,
    n_iter: usize,
    lo: usize,
    hi: usize,
    mask0: usize,
    mask1: usize,
    m: &Mat4x4Broadcast256,
) {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        if lo > 0 {
            for_each_2q_base(n_iter, lo, hi, 2, |base| {
                let p = [base, base + mask1, base + mask0, base + mask0 + mask1]
                    .map(|i| state.add(i * 2));
                let out = rows(p.map(|p| _mm256_loadu_pd(p)), m);
                for (p, v) in p.into_iter().zip(out) {
                    _mm256_storeu_pd(p, v);
                }
            });
            return;
        }
        let q0_is_lo = mask0 < mask1;
        if hi == 1 {
            for k in (0..n_iter).step_by(2) {
                // Both groups are contiguous, so their halves interleave: swap the middle
                // pairs in and out of the split layout `pair_lo0` reads.
                let p = state.add(k * 8);
                let (x, y) = (_mm256_loadu_pd(p.add(4)), _mm256_loadu_pd(p.add(8)));
                _mm256_storeu_pd(p.add(4), y);
                _mm256_storeu_pd(p.add(8), x);
                if q0_is_lo {
                    pair_lo0::<true>(p, p.add(8), m);
                } else {
                    pair_lo0::<false>(p, p.add(8), m);
                }
                let (x, y) = (_mm256_loadu_pd(p.add(4)), _mm256_loadu_pd(p.add(8)));
                _mm256_storeu_pd(p.add(4), y);
                _mm256_storeu_pd(p.add(8), x);
            }
            return;
        }
        let hi_off = mask0.max(mask1) * 2;
        let b_len = 1usize << (hi - 1);
        for c in 0..n_iter / b_len {
            for b in (0..b_len).step_by(2) {
                let p = state.add(((c << (hi + 1)) + (b << 1)) * 2);
                if q0_is_lo {
                    pair_lo0::<true>(p, p.add(hi_off), m);
                } else {
                    pair_lo0::<false>(p, p.add(hi_off), m);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{PreparedGate2q, gauged_2q_enabled};
    use super::*;

    fn matrix() -> [[Complex64; 4]; 4] {
        let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, z) in row.iter_mut().enumerate() {
                let k = (4 * r + c) as f64;
                *z = Complex64::new((0.7 * k + 0.2).sin(), (1.3 * k + 0.5).cos());
            }
        }
        m[1][0] = Complex64::new(0.0, 0.0);
        m[2][0] = Complex64::new(0.0, 0.0);
        m[0][0].im = 0.0;
        m[3][0].im = 0.0;
        m[1][1].im = 0.0;
        m
    }

    fn state(n: usize) -> Vec<Complex64> {
        (0..1usize << n)
            .map(|i| Complex64::new((0.37 * i as f64).sin(), (0.91 * i as f64).cos()))
            .collect()
    }

    fn reference(n: usize, q0: usize, q1: usize) -> Vec<Complex64> {
        let (m, input) = (matrix(), state(n));
        let mut out = input.clone();
        for (i, z) in out.iter_mut().enumerate() {
            let row = 2 * (i >> q0 & 1) + (i >> q1 & 1);
            let base = i & !(1 << q0) & !(1 << q1);
            *z = (0..4)
                .map(|c| m[row][c] * input[base | (c >> 1) << q0 | (c & 1) << q1])
                .sum();
        }
        out
    }

    fn assert_close(got: &[Complex64], want: &[Complex64], what: &str) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).norm() < 1e-13, "{what}, amplitude {i}: {g} != {w}");
        }
    }

    #[test]
    fn gauged_kernel_matches_the_matrix_on_every_pair() {
        if !gauged_2q_enabled() {
            return;
        }
        assert!(is_gauged(&matrix()));
        let prepared = PreparedGate2q::new(&matrix());
        for n in 2..=7 {
            for q0 in 0..n {
                for q1 in (0..n).filter(|&q| q != q0) {
                    let want = reference(n, q0, q1);
                    let mut got = state(n);
                    prepared.apply_tiled(&mut got, n, q0, q1);
                    assert_close(&got, &want, &format!("tiled n={n} q0={q0} q1={q1}"));
                    #[cfg(feature = "parallel")]
                    for run in (0..=n - 2).map(|b| 1usize << b) {
                        let mut got = state(n);
                        for first in (0..1usize << (n - 2)).step_by(run) {
                            // SAFETY: the runs tile the group order of a state this
                            // thread owns.
                            unsafe {
                                prepared.apply_groups_ptr(
                                    got.as_mut_ptr() as *mut f64,
                                    first,
                                    run,
                                    q0,
                                    q1,
                                );
                            }
                        }
                        assert_close(&got, &want, &format!("run={run} n={n} q0={q0} q1={q1}"));
                    }
                }
            }
        }
    }
}
