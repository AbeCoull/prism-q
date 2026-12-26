//! Row-major complex and real matrix products for the MPS, MPO, and tensor network
//! backends: faer at or above the work thresholds, scalar loops below them.

use num_complex::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
#[cfg(feature = "parallel")]
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// `m * k * n` at or above which a product multiplies through faer rather than
/// the scalar loops: a 64-cubed complex product, which one pass of an MPS environment
/// step clears at bond 64 and not at 32. Routing every tensor network contraction to
/// faer instead costs 23% on `tn/scalar_depth_20q/4`, where the operands are too small
/// to cover its packing.
#[cfg(feature = "parallel")]
pub(crate) const MIN_FAER_GEMM_WORK: usize = 1 << 18;

/// Minimum product work (`m * k * n` for complex, quartered for real)
/// before a faer kernel dispatches across Rayon workers instead of running
/// sequentially on the calling thread.
#[cfg(feature = "parallel")]
pub(crate) const MIN_FAER_PAR_WORK: usize = 1 << 20;

/// Parallelism policy for faer dense kernels (GEMM, SVD, QR, Gram EVD).
///
/// Small problems stay sequential to avoid thread wakeups, nested Rayon regions
/// stay sequential via [`crate::backend::serial_kernels`], and parallel calls
/// cap worker count to the host's performance core class so hybrid CPUs do not
/// stall at barriers on efficiency cores even when `RAYON_NUM_THREADS` is set.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn faer_par(work: usize) -> faer::Par {
    if work < MIN_FAER_PAR_WORK || crate::backend::serial_kernels() {
        return faer::Par::Seq;
    }
    let avail = rayon::current_num_threads();
    if avail <= 1 {
        return faer::Par::Seq;
    }
    let cap = crate::backend::hybrid::performance_cores()
        .map_or(8, |p| p.count)
        .min(avail);
    if cap <= 1 {
        faer::Par::Seq
    } else {
        faer::Par::rayon(cap)
    }
}

/// `out = xᵀ · y` over row-major `x` (`r` by `m`), `y` (`r` by `n`) and
/// `out` (`m` by `n`), with `y` conjugated when `CONJ_Y`.
pub(crate) fn gemm_tn<const CONJ_Y: bool>(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    r: usize,
    m: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (r * m, r * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if r == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if r * m * n >= MIN_FAER_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        let out = MatMut::from_column_major_slice_mut(out, n, m);
        let y = MatRef::from_column_major_slice(y, n, r);
        let x = MatRef::from_column_major_slice(x, m, r).transpose();
        let par = faer_par(r * m * n);
        if CONJ_Y {
            matmul(out, Accum::Replace, y.conjugate(), x, ONE, par);
        } else {
            matmul(out, Accum::Replace, y, x, ONE, par);
        }
        return;
    }
    out.fill(ZERO);
    for (x_row, y_row) in x.chunks_exact(m).zip(y.chunks_exact(n)) {
        for (&xv, out_row) in x_row.iter().zip(out.chunks_exact_mut(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * if CONJ_Y { yv.conj() } else { yv };
            }
        }
    }
}

/// `out = x · y` over row-major `x` (`m` by `k`), `y` (`k` by `n`) and `out`
/// (`m` by `n`).
pub(crate) fn gemm_nn(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_GEMM_WORK {
        faer_gemm_nn(out, x, y, m, k, n);
        return;
    }
    out.fill(ZERO);
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (&xv, y_row) in x_row.iter().zip(y.chunks_exact(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * yv;
            }
        }
    }
}

/// [`gemm_nn`] through faer at any size, overwriting `out`.
///
/// A row-major array is its own transpose read column-major, so `out = x · y` is
/// issued as `outᵀ = yᵀ · xᵀ` over the same buffers with no repacking.
#[cfg(feature = "parallel")]
pub(crate) fn faer_gemm_nn(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef};
    matmul(
        MatMut::from_column_major_slice_mut(out, n, m),
        Accum::Replace,
        MatRef::from_column_major_slice(y, n, k),
        MatRef::from_column_major_slice(x, k, m),
        ONE,
        faer_par(m * k * n),
    );
}

/// `out = x · yᴴ` over row-major `x` (`m` by `k`), `y` (`n` by `k`) and `out`
/// (`m` by `n`).
pub(crate) fn gemm_nh(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, n * k, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, k, n).adjoint(),
            MatRef::from_column_major_slice(x, k, m),
            ONE,
            faer_par(m * k * n),
        );
        return;
    }
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (o, y_row) in out_row.iter_mut().zip(y.chunks_exact(k)) {
            *o = x_row
                .iter()
                .zip(y_row)
                .fold(ZERO, |acc, (&xv, &yv)| acc + xv * yv.conj());
        }
    }
}

/// Sequential faer threshold (`m * k * n`) for `Par::Seq` products inside an outer
/// Rayon loop or medium tensor contractions, where thread dispatch overhead is absent.
#[cfg(feature = "parallel")]
pub(crate) const MIN_FAER_SEQ_GEMM_WORK: usize = 1 << 12;

/// [`gemm_nn_seq`] through faer (`Par::Seq`) at any size, overwriting `out`.
#[cfg(feature = "parallel")]
pub(crate) fn faer_gemm_nn_seq(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef, Par};
    matmul(
        MatMut::from_column_major_slice_mut(out, n, m),
        Accum::Replace,
        MatRef::from_column_major_slice(y, n, k),
        MatRef::from_column_major_slice(x, k, m),
        ONE,
        Par::Seq,
    );
}

/// `out = x · y` on the calling thread (`Par::Seq`) over row-major `x` (`m` by `k`),
/// `y` (`k` by `n`), and `out` (`m` by `n`).
pub(crate) fn gemm_nn_seq(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_SEQ_GEMM_WORK {
        faer_gemm_nn_seq(out, x, y, m, k, n);
        return;
    }
    out.fill(ZERO);
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (&xv, y_row) in x_row.iter().zip(y.chunks_exact(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * yv;
            }
        }
    }
}

/// `out = xᵀ · y` on the calling thread (`Par::Seq`) over row-major `x` (`r` by `m`),
/// `y` (`r` by `n`), and `out` (`m` by `n`), with `y` conjugated when `CONJ_Y`.
pub(crate) fn gemm_tn_seq<const CONJ_Y: bool>(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    r: usize,
    m: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (r * m, r * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if r == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if r * m * n >= MIN_FAER_SEQ_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        let out = MatMut::from_column_major_slice_mut(out, n, m);
        let y = MatRef::from_column_major_slice(y, n, r);
        let x = MatRef::from_column_major_slice(x, m, r).transpose();
        if CONJ_Y {
            matmul(out, Accum::Replace, y.conjugate(), x, ONE, Par::Seq);
        } else {
            matmul(out, Accum::Replace, y, x, ONE, Par::Seq);
        }
        return;
    }
    out.fill(ZERO);
    for (x_row, y_row) in x.chunks_exact(m).zip(y.chunks_exact(n)) {
        for (&xv, out_row) in x_row.iter().zip(out.chunks_exact_mut(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * if CONJ_Y { yv.conj() } else { yv };
            }
        }
    }
}

/// `out = x · yᴴ` on the calling thread (`Par::Seq`) over row-major `x` (`m` by `k`),
/// `y` (`n` by `k`), and `out` (`m` by `n`).
pub(crate) fn gemm_nh_seq(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, n * k, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_SEQ_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, k, n).adjoint(),
            MatRef::from_column_major_slice(x, k, m),
            ONE,
            Par::Seq,
        );
        return;
    }
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (o, y_row) in out_row.iter_mut().zip(y.chunks_exact(k)) {
            *o = x_row
                .iter()
                .zip(y_row)
                .fold(ZERO, |acc, (&xv, &yv)| acc + xv * yv.conj());
        }
    }
}

/// `out = uᴴ · y` on the calling thread (`Par::Seq`) for column-major `u` (`k` by `m`),
/// row-major `y` (`k` by `n`), and row-major `out` (`m` by `n`).
pub(crate) fn gemm_col_adj_row_seq(
    out: &mut [Complex64],
    u_col: &[Complex64],
    y_row: &[Complex64],
    k: usize,
    m: usize,
    n: usize,
) {
    debug_assert_eq!((u_col.len(), y_row.len(), out.len()), (k * m, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if k * m * n >= MIN_FAER_SEQ_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y_row, n, k),
            MatRef::from_column_major_slice(u_col, k, m).conjugate(),
            ONE,
            Par::Seq,
        );
        return;
    }
    out.fill(ZERO);
    for (out_row, u_slice) in out.chunks_exact_mut(n).zip(u_col.chunks_exact(k)) {
        for (&u_val, y_slice) in u_slice.iter().zip(y_row.chunks_exact(n)) {
            let uc = u_val.conj();
            for (o, &yv) in out_row.iter_mut().zip(y_slice) {
                *o += uc * yv;
            }
        }
    }
}

#[cfg(feature = "parallel")]
const MIN_FAER_REAL_GEMM_WORK: usize = 1 << 17;

/// Sequential faer threshold (`m * k * n`) for `Par::Seq` real products inside an outer
/// Rayon loop, where thread dispatch overhead is absent.
#[cfg(feature = "parallel")]
const MIN_FAER_SEQ_REAL_GEMM_WORK: usize = 1 << 13;

/// `out = x * y` on the calling thread (`Par::Seq`) over row-major real `x` (`m` by `k`),
/// `y` (`k` by `n`), and `out` (`m` by `n`).
pub(crate) fn gemm_nn_f64_seq(out: &mut [f64], x: &[f64], y: &[f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_SEQ_REAL_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, n, k),
            MatRef::from_column_major_slice(x, k, m),
            1.0,
            Par::Seq,
        );
        return;
    }
    out.fill(0.0);
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (&xv, y_row) in x_row.iter().zip(y.chunks_exact(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * yv;
            }
        }
    }
}

/// `out = x * y^T` on the calling thread (`Par::Seq`) over row-major real `x` (`m` by `k`),
/// `y` (`n` by `k`), and `out` (`m` by `n`).
pub(crate) fn gemm_nt_f64_seq(out: &mut [f64], x: &[f64], y: &[f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, n * k, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_SEQ_REAL_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, k, n).transpose(),
            MatRef::from_column_major_slice(x, k, m),
            1.0,
            Par::Seq,
        );
        return;
    }
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (o, y_row) in out_row.iter_mut().zip(y.chunks_exact(k)) {
            *o = x_row.iter().zip(y_row).map(|(&xv, &yv)| xv * yv).sum();
        }
    }
}

/// `out = x * y` over row-major real `x` (`m` by `k`), `y` (`k` by `n`), and
/// `out` (`m` by `n`).
pub(crate) fn gemm_nn_f64(out: &mut [f64], x: &[f64], y: &[f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_REAL_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, n, k),
            MatRef::from_column_major_slice(x, k, m),
            1.0,
            faer_par((m * k * n) >> 2),
        );
        return;
    }
    out.fill(0.0);
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (&xv, y_row) in x_row.iter().zip(y.chunks_exact(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * yv;
            }
        }
    }
}

/// `out = x * y^T` over row-major real `x` (`m` by `k`), `y` (`n` by `k`), and
/// `out` (`m` by `n`).
pub(crate) fn gemm_nt_f64(out: &mut [f64], x: &[f64], y: &[f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, n * k, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_REAL_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, k, n).transpose(),
            MatRef::from_column_major_slice(x, k, m),
            1.0,
            faer_par((m * k * n) >> 2),
        );
        return;
    }
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (o, y_row) in out_row.iter_mut().zip(y.chunks_exact(k)) {
            *o = x_row.iter().zip(y_row).map(|(&xv, &yv)| xv * yv).sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn random_vec(rng: &mut ChaCha8Rng, len: usize) -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    }

    #[test]
    fn gemm_zero_dimensions_do_not_panic_and_zero_fill_empty_inner() {
        let sentinel = Complex64::new(9.0, -3.0);

        let mut empty = [];
        let z12 = [ZERO; 12];
        gemm_nn(&mut empty, &[], &z12, 0, 3, 4);
        gemm_nn(&mut empty, &z12, &[], 3, 4, 0);
        gemm_nh(&mut empty, &[], &z12, 0, 3, 4);
        gemm_nh(&mut empty, &z12, &[], 3, 4, 0);
        gemm_tn::<false>(&mut empty, &[], &z12, 3, 0, 4);
        gemm_tn::<true>(&mut empty, &z12, &[], 3, 4, 0);
        gemm_tn_seq::<false>(&mut empty, &[], &z12, 3, 0, 4);
        gemm_tn_seq::<true>(&mut empty, &z12, &[], 3, 4, 0);

        let mut empty_f64 = [];
        let z12_f64 = [0.0; 12];
        gemm_nt_f64_seq(&mut empty_f64, &[], &z12_f64, 0, 3, 4);
        gemm_nt_f64_seq(&mut empty_f64, &z12_f64, &[], 3, 4, 0);

        let mut out_nn = vec![sentinel; 6];
        gemm_nn(&mut out_nn, &[], &[], 2, 0, 3);
        assert!(out_nn.iter().all(|&z| z == ZERO));

        let mut out_nh = vec![sentinel; 6];
        gemm_nh(&mut out_nh, &[], &[], 2, 0, 3);
        assert!(out_nh.iter().all(|&z| z == ZERO));

        let mut out_tn = vec![sentinel; 6];
        gemm_tn::<false>(&mut out_tn, &[], &[], 0, 2, 3);
        assert!(out_tn.iter().all(|&z| z == ZERO));
        let mut out_tn_conj = vec![sentinel; 6];
        gemm_tn::<true>(&mut out_tn_conj, &[], &[], 0, 2, 3);
        assert!(out_tn_conj.iter().all(|&z| z == ZERO));

        let mut out_tn_seq = vec![sentinel; 6];
        gemm_tn_seq::<false>(&mut out_tn_seq, &[], &[], 0, 2, 3);
        assert!(out_tn_seq.iter().all(|&z| z == ZERO));
        let mut out_tn_seq_conj = vec![sentinel; 6];
        gemm_tn_seq::<true>(&mut out_tn_seq_conj, &[], &[], 0, 2, 3);
        assert!(out_tn_seq_conj.iter().all(|&z| z == ZERO));

        let mut out_nt_f64_seq = vec![7.5; 6];
        gemm_nt_f64_seq(&mut out_nt_f64_seq, &[], &[], 2, 0, 3);
        assert!(out_nt_f64_seq.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn gemm_nn_and_gemm_nh_match_reference_across_threshold() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for &(m, k, n) in &[(7, 5, 11), (32, 32, 32), (64, 64, 64), (70, 65, 60)] {
            let x = random_vec(&mut rng, m * k);
            let y_nn = random_vec(&mut rng, k * n);
            let mut out_nn = vec![Complex64::new(1.0, 1.0); m * n];
            gemm_nn(&mut out_nn, &x, &y_nn, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let mut ref_val = ZERO;
                    for p in 0..k {
                        ref_val += x[i * k + p] * y_nn[p * n + j];
                    }
                    assert!(
                        (out_nn[i * n + j] - ref_val).norm() < 1e-12,
                        "gemm_nn ({m},{k},{n})[{i},{j}]"
                    );
                }
            }

            let y_nh = random_vec(&mut rng, n * k);
            let mut out_nh = vec![Complex64::new(1.0, 1.0); m * n];
            gemm_nh(&mut out_nh, &x, &y_nh, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let mut ref_val = ZERO;
                    for p in 0..k {
                        ref_val += x[i * k + p] * y_nh[j * k + p].conj();
                    }
                    assert!(
                        (out_nh[i * n + j] - ref_val).norm() < 1e-12,
                        "gemm_nh ({m},{k},{n})[{i},{j}]"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_f64_matches_reference_across_threshold() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for &(m, k, n) in &[(7, 5, 11), (32, 32, 32), (64, 64, 64)] {
            let x: Vec<f64> = (0..m * k).map(|_| rng.random::<f64>() - 0.5).collect();
            let y_nn: Vec<f64> = (0..k * n).map(|_| rng.random::<f64>() - 0.5).collect();
            let mut out_nn = vec![1.0; m * n];
            gemm_nn_f64(&mut out_nn, &x, &y_nn, m, k, n);
            let mut out_nn_seq = vec![1.0; m * n];
            gemm_nn_f64_seq(&mut out_nn_seq, &x, &y_nn, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let ref_val: f64 = (0..k).map(|p| x[i * k + p] * y_nn[p * n + j]).sum();
                    assert!(
                        (out_nn[i * n + j] - ref_val).abs() < 1e-12,
                        "gemm_nn_f64 ({m},{k},{n})[{i},{j}]"
                    );
                    assert!(
                        (out_nn_seq[i * n + j] - ref_val).abs() < 1e-12,
                        "gemm_nn_f64_seq ({m},{k},{n})[{i},{j}]"
                    );
                }
            }

            let y_nt: Vec<f64> = (0..n * k).map(|_| rng.random::<f64>() - 0.5).collect();
            let mut out_nt = vec![1.0; m * n];
            gemm_nt_f64(&mut out_nt, &x, &y_nt, m, k, n);
            let mut out_nt_seq = vec![1.0; m * n];
            gemm_nt_f64_seq(&mut out_nt_seq, &x, &y_nt, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let ref_val: f64 = (0..k).map(|p| x[i * k + p] * y_nt[j * k + p]).sum();
                    assert!(
                        (out_nt[i * n + j] - ref_val).abs() < 1e-12,
                        "gemm_nt_f64 ({m},{k},{n})[{i},{j}]"
                    );
                    assert!(
                        (out_nt_seq[i * n + j] - ref_val).abs() < 1e-12,
                        "gemm_nt_f64_seq ({m},{k},{n})[{i},{j}]"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_seq_variants_match_reference_across_threshold() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let sentinel = Complex64::new(3.5, -2.25);
        for &(m, k, n) in &[(5, 7, 6), (20, 24, 18), (32, 32, 32)] {
            let x = random_vec(&mut rng, m * k);
            let y = random_vec(&mut rng, k * n);
            let mut out = vec![sentinel; m * n];
            gemm_nn_seq(&mut out, &x, &y, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let ref_val: Complex64 = (0..k).map(|p| x[i * k + p] * y[p * n + j]).sum();
                    assert!((out[i * n + j] - ref_val).norm() < 1e-12);
                }
            }

            let y_nh = random_vec(&mut rng, n * k);
            let mut out_nh = vec![sentinel; m * n];
            gemm_nh_seq(&mut out_nh, &x, &y_nh, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let ref_val: Complex64 =
                        (0..k).map(|p| x[i * k + p] * y_nh[j * k + p].conj()).sum();
                    assert!((out_nh[i * n + j] - ref_val).norm() < 1e-12);
                }
            }

            let u_col = random_vec(&mut rng, k * m);
            let mut out_ca = vec![sentinel; m * n];
            gemm_col_adj_row_seq(&mut out_ca, &u_col, &y, k, m, n);
            for i in 0..m {
                for j in 0..n {
                    let ref_val: Complex64 =
                        (0..k).map(|p| u_col[i * k + p].conj() * y[p * n + j]).sum();
                    assert!((out_ca[i * n + j] - ref_val).norm() < 1e-12);
                }
            }

            let x_tn = random_vec(&mut rng, k * m);
            let mut out_tn = vec![sentinel; m * n];
            gemm_tn_seq::<false>(&mut out_tn, &x_tn, &y, k, m, n);
            let mut out_tn_conj = vec![sentinel; m * n];
            gemm_tn_seq::<true>(&mut out_tn_conj, &x_tn, &y, k, m, n);
            for i in 0..m {
                for j in 0..n {
                    let ref_nc: Complex64 = (0..k).map(|p| x_tn[p * m + i] * y[p * n + j]).sum();
                    let ref_c: Complex64 =
                        (0..k).map(|p| x_tn[p * m + i] * y[p * n + j].conj()).sum();
                    assert!((out_tn[i * n + j] - ref_nc).norm() < 1e-12);
                    assert!((out_tn_conj[i * n + j] - ref_c).norm() < 1e-12);
                }
            }
        }
    }
}
