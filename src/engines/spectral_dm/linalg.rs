//! Sector packing, Gram products, matrix multiplications, and Hermitian eigensolvers for
//! [`super::SpectralDmState`].

use num_complex::Complex64;

use crate::backend::statevector::StatevectorBackend;
use crate::error::{PrismError, Result};

use super::{CompressionKind, ONE, RecordedCompression, ZERO, ensure_complex_scratch};

/// Pack `r` ket vectors into column-major `(2^(n-1) x 2r)` buffer `dst`:
/// columns `0..r` carry `x_q = 0` and columns `r..2r` carry `x_q = 1`.
pub(super) fn pack_1q_sectors(
    kets: &[StatevectorBackend],
    n: usize,
    q: usize,
    dst: &mut Vec<Complex64>,
) -> Result<()> {
    let r = kets.len();
    let half = 1usize << (n - 1);
    let step = 1usize << q;
    let block = step << 1;
    let total = half * 2 * r;
    ensure_complex_scratch(dst, total, "pack_1q_sectors")?;
    let slice = &mut dst[..total];

    let ket_slices: Vec<&[Complex64]> = kets.iter().map(StatevectorBackend::state_vector).collect();
    let pack_col = |col_idx: usize, out_col: &mut [Complex64]| {
        let is_hi = col_idx >= r;
        let a = if is_hi { col_idx - r } else { col_idx };
        let src = ket_slices[a];
        let shift = if is_hi { step } else { 0 };
        let mut off = 0;
        for blk in src.chunks_exact(block) {
            out_col[off..off + step].copy_from_slice(&blk[shift..shift + step]);
            off += step;
        }
    };

    #[cfg(feature = "parallel")]
    if total >= (1 << 14) {
        use rayon::prelude::*;
        slice
            .par_chunks_exact_mut(half)
            .enumerate()
            .for_each(|(col_idx, out_col)| pack_col(col_idx, out_col));
        return Ok(());
    }

    for (col_idx, out_col) in slice.chunks_exact_mut(half).enumerate() {
        pack_col(col_idx, out_col);
    }
    Ok(())
}

/// Unpack column-major `(2^(n-1) x 2r)` buffer `src` back into `kets`.
pub(super) fn unpack_1q_sectors(
    src: &[Complex64],
    n: usize,
    q: usize,
    kets: &mut [StatevectorBackend],
) {
    let r = kets.len();
    let half = 1usize << (n - 1);
    let step = 1usize << q;
    let block = step << 1;

    let unpack_ket = |j: usize, ket: &mut StatevectorBackend| {
        let lo_src = &src[j * half..(j + 1) * half];
        let hi_src = &src[(r + j) * half..(r + j + 1) * half];
        let mut off = 0;
        for blk in ket.state.chunks_exact_mut(block) {
            blk[0..step].copy_from_slice(&lo_src[off..off + step]);
            blk[step..block].copy_from_slice(&hi_src[off..off + step]);
            off += step;
        }
    };

    #[cfg(feature = "parallel")]
    if r > 1 && (1usize << n) * r >= (1 << 14) {
        use rayon::prelude::*;
        kets.par_iter_mut()
            .enumerate()
            .for_each(|(j, ket)| unpack_ket(j, ket));
        return;
    }

    for (j, ket) in kets.iter_mut().enumerate() {
        unpack_ket(j, ket);
    }
}

/// Sector offset for two-qubit index `(q0, q1)` in `t = (bit(q0) << 1) | bit(q1)` order.
#[inline(always)]
pub(super) fn two_qubit_sector_base(q0: usize, q1: usize, sector: usize) -> usize {
    let b0 = (sector >> 1) & 1;
    let b1 = sector & 1;
    (b0 << q0) | (b1 << q1)
}

/// Pack `r` ket vectors into column-major `(2^(n-2) x 4r)` buffer `dst`:
/// sector `s in 0..4` occupies columns `s*r .. (s+1)*r` with `s = (bit(q0) << 1) | bit(q1)`.
pub(super) fn pack_2q_sectors(
    kets: &[StatevectorBackend],
    n: usize,
    q0: usize,
    q1: usize,
    dst: &mut Vec<Complex64>,
) -> Result<()> {
    let r = kets.len();
    let quarter = 1usize << (n - 2);
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;
    let total = quarter * 4 * r;
    ensure_complex_scratch(dst, total, "pack_2q_sectors")?;
    let slice = &mut dst[..total];

    let ket_slices: Vec<&[Complex64]> = kets.iter().map(StatevectorBackend::state_vector).collect();
    let pack_col = |col_idx: usize, out_col: &mut [Complex64]| {
        let sector = col_idx / r;
        let a = col_idx % r;
        let src = ket_slices[a];
        let sector_off = two_qubit_sector_base(q0, q1, sector);
        let mut off = 0;
        let mut h_base = 0;
        let dim = 1usize << n;
        while h_base < dim {
            let mut m_base = h_base;
            let m_end = h_base + hi_step;
            while m_base < m_end {
                let start = m_base + sector_off;
                out_col[off..off + lo_step].copy_from_slice(&src[start..start + lo_step]);
                off += lo_step;
                m_base += lo_block;
            }
            h_base += hi_block;
        }
    };

    #[cfg(feature = "parallel")]
    if total >= (1 << 14) {
        use rayon::prelude::*;
        slice
            .par_chunks_exact_mut(quarter)
            .enumerate()
            .for_each(|(col_idx, out_col)| pack_col(col_idx, out_col));
        return Ok(());
    }

    for (col_idx, out_col) in slice.chunks_exact_mut(quarter).enumerate() {
        pack_col(col_idx, out_col);
    }
    Ok(())
}

/// Unpack column-major `(2^(n-2) x 4r)` buffer `src` back into `kets`.
pub(super) fn unpack_2q_sectors(
    src: &[Complex64],
    n: usize,
    q0: usize,
    q1: usize,
    kets: &mut [StatevectorBackend],
) {
    let r = kets.len();
    let quarter = 1usize << (n - 2);
    let lo = q0.min(q1);
    let hi = q0.max(q1);
    let lo_step = 1usize << lo;
    let lo_block = lo_step << 1;
    let hi_step = 1usize << hi;
    let hi_block = hi_step << 1;
    let dim = 1usize << n;
    let offsets = [
        two_qubit_sector_base(q0, q1, 0),
        two_qubit_sector_base(q0, q1, 1),
        two_qubit_sector_base(q0, q1, 2),
        two_qubit_sector_base(q0, q1, 3),
    ];

    let unpack_ket = |j: usize, ket: &mut StatevectorBackend| {
        let s0 = &src[j * quarter..(j + 1) * quarter];
        let s1 = &src[(r + j) * quarter..(r + j + 1) * quarter];
        let s2 = &src[(2 * r + j) * quarter..(2 * r + j + 1) * quarter];
        let s3 = &src[(3 * r + j) * quarter..(3 * r + j + 1) * quarter];
        let secs = [s0, s1, s2, s3];
        let mut off = 0;
        let mut h_base = 0;
        while h_base < dim {
            let mut m_base = h_base;
            let m_end = h_base + hi_step;
            while m_base < m_end {
                for (sec_idx, &sec_off) in offsets.iter().enumerate() {
                    let start = m_base + sec_off;
                    ket.state[start..start + lo_step]
                        .copy_from_slice(&secs[sec_idx][off..off + lo_step]);
                }
                off += lo_step;
                m_base += lo_block;
            }
            h_base += hi_block;
        }
    };

    #[cfg(feature = "parallel")]
    if r > 1 && dim * r >= (1 << 14) {
        use rayon::prelude::*;
        kets.par_iter_mut()
            .enumerate()
            .for_each(|(j, ket)| unpack_ket(j, ket));
        return;
    }

    for (j, ket) in kets.iter_mut().enumerate() {
        unpack_ket(j, ket);
    }
}

/// Column-major Gram product `out = a^H * a` where `a` is `rows x cols` and `out` is `cols x cols`.
pub(super) fn gram_hermitian_into(
    a: &[Complex64],
    rows: usize,
    cols: usize,
    out: &mut Vec<Complex64>,
) -> Result<()> {
    let total = cols * cols;
    ensure_complex_scratch(out, total, "gram_hermitian")?;
    let dst = &mut out[..total];

    #[cfg(feature = "parallel")]
    {
        let ops = rows.saturating_mul(cols).saturating_mul(cols);
        if ops >= (1 << 14) {
            use faer::linalg::matmul::matmul;
            use faer::{Accum, MatMut, MatRef, Par};
            let a_ref = MatRef::from_column_major_slice(a, rows, cols);
            let out_mut = MatMut::from_column_major_slice_mut(dst, cols, cols);
            let par = if ops < (1 << 18) {
                Par::Seq
            } else {
                Par::rayon(0)
            };
            matmul(out_mut, Accum::Replace, a_ref.adjoint(), a_ref, ONE, par);
            return Ok(());
        }
    }

    for c in 0..cols {
        let col_c = &a[c * rows..(c + 1) * rows];
        for r in 0..=c {
            let col_r = &a[r * rows..(r + 1) * rows];
            let mut sum = ZERO;
            for (&vr, &vc) in col_r.iter().zip(col_c.iter()) {
                sum += vr.conj() * vc;
            }
            dst[c * cols + r] = sum;
            if r != c {
                dst[r * cols + c] = sum.conj();
            }
        }
    }
    Ok(())
}

/// Column-major matrix product `out = a * b` where `a` is `m x k` and `b` is `k x n`.
pub(super) fn colmajor_matmul(
    a: &[Complex64],
    b: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
    conj_transpose_b: bool,
    out: &mut Vec<Complex64>,
) -> Result<()> {
    let total = m * n;
    ensure_complex_scratch(out, total, "colmajor_matmul")?;
    let dst = &mut out[..total];

    #[cfg(feature = "parallel")]
    {
        let ops = m.saturating_mul(k).saturating_mul(n);
        if ops >= (1 << 14) {
            use faer::linalg::matmul::matmul;
            use faer::{Accum, MatMut, MatRef, Par};
            let a_ref = MatRef::from_column_major_slice(a, m, k);
            let dst_mut = MatMut::from_column_major_slice_mut(dst, m, n);
            let par = if ops < (1 << 18) {
                Par::Seq
            } else {
                Par::rayon(0)
            };
            if conj_transpose_b {
                let b_ref = MatRef::from_column_major_slice(b, n, k);
                matmul(dst_mut, Accum::Replace, a_ref, b_ref.adjoint(), ONE, par);
            } else {
                let b_ref = MatRef::from_column_major_slice(b, k, n);
                matmul(dst_mut, Accum::Replace, a_ref, b_ref, ONE, par);
            }
            return Ok(());
        }
    }

    dst.fill(ZERO);
    for col in 0..n {
        let out_col = &mut dst[col * m..(col + 1) * m];
        for inner in 0..k {
            let factor = if conj_transpose_b {
                b[inner * n + col].conj()
            } else {
                b[col * k + inner]
            };
            if factor == ZERO {
                continue;
            }
            let a_col = &a[inner * m..(inner + 1) * m];
            for (d, &av) in out_col.iter_mut().zip(a_col.iter()) {
                *d += av * factor;
            }
        }
    }
    Ok(())
}

/// Cyclic Hermitian Jacobi eigensolver (`A <- J^H A J`, `V <- V J`) preserving signed
/// eigenvalues and full eigenvector unitarity without squaring `A`.
#[cfg(any(not(feature = "parallel"), test))]
pub(super) fn hermitian_jacobi_evd_descending(
    matrix: &[Complex64],
    dim: usize,
) -> Result<(Vec<f64>, Vec<Complex64>)> {
    if dim == 1 {
        let ev = matrix[0].re;
        if !ev.is_finite() {
            return Err(PrismError::InvalidParameter {
                message: "Hermitian eigendecomposition received an invalid entry".into(),
            });
        }
        return Ok((vec![ev], vec![ONE]));
    }
    let mut a = vec![ZERO; dim * dim];
    let mut diag_scale = 0.0f64;
    for col in 0..dim {
        for row in 0..=col {
            let v1 = matrix[col * dim + row];
            let v2 = matrix[row * dim + col];
            if !v1.re.is_finite() || !v1.im.is_finite() || !v2.re.is_finite() || !v2.im.is_finite()
            {
                return Err(PrismError::InvalidParameter {
                    message: "Hermitian eigendecomposition received an invalid entry".into(),
                });
            }
            if row == col {
                let d = Complex64::new(v1.re, 0.0);
                a[col * dim + col] = d;
                diag_scale = diag_scale.max(d.re.abs());
            } else {
                let avg = (v1 + v2.conj()) * 0.5;
                a[col * dim + row] = avg;
                a[row * dim + col] = avg.conj();
            }
        }
    }
    let mut v = vec![ZERO; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = ONE;
    }

    let max_sweeps = 100usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for col in 0..dim {
            diag_scale = diag_scale.max(a[col * dim + col].re.abs());
            for row in 0..col {
                max_off = max_off.max(a[col * dim + row].norm());
            }
        }
        let tol = 1e-15 * diag_scale.max(1e-30);
        if max_off <= tol {
            break;
        }
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[q * dim + p];
                let mag = apq.norm();
                if mag <= tol {
                    continue;
                }
                let app = a[p * dim + p].re;
                let aqq = a[q * dim + q].re;
                let tau = (aqq - app) / (2.0 * mag);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let u = apq / mag;
                let su = u * s;
                let su_conj = u.conj() * s;

                a[p * dim + p] = Complex64::new(app - t * mag, 0.0);
                a[q * dim + q] = Complex64::new(aqq + t * mag, 0.0);
                a[q * dim + p] = ZERO;
                a[p * dim + q] = ZERO;

                for k in 0..dim {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[p * dim + k];
                    let akq = a[q * dim + k];
                    let new_kp = akp * c - akq * su_conj;
                    let new_kq = akp * su + akq * c;
                    a[p * dim + k] = new_kp;
                    a[k * dim + p] = new_kp.conj();
                    a[q * dim + k] = new_kq;
                    a[k * dim + q] = new_kq.conj();
                }

                for k in 0..dim {
                    let vkp = v[p * dim + k];
                    let vkq = v[q * dim + k];
                    v[p * dim + k] = vkp * c - vkq * su_conj;
                    v[q * dim + k] = vkp * su + vkq * c;
                }
            }
        }
    }

    let mut order: Vec<(usize, f64)> = (0..dim).map(|i| (i, a[i * dim + i].re)).collect();
    order.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
    let mut vals = Vec::with_capacity(dim);
    let mut vecs = vec![ZERO; dim * dim];
    for (dst_col, &(src_col, ev)) in order.iter().enumerate() {
        vals.push(ev);
        let src = &v[src_col * dim..(src_col + 1) * dim];
        let dst = &mut vecs[dst_col * dim..(dst_col + 1) * dim];
        dst.copy_from_slice(src);
    }
    Ok((vals, vecs))
}

/// Eigenvalues descending and corresponding column-major orthonormal eigenvectors of a
/// Hermitian `dim x dim` column-major matrix, written into `vals` (`dim`) and `vecs` (`dim^2`).
pub(super) fn hermitian_evd_descending_into(
    matrix: &[Complex64],
    dim: usize,
    vals: &mut Vec<f64>,
    vecs: &mut Vec<Complex64>,
    order: &mut Vec<(usize, f64)>,
) -> Result<()> {
    if dim == 1 {
        let ev = matrix[0].re;
        if !ev.is_finite() {
            return Err(PrismError::InvalidParameter {
                message: "Hermitian eigendecomposition received an invalid entry".into(),
            });
        }
        vals.clear();
        vals.push(ev);
        ensure_complex_scratch(vecs, 1, "hermitian_evd")?;
        vecs[0] = ONE;
        return Ok(());
    }
    #[cfg(feature = "parallel")]
    {
        use faer::{MatRef, Side};
        let m_ref = MatRef::from_column_major_slice(matrix, dim, dim);
        let evd =
            m_ref
                .self_adjoint_eigen(Side::Lower)
                .map_err(|_| PrismError::InvalidParameter {
                    message: "Hermitian eigendecomposition failed to converge".into(),
                })?;
        let s = evd.S().column_vector();
        let u = evd.U();
        order.clear();
        order.extend((0..dim).map(|i| (i, s[i].re)));
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        vals.clear();
        vals.reserve(dim);
        ensure_complex_scratch(vecs, dim * dim, "hermitian_evd")?;
        let vecs_dst = &mut vecs[..dim * dim];
        for (dst_col, &(src_col, ev)) in order.iter().enumerate() {
            vals.push(ev);
            for row in 0..dim {
                let v = u[(row, src_col)];
                vecs_dst[dst_col * dim + row] = Complex64::new(v.re, v.im);
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = order;
        let (v_out, u_out) = hermitian_jacobi_evd_descending(matrix, dim)?;
        *vals = v_out;
        *vecs = u_out;
        Ok(())
    }
}

/// Record a single-Kraus operator (`D = 2` for 1q, `D = 4` for 2q) on the reverse-mode
/// compression tape without eigendecomposition.
pub(super) fn push_single_kraus_tape<const D: usize>(
    tape: &mut Option<&mut Vec<RecordedCompression>>,
    kind: CompressionKind,
    r: usize,
    op: &[[Complex64; D]; D],
) {
    let Some(log) = tape.as_mut() else {
        return;
    };
    let rows_c = D * r;
    let mut c_mat = vec![ZERO; rows_c * rows_c];
    for (out_s, row) in op.iter().enumerate() {
        for (in_s, &v) in row.iter().enumerate() {
            if v == ZERO {
                continue;
            }
            for a in 0..r {
                c_mat[(out_s * r + a) * rows_c + (in_s * r + a)] = v;
            }
        }
    }
    log.push(RecordedCompression {
        kind,
        r_in: r,
        r_out: r,
        c_mat,
    });
}

/// Build the `(m*r) x (m*r)` column-major Hermitian Kraus Gram matrix `g` from the
/// `(2r) x (2r)` sector Gram matrix `a_mat` and `m` single-qubit Kraus operators.
pub(super) fn build_1q_kraus_gram(
    a_mat: &[Complex64],
    r: usize,
    kraus: &[[[Complex64; 2]; 2]],
    g: &mut [Complex64],
) {
    let m = kraus.len();
    let mr = m * r;
    let cols_s = 2 * r;
    for c in 0..m {
        for d in c..m {
            let kc = &kraus[c];
            let kd = &kraus[d];
            let mut mcd = [[ZERO; 2]; 2];
            for u in 0..2 {
                for v in 0..2 {
                    mcd[u][v] = kc[0][u].conj() * kd[0][v] + kc[1][u].conj() * kd[1][v];
                }
            }
            for a in 0..r {
                let b_start = if c == d { a } else { 0 };
                for b in b_start..r {
                    let a00 = a_mat[b * cols_s + a];
                    let a01 = a_mat[(r + b) * cols_s + a];
                    let a10 = a_mat[b * cols_s + (r + a)];
                    let a11 = a_mat[(r + b) * cols_s + (r + a)];
                    let val = mcd[0][0] * a00 + mcd[0][1] * a01 + mcd[1][0] * a10 + mcd[1][1] * a11;
                    let i = c * r + a;
                    let j = d * r + b;
                    if i == j {
                        g[j * mr + i] = Complex64::new(val.re, 0.0);
                    } else {
                        g[j * mr + i] = val;
                        g[i * mr + j] = val.conj();
                    }
                }
            }
        }
    }
}

/// Build the `(2r) x (2r_new)` column-major 1q Kraus recombination matrix `c_mat` from
/// the retained eigenvectors `evecs` of the `(m*r) x (m*r)` Kraus Gram matrix.
pub(super) fn build_1q_kraus_recomb(
    evecs: &[Complex64],
    r: usize,
    r_new: usize,
    kraus: &[[[Complex64; 2]; 2]],
    c_mat: &mut [Complex64],
) {
    let mr = kraus.len() * r;
    let rows_c = 2 * r;
    for a in 0..r {
        for j in 0..r_new {
            let mut s00 = ZERO;
            let mut s01 = ZERO;
            let mut s10 = ZERO;
            let mut s11 = ZERO;
            for (c, kc) in kraus.iter().enumerate() {
                let w = evecs[j * mr + (c * r + a)];
                s00 += w * kc[0][0];
                s01 += w * kc[0][1];
                s10 += w * kc[1][0];
                s11 += w * kc[1][1];
            }
            c_mat[j * rows_c + a] = s00;
            c_mat[j * rows_c + (r + a)] = s01;
            c_mat[(r_new + j) * rows_c + a] = s10;
            c_mat[(r_new + j) * rows_c + (r + a)] = s11;
        }
    }
}

/// Build the `(m*r) x (m*r)` column-major Hermitian Kraus Gram matrix `g` from the
/// `(4r) x (4r)` sector Gram matrix `a_mat` and `m` two-qubit Kraus operators.
pub(super) fn build_2q_kraus_gram(
    a_mat: &[Complex64],
    r: usize,
    kraus: &[[[Complex64; 4]; 4]],
    g: &mut [Complex64],
) {
    let m = kraus.len();
    let mr = m * r;
    let cols_s = 4 * r;
    for c in 0..m {
        for d in c..m {
            let kc = &kraus[c];
            let kd = &kraus[d];
            let mut mcd = [[ZERO; 4]; 4];
            for u in 0..4 {
                for v in 0..4 {
                    let mut acc = ZERO;
                    for w in 0..4 {
                        acc += kc[w][u].conj() * kd[w][v];
                    }
                    mcd[u][v] = acc;
                }
            }
            for a in 0..r {
                let b_start = if c == d { a } else { 0 };
                for b in b_start..r {
                    let mut val = ZERO;
                    for (u, mcd_row) in mcd.iter().enumerate() {
                        let row_a = u * r + a;
                        for (v, &coeff) in mcd_row.iter().enumerate() {
                            if coeff != ZERO {
                                val += coeff * a_mat[(v * r + b) * cols_s + row_a];
                            }
                        }
                    }
                    let i = c * r + a;
                    let j = d * r + b;
                    if i == j {
                        g[j * mr + i] = Complex64::new(val.re, 0.0);
                    } else {
                        g[j * mr + i] = val;
                        g[i * mr + j] = val.conj();
                    }
                }
            }
        }
    }
}

/// Build the `(4r) x (4r_new)` column-major 2q Kraus recombination matrix `c_mat` from
/// the retained eigenvectors `evecs` of the `(m*r) x (m*r)` Kraus Gram matrix.
pub(super) fn build_2q_kraus_recomb(
    evecs: &[Complex64],
    r: usize,
    r_new: usize,
    kraus: &[[[Complex64; 4]; 4]],
    c_mat: &mut [Complex64],
) {
    let mr = kraus.len() * r;
    let rows_c = 4 * r;
    for a in 0..r {
        for j in 0..r_new {
            let mut blk = [[ZERO; 4]; 4];
            for (c, kc) in kraus.iter().enumerate() {
                let w = evecs[j * mr + (c * r + a)];
                if w == ZERO {
                    continue;
                }
                for u in 0..4 {
                    for v in 0..4 {
                        blk[u][v] += w * kc[u][v];
                    }
                }
            }
            for (out_s, blk_row) in blk.iter().enumerate() {
                let dst_col = out_s * r_new + j;
                for (in_s, &entry) in blk_row.iter().enumerate() {
                    c_mat[dst_col * rows_c + (in_s * r + a)] = entry;
                }
            }
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn spectral_dm_pack_1q_2q_indices_in_bounds() {
        let n: usize = kani::any();
        kani::assume((2..=6).contains(&n));
        let dim = 1usize << n;

        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume(q0 < n && q1 < n && q0 != q1);

        let lo = q0.min(q1);
        let hi = q0.max(q1);
        let lo_step = 1usize << lo;
        let lo_block = lo_step << 1;
        let hi_step = 1usize << hi;
        let hi_block = hi_step << 1;

        let sector: usize = kani::any();
        kani::assume(sector < 4);
        let sec_off = two_qubit_sector_base(q0, q1, sector);

        let h_idx: usize = kani::any();
        kani::assume(h_idx < (dim >> (hi + 1)));
        let m_idx: usize = kani::any();
        kani::assume(m_idx < (hi_step >> (lo + 1)));

        let start = h_idx * hi_block + m_idx * lo_block + sec_off;
        kani::assert(
            start + lo_step <= dim,
            "two-qubit sector slice stays within 2^n state length",
        );
    }
}
