//! Real-symmetric Kraus dephasing, Gram/recombination builders, symmetric eigensolvers,
//! and SVD fallback helpers for GPU spectral density-matrix evolution.

use num_complex::Complex64;

use crate::backend::reserve_dense_output;
#[cfg(feature = "parallel")]
use crate::engines::spectral_dm::{SpectralDmOptions, ZERO};
use crate::error::{PrismError, Result};

use super::CompressionKind;

const KRAUS_PHASE_TOL: f64 = 1e-13;

/// Recorded real linear compression step for real reverse-mode noisy adjoint backpropagation.
pub(super) struct RecordedRealCompression {
    pub(super) kind: CompressionKind,
    pub(super) r_in: usize,
    pub(super) r_out: usize,
    /// Column-major `(d * r_in) x (d * r_out)` effective real operator matrix `C`.
    pub(super) c_mat: Vec<f64>,
}

pub(super) fn ensure_real_scratch(buf: &mut Vec<f64>, len: usize, operation: &str) -> Result<()> {
    if buf.len() < len {
        reserve_dense_output(buf, len - buf.len(), "spectral_dm", operation)?;
        buf.resize(len, 0.0);
    }
    Ok(())
}

/// Strip a per-operator global phase `e^{i theta}` from each Kraus matrix when every entry
/// of `e^{-i theta} K_c` is real within `KRAUS_PHASE_TOL`, preserving `sum_c K_c rho K_c^H`.
pub(super) fn dephase_kraus_matrix<const D: usize>(
    op: &[[Complex64; D]; D],
) -> Option<[[f64; D]; D]> {
    let mut best = Complex64::new(0.0, 0.0);
    let mut best_sq = 0.0f64;
    for row in op {
        for &z in row {
            let sq = z.norm_sqr();
            if sq > best_sq {
                best_sq = sq;
                best = z;
            }
        }
    }
    if best_sq == 0.0 {
        return Some([[0.0; D]; D]);
    }
    let scale = best_sq.sqrt();
    let inv_phase = best.conj() / scale;
    let tol = KRAUS_PHASE_TOL * scale;
    let mut out = [[0.0f64; D]; D];
    for (r, row) in op.iter().enumerate() {
        for (c, &z) in row.iter().enumerate() {
            let rot = z * inv_phase;
            if rot.im.abs() > tol {
                return None;
            }
            out[r][c] = rot.re;
        }
    }
    Some(out)
}

pub(super) fn dephase_kraus_1q(kraus: &[[[Complex64; 2]; 2]]) -> Option<Vec<[[f64; 2]; 2]>> {
    kraus.iter().map(dephase_kraus_matrix).collect()
}

pub(super) fn dephase_kraus_2q(kraus: &[[[Complex64; 4]; 4]]) -> Option<Vec<[[f64; 4]; 4]>> {
    kraus.iter().map(dephase_kraus_matrix).collect()
}

pub(super) fn push_single_kraus_tape_real<const D: usize>(
    tape: &mut Option<&mut Vec<RecordedRealCompression>>,
    kind: CompressionKind,
    r: usize,
    op: &[[f64; D]; D],
) {
    let Some(log) = tape.as_mut() else {
        return;
    };
    let rows_c = D * r;
    let mut c_mat = vec![0.0f64; rows_c * rows_c];
    for (out_s, row) in op.iter().enumerate() {
        for (in_s, &v) in row.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            for a in 0..r {
                c_mat[(out_s * r + a) * rows_c + (in_s * r + a)] = v;
            }
        }
    }
    log.push(RecordedRealCompression {
        kind,
        r_in: r,
        r_out: r,
        c_mat,
    });
}

/// Cyclic real symmetric Jacobi eigensolver (`A <- J^T A J`, `V <- V J`) descending.
#[cfg(any(not(feature = "parallel"), test))]
pub(super) fn symmetric_jacobi_evd_descending(
    matrix: &[f64],
    dim: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if dim == 1 {
        let ev = matrix[0];
        if !ev.is_finite() {
            return Err(PrismError::InvalidParameter {
                message: "Symmetric eigendecomposition received an invalid entry".into(),
            });
        }
        return Ok((vec![ev], vec![1.0]));
    }
    let mut a = vec![0.0f64; dim * dim];
    let mut diag_scale = 0.0f64;
    for col in 0..dim {
        for row in 0..=col {
            let v1 = matrix[col * dim + row];
            let v2 = matrix[row * dim + col];
            if !v1.is_finite() || !v2.is_finite() {
                return Err(PrismError::InvalidParameter {
                    message: "Symmetric eigendecomposition received an invalid entry".into(),
                });
            }
            let avg = if row == col { v1 } else { 0.5 * (v1 + v2) };
            a[col * dim + row] = avg;
            a[row * dim + col] = avg;
            if row == col {
                diag_scale = diag_scale.max(avg.abs());
            }
        }
    }
    let mut v = vec![0.0f64; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }

    for _ in 0..100 {
        let mut max_off = 0.0f64;
        for col in 0..dim {
            diag_scale = diag_scale.max(a[col * dim + col].abs());
            for row in 0..col {
                max_off = max_off.max(a[col * dim + row].abs());
            }
        }
        let tol = 1e-15 * diag_scale.max(1e-30);
        if max_off <= tol {
            break;
        }
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[q * dim + p];
                if apq.abs() <= tol {
                    continue;
                }
                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * dim + p] = app - t * apq;
                a[q * dim + q] = aqq + t * apq;
                a[q * dim + p] = 0.0;
                a[p * dim + q] = 0.0;

                for k in 0..dim {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[p * dim + k];
                    let akq = a[q * dim + k];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[p * dim + k] = new_kp;
                    a[k * dim + p] = new_kp;
                    a[q * dim + k] = new_kq;
                    a[k * dim + q] = new_kq;
                }

                for k in 0..dim {
                    let vkp = v[p * dim + k];
                    let vkq = v[q * dim + k];
                    v[p * dim + k] = c * vkp - s * vkq;
                    v[q * dim + k] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut order: Vec<(usize, f64)> = (0..dim).map(|i| (i, a[i * dim + i])).collect();
    order.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
    let mut vals = Vec::with_capacity(dim);
    let mut vecs = vec![0.0f64; dim * dim];
    for (dst_col, &(src_col, ev)) in order.iter().enumerate() {
        vals.push(ev);
        vecs[dst_col * dim..(dst_col + 1) * dim]
            .copy_from_slice(&v[src_col * dim..(src_col + 1) * dim]);
    }
    Ok((vals, vecs))
}

/// Descending eigenvalues and column-major orthonormal eigenvectors of a real symmetric
/// `dim x dim` column-major matrix, written into `vals` (`dim`) and `vecs` (`dim^2`).
pub(super) fn symmetric_evd_descending_into(
    matrix: &[f64],
    dim: usize,
    vals: &mut Vec<f64>,
    vecs: &mut Vec<f64>,
    order: &mut Vec<(usize, f64)>,
) -> Result<()> {
    if dim == 1 {
        let ev = matrix[0];
        if !ev.is_finite() {
            return Err(PrismError::InvalidParameter {
                message: "Symmetric eigendecomposition received an invalid entry".into(),
            });
        }
        vals.clear();
        vals.push(ev);
        ensure_real_scratch(vecs, 1, "symmetric_evd")?;
        vecs[0] = 1.0;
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
                    message: "Symmetric eigendecomposition failed to converge".into(),
                })?;
        let s = evd.S().column_vector();
        let u = evd.U();
        order.clear();
        order.extend((0..dim).map(|i| (i, s[i])));
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        vals.clear();
        vals.reserve(dim);
        ensure_real_scratch(vecs, dim * dim, "symmetric_evd")?;
        let vecs_dst = &mut vecs[..dim * dim];
        for (dst_col, &(src_col, ev)) in order.iter().enumerate() {
            vals.push(ev);
            for row in 0..dim {
                vecs_dst[dst_col * dim + row] = u[(row, src_col)];
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = order;
        let (v_out, u_out) = symmetric_jacobi_evd_descending(matrix, dim)?;
        *vals = v_out;
        *vecs = u_out;
        Ok(())
    }
}

/// Certified deterministic Block-Lanczos for the top `max_rank` eigenpairs of a large
/// (`dim >= 256`, `max_rank * 4 <= dim`) real symmetric PSD column-major matrix `g`.
///
/// Returns `Some((r_new, dropped_trace))` and writes `vals[..r_new]` and column-major
/// `vecs[..dim * r_new]` only when exact Ritz residuals (`<= 1e-12 * max_ev`) and the
/// exact PSD trace complement (`Tr(G) - sum_{j < m} mu_j < cutoff_ev`) both certify that
/// every retained eigenpair is converged and no missed eigenvalue can enter the top `r_new`.
/// Returns `None` to fall back to full eigendecomposition on flat or ill-conditioned spectra.
#[cfg(feature = "parallel")]
pub(super) fn try_certified_top_symmetric_evd(
    g: &[f64],
    dim: usize,
    options: SpectralDmOptions,
    vals: &mut Vec<f64>,
    vecs: &mut Vec<f64>,
    order: &mut Vec<(usize, f64)>,
) -> Option<(usize, f64)> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd;
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Mat, MatRef, Par};

    let max_rank = options.max_rank;
    if dim < 256 || max_rank == 0 || max_rank.saturating_mul(4) > dim {
        return None;
    }

    let g_ref = MatRef::from_column_major_slice(g, dim, dim);
    let mut trace_g = 0.0f64;
    let mut max_diag = 0.0f64;
    order.clear();
    order.reserve(dim);
    for c in 0..dim {
        let d = g[c * dim + c];
        if !d.is_finite() {
            return None;
        }
        trace_g += d;
        max_diag = max_diag.max(d.abs());
        order.push((c, d));
    }
    if max_diag <= 0.0 || !trace_g.is_finite() {
        return None;
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let b = (max_rank + 16).min(dim / 3);
    let max_steps = 3usize;
    let m_cap = (b * max_steps).min(dim);
    let mut u_all = Mat::<f64>::zeros(dim, m_cap);
    let mut w_all = Mat::<f64>::zeros(dim, m_cap);

    // Block 0: top-b diagonal coordinate vectors (orthonormal; `G * Q_0` copies `b` columns).
    for (j, &(col, _)) in order.iter().take(b).enumerate() {
        u_all[(col, j)] = 1.0;
        let src = &g[col * dim..(col + 1) * dim];
        for (row, &val) in src.iter().enumerate() {
            w_all[(row, j)] = val;
        }
    }
    let mut m_cur = b;
    let mut prev_start = 0usize;
    let mut prev_len = b;
    let orth_tol = 1e-12 * max_diag;

    for step in 1..max_steps {
        if m_cur < dim && prev_len > 0 {
            let mut cand = Mat::<f64>::zeros(dim, prev_len);
            cand.copy_from(w_all.subcols(prev_start, prev_len));

            // Two-pass block Gram-Schmidt against `u_all[:, 0..m_cur]`.
            let u_prev = u_all.subcols(0, m_cur);
            let mut proj = Mat::<f64>::zeros(m_cur, prev_len);
            for _ in 0..2 {
                matmul(
                    proj.as_mut(),
                    Accum::Replace,
                    u_prev.transpose(),
                    cand.as_ref(),
                    1.0,
                    Par::Seq,
                );
                matmul(
                    cand.as_mut(),
                    Accum::Add,
                    u_prev,
                    proj.as_ref(),
                    -1.0,
                    Par::Seq,
                );
            }

            // Two-pass Modified Gram-Schmidt within `cand`, writing orthonormal columns into `u_all`.
            let mut added = 0usize;
            for j in 0..prev_len {
                if m_cur + added >= m_cap {
                    break;
                }
                let mut col_buf = vec![0.0f64; dim];
                for (row, dst) in col_buf.iter_mut().enumerate() {
                    *dst = cand[(row, j)];
                }
                for _ in 0..2 {
                    for k in 0..added {
                        let c_idx = m_cur + k;
                        let mut dot = 0.0f64;
                        for (row, &val) in col_buf.iter().enumerate() {
                            dot += u_all[(row, c_idx)] * val;
                        }
                        for (row, val) in col_buf.iter_mut().enumerate() {
                            *val -= dot * u_all[(row, c_idx)];
                        }
                    }
                }
                let nrm = col_buf.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if nrm > orth_tol {
                    let inv = 1.0 / nrm;
                    let dst_col = m_cur + added;
                    for (row, &val) in col_buf.iter().enumerate() {
                        u_all[(row, dst_col)] = val * inv;
                    }
                    added += 1;
                }
            }

            if added > 0 {
                // Re-orthogonalize newly accepted block once against `u_all[:, 0..m_cur]`.
                let (u_left, u_right) = u_all.as_mut().split_at_col_mut(m_cur);
                let mut u_blk = u_right.subcols_mut(0, added);
                let mut p2 = Mat::<f64>::zeros(m_cur, added);
                matmul(
                    p2.as_mut(),
                    Accum::Replace,
                    u_left.as_ref().transpose(),
                    u_blk.as_ref(),
                    1.0,
                    Par::Seq,
                );
                matmul(
                    u_blk.as_mut(),
                    Accum::Add,
                    u_left.as_ref(),
                    p2.as_ref(),
                    -1.0,
                    Par::Seq,
                );
                for j in 0..added {
                    let mut nrm2 = 0.0f64;
                    for row in 0..dim {
                        let v = u_blk[(row, j)];
                        nrm2 += v * v;
                    }
                    if nrm2 <= 1e-26 {
                        return None;
                    }
                    let inv = 1.0 / nrm2.sqrt();
                    for row in 0..dim {
                        u_blk[(row, j)] *= inv;
                    }
                }

                matmul(
                    w_all.subcols_mut(m_cur, added),
                    Accum::Replace,
                    g_ref,
                    u_all.subcols(m_cur, added),
                    1.0,
                    Par::Seq,
                );
                prev_start = m_cur;
                prev_len = added;
                m_cur += added;
            } else {
                prev_len = 0;
            }
        }

        // Check Rayleigh-Ritz convergence at `step == 1` (`m_cur <= 2b`) and again at `step == 2`.
        let u_sub = u_all.subcols(0, m_cur);
        let w_sub = w_all.subcols(0, m_cur);
        let mut h_mat = Mat::<f64>::zeros(m_cur, m_cur);
        matmul(
            h_mat.as_mut(),
            Accum::Replace,
            u_sub.transpose(),
            w_sub,
            1.0,
            Par::Seq,
        );
        for c in 0..m_cur {
            for r in (c + 1)..m_cur {
                let avg = 0.5 * (h_mat[(r, c)] + h_mat[(c, r)]);
                h_mat[(r, c)] = avg;
                h_mat[(c, r)] = avg;
            }
        }

        let mut s_diag = Mat::<f64>::zeros(m_cur, 1);
        let mut y_mat = Mat::<f64>::zeros(m_cur, m_cur);
        let params = Default::default();
        let req = evd::self_adjoint_evd_scratch::<f64>(
            m_cur,
            evd::ComputeEigenvectors::Yes,
            Par::Seq,
            params,
        );
        let mut mem = MemBuffer::new(req);
        evd::self_adjoint_evd(
            h_mat.as_ref(),
            s_diag.col_mut(0).as_diagonal_mut(),
            Some(y_mat.as_mut()),
            Par::Seq,
            MemStack::new(&mut mem),
            params,
        )
        .ok()?;

        order.clear();
        order.extend((0..m_cur).map(|i| (i, s_diag[(i, 0)])));
        order.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_ev = order.first()?.1;
        if !max_ev.is_finite() || max_ev <= 0.0 {
            return None;
        }
        // Defer ill-conditioned or negative spectra to full EVD + SVD guard.
        if order.iter().any(|&(_, ev)| ev < -max_ev * 1e-12) {
            return None;
        }
        if order.len() > 1
            && order[1].1 > options.eigen_cutoff * 0.1
            && order[1].1 <= max_ev * 1e-11
        {
            return None;
        }

        let mut r_new = 0usize;
        let mut kept_sum = 0.0f64;
        for (idx, &(_, ev)) in order.iter().enumerate() {
            if idx == 0 || (r_new < max_rank && ev > options.eigen_cutoff) {
                r_new += 1;
                kept_sum += ev;
            }
        }

        let all_ritz_sum: f64 = order.iter().map(|&(_, ev)| ev).sum();
        let tail_trace = (trace_g - all_ritz_sum).max(0.0);
        let cutoff_ev = if r_new < max_rank {
            options.eigen_cutoff
        } else {
            order[r_new - 1].1
        };
        if tail_trace >= cutoff_ev * 0.99 && tail_trace > 1e-13 * max_ev {
            if step + 1 < max_steps && prev_len > 0 {
                continue;
            }
            return None;
        }

        let mut y_k = Mat::<f64>::zeros(m_cur, r_new);
        for (dst, &(src, _)) in order.iter().take(r_new).enumerate() {
            for row in 0..m_cur {
                y_k[(row, dst)] = y_mat[(row, src)];
            }
        }
        let mut v_k = Mat::<f64>::zeros(dim, r_new);
        let mut gv_k = Mat::<f64>::zeros(dim, r_new);
        matmul(
            v_k.as_mut(),
            Accum::Replace,
            u_sub,
            y_k.as_ref(),
            1.0,
            Par::Seq,
        );
        matmul(
            gv_k.as_mut(),
            Accum::Replace,
            w_sub,
            y_k.as_ref(),
            1.0,
            Par::Seq,
        );

        let res_tol = 1e-12 * max_ev;
        let mut converged = true;
        for j in 0..r_new {
            let ev = order[j].1;
            let mut r2 = 0.0f64;
            for row in 0..dim {
                let diff = gv_k[(row, j)] - ev * v_k[(row, j)];
                r2 += diff * diff;
            }
            if r2.sqrt() > res_tol {
                converged = false;
                break;
            }
        }
        if !converged {
            if step + 1 < max_steps && prev_len > 0 {
                continue;
            }
            return None;
        }

        vals.clear();
        vals.extend(order.iter().take(r_new).map(|&(_, ev)| ev));
        if vecs.len() < dim * r_new {
            vecs.resize(dim * r_new, 0.0);
        }
        for c in 0..r_new {
            for r in 0..dim {
                vecs[c * dim + r] = v_k[(r, c)];
            }
        }
        let dropped = (trace_g - kept_sum).max(0.0);
        return Some((r_new, dropped));
    }

    None
}

/// Build the `(m*r) x (m*r)` column-major real symmetric Kraus Gram matrix `g` from the
/// `(2r) x (2r)` real sector Gram matrix `a_mat` and `m` real single-qubit Kraus operators.
pub(super) fn build_1q_kraus_gram_real(
    a_mat: &[f64],
    r: usize,
    kraus: &[[[f64; 2]; 2]],
    g: &mut [f64],
) {
    let m = kraus.len();
    let mr = m * r;
    let cols_s = 2 * r;
    for c in 0..m {
        for d in c..m {
            let kc = &kraus[c];
            let kd = &kraus[d];
            let mut mcd = [[0.0f64; 2]; 2];
            for u in 0..2 {
                for v in 0..2 {
                    mcd[u][v] = kc[0][u] * kd[0][v] + kc[1][u] * kd[1][v];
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
                    g[j * mr + i] = val;
                    if i != j {
                        g[i * mr + j] = val;
                    }
                }
            }
        }
    }
}

/// Build the `(2r) x (2r_new)` column-major real 1q Kraus recombination matrix `c_mat`.
pub(super) fn build_1q_kraus_recomb_real(
    evecs: &[f64],
    r: usize,
    r_new: usize,
    kraus: &[[[f64; 2]; 2]],
    c_mat: &mut [f64],
) {
    let mr = kraus.len() * r;
    let rows_c = 2 * r;
    for a in 0..r {
        for j in 0..r_new {
            let mut s00 = 0.0f64;
            let mut s01 = 0.0f64;
            let mut s10 = 0.0f64;
            let mut s11 = 0.0f64;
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

/// Build the `(m*r) x (m*r)` column-major real symmetric Kraus Gram matrix `g` from the
/// `(4r) x (4r)` real sector Gram matrix `a_mat` and `m` real two-qubit Kraus operators.
pub(super) fn build_2q_kraus_gram_real(
    a_mat: &[f64],
    r: usize,
    kraus: &[[[f64; 4]; 4]],
    g: &mut [f64],
) {
    let m = kraus.len();
    let mr = m * r;
    let cols_s = 4 * r;
    let mut nz: [(usize, usize, f64); 16] = [(0, 0, 0.0); 16];
    for c in 0..m {
        for d in c..m {
            let kc = &kraus[c];
            let kd = &kraus[d];
            let mut nnz = 0usize;
            #[allow(clippy::needless_range_loop)]
            for u in 0..4 {
                #[allow(clippy::needless_range_loop)]
                for v in 0..4 {
                    let acc = kc[0][u] * kd[0][v]
                        + kc[1][u] * kd[1][v]
                        + kc[2][u] * kd[2][v]
                        + kc[3][u] * kd[3][v];
                    if acc != 0.0 {
                        nz[nnz] = (u, v, acc);
                        nnz += 1;
                    }
                }
            }
            let terms = &nz[..nnz];
            for a in 0..r {
                let b_start = if c == d { a } else { 0 };
                for b in b_start..r {
                    let mut val = 0.0f64;
                    for &(u, v, coeff) in terms {
                        val += coeff * a_mat[(v * r + b) * cols_s + (u * r + a)];
                    }
                    let i = c * r + a;
                    let j = d * r + b;
                    g[j * mr + i] = val;
                    if i != j {
                        g[i * mr + j] = val;
                    }
                }
            }
        }
    }
}

/// Build the `(4r) x (4r_new)` column-major real 2q Kraus recombination matrix `c_mat`.
pub(super) fn build_2q_kraus_recomb_real(
    evecs: &[f64],
    r: usize,
    r_new: usize,
    kraus: &[[[f64; 4]; 4]],
    c_mat: &mut [f64],
) {
    let mr = kraus.len() * r;
    let rows_c = 4 * r;
    for a in 0..r {
        for j in 0..r_new {
            let mut blk = [[0.0f64; 4]; 4];
            for (c, kc) in kraus.iter().enumerate() {
                let w = evecs[j * mr + (c * r + a)];
                if w == 0.0 {
                    continue;
                }
                for u in 0..4 {
                    for v in 0..4 {
                        let kv = kc[u][v];
                        if kv != 0.0 {
                            blk[u][v] += w * kv;
                        }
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

#[cfg(feature = "parallel")]
pub(super) fn needs_svd_guard(evals: &[f64], options: SpectralDmOptions) -> bool {
    let Some(&max_ev) = evals.first() else {
        return false;
    };
    if !max_ev.is_finite() || max_ev <= 0.0 {
        return false;
    }
    let neg_floor = -max_ev * 1e-12;
    let extreme_cond =
        evals.len() > 1 && evals[1] > options.eigen_cutoff * 0.1 && evals[1] <= max_ev * 1e-11;
    extreme_cond || evals.iter().any(|&ev| ev < neg_floor)
}

#[cfg(feature = "parallel")]
pub(super) fn qr_svd_kraus_1q(
    s_interleaved: &[f64],
    rows: usize,
    r: usize,
    kraus: &[[[Complex64; 2]; 2]],
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<Complex64>,
) {
    let cols = 2 * r;
    let m = kraus.len();
    let mr = m * r;
    let r_mat = thin_qr_factor(s_interleaved, rows, cols);
    let r_rows = r_mat.nrows();
    let t_rows = 2 * r_rows;
    let mut t_mat = faer::Mat::<faer::c64>::zeros(t_rows, mr);
    for (c, kc) in kraus.iter().enumerate() {
        for a in 0..r {
            let dst_col = c * r + a;
            for (v, kc_row) in kc.iter().enumerate() {
                let k0 = kc_row[0];
                let k1 = kc_row[1];
                let row_off = v * r_rows;
                for row in 0..r_rows {
                    let s0 = r_mat[(row, a)];
                    let s1 = r_mat[(row, r + a)];
                    t_mat[(row_off + row, dst_col)] = faer::c64::new(
                        k0.re * s0.re - k0.im * s0.im + k1.re * s1.re - k1.im * s1.im,
                        k0.re * s0.im + k0.im * s0.re + k1.re * s1.im + k1.im * s1.re,
                    );
                }
            }
        }
    }
    fill_svd_spectrum(&t_mat, mr, evals_out, evecs_out);
}

#[cfg(feature = "parallel")]
pub(super) fn qr_svd_kraus_2q(
    s_interleaved: &[f64],
    rows: usize,
    r: usize,
    kraus: &[[[Complex64; 4]; 4]],
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<Complex64>,
) {
    let cols = 4 * r;
    let m = kraus.len();
    let mr = m * r;
    let r_mat = thin_qr_factor(s_interleaved, rows, cols);
    let r_rows = r_mat.nrows();
    let t_rows = 4 * r_rows;
    let mut t_mat = faer::Mat::<faer::c64>::zeros(t_rows, mr);
    for (c, kc) in kraus.iter().enumerate() {
        for a in 0..r {
            let dst_col = c * r + a;
            for (v, kc_row) in kc.iter().enumerate() {
                let row_off = v * r_rows;
                for row in 0..r_rows {
                    let mut re = 0.0f64;
                    let mut im = 0.0f64;
                    for (u, &k) in kc_row.iter().enumerate() {
                        let s = r_mat[(row, u * r + a)];
                        re += k.re * s.re - k.im * s.im;
                        im += k.re * s.im + k.im * s.re;
                    }
                    t_mat[(row_off + row, dst_col)] = faer::c64::new(re, im);
                }
            }
        }
    }
    fill_svd_spectrum(&t_mat, mr, evals_out, evecs_out);
}

#[cfg(feature = "parallel")]
fn thin_qr_factor(s_interleaved: &[f64], rows: usize, cols: usize) -> faer::Mat<faer::c64> {
    let mut s_mat = faer::Mat::<faer::c64>::zeros(rows, cols);
    for c in 0..cols {
        let base = c * 2 * rows;
        for row in 0..rows {
            s_mat[(row, c)] = faer::c64::new(
                s_interleaved[base + 2 * row],
                s_interleaved[base + 2 * row + 1],
            );
        }
    }
    if rows < cols {
        return s_mat;
    }
    let qr = s_mat.as_ref().qr();
    let r_view = qr.R();
    let mut r_mat = faer::Mat::<faer::c64>::zeros(cols, cols);
    for c in 0..cols {
        for row in 0..=c {
            r_mat[(row, c)] = r_view[(row, c)];
        }
    }
    r_mat
}

#[cfg(feature = "parallel")]
fn fill_svd_spectrum(
    t_mat: &faer::Mat<faer::c64>,
    mr: usize,
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<Complex64>,
) {
    let Ok(svd) = t_mat.as_ref().svd() else {
        return;
    };
    let s_diag = svd.S().column_vector();
    let v_mat = svd.V();
    let k = s_diag.nrows().min(mr);
    let v_cols = v_mat.ncols().min(mr);
    for j in 0..k {
        if !s_diag[j].re.is_finite() {
            return;
        }
    }
    for col in 0..v_cols {
        for row in 0..mr {
            let z = v_mat[(row, col)];
            if !z.re.is_finite() || !z.im.is_finite() {
                return;
            }
        }
    }
    evals_out.clear();
    evals_out.resize(mr, 0.0);
    for j in 0..k {
        let sv = s_diag[j].re;
        evals_out[j] = sv * sv;
    }
    evecs_out.clear();
    evecs_out.resize(mr * mr, ZERO);
    for col in 0..v_cols {
        for row in 0..mr {
            let z = v_mat[(row, col)];
            evecs_out[col * mr + row] = Complex64::new(z.re, z.im);
        }
    }
}

#[cfg(feature = "parallel")]
pub(super) fn qr_svd_kraus_1q_real(
    s_real: &[f64],
    rows: usize,
    r: usize,
    kraus: &[[[f64; 2]; 2]],
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<f64>,
) {
    let cols = 2 * r;
    let m = kraus.len();
    let mr = m * r;
    let r_mat = thin_qr_factor_real(s_real, rows, cols);
    let r_rows = r_mat.nrows();
    let t_rows = 2 * r_rows;
    let mut t_mat = faer::Mat::<f64>::zeros(t_rows, mr);
    for (c, kc) in kraus.iter().enumerate() {
        for a in 0..r {
            let dst_col = c * r + a;
            for (v, kc_row) in kc.iter().enumerate() {
                let k0 = kc_row[0];
                let k1 = kc_row[1];
                let row_off = v * r_rows;
                for row in 0..r_rows {
                    t_mat[(row_off + row, dst_col)] =
                        k0 * r_mat[(row, a)] + k1 * r_mat[(row, r + a)];
                }
            }
        }
    }
    fill_svd_spectrum_real(&t_mat, mr, evals_out, evecs_out);
}

#[cfg(feature = "parallel")]
pub(super) fn qr_svd_kraus_2q_real(
    s_real: &[f64],
    rows: usize,
    r: usize,
    kraus: &[[[f64; 4]; 4]],
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<f64>,
) {
    let cols = 4 * r;
    let m = kraus.len();
    let mr = m * r;
    let r_mat = thin_qr_factor_real(s_real, rows, cols);
    let r_rows = r_mat.nrows();
    let t_rows = 4 * r_rows;
    let mut t_mat = faer::Mat::<f64>::zeros(t_rows, mr);
    for (c, kc) in kraus.iter().enumerate() {
        for a in 0..r {
            let dst_col = c * r + a;
            for (v, kc_row) in kc.iter().enumerate() {
                let row_off = v * r_rows;
                for row in 0..r_rows {
                    let mut acc = 0.0f64;
                    for (u, &k) in kc_row.iter().enumerate() {
                        acc += k * r_mat[(row, u * r + a)];
                    }
                    t_mat[(row_off + row, dst_col)] = acc;
                }
            }
        }
    }
    fill_svd_spectrum_real(&t_mat, mr, evals_out, evecs_out);
}

#[cfg(feature = "parallel")]
fn thin_qr_factor_real(s_real: &[f64], rows: usize, cols: usize) -> faer::Mat<f64> {
    let mut s_mat = faer::Mat::<f64>::zeros(rows, cols);
    for c in 0..cols {
        let base = c * rows;
        for row in 0..rows {
            s_mat[(row, c)] = s_real[base + row];
        }
    }
    if rows < cols {
        return s_mat;
    }
    let qr = s_mat.as_ref().qr();
    let r_view = qr.R();
    let mut r_mat = faer::Mat::<f64>::zeros(cols, cols);
    for c in 0..cols {
        for row in 0..=c {
            r_mat[(row, c)] = r_view[(row, c)];
        }
    }
    r_mat
}

#[cfg(feature = "parallel")]
fn fill_svd_spectrum_real(
    t_mat: &faer::Mat<f64>,
    mr: usize,
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<f64>,
) {
    let Ok(svd) = t_mat.as_ref().svd() else {
        return;
    };
    let s_diag = svd.S().column_vector();
    let v_mat = svd.V();
    let k = s_diag.nrows().min(mr);
    let v_cols = v_mat.ncols().min(mr);
    for j in 0..k {
        if !s_diag[j].is_finite() {
            return;
        }
    }
    for col in 0..v_cols {
        for row in 0..mr {
            if !v_mat[(row, col)].is_finite() {
                return;
            }
        }
    }
    evals_out.clear();
    evals_out.resize(mr, 0.0);
    for j in 0..k {
        let sv = s_diag[j];
        evals_out[j] = sv * sv;
    }
    evecs_out.clear();
    evecs_out.resize(mr * mr, 0.0);
    for col in 0..v_cols {
        for row in 0..mr {
            evecs_out[col * mr + row] = v_mat[(row, col)];
        }
    }
}
