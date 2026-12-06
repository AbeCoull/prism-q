//! Small dense linear-algebra primitives shared by gate spectral decomposition
//! and the MPS backend.

use num_complex::Complex64;

use crate::platform::NORM_CLAMP_MIN;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const MAX_SVD_SWEEPS: usize = 100;

/// Relative pair threshold of the one-sided Jacobi sweep: a pair rotates while
/// `|a_p^H a_q|` exceeds this times `|a_p| |a_q|`. Judged against the pair's
/// own norms rather than the whole matrix, so the columns of `U` come out
/// orthogonal on the small singular values too; an absolute residual left
/// them 0.56 apart on an 8x8 whose values span six decades.
const JACOBI_REL_TOL: f64 = 1e-15;

/// Thin SVD result: A = U · diag(S) · V†
#[doc(hidden)]
#[derive(Default)]
pub struct SvdResult {
    pub u: Vec<Complex64>,
    pub u_rows: usize,
    pub s: Vec<f64>,
    pub vt: Vec<Complex64>,
    pub vt_cols: usize,
}

/// Reusable scratch buffers for [`svd_jacobi_into`].
#[derive(Default)]
pub(crate) struct JacobiWorkspace {
    work: Vec<Complex64>,
    v: Vec<Complex64>,
    s: Vec<f64>,
    u: Vec<Complex64>,
    order: Vec<usize>,
}

/// Compute thin SVD using Jacobi one-sided rotations (column-major storage).
///
/// Returns U (m×k), S (k), V† (k×n) where k = min(m, n),
/// sorted by descending singular values.
#[doc(hidden)]
pub fn svd_jacobi(a: &[Complex64], m: usize, n: usize) -> SvdResult {
    let mut ws = JacobiWorkspace::default();
    let mut result = SvdResult::default();
    svd_jacobi_into(&mut ws, &mut result, a, m, n, true);
    result
}

pub(crate) fn svd_jacobi_into(
    ws: &mut JacobiWorkspace,
    result: &mut SvdResult,
    a: &[Complex64],
    m: usize,
    n: usize,
    compute_vectors: bool,
) {
    let k = m.min(n);
    if k == 0 {
        result.s.clear();
        if compute_vectors {
            result.u.clear();
            result.vt.clear();
            result.u_rows = m;
            result.vt_cols = n;
        }
        return;
    }

    let transpose = m < n;
    let (work_m, work_n) = if transpose { (n, m) } else { (m, n) };

    ws.work.resize(work_m * work_n, ZERO);
    let work = &mut ws.work[..work_m * work_n];
    if transpose {
        for col_b in 0..work_n {
            for row_b in 0..work_m {
                work[col_b * work_m + row_b] = a[row_b * m + col_b].conj();
            }
        }
    } else {
        work.copy_from_slice(&a[..work_m * work_n]);
    }

    if compute_vectors {
        ws.v.resize(work_n * work_n, ZERO);
        ws.v.fill(ZERO);
        for i in 0..work_n {
            ws.v[i * work_n + i] = ONE;
        }
    }
    let v = &mut ws.v;

    for _sweep in 0..MAX_SVD_SWEEPS {
        let mut rotated = false;

        for p in 0..work_n {
            for q in (p + 1)..work_n {
                let mut g_pp = 0.0f64;
                let mut g_qq = 0.0f64;
                let mut g_pq = ZERO;

                for r in 0..work_m {
                    let ap = work[p * work_m + r];
                    let aq = work[q * work_m + r];
                    g_pp += ap.norm_sqr();
                    g_qq += aq.norm_sqr();
                    g_pq += ap.conj() * aq;
                }

                if g_pq.norm_sqr() <= JACOBI_REL_TOL * JACOBI_REL_TOL * g_pp * g_qq {
                    continue;
                }
                rotated = true;

                let beta_norm = g_pq.norm();
                let phase = g_pq / beta_norm;

                let tau = (g_qq - g_pp) / (2.0 * beta_norm);
                let t = if tau >= 0.0 {
                    -1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };

                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let c_cx = Complex64::new(c, 0.0);
                let s_cx = Complex64::new(s, 0.0);
                let phase_conj = phase.conj();

                for r in 0..work_m {
                    let ap = work[p * work_m + r];
                    let aq = work[q * work_m + r];
                    work[p * work_m + r] = c_cx * ap + s_cx * phase_conj * aq;
                    work[q * work_m + r] = -s_cx * ap + c_cx * phase_conj * aq;
                }

                if compute_vectors {
                    for r in 0..work_n {
                        let vp = v[p * work_n + r];
                        let vq = v[q * work_n + r];
                        v[p * work_n + r] = c_cx * vp + s_cx * phase_conj * vq;
                        v[q * work_n + r] = -s_cx * vp + c_cx * phase_conj * vq;
                    }
                }
            }
        }

        if !rotated {
            break;
        }
    }

    ws.s.resize(work_n, 0.0);
    if compute_vectors {
        ws.u.resize(work_m * work_n, ZERO);
        ws.u.fill(ZERO);
    }

    for j in 0..work_n {
        let mut norm_sq = 0.0f64;
        for r in 0..work_m {
            norm_sq += work[j * work_m + r].norm_sqr();
        }
        let norm = norm_sq.sqrt();
        ws.s[j] = norm;
        if compute_vectors && norm > NORM_CLAMP_MIN {
            let inv_norm = 1.0 / norm;
            for r in 0..work_m {
                ws.u[j * work_m + r] = work[j * work_m + r] * inv_norm;
            }
        }
    }

    ws.order.clear();
    ws.order.extend(0..work_n);
    ws.order
        .sort_by(|&a, &b| ws.s[b].partial_cmp(&ws.s[a]).unwrap());

    result.s.resize(k, 0.0);
    for (new_idx, &old_idx) in ws.order.iter().take(k).enumerate() {
        result.s[new_idx] = ws.s[old_idx];
    }

    if !compute_vectors {
        return;
    }

    result.u_rows = m;
    result.vt_cols = n;
    result.u.resize(m * k, ZERO);
    result.vt.resize(k * n, ZERO);

    for (new_idx, &old_idx) in ws.order.iter().take(k).enumerate() {
        if transpose {
            for r in 0..work_n {
                result.u[new_idx * m + r] = ws.v[old_idx * work_n + r];
            }
            for r in 0..work_m {
                result.vt[new_idx * n + r] = ws.u[old_idx * work_m + r].conj();
            }
        } else {
            for r in 0..work_m {
                result.u[new_idx * work_m + r] = ws.u[old_idx * work_m + r];
            }
            for r in 0..work_n {
                result.vt[new_idx * work_n + r] = ws.v[old_idx * work_n + r].conj();
            }
        }
    }
}
