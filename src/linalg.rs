//! Small dense linear-algebra primitives shared by gate spectral decomposition
//! and the MPS/MPO backends.

use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};

use num_complex::Complex64;

use crate::platform::NORM_CLAMP_MIN;

const MAX_SVD_SWEEPS: usize = 100;

/// Relative pair threshold of the one-sided Jacobi sweep: a pair rotates while
/// `|a_p^H a_q|` exceeds this times `|a_p| |a_q|`. Judged against the pair's
/// own norms rather than the whole matrix, so the columns of `U` come out
/// orthogonal on the small singular values too; an absolute residual left
/// them 0.56 apart on an 8x8 whose values span six decades.
const JACOBI_REL_TOL: f64 = 1e-15;

/// Scalar operations required by the one-sided Jacobi SVD kernel.
pub(crate) trait JacobiScalar:
    Copy
    + Default
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + AddAssign
    + SubAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;

    fn conj(self) -> Self;
    fn norm_sqr(self) -> f64;
    fn scale_real(self, s: f64) -> Self;

    /// Apply one Jacobi plane rotation to column slices `col_p` and `col_q`
    /// given diagonal norms `g_pp`, `g_qq` and inner product `g_pq = col_p^H col_q`.
    fn jacobi_rotate_columns(
        g_pp: f64,
        g_qq: f64,
        g_pq: Self,
        work_p: &mut [Self],
        work_q: &mut [Self],
        v_pair: Option<(&mut [Self], &mut [Self])>,
    );
}

impl JacobiScalar for Complex64 {
    const ZERO: Self = Complex64::new(0.0, 0.0);
    const ONE: Self = Complex64::new(1.0, 0.0);

    #[inline(always)]
    fn conj(self) -> Self {
        Complex64::conj(&self)
    }

    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        Complex64::norm_sqr(&self)
    }

    #[inline(always)]
    fn scale_real(self, s: f64) -> Self {
        self * s
    }

    #[inline(always)]
    fn jacobi_rotate_columns(
        g_pp: f64,
        g_qq: f64,
        g_pq: Self,
        work_p: &mut [Self],
        work_q: &mut [Self],
        v_pair: Option<(&mut [Self], &mut [Self])>,
    ) {
        let beta_norm = g_pq.norm();
        let phase_conj = (g_pq / beta_norm).conj();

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

        for (ap, aq) in work_p.iter_mut().zip(work_q.iter_mut()) {
            let p_val = *ap;
            let q_val = *aq;
            *ap = c_cx * p_val + s_cx * phase_conj * q_val;
            *aq = -s_cx * p_val + c_cx * phase_conj * q_val;
        }

        if let Some((vp, vq)) = v_pair {
            for (p_elem, q_elem) in vp.iter_mut().zip(vq.iter_mut()) {
                let p_val = *p_elem;
                let q_val = *q_elem;
                *p_elem = c_cx * p_val + s_cx * phase_conj * q_val;
                *q_elem = -s_cx * p_val + c_cx * phase_conj * q_val;
            }
        }
    }
}

impl JacobiScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline(always)]
    fn conj(self) -> Self {
        self
    }

    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        self * self
    }

    #[inline(always)]
    fn scale_real(self, s: f64) -> Self {
        self * s
    }

    #[inline(always)]
    fn jacobi_rotate_columns(
        g_pp: f64,
        g_qq: f64,
        g_pq: Self,
        work_p: &mut [Self],
        work_q: &mut [Self],
        v_pair: Option<(&mut [Self], &mut [Self])>,
    ) {
        let tau = (g_qq - g_pp) / (2.0 * g_pq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for (ap, aq) in work_p.iter_mut().zip(work_q.iter_mut()) {
            let p_val = *ap;
            let q_val = *aq;
            *ap = c * p_val - s * q_val;
            *aq = s * p_val + c * q_val;
        }

        if let Some((vp, vq)) = v_pair {
            for (p_elem, q_elem) in vp.iter_mut().zip(vq.iter_mut()) {
                let p_val = *p_elem;
                let q_val = *q_elem;
                *p_elem = c * p_val - s * q_val;
                *q_elem = s * p_val + c * q_val;
            }
        }
    }
}

/// Thin SVD result: A = U * diag(S) * V^H (or V^T for real `T`).
#[doc(hidden)]
#[derive(Default)]
pub struct SvdResult<T = Complex64> {
    pub u: Vec<T>,
    pub u_rows: usize,
    pub s: Vec<f64>,
    pub vt: Vec<T>,
    pub vt_cols: usize,
}

/// Reusable scratch buffers for [`svd_jacobi_into`].
#[derive(Default)]
pub(crate) struct JacobiWorkspace<T = Complex64> {
    work: Vec<T>,
    v: Vec<T>,
    s: Vec<f64>,
    u: Vec<T>,
    order: Vec<usize>,
}

/// Compute thin SVD using Jacobi one-sided rotations (column-major storage).
///
/// Returns U (m x k), S (k), V^H (k x n) where k = min(m, n),
/// sorted by descending singular values.
#[doc(hidden)]
pub fn svd_jacobi(a: &[Complex64], m: usize, n: usize) -> SvdResult {
    let mut ws = JacobiWorkspace::default();
    let mut result = SvdResult::default();
    svd_jacobi_into(&mut ws, &mut result, a, m, n, true);
    result
}

pub(crate) fn svd_jacobi_into<T: JacobiScalar>(
    ws: &mut JacobiWorkspace<T>,
    result: &mut SvdResult<T>,
    a: &[T],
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

    ws.work.resize(work_m * work_n, T::ZERO);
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
        ws.v.resize(work_n * work_n, T::ZERO);
        ws.v.fill(T::ZERO);
        for i in 0..work_n {
            ws.v[i * work_n + i] = T::ONE;
        }
    }
    let v = &mut ws.v[..if compute_vectors { work_n * work_n } else { 0 }];

    for _sweep in 0..MAX_SVD_SWEEPS {
        let mut rotated = false;

        for p in 0..work_n {
            for q in (p + 1)..work_n {
                let (head, tail) = work.split_at_mut(q * work_m);
                let work_p = &mut head[p * work_m..(p + 1) * work_m];
                let work_q = &mut tail[..work_m];

                let mut g_pp = 0.0f64;
                let mut g_qq = 0.0f64;
                let mut g_pq = T::ZERO;

                for (&ap, &aq) in work_p.iter().zip(work_q.iter()) {
                    g_pp += ap.norm_sqr();
                    g_qq += aq.norm_sqr();
                    g_pq += ap.conj() * aq;
                }

                if g_pq.norm_sqr() <= JACOBI_REL_TOL * JACOBI_REL_TOL * g_pp * g_qq {
                    continue;
                }
                rotated = true;

                let v_pair = if compute_vectors {
                    let (v_head, v_tail) = v.split_at_mut(q * work_n);
                    Some((
                        &mut v_head[p * work_n..(p + 1) * work_n],
                        &mut v_tail[..work_n],
                    ))
                } else {
                    None
                };

                T::jacobi_rotate_columns(g_pp, g_qq, g_pq, work_p, work_q, v_pair);
            }
        }

        if !rotated {
            break;
        }
    }

    ws.s.resize(work_n, 0.0);
    if compute_vectors {
        ws.u.resize(work_m * work_n, T::ZERO);
        ws.u.fill(T::ZERO);
    }

    for j in 0..work_n {
        let col = &work[j * work_m..(j + 1) * work_m];
        let norm_sq: f64 = col.iter().map(|x| x.norm_sqr()).sum();
        let norm = norm_sq.sqrt();
        ws.s[j] = norm;
        if compute_vectors && norm > NORM_CLAMP_MIN {
            let inv_norm = 1.0 / norm;
            let dst = &mut ws.u[j * work_m..(j + 1) * work_m];
            for (d, &x) in dst.iter_mut().zip(col) {
                *d = x.scale_real(inv_norm);
            }
        }
    }

    ws.order.clear();
    ws.order.extend(0..work_n);
    ws.order.sort_by(|&a, &b| {
        ws.s[b]
            .partial_cmp(&ws.s[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    result.s.resize(k, 0.0);
    for (new_idx, &old_idx) in ws.order.iter().take(k).enumerate() {
        result.s[new_idx] = ws.s[old_idx];
    }

    if !compute_vectors {
        return;
    }

    result.u_rows = m;
    result.vt_cols = n;
    result.u.resize(m * k, T::ZERO);
    result.vt.resize(k * n, T::ZERO);

    for (new_idx, &old_idx) in ws.order.iter().take(k).enumerate() {
        if transpose {
            result.u[new_idx * m..(new_idx + 1) * m]
                .copy_from_slice(&ws.v[old_idx * work_n..(old_idx + 1) * work_n]);
            let dst_vt = &mut result.vt[new_idx * n..(new_idx + 1) * n];
            let src_u = &ws.u[old_idx * work_m..(old_idx + 1) * work_m];
            for (d, &x) in dst_vt.iter_mut().zip(src_u) {
                *d = x.conj();
            }
        } else {
            result.u[new_idx * work_m..(new_idx + 1) * work_m]
                .copy_from_slice(&ws.u[old_idx * work_m..(old_idx + 1) * work_m]);
            let dst_vt = &mut result.vt[new_idx * n..(new_idx + 1) * n];
            let src_v = &ws.v[old_idx * work_n..(old_idx + 1) * work_n];
            for (d, &x) in dst_vt.iter_mut().zip(src_v) {
                *d = x.conj();
            }
        }
    }
}
