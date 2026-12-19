//! Block-sparse Hastings canonical MPS primitives parameterized over charge key `Q`,
//! plus the specialized single-`U(1)` (`u16`) contraction kernel and TEBD engine.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::detect::{U1Gate2q, U1Layer};
use crate::backend::gemm::{gemm_col_adj_row_seq, gemm_nh_seq, gemm_nn_seq};
#[cfg(feature = "parallel")]
use crate::backend::mps::svd::try_gram_evd_factor_seq;
use crate::backend::mps::svd::{SvdWorkspace, ThinQr, scratch_slice, svd_with_workspace_seq};
use crate::backend::mps::{ONE, SiteTensor, ZERO, require_weight};
use crate::error::Result;
use crate::limits::ResolvedLimits;

/// Minimum `lambda_min / lambda_max` ratio admitted by the `O(chi^2)` `Lambda^{-1}`
/// update fast path before falling back to inversion-free Hastings GEMMs.
const LAMBDA_INV_COND_FLOOR: f64 = 1e-4;

#[inline]
pub(super) fn sector_lambda_pair_conditioned(lam0: Option<&[f64]>, lam1: Option<&[f64]>) -> bool {
    let mut min_v = f64::INFINITY;
    let mut max_v = 0.0f64;
    let mut any = false;
    for slice in [lam0, lam1].into_iter().flatten() {
        for &v in slice {
            if !v.is_finite() || v <= 0.0 {
                return false;
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            any = true;
        }
    }
    any && max_v > 1e-100 && min_v >= LAMBDA_INV_COND_FLOOR * max_v
}

/// Monomorphized charge transition rule for a symmetry family.
pub(super) trait ChargeStep<Q: Copy>: Sync {
    fn q_right(&self, site: usize, q_left: Q, phys: u8) -> Q;
    fn q_left_for_one(&self, site: usize, q_r: Q) -> Option<Q>;
}

/// Singular values on one bond, partitioned by ascending charge key `Q`.
#[derive(Clone, Debug)]
pub(super) struct BondLambda<Q> {
    pub(super) sectors: Vec<(Q, Vec<f64>)>,
}

impl<Q: Copy + Ord> BondLambda<Q> {
    pub(super) fn from_single(q: Q, s: Vec<f64>) -> Self {
        Self {
            sectors: vec![(q, s)],
        }
    }

    #[inline]
    pub(super) fn get(&self, q: Q) -> Option<&[f64]> {
        self.sectors
            .binary_search_by_key(&q, |&(sq, _)| sq)
            .ok()
            .map(|idx| self.sectors[idx].1.as_slice())
    }

    #[inline]
    pub(super) fn dim(&self, q: Q) -> usize {
        self.get(q).map_or(0, |s| s.len())
    }
}

/// One `(q_left, phys)` sector block of a site tensor, stored row-major (`rows * cols`).
#[derive(Clone, Debug)]
pub(super) struct ChargeBlock<Q> {
    pub(super) q_left: Q,
    pub(super) phys: u8,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) data: Vec<Complex64>,
}

impl ChargeBlock<u16> {
    #[cfg(test)]
    #[inline(always)]
    pub(super) fn q_right(&self) -> u16 {
        self.q_left + u16::from(self.phys)
    }
}

/// All non-empty `(q_left, phys)` blocks on one site, sorted ascending by `(q_left, phys)`.
#[derive(Clone, Debug)]
pub(super) struct SiteBlocks<Q> {
    pub(super) blocks: Vec<ChargeBlock<Q>>,
}

impl<Q> Default for SiteBlocks<Q> {
    fn default() -> Self {
        Self { blocks: Vec::new() }
    }
}

impl<Q: Copy + Ord> SiteBlocks<Q> {
    pub(super) fn from_single(q_left: Q, phys: u8, val: Complex64) -> Self {
        Self {
            blocks: vec![ChargeBlock {
                q_left,
                phys,
                rows: 1,
                cols: 1,
                data: vec![val],
            }],
        }
    }

    #[inline]
    pub(super) fn get(&self, q_left: Q, phys: u8) -> Option<&ChargeBlock<Q>> {
        self.blocks
            .binary_search_by_key(&(q_left, phys), |b| (b.q_left, b.phys))
            .ok()
            .map(|idx| &self.blocks[idx])
    }

    pub(super) fn sort(&mut self) {
        self.blocks.sort_unstable_by_key(|b| (b.q_left, b.phys));
    }
}

/// Persistent scratch per worker allocated once per symmetry run and reused across layers.
#[derive(Default)]
pub(super) struct U1WorkerScratch {
    pub(super) svd: SvdWorkspace,
    pub(super) qr: ThinQr,
    pub(super) theta_col: Vec<Complex64>,
    pub(super) x_row: Vec<Complex64>,
    pub(super) p01: Vec<Complex64>,
    pub(super) p10: Vec<Complex64>,
    pub(super) b_left: Vec<Complex64>,
    pub(super) a_right: Vec<Complex64>,
    pub(super) inv_lam: Vec<f64>,
}

/// Truncation accounting returned by one parallel layer.
pub(super) struct LayerReport {
    pub(super) peak_bond: usize,
    pub(super) sum_rel_d: f64,
    pub(super) sum_abs_delta: f64,
    pub(super) min_bond_norm: f64,
    pub(super) used_gram_evd: bool,
}

/// Scheduling metadata for one two-site sector task.
#[derive(Clone, Copy)]
pub(super) struct TaskDesc {
    pub(super) pair_idx: usize,
    pub(super) left_site: usize,
    pub(super) flops: usize,
}

#[derive(Default)]
pub(super) struct SectorSvdOut<Q> {
    pub(super) q_m: Q,
    pub(super) q_l1: Option<Q>,
    pub(super) q_r1: Option<Q>,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) d_l0: usize,
    pub(super) d_l1: usize,
    pub(super) d_r0: usize,
    pub(super) d_r1: usize,
    pub(super) u: Vec<Complex64>,
    pub(super) s: Vec<f64>,
    pub(super) vt: Vec<Complex64>,
    pub(super) x_mat: Vec<Complex64>,
    pub(super) y_mat: Vec<Complex64>,
    pub(super) used_gram_evd: bool,
}

pub(super) struct SectorUpdateOut<Q> {
    pub(super) q_m: Q,
    pub(super) left_blocks: Vec<ChargeBlock<Q>>,
    pub(super) right_blocks_k: Vec<ChargeBlock<Q>>,
    pub(super) left_blocks_k1: Vec<ChargeBlock<Q>>,
    pub(super) right_blocks_k1: Vec<ChargeBlock<Q>>,
    pub(super) lambda_s: Vec<f64>,
}

#[inline]
pub(super) fn add_scaled_submatrix(
    dst: &mut [Complex64],
    dst_stride: usize,
    offset: (usize, usize),
    src: &[Complex64],
    shape: (usize, usize),
    coeff: Complex64,
) {
    if coeff == ZERO {
        return;
    }
    let (row_off, col_off) = offset;
    let (rows, cols) = shape;
    for r in 0..rows {
        let d_row = &mut dst
            [(row_off + r) * dst_stride + col_off..(row_off + r) * dst_stride + col_off + cols];
        let s_row = &src[r * cols..(r + 1) * cols];
        if coeff == ONE {
            for (d, &s) in d_row.iter_mut().zip(s_row) {
                *d += s;
            }
        } else {
            for (d, &s) in d_row.iter_mut().zip(s_row) {
                *d += coeff * s;
            }
        }
    }
}

/// Closed-form SVD for `1x1`, `1xN`, `Nx1`, and `2x2` blocks, falling back to
/// sequential Gram-EVD (when conditioned) or workspace Jacobi/faer SVD for larger sectors.
#[inline]
pub(super) fn svd_small_or_ws(
    m: usize,
    n: usize,
    svd_epsilon: f64,
    max_bond_dim: usize,
    ws: &mut U1WorkerScratch,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>, bool) {
    let theta = &ws.theta_col[..m * n];
    if m == 1 && n == 1 {
        let z = theta[0];
        let norm = z.norm();
        let u_val = if norm > 0.0 { z / norm } else { ONE };
        return (vec![u_val], vec![norm], vec![ONE], false);
    }
    if m == 1 {
        let norm_sq: f64 = theta[..n].iter().map(Complex64::norm_sqr).sum();
        let norm = norm_sq.sqrt();
        let mut vt = vec![ZERO; n];
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for (dst, &src) in vt.iter_mut().zip(&theta[..n]) {
                *dst = src * inv;
            }
        } else {
            vt[0] = ONE;
        }
        return (vec![ONE], vec![norm], vt, false);
    }
    if n == 1 {
        let norm_sq: f64 = theta[..m].iter().map(Complex64::norm_sqr).sum();
        let norm = norm_sq.sqrt();
        let mut u = vec![ZERO; m];
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for (dst, &src) in u.iter_mut().zip(&theta[..m]) {
                *dst = src * inv;
            }
        } else {
            u[0] = ONE;
        }
        return (u, vec![norm], vec![ONE], false);
    }
    if m == 2 && n == 2 {
        let (u, s, vt) = svd_2x2_exact(theta);
        return (u, s, vt, false);
    }
    #[cfg(feature = "parallel")]
    if let Some(chi) = try_gram_evd_factor_seq(
        &mut ws.svd,
        &theta[..m * n],
        m,
        n,
        svd_epsilon,
        max_bond_dim,
    ) {
        let rank = m.min(n);
        return (
            ws.svd.result.u[..m * chi].to_vec(),
            ws.svd.result.s[..rank].to_vec(),
            ws.svd.result.vt[..chi * n].to_vec(),
            true,
        );
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (svd_epsilon, max_bond_dim);
    svd_with_workspace_seq(&mut ws.svd, &theta[..m * n], m, n);
    let rank = m.min(n);
    (
        ws.svd.result.u[..m * rank].to_vec(),
        ws.svd.result.s[..rank].to_vec(),
        ws.svd.result.vt[..rank * n].to_vec(),
        false,
    )
}

/// Exact single-rotation one-sided Jacobi SVD for column-major `2x2` complex matrices.
#[inline]
fn svd_2x2_exact(a: &[Complex64]) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>) {
    let mut w0 = [a[0], a[1]];
    let mut w1 = [a[2], a[3]];
    let mut v0 = [ONE, ZERO];
    let mut v1 = [ZERO, ONE];

    let g00 = w0[0].norm_sqr() + w0[1].norm_sqr();
    let g11 = w1[0].norm_sqr() + w1[1].norm_sqr();
    let g01 = w0[0].conj() * w1[0] + w0[1].conj() * w1[1];

    if g01.norm_sqr() > 1e-30 * g00 * g11 {
        let beta = g01.norm();
        let pc = (g01 / beta).conj();
        let tau = (g11 - g00) / (2.0 * beta);
        let t = if tau >= 0.0 {
            -1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let c_cx = Complex64::new(c, 0.0);
        let s_cx = Complex64::new(s, 0.0);

        for (p_ref, q_ref) in w0.iter_mut().zip(&mut w1) {
            let p = *p_ref;
            let q = *q_ref;
            *p_ref = c_cx * p + s_cx * pc * q;
            *q_ref = -s_cx * p + c_cx * pc * q;
        }
        v0 = [c_cx, s_cx * pc];
        v1 = [-s_cx, c_cx * pc];
    }

    let mut s0 = (w0[0].norm_sqr() + w0[1].norm_sqr()).sqrt();
    let mut s1 = (w1[0].norm_sqr() + w1[1].norm_sqr()).sqrt();
    if s1 > s0 {
        std::mem::swap(&mut s0, &mut s1);
        std::mem::swap(&mut w0, &mut w1);
        std::mem::swap(&mut v0, &mut v1);
    }

    let u0 = if s0 > 0.0 {
        [w0[0] / s0, w0[1] / s0]
    } else {
        [ONE, ZERO]
    };

    // Re-orthogonalize the second column against `u0` before normalizing so nearly
    // rank-deficient 2x2 blocks preserve full orthogonality.
    let u1 = if s1 > 1e-14 * s0 {
        let proj = u0[0].conj() * w1[0] + u0[1].conj() * w1[1];
        let o0 = w1[0] - proj * u0[0];
        let o1 = w1[1] - proj * u0[1];
        let o_norm = (o0.norm_sqr() + o1.norm_sqr()).sqrt();
        if o_norm > 0.0 {
            [o0 / o_norm, o1 / o_norm]
        } else {
            [-u0[1].conj(), u0[0].conj()]
        }
    } else {
        [-u0[1].conj(), u0[0].conj()]
    };

    let u = vec![u0[0], u0[1], u1[0], u1[1]];
    let s = vec![s0, s1];
    let vt = vec![v0[0].conj(), v0[1].conj(), v1[0].conj(), v1[1].conj()];
    (u, s, vt)
}

/// Scale `ws.x_row[..m * n]` by left bond `lambda_k`, run sector Gram-EVD/SVD, and pack
/// `SectorSvdOut<Q>`. Saves `x_mat` only when `left_site > 0` and `lambda_k` is ill-conditioned.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn finish_sector_svd<Q: Copy + Ord>(
    left_site: usize,
    lambda_k: &BondLambda<Q>,
    q_m: Q,
    q_l1: Option<Q>,
    q_r1: Option<Q>,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
    y_mat: Vec<Complex64>,
    svd_epsilon: f64,
    max_bond_dim: usize,
    ws: &mut U1WorkerScratch,
) -> SectorSvdOut<Q> {
    let m = d_l0 + d_l1;
    let n = d_r0 + d_r1;
    let lam0 = if d_l0 > 0 { lambda_k.get(q_m) } else { None };
    let lam1 = if d_l1 > 0 {
        q_l1.and_then(|q| lambda_k.get(q))
    } else {
        None
    };
    let need_x_mat = left_site > 0 && !sector_lambda_pair_conditioned(lam0, lam1);
    let x_mat = if need_x_mat {
        ws.x_row[..m * n].to_vec()
    } else {
        Vec::new()
    };

    {
        let x_slice = &ws.x_row[..m * n];
        let theta = scratch_slice(&mut ws.theta_col, m * n);
        for col in 0..n {
            let base = col * m;
            if let Some(l0) = lam0 {
                for r0 in 0..d_l0 {
                    theta[base + r0] = x_slice[r0 * n + col] * l0[r0];
                }
            }
            if let Some(l1) = lam1 {
                for r1 in 0..d_l1 {
                    theta[base + d_l0 + r1] = x_slice[(d_l0 + r1) * n + col] * l1[r1];
                }
            }
        }
    }

    let (u, s, vt, used_gram_evd) = svd_small_or_ws(m, n, svd_epsilon, max_bond_dim, ws);

    SectorSvdOut {
        q_m,
        q_l1,
        q_r1,
        m,
        n,
        d_l0,
        d_l1,
        d_r0,
        d_r1,
        u,
        s,
        vt,
        x_mat,
        y_mat,
        used_gram_evd,
    }
}

pub(super) fn run_sector_update<Q: Copy + Ord>(
    n_sites: usize,
    left_site: usize,
    lambda_k: &BondLambda<Q>,
    lambda_k2: &BondLambda<Q>,
    svd: &SectorSvdOut<Q>,
    r: usize,
    ws: &mut U1WorkerScratch,
) -> SectorUpdateOut<Q> {
    let mut out = SectorUpdateOut {
        q_m: svd.q_m,
        left_blocks: Vec::with_capacity(2),
        right_blocks_k: Vec::with_capacity(2),
        left_blocks_k1: Vec::with_capacity(2),
        right_blocks_k1: Vec::with_capacity(2),
        lambda_s: svd.s[..r].to_vec(),
    };
    let m = svd.m;
    let n = svd.n;

    // left[k] = U[:, 0..r]
    if svd.d_l0 > 0 {
        let mut data = vec![ZERO; svd.d_l0 * r];
        for r0 in 0..svd.d_l0 {
            for c in 0..r {
                data[r0 * r + c] = svd.u[c * m + r0];
            }
        }
        out.left_blocks.push(ChargeBlock {
            q_left: svd.q_m,
            phys: 0,
            rows: svd.d_l0,
            cols: r,
            data,
        });
    }
    if svd.d_l1 > 0 {
        let q_prev = svd.q_l1.expect("q_l1 present when d_l1 > 0");
        let mut data = vec![ZERO; svd.d_l1 * r];
        for r1 in 0..svd.d_l1 {
            for c in 0..r {
                data[r1 * r + c] = svd.u[c * m + svd.d_l0 + r1];
            }
        }
        out.left_blocks.push(ChargeBlock {
            q_left: q_prev,
            phys: 1,
            rows: svd.d_l1,
            cols: r,
            data,
        });
    }

    // right[k + 1] = Vt[0..r, :]
    if svd.d_r0 > 0 {
        let mut data = vec![ZERO; r * svd.d_r0];
        for c in 0..r {
            data[c * svd.d_r0..(c + 1) * svd.d_r0]
                .copy_from_slice(&svd.vt[c * n..c * n + svd.d_r0]);
        }
        out.right_blocks_k1.push(ChargeBlock {
            q_left: svd.q_m,
            phys: 0,
            rows: r,
            cols: svd.d_r0,
            data,
        });
    }
    if svd.d_r1 > 0 {
        let mut data = vec![ZERO; r * svd.d_r1];
        for c in 0..r {
            data[c * svd.d_r1..(c + 1) * svd.d_r1]
                .copy_from_slice(&svd.vt[c * n + svd.d_r0..c * n + n]);
        }
        out.right_blocks_k1.push(ChargeBlock {
            q_left: svd.q_m,
            phys: 1,
            rows: r,
            cols: svd.d_r1,
            data,
        });
    }

    // right[k] = U * S (boundary k == 0), Lambda[k]^{-1} * U * S (conditioned), or X * V.
    let b_left = scratch_slice(&mut ws.b_left, m * r);
    if left_site == 0 {
        for row in 0..m {
            for c in 0..r {
                b_left[row * r + c] = svd.u[c * m + row] * svd.s[c];
            }
        }
    } else if svd.x_mat.is_empty() {
        let inv_lam = scratch_slice(&mut ws.inv_lam, m);
        if svd.d_l0 > 0 {
            let l0 = lambda_k.get(svd.q_m).expect("lambda[k] sector present");
            for (dst, &v) in inv_lam[..svd.d_l0].iter_mut().zip(l0) {
                *dst = 1.0 / v;
            }
        }
        if svd.d_l1 > 0 {
            let q_prev = svd.q_l1.expect("q_l1 present when d_l1 > 0");
            let l1 = lambda_k.get(q_prev).expect("lambda[k] sector present");
            for (dst, &v) in inv_lam[svd.d_l0..m].iter_mut().zip(l1) {
                *dst = 1.0 / v;
            }
        }
        for row in 0..m {
            let inv = inv_lam[row];
            let dst_row = &mut b_left[row * r..(row + 1) * r];
            for (c, dst) in dst_row.iter_mut().enumerate() {
                *dst = svd.u[c * m + row] * (svd.s[c] * inv);
            }
        }
    } else {
        gemm_nh_seq(b_left, &svd.x_mat, &svd.vt[..r * n], m, n, r);
    }
    if svd.d_l0 > 0 {
        out.right_blocks_k.push(ChargeBlock {
            q_left: svd.q_m,
            phys: 0,
            rows: svd.d_l0,
            cols: r,
            data: b_left[..svd.d_l0 * r].to_vec(),
        });
    }
    if svd.d_l1 > 0 {
        let q_prev = svd.q_l1.expect("q_l1 present when d_l1 > 0");
        out.right_blocks_k.push(ChargeBlock {
            q_left: q_prev,
            phys: 1,
            rows: svd.d_l1,
            cols: r,
            data: b_left[svd.d_l0 * r..m * r].to_vec(),
        });
    }

    // left[k + 1] = S * Vt (boundary k + 1 == n - 1), S * Vt * Lambda[k + 2]^{-1}
    // (conditioned), or U^H * Y.
    let a_right = scratch_slice(&mut ws.a_right, r * n);
    if left_site + 1 == n_sites - 1 {
        for c in 0..r {
            let sc = svd.s[c];
            for col in 0..n {
                a_right[c * n + col] = svd.vt[c * n + col] * sc;
            }
        }
    } else if svd.y_mat.is_empty() {
        let inv_lam = scratch_slice(&mut ws.inv_lam, n);
        if svd.d_r0 > 0 {
            let r0 = lambda_k2
                .get(svd.q_m)
                .expect("lambda[k + 2] sector present");
            for (dst, &v) in inv_lam[..svd.d_r0].iter_mut().zip(r0) {
                *dst = 1.0 / v;
            }
        }
        if svd.d_r1 > 0 {
            let q_next = svd.q_r1.expect("q_r1 present when d_r1 > 0");
            let r1 = lambda_k2.get(q_next).expect("lambda[k + 2] sector present");
            for (dst, &v) in inv_lam[svd.d_r0..n].iter_mut().zip(r1) {
                *dst = 1.0 / v;
            }
        }
        for c in 0..r {
            let sc = svd.s[c];
            let src_row = &svd.vt[c * n..(c + 1) * n];
            let dst_row = &mut a_right[c * n..(c + 1) * n];
            for col in 0..n {
                dst_row[col] = src_row[col] * (sc * inv_lam[col]);
            }
        }
    } else {
        gemm_col_adj_row_seq(a_right, &svd.u[..r * m], &svd.y_mat, m, r, n);
    }
    if svd.d_r0 > 0 {
        let mut data = vec![ZERO; r * svd.d_r0];
        for c in 0..r {
            data[c * svd.d_r0..(c + 1) * svd.d_r0]
                .copy_from_slice(&a_right[c * n..c * n + svd.d_r0]);
        }
        out.left_blocks_k1.push(ChargeBlock {
            q_left: svd.q_m,
            phys: 0,
            rows: r,
            cols: svd.d_r0,
            data,
        });
    }
    if svd.d_r1 > 0 {
        let mut data = vec![ZERO; r * svd.d_r1];
        for c in 0..r {
            data[c * svd.d_r1..(c + 1) * svd.d_r1]
                .copy_from_slice(&a_right[c * n + svd.d_r0..c * n + n]);
        }
        out.left_blocks_k1.push(ChargeBlock {
            q_left: svd.q_m,
            phys: 1,
            rows: r,
            cols: svd.d_r1,
            data,
        });
    }

    out
}

/// Dispatch `work_count` independent items across persistent worker workspaces using a
/// lock-free dynamic queue (LPT when the caller sorts items descending by weight).
pub(super) fn dispatch_dynamic<F>(work_count: usize, workspaces: &mut [U1WorkerScratch], work: F)
where
    F: Fn(usize, &mut U1WorkerScratch) + Sync,
{
    if work_count == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    if workspaces.len() > 1 && work_count > 1 {
        let next = AtomicUsize::new(0);
        let active = workspaces.len().min(work_count);
        workspaces[..active].par_iter_mut().for_each(|ws| {
            loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= work_count {
                    break;
                }
                work(idx, ws);
            }
        });
        return;
    }
    let ws = &mut workspaces[0];
    for idx in 0..work_count {
        work(idx, ws);
    }
}

/// Apply a diagonal single-qubit unitary `diag(d[0], d[1])` to `site` in place.
pub(super) fn apply_diag_1q_sites<Q>(
    left: &mut [SiteBlocks<Q>],
    right: &mut [SiteBlocks<Q>],
    site: usize,
    d: [Complex64; 2],
) {
    for blk in &mut left[site].blocks {
        let phase = d[usize::from(blk.phys)];
        if phase != ONE {
            for z in &mut blk.data {
                *z *= phase;
            }
        }
    }
    for blk in &mut right[site].blocks {
        let phase = d[usize::from(blk.phys)];
        if phase != ONE {
            for z in &mut blk.data {
                *z *= phase;
            }
        }
    }
}

/// Generic 3-stage parallel Hastings TEBD driver parameterized over charge key `Q`.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_sector_tasks<Q, F>(
    n_sites: usize,
    left: &mut [SiteBlocks<Q>],
    right: &mut [SiteBlocks<Q>],
    lambda: &mut [BondLambda<Q>],
    pair_sites: &[usize],
    task_descs: &[TaskDesc],
    workspace_elems: u128,
    max_bond_dim: usize,
    svd_epsilon: f64,
    workspace_cap: u128,
    limits: &ResolvedLimits,
    workspaces: &mut [U1WorkerScratch],
    run_svd: F,
) -> Result<LayerReport>
where
    Q: Copy + Ord + Default + Send + Sync,
    F: Fn(
            &[SiteBlocks<Q>],
            &[SiteBlocks<Q>],
            &[BondLambda<Q>],
            usize,
            &mut U1WorkerScratch,
        ) -> SectorSvdOut<Q>
        + Sync,
{
    if workspace_elems > workspace_cap {
        return Err(crate::backend::workspace_allocation_error(
            "mps",
            "two-qubit gate application",
            workspace_elems,
            limits,
        ));
    }

    let num_pairs = pair_sites.len();
    let num_tasks = task_descs.len();

    // Stage A: parallel sector SVDs in LPT order so fast cores absorb the tail.
    let mut order: Vec<usize> = (0..num_tasks).collect();
    order.sort_unstable_by(|&a, &b| task_descs[b].flops.cmp(&task_descs[a].flops));

    let svd_slots: Vec<std::sync::Mutex<Option<SectorSvdOut<Q>>>> = (0..num_tasks)
        .map(|_| std::sync::Mutex::new(None))
        .collect();

    {
        let left_ref: &[SiteBlocks<Q>] = left;
        let right_ref: &[SiteBlocks<Q>] = right;
        let lambda_ref: &[BondLambda<Q>] = lambda;
        dispatch_dynamic(order.len(), workspaces, |pos, ws| {
            let tid = order[pos];
            let res = run_svd(left_ref, right_ref, lambda_ref, tid, ws);
            *svd_slots[tid].lock().unwrap() = Some(res);
        });
    }

    let svd_outs: Vec<SectorSvdOut<Q>> = svd_slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();
    let used_gram_evd = svd_outs.iter().any(|o| o.used_gram_evd);

    // Stage B: deterministic global truncation across sectors per bond.
    let mut pair_tasks: Vec<Vec<usize>> = vec![Vec::new(); num_pairs];
    for (tid, desc) in task_descs.iter().enumerate() {
        pair_tasks[desc.pair_idx].push(tid);
    }

    let mut kept_per_task = vec![0usize; num_tasks];
    let mut peak_bond = 1usize;
    let mut sum_rel_d = 0.0f64;
    let mut sum_abs_delta = 0.0f64;
    let mut min_bond_norm = f64::INFINITY;
    let mut all_s: Vec<(f64, Q, usize, usize)> = Vec::new();

    for tids in &pair_tasks {
        all_s.clear();
        for &tid in tids {
            let svd = &svd_outs[tid];
            for (local_idx, &sv) in svd.s.iter().enumerate() {
                all_s.push((sv, svd.q_m, local_idx, tid));
            }
        }
        if all_s.is_empty() {
            require_weight([0.0, 0.0])?;
        }
        all_s.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let s_max = all_s[0].0;
        let threshold = svd_epsilon * s_max;
        let chi_kept = all_s
            .iter()
            .take_while(|&&(sv, _, _, _)| sv > threshold)
            .count()
            .max(1)
            .min(max_bond_dim)
            .min(all_s.len());

        peak_bond = peak_bond.max(chi_kept);

        let kept_sq: f64 = all_s[..chi_kept].iter().map(|&(sv, _, _, _)| sv * sv).sum();
        min_bond_norm = min_bond_norm.min(kept_sq.sqrt());

        if chi_kept < all_s.len() {
            let disc_sq: f64 = all_s[chi_kept..].iter().map(|&(sv, _, _, _)| sv * sv).sum();
            let total_sq = kept_sq + disc_sq;
            if total_sq > 0.0 {
                sum_rel_d += disc_sq / total_sq;
                sum_abs_delta += disc_sq.sqrt();
            }
        }

        for &(_, _, _, tid) in &all_s[..chi_kept] {
            kept_per_task[tid] += 1;
        }
    }

    // Stage C: parallel Hastings updates (X * V and U^H * Y) for all kept sectors.
    let mut active_tids: Vec<usize> = (0..num_tasks)
        .filter(|&tid| kept_per_task[tid] > 0)
        .collect();
    active_tids.sort_unstable_by(|&a, &b| task_descs[b].flops.cmp(&task_descs[a].flops));

    let upd_slots: Vec<std::sync::Mutex<Option<SectorUpdateOut<Q>>>> = (0..active_tids.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();

    {
        let lambda_ref: &[BondLambda<Q>] = lambda;
        dispatch_dynamic(active_tids.len(), workspaces, |pos, ws| {
            let tid = active_tids[pos];
            let left_site = task_descs[tid].left_site;
            let res = run_sector_update(
                n_sites,
                left_site,
                &lambda_ref[left_site],
                &lambda_ref[left_site + 2],
                &svd_outs[tid],
                kept_per_task[tid],
                ws,
            );
            *upd_slots[pos].lock().unwrap() = Some(res);
        });
    }

    let mut new_left_k: Vec<SiteBlocks<Q>> =
        (0..num_pairs).map(|_| SiteBlocks::default()).collect();
    let mut new_right_k: Vec<SiteBlocks<Q>> =
        (0..num_pairs).map(|_| SiteBlocks::default()).collect();
    let mut new_left_k1: Vec<SiteBlocks<Q>> =
        (0..num_pairs).map(|_| SiteBlocks::default()).collect();
    let mut new_right_k1: Vec<SiteBlocks<Q>> =
        (0..num_pairs).map(|_| SiteBlocks::default()).collect();
    let mut new_lambda: Vec<Vec<(Q, Vec<f64>)>> = vec![Vec::new(); num_pairs];

    for (pos, slot) in upd_slots.into_iter().enumerate() {
        let tid = active_tids[pos];
        let p = task_descs[tid].pair_idx;
        let upd = slot.into_inner().unwrap().unwrap();
        new_left_k[p].blocks.extend(upd.left_blocks);
        new_right_k[p].blocks.extend(upd.right_blocks_k);
        new_left_k1[p].blocks.extend(upd.left_blocks_k1);
        new_right_k1[p].blocks.extend(upd.right_blocks_k1);
        new_lambda[p].push((upd.q_m, upd.lambda_s));
    }

    for (p, &left_site) in pair_sites.iter().enumerate() {
        new_left_k[p].sort();
        new_right_k[p].sort();
        new_left_k1[p].sort();
        new_right_k1[p].sort();
        new_lambda[p].sort_unstable_by_key(|&(q, _)| q);

        left[left_site] = std::mem::take(&mut new_left_k[p]);
        right[left_site] = std::mem::take(&mut new_right_k[p]);
        left[left_site + 1] = std::mem::take(&mut new_left_k1[p]);
        right[left_site + 1] = std::mem::take(&mut new_right_k1[p]);
        lambda[left_site + 1] = BondLambda {
            sectors: std::mem::take(&mut new_lambda[p]),
        };
    }

    Ok(LayerReport {
        peak_bond,
        sum_rel_d,
        sum_abs_delta,
        min_bond_norm,
        used_gram_evd,
    })
}

pub(super) use super::tebd_canon::{recanonicalize_exact_generic, to_dense_sites_generic};

/// `U(1)` total-`Sz` block-sparse Hastings canonical MPS (`0`-based bond indexing).
///
/// Site `k` sits between left bond `k` and right bond `k + 1`:
/// - `left[k]` holds `A[k] = Lambda[k] * Gamma[k]`
/// - `right[k]` holds `B[k] = Gamma[k] * Lambda[k + 1]`
/// - `lambda[0]` has `{0: [1.0]}`, `lambda[n]` has `{N: [1.0]}`.
pub(super) struct U1Mps {
    pub(super) n: usize,
    pub(super) left: Vec<SiteBlocks<u16>>,
    pub(super) right: Vec<SiteBlocks<u16>>,
    pub(super) lambda: Vec<BondLambda<u16>>,
}

pub(super) struct U1ChargeStep;

impl ChargeStep<u16> for U1ChargeStep {
    #[inline(always)]
    fn q_right(&self, _site: usize, q_left: u16, phys: u8) -> u16 {
        q_left + u16::from(phys)
    }

    #[inline(always)]
    fn q_left_for_one(&self, _site: usize, q_r: u16) -> Option<u16> {
        q_r.checked_sub(1)
    }
}

#[derive(Clone, Copy)]
struct U1SectorTask {
    left_site: usize,
    gate: U1Gate2q,
    q_m: u16,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_two_site_sector(
    s_left: &SiteBlocks<u16>,
    s_right: &SiteBlocks<u16>,
    gate: U1Gate2q,
    q_m: u16,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
    out: &mut Vec<Complex64>,
    p01: &mut Vec<Complex64>,
    p10: &mut Vec<Complex64>,
) {
    let m = d_l0 + d_l1;
    let n = d_r0 + d_r1;
    out.clear();
    out.resize(m * n, ZERO);

    // Quadrant (0, 0): q_L = q_m, q_R = q_m, inner bond q_m.
    if d_l0 > 0
        && d_r0 > 0
        && let (Some(bl), Some(br)) = (s_left.get(q_m, 0), s_right.get(q_m, 0))
    {
        debug_assert_eq!(bl.cols, br.rows);
        let prod = scratch_slice(p01, d_l0 * d_r0);
        gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r0);
        add_scaled_submatrix(out, n, (0, 0), prod, (d_l0, d_r0), gate.g00);
    }

    // Quadrant (0, 1): q_L = q_m, q_R = q_m + 1.
    if d_l0 > 0 && d_r1 > 0 {
        if let (Some(bl), Some(br)) = (s_left.get(q_m, 0), s_right.get(q_m, 1)) {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l0 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (0, d_r0), prod, (d_l0, d_r1), gate.g_mid[0][0]);
        }
        if !gate.is_diagonal
            && gate.g_mid[0][1] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 1), s_right.get(q_m + 1, 0))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l0 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (0, d_r0), prod, (d_l0, d_r1), gate.g_mid[0][1]);
        }
    }

    // Quadrant (1, 0): q_L = q_m - 1, q_R = q_m.
    if d_l1 > 0 && d_r0 > 0 {
        let q_prev = q_m - 1;
        if !gate.is_diagonal
            && gate.g_mid[1][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_prev, 0), s_right.get(q_prev, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l1 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (d_l0, 0), prod, (d_l1, d_r0), gate.g_mid[1][0]);
        }
        if let (Some(bl), Some(br)) = (s_left.get(q_prev, 1), s_right.get(q_m, 0)) {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l1 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (d_l0, 0), prod, (d_l1, d_r0), gate.g_mid[1][1]);
        }
    }

    // Quadrant (1, 1): q_L = q_m - 1, q_R = q_m + 1, inner bond q_m.
    if d_l1 > 0 && d_r1 > 0 {
        let q_prev = q_m - 1;
        if let (Some(bl), Some(br)) = (s_left.get(q_prev, 1), s_right.get(q_m, 1)) {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l1 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (d_l0, d_r0), prod, (d_l1, d_r1), gate.g11);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_u1_sector_svd(
    n_sites: usize,
    left: &[SiteBlocks<u16>],
    right: &[SiteBlocks<u16>],
    lambda: &[BondLambda<u16>],
    task: U1SectorTask,
    svd_epsilon: f64,
    max_bond_dim: usize,
    ws: &mut U1WorkerScratch,
) -> SectorSvdOut<u16> {
    let k = task.left_site;
    let m = task.d_l0 + task.d_l1;
    let n = task.d_r0 + task.d_r1;
    ws.x_row.clear();
    ws.x_row.reserve(m * n);
    build_two_site_sector(
        &right[k],
        &right[k + 1],
        task.gate,
        task.q_m,
        task.d_l0,
        task.d_l1,
        task.d_r0,
        task.d_r1,
        &mut ws.x_row,
        &mut ws.p01,
        &mut ws.p10,
    );

    let q_r1 = task.q_m + 1;
    let lam_r0 = if task.d_r0 > 0 {
        lambda[k + 2].get(task.q_m)
    } else {
        None
    };
    let lam_r1 = if task.d_r1 > 0 {
        lambda[k + 2].get(q_r1)
    } else {
        None
    };
    let need_y = k + 1 < n_sites - 1 && !sector_lambda_pair_conditioned(lam_r0, lam_r1);

    let mut y_mat = Vec::new();
    if need_y {
        build_two_site_sector(
            &left[k],
            &left[k + 1],
            task.gate,
            task.q_m,
            task.d_l0,
            task.d_l1,
            task.d_r0,
            task.d_r1,
            &mut y_mat,
            &mut ws.p01,
            &mut ws.p10,
        );
    }

    finish_sector_svd(
        k,
        &lambda[k],
        task.q_m,
        task.q_m.checked_sub(1),
        Some(q_r1),
        task.d_l0,
        task.d_l1,
        task.d_r0,
        task.d_r1,
        y_mat,
        svd_epsilon,
        max_bond_dim,
        ws,
    )
}

impl U1Mps {
    /// Construct the exact computational-basis product state `|init_bits>`.
    pub(super) fn from_basis_bits(init_bits: &[u8]) -> Self {
        let n = init_bits.len();
        let mut lambda = Vec::with_capacity(n + 1);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        let mut charge = 0u16;
        lambda.push(BondLambda::from_single(0, vec![1.0]));
        for &bit in init_bits {
            left.push(SiteBlocks::from_single(charge, bit, ONE));
            right.push(SiteBlocks::from_single(charge, bit, ONE));
            charge += u16::from(bit);
            lambda.push(BondLambda::from_single(charge, vec![1.0]));
        }
        Self {
            n,
            left,
            right,
            lambda,
        }
    }

    /// Apply a diagonal single-qubit unitary `diag(d[0], d[1])` to `site` in place.
    pub(super) fn apply_diag_1q(&mut self, site: usize, d: [Complex64; 2]) {
        apply_diag_1q_sites(&mut self.left, &mut self.right, site, d);
    }

    /// Apply one disjoint layer of adjacent two-qubit `U(1)` gates via Hastings
    /// inversion-free parallel TEBD.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_layer(
        &mut self,
        layer: &U1Layer,
        max_bond_dim: usize,
        svd_epsilon: f64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<LayerReport> {
        let mut tasks = Vec::new();
        let mut task_descs = Vec::new();
        let mut left_qs = Vec::new();
        let mut workspace_elems = 0u128;

        for (pair_idx, &(left_site, gate)) in layer.gates.iter().enumerate() {
            left_qs.clear();
            for &(ql, _) in &self.lambda[left_site].sectors {
                left_qs.push(ql);
                left_qs.push(ql + 1);
            }
            left_qs.sort_unstable();
            left_qs.dedup();

            for &q_m in &left_qs {
                let d_r0 = self.lambda[left_site + 2].dim(q_m);
                let d_r1 = self.lambda[left_site + 2].dim(q_m + 1);
                let n = d_r0 + d_r1;
                if n == 0 {
                    continue;
                }
                let d_l0 = self.lambda[left_site].dim(q_m);
                let d_l1 = if q_m > 0 {
                    self.lambda[left_site].dim(q_m - 1)
                } else {
                    0
                };
                let m = d_l0 + d_l1;
                if m == 0 {
                    continue;
                }
                workspace_elems = workspace_elems.saturating_add(20u128 * m as u128 * n as u128);
                let k_min = m.min(n);
                tasks.push(U1SectorTask {
                    left_site,
                    gate,
                    q_m,
                    d_l0,
                    d_l1,
                    d_r0,
                    d_r1,
                });
                task_descs.push(TaskDesc {
                    pair_idx,
                    left_site,
                    flops: m.saturating_mul(n).saturating_mul(k_min),
                });
            }
        }

        let pair_sites: Vec<usize> = layer.gates.iter().map(|&(s, _)| s).collect();
        let n_sites = self.n;
        execute_sector_tasks(
            n_sites,
            &mut self.left,
            &mut self.right,
            &mut self.lambda,
            &pair_sites,
            &task_descs,
            workspace_elems,
            max_bond_dim,
            svd_epsilon,
            workspace_cap,
            limits,
            workspaces,
            |left, right, lambda, tid, ws| {
                run_u1_sector_svd(
                    n_sites,
                    left,
                    right,
                    lambda,
                    tasks[tid],
                    svd_epsilon,
                    max_bond_dim,
                    ws,
                )
            },
        )
    }

    /// Restore exact left and right isometries, `Lambda[k] B[k] = A[k] Lambda[k+1]`
    /// coupling, and unit norm without `Lambda` inversion when a deeply truncated chain
    /// nears the underflow floor.
    pub(super) fn recanonicalize_exact(
        &mut self,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<()> {
        recanonicalize_exact_generic(
            self.n,
            &mut self.left,
            &mut self.right,
            &mut self.lambda,
            &U1ChargeStep,
            workspaces,
        )
    }

    /// Materialize the `U(1)` block-sparse MPS into dense `SiteTensor`s from `self.right`,
    /// folding `global_phase` into site 0.
    pub(super) fn to_dense_sites(
        &self,
        global_phase: Complex64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
    ) -> Result<Vec<SiteTensor>> {
        to_dense_sites_generic(
            self.n,
            &self.right,
            &self.lambda,
            false,
            &U1ChargeStep,
            global_phase,
            None,
            workspace_cap,
            limits,
            "U(1) dense materialization",
        )
    }
}
