//! Block-sparse Hastings canonical MPS primitives parameterized over charge key `Q`,
//! plus the specialized single-`U(1)` (`u16`) contraction kernel and TEBD engine.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::detect::{U1Gate2q, U1Layer};
use crate::backend::gemm::{gemm_col_adj_row_seq, gemm_nh_seq, gemm_nn_seq};
use crate::backend::mps::svd::{SvdWorkspace, ThinQr, scratch_slice, svd_with_workspace_seq};
use crate::backend::mps::{ONE, SiteTensor, ZERO, require_weight};
use crate::error::Result;
use crate::limits::ResolvedLimits;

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
    pub(super) p01: Vec<Complex64>,
    pub(super) p10: Vec<Complex64>,
    pub(super) b_left: Vec<Complex64>,
    pub(super) a_right: Vec<Complex64>,
}

/// Truncation accounting returned by one parallel layer.
pub(super) struct LayerReport {
    pub(super) peak_bond: usize,
    pub(super) sum_rel_d: f64,
    pub(super) sum_abs_delta: f64,
    pub(super) min_bond_norm: f64,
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

/// Closed-form SVD for `1x1`, `1xN`, `Nx1`, and `2x2` blocks, falling back to the
/// workspace Jacobi/faer SVD for larger sectors.
#[inline]
pub(super) fn svd_small_or_ws(
    m: usize,
    n: usize,
    ws: &mut U1WorkerScratch,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>) {
    let theta = &ws.theta_col[..m * n];
    if m == 1 && n == 1 {
        let z = theta[0];
        let norm = z.norm();
        let u_val = if norm > 0.0 { z / norm } else { ONE };
        return (vec![u_val], vec![norm], vec![ONE]);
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
        return (vec![ONE], vec![norm], vt);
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
        return (u, vec![norm], vec![ONE]);
    }
    if m == 2 && n == 2 {
        return svd_2x2_exact(theta);
    }
    svd_with_workspace_seq(&mut ws.svd, &theta[..m * n], m, n);
    let rank = m.min(n);
    (
        ws.svd.result.u[..m * rank].to_vec(),
        ws.svd.result.s[..rank].to_vec(),
        ws.svd.result.vt[..rank * n].to_vec(),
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

/// Scale `x_mat` by left bond `lambda_k`, run sector SVD, and pack `SectorSvdOut<Q>`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn finish_sector_svd<Q: Copy + Ord>(
    left_site: usize,
    lambda_k: &BondLambda<Q>,
    q_m: Q,
    q_l1: Option<Q>,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
    mut x_mat: Vec<Complex64>,
    y_mat: Vec<Complex64>,
    ws: &mut U1WorkerScratch,
) -> SectorSvdOut<Q> {
    let m = d_l0 + d_l1;
    let n = d_r0 + d_r1;
    let theta = scratch_slice(&mut ws.theta_col, m * n);
    let lam0 = if d_l0 > 0 { lambda_k.get(q_m) } else { None };
    let lam1 = if d_l1 > 0 {
        q_l1.and_then(|q| lambda_k.get(q))
    } else {
        None
    };
    for col in 0..n {
        let base = col * m;
        if let Some(l0) = lam0 {
            for r0 in 0..d_l0 {
                theta[base + r0] = x_mat[r0 * n + col] * l0[r0];
            }
        }
        if let Some(l1) = lam1 {
            for r1 in 0..d_l1 {
                theta[base + d_l0 + r1] = x_mat[(d_l0 + r1) * n + col] * l1[r1];
            }
        }
    }

    let (u, s, vt) = svd_small_or_ws(m, n, ws);

    if left_site == 0 {
        x_mat.clear();
    }

    SectorSvdOut {
        q_m,
        q_l1,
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
    }
}

pub(super) fn run_sector_update<Q: Copy>(
    n_sites: usize,
    left_site: usize,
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

    // right[k] = U * S (boundary k == 0) or X * V (interior)
    let b_left = scratch_slice(&mut ws.b_left, m * r);
    if left_site == 0 {
        for row in 0..m {
            for c in 0..r {
                b_left[row * r + c] = svd.u[c * m + row] * svd.s[c];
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

    // left[k + 1] = S * Vt (boundary k + 1 == n - 1) or U^H * Y (interior)
    let a_right = scratch_slice(&mut ws.a_right, r * n);
    if left_site + 1 == n_sites - 1 {
        for c in 0..r {
            let sc = svd.s[c];
            for col in 0..n {
                a_right[c * n + col] = svd.vt[c * n + col] * sc;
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

    dispatch_dynamic(active_tids.len(), workspaces, |pos, ws| {
        let tid = active_tids[pos];
        let res = run_sector_update(
            n_sites,
            task_descs[tid].left_site,
            &svd_outs[tid],
            kept_per_task[tid],
            ws,
        );
        *upd_slots[pos].lock().unwrap() = Some(res);
    });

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
    })
}

/// Restore exact left and right isometries, `Lambda[k] B[k] = A[k] Lambda[k+1]`
/// coupling, and unit norm without `Lambda` inversion.
pub(super) fn recanonicalize_exact_generic<Q, S>(
    n: usize,
    left: &mut Vec<SiteBlocks<Q>>,
    right: &mut Vec<SiteBlocks<Q>>,
    lambda: &mut [BondLambda<Q>],
    step: &S,
    workspaces: &mut [U1WorkerScratch],
) -> Result<()>
where
    Q: Copy + Ord + Default + Send + Sync,
    S: ChargeStep<Q>,
{
    if n <= 1 {
        return Ok(());
    }

    // Pass 1: left to right block-sparse thin QR on `left[0..n - 1]`.
    let mut cur_left = std::mem::take(left);
    let mut q_sites: Vec<SiteBlocks<Q>> = Vec::with_capacity(n - 1);

    for k in 0..n - 1 {
        let site_k = &cur_left[k];
        let mut right_qs: Vec<Q> = site_k
            .blocks
            .iter()
            .map(|b| step.q_right(k, b.q_left, b.phys))
            .collect();
        right_qs.sort_unstable();
        right_qs.dedup();

        struct QrSectorOut<Q> {
            q_r: Q,
            q_blocks: Vec<ChargeBlock<Q>>,
            r_mat: Vec<Complex64>,
            rank: usize,
            cols: usize,
        }

        impl<Q: Default> Default for QrSectorOut<Q> {
            fn default() -> Self {
                Self {
                    q_r: Q::default(),
                    q_blocks: Vec::new(),
                    r_mat: Vec::new(),
                    rank: 0,
                    cols: 0,
                }
            }
        }

        let qr_slots: Vec<std::sync::Mutex<Option<QrSectorOut<Q>>>> = right_qs
            .iter()
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        dispatch_dynamic(right_qs.len(), workspaces, |idx, ws| {
            let q_r = right_qs[idx];
            let q_l1_opt = step.q_left_for_one(k, q_r);
            let b0 = site_k.get(q_r, 0);
            let b1 = q_l1_opt.and_then(|ql| site_k.get(ql, 1));
            let d_l0 = b0.map_or(0, |b| b.rows);
            let d_l1 = b1.map_or(0, |b| b.rows);
            let cols = b0
                .map(|b| b.cols)
                .or_else(|| b1.map(|b| b.cols))
                .unwrap_or(0);
            let rows = d_l0 + d_l1;
            if rows == 0 || cols == 0 {
                *qr_slots[idx].lock().unwrap() = Some(QrSectorOut::default());
                return;
            }

            let mat = scratch_slice(&mut ws.theta_col, rows * cols);
            for c in 0..cols {
                let base = c * rows;
                if let Some(b) = b0 {
                    for r0 in 0..d_l0 {
                        mat[base + r0] = b.data[r0 * cols + c];
                    }
                }
                if let Some(b) = b1 {
                    for r1 in 0..d_l1 {
                        mat[base + d_l0 + r1] = b.data[r1 * cols + c];
                    }
                }
            }
            ws.qr
                .factorize_seq(&ws.theta_col[..rows * cols], rows, cols);
            let rank = ws.qr.rank;
            if rank == 0 {
                *qr_slots[idx].lock().unwrap() = Some(QrSectorOut::default());
                return;
            }
            let mut q_blocks = Vec::with_capacity(2);
            if d_l0 > 0 {
                let mut data = vec![ZERO; d_l0 * rank];
                for r0 in 0..d_l0 {
                    for c in 0..rank {
                        data[r0 * rank + c] = ws.qr.q[c * rows + r0];
                    }
                }
                q_blocks.push(ChargeBlock {
                    q_left: q_r,
                    phys: 0,
                    rows: d_l0,
                    cols: rank,
                    data,
                });
            }
            if d_l1 > 0 {
                let q_l1 = q_l1_opt.expect("q_l1 present when d_l1 > 0");
                let mut data = vec![ZERO; d_l1 * rank];
                for r1 in 0..d_l1 {
                    for c in 0..rank {
                        data[r1 * rank + c] = ws.qr.q[c * rows + d_l0 + r1];
                    }
                }
                q_blocks.push(ChargeBlock {
                    q_left: q_l1,
                    phys: 1,
                    rows: d_l1,
                    cols: rank,
                    data,
                });
            }
            let r_mat = ws.qr.r[..rank * cols].to_vec();
            *qr_slots[idx].lock().unwrap() = Some(QrSectorOut {
                q_r,
                q_blocks,
                r_mat,
                rank,
                cols,
            });
        });

        let mut q_site = SiteBlocks::default();
        let mut r_map: Vec<(Q, usize, usize, Vec<Complex64>)> = Vec::new();
        for slot in qr_slots {
            let out = slot.into_inner().unwrap().unwrap();
            if out.rank == 0 {
                continue;
            }
            q_site.blocks.extend(out.q_blocks);
            r_map.push((out.q_r, out.rank, out.cols, out.r_mat));
        }
        q_site.sort();
        r_map.sort_unstable_by_key(|&(q, _, _, _)| q);
        q_sites.push(q_site);

        // Absorb R into cur_left[k + 1].
        let mut next_blocks = Vec::with_capacity(cur_left[k + 1].blocks.len());
        for blk in &cur_left[k + 1].blocks {
            if let Ok(pos) = r_map.binary_search_by_key(&blk.q_left, |&(q, _, _, _)| q) {
                let (_, rank, r_cols, ref r_mat) = r_map[pos];
                debug_assert_eq!(r_cols, blk.rows);
                let mut data = vec![ZERO; rank * blk.cols];
                gemm_nn_seq(&mut data, r_mat, &blk.data, rank, r_cols, blk.cols);
                next_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: rank,
                    cols: blk.cols,
                    data,
                });
            }
        }
        cur_left[k + 1] = SiteBlocks {
            blocks: next_blocks,
        };
        cur_left[k + 1].sort();
    }

    // Normalize center at site `n - 1`.
    let mut center_k = std::mem::take(&mut cur_left[n - 1]);
    let norm_sq: f64 = center_k
        .blocks
        .iter()
        .flat_map(|b| b.data.iter())
        .map(Complex64::norm_sqr)
        .sum();
    require_weight([norm_sq, 0.0])?;
    let inv_norm = 1.0 / norm_sq.sqrt();
    for blk in &mut center_k.blocks {
        for z in &mut blk.data {
            *z *= inv_norm;
        }
    }

    // Pass 2: right to left exact block-sparse SVD (`k = n - 1` down to `1`).
    let mut new_left: Vec<SiteBlocks<Q>> = (0..n).map(|_| SiteBlocks::default()).collect();
    let mut new_right: Vec<SiteBlocks<Q>> = (0..n).map(|_| SiteBlocks::default()).collect();
    let mut u_map: Vec<(Q, usize, usize, Vec<Complex64>)> = Vec::new();

    for k in (1..n).rev() {
        let m_k_opt = if k < n - 1 {
            let mut m_blocks = Vec::with_capacity(q_sites[k].blocks.len());
            let mut c_blocks = Vec::with_capacity(q_sites[k].blocks.len());
            for blk in &q_sites[k].blocks {
                let q_r = step.q_right(k, blk.q_left, blk.phys);
                let Ok(pos) = u_map.binary_search_by_key(&q_r, |&(q, _, _, _)| q) else {
                    continue;
                };
                let (_, u_rows, u_cols, ref u_col) = u_map[pos];
                debug_assert_eq!(blk.cols, u_rows);
                let mut m_data = vec![ZERO; blk.rows * u_cols];
                let mut u_row = vec![ZERO; u_rows * u_cols];
                for r in 0..u_rows {
                    for c in 0..u_cols {
                        u_row[r * u_cols + c] = u_col[c * u_rows + r];
                    }
                }
                gemm_nn_seq(&mut m_data, &blk.data, &u_row, blk.rows, u_rows, u_cols);
                let lam_r = lambda[k + 1]
                    .get(q_r)
                    .expect("lambda sector present for active u_map sector");
                let mut c_data = m_data.clone();
                for row in c_data.chunks_exact_mut(u_cols) {
                    for (val, &s) in row.iter_mut().zip(lam_r) {
                        *val *= s;
                    }
                }
                m_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: blk.rows,
                    cols: u_cols,
                    data: m_data,
                });
                c_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: blk.rows,
                    cols: u_cols,
                    data: c_data,
                });
            }
            let mut m_site = SiteBlocks { blocks: m_blocks };
            m_site.sort();
            center_k = SiteBlocks { blocks: c_blocks };
            center_k.sort();
            Some(m_site)
        } else {
            None
        };

        let mut left_qs: Vec<Q> = center_k.blocks.iter().map(|b| b.q_left).collect();
        left_qs.sort_unstable();
        left_qs.dedup();

        #[derive(Default)]
        struct SvdSiteOut<Q> {
            q_l: Q,
            d_l: usize,
            d_r0: usize,
            d_r1: usize,
            u_col: Vec<Complex64>,
            s: Vec<f64>,
            vt: Vec<Complex64>,
        }

        let svd_slots: Vec<std::sync::Mutex<Option<SvdSiteOut<Q>>>> = left_qs
            .iter()
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        dispatch_dynamic(left_qs.len(), workspaces, |idx, ws| {
            let q_l = left_qs[idx];
            let c0 = center_k.get(q_l, 0);
            let c1 = center_k.get(q_l, 1);
            let d_l = c0
                .map(|b| b.rows)
                .or_else(|| c1.map(|b| b.rows))
                .unwrap_or(0);
            let d_r0 = c0.map_or(0, |b| b.cols);
            let d_r1 = c1.map_or(0, |b| b.cols);
            let cols = d_r0 + d_r1;
            if d_l == 0 || cols == 0 {
                *svd_slots[idx].lock().unwrap() = Some(SvdSiteOut::default());
                return;
            }
            let mat = scratch_slice(&mut ws.theta_col, d_l * cols);
            if let Some(b) = c0 {
                for c in 0..d_r0 {
                    let base = c * d_l;
                    for r in 0..d_l {
                        mat[base + r] = b.data[r * d_r0 + c];
                    }
                }
            }
            if let Some(b) = c1 {
                for c in 0..d_r1 {
                    let base = (d_r0 + c) * d_l;
                    for r in 0..d_l {
                        mat[base + r] = b.data[r * d_r1 + c];
                    }
                }
            }
            let (u_col, s, vt) = svd_small_or_ws(d_l, cols, ws);
            *svd_slots[idx].lock().unwrap() = Some(SvdSiteOut {
                q_l,
                d_l,
                d_r0,
                d_r1,
                u_col,
                s,
                vt,
            });
        });

        let outs: Vec<SvdSiteOut<Q>> = svd_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect();

        let mut kept_counts = vec![0usize; outs.len()];
        let mut total_kept = 0usize;
        let mut best_global = (0usize, -1.0f64);
        for (i, o) in outs.iter().enumerate() {
            if let Some(&first_s) = o.s.first()
                && first_s > best_global.1
            {
                best_global = (i, first_s);
            }
            let r = o.s.iter().take_while(|&&sv| sv > 0.0).count();
            kept_counts[i] = r;
            total_kept += r;
        }
        if total_kept == 0 && !outs.is_empty() && !outs[best_global.0].s.is_empty() {
            kept_counts[best_global.0] = 1;
        }

        let mut lam_sectors = Vec::new();
        let mut next_u_map = Vec::new();
        let mut r_site = SiteBlocks::default();
        let mut l_site = SiteBlocks::default();

        for (i, o) in outs.into_iter().enumerate() {
            let r = kept_counts[i];
            if r == 0 {
                continue;
            }
            let cols = o.d_r0 + o.d_r1;
            lam_sectors.push((o.q_l, o.s[..r].to_vec()));

            if o.d_r0 > 0 {
                let mut data = vec![ZERO; r * o.d_r0];
                for c in 0..r {
                    data[c * o.d_r0..(c + 1) * o.d_r0]
                        .copy_from_slice(&o.vt[c * cols..c * cols + o.d_r0]);
                }
                r_site.blocks.push(ChargeBlock {
                    q_left: o.q_l,
                    phys: 0,
                    rows: r,
                    cols: o.d_r0,
                    data,
                });
            }
            if o.d_r1 > 0 {
                let mut data = vec![ZERO; r * o.d_r1];
                for c in 0..r {
                    data[c * o.d_r1..(c + 1) * o.d_r1]
                        .copy_from_slice(&o.vt[c * cols + o.d_r0..c * cols + cols]);
                }
                r_site.blocks.push(ChargeBlock {
                    q_left: o.q_l,
                    phys: 1,
                    rows: r,
                    cols: o.d_r1,
                    data,
                });
            }

            if let Some(ref m_site) = m_k_opt {
                for phys in 0..=1u8 {
                    if let Some(mb) = m_site.get(o.q_l, phys) {
                        let mut data = vec![ZERO; r * mb.cols];
                        gemm_col_adj_row_seq(
                            &mut data,
                            &o.u_col[..o.d_l * r],
                            &mb.data,
                            o.d_l,
                            r,
                            mb.cols,
                        );
                        l_site.blocks.push(ChargeBlock {
                            q_left: o.q_l,
                            phys,
                            rows: r,
                            cols: mb.cols,
                            data,
                        });
                    }
                }
            } else {
                // k == n - 1: left[n - 1] = S * Vt.
                if o.d_r0 > 0 {
                    let mut data = vec![ZERO; r * o.d_r0];
                    for c in 0..r {
                        let sc = o.s[c];
                        for j in 0..o.d_r0 {
                            data[c * o.d_r0 + j] = o.vt[c * cols + j] * sc;
                        }
                    }
                    l_site.blocks.push(ChargeBlock {
                        q_left: o.q_l,
                        phys: 0,
                        rows: r,
                        cols: o.d_r0,
                        data,
                    });
                }
                if o.d_r1 > 0 {
                    let mut data = vec![ZERO; r * o.d_r1];
                    for c in 0..r {
                        let sc = o.s[c];
                        for j in 0..o.d_r1 {
                            data[c * o.d_r1 + j] = o.vt[c * cols + o.d_r0 + j] * sc;
                        }
                    }
                    l_site.blocks.push(ChargeBlock {
                        q_left: o.q_l,
                        phys: 1,
                        rows: r,
                        cols: o.d_r1,
                        data,
                    });
                }
            }

            next_u_map.push((o.q_l, o.d_l, r, o.u_col[..o.d_l * r].to_vec()));
        }

        lam_sectors.sort_unstable_by_key(|&(q, _)| q);
        next_u_map.sort_unstable_by_key(|&(q, _, _, _)| q);
        r_site.sort();
        l_site.sort();

        lambda[k] = BondLambda {
            sectors: lam_sectors,
        };
        new_right[k] = r_site;
        new_left[k] = l_site;
        u_map = next_u_map;
    }

    // Site 0: left[0] = Q_0 * u_map, right[0] = left[0] * lambda[1].
    let mut l0 = SiteBlocks::default();
    let mut r0 = SiteBlocks::default();
    for blk in &q_sites[0].blocks {
        let q_r = step.q_right(0, blk.q_left, blk.phys);
        let Ok(pos) = u_map.binary_search_by_key(&q_r, |&(q, _, _, _)| q) else {
            continue;
        };
        let (_, u_rows, u_cols, ref u_col) = u_map[pos];
        debug_assert_eq!(blk.cols, u_rows);
        let mut u_row = vec![ZERO; u_rows * u_cols];
        for r in 0..u_rows {
            for c in 0..u_cols {
                u_row[r * u_cols + c] = u_col[c * u_rows + r];
            }
        }
        let mut l_data = vec![ZERO; blk.rows * u_cols];
        gemm_nn_seq(&mut l_data, &blk.data, &u_row, blk.rows, u_rows, u_cols);
        let lam_r = lambda[1]
            .get(q_r)
            .expect("lambda[1] sector present for active u_map sector");
        let mut r_data = l_data.clone();
        for row in r_data.chunks_exact_mut(u_cols) {
            for (val, &s) in row.iter_mut().zip(lam_r) {
                *val *= s;
            }
        }
        l0.blocks.push(ChargeBlock {
            q_left: blk.q_left,
            phys: blk.phys,
            rows: blk.rows,
            cols: u_cols,
            data: l_data,
        });
        r0.blocks.push(ChargeBlock {
            q_left: blk.q_left,
            phys: blk.phys,
            rows: blk.rows,
            cols: u_cols,
            data: r_data,
        });
    }
    l0.sort();
    r0.sort();
    new_left[0] = l0;
    new_right[0] = r0;

    *left = new_left;
    *right = new_right;
    Ok(())
}

/// Materialize a block-sparse MPS into dense `SiteTensor`s, folding `global_phase` into
/// site 0 and applying any per-site trailing 1q unitary.
#[allow(clippy::too_many_arguments)]
pub(super) fn to_dense_sites_generic<Q, S>(
    n: usize,
    left: &[SiteBlocks<Q>],
    lambda: &[BondLambda<Q>],
    two_sector_right: bool,
    step: &S,
    global_phase: Complex64,
    post_1q: Option<&[Option<[[Complex64; 2]; 2]>]>,
    workspace_cap: u128,
    limits: &ResolvedLimits,
    context: &str,
) -> Result<Vec<SiteTensor>>
where
    Q: Copy + Ord + Send + Sync,
    S: ChargeStep<Q>,
{
    let mut offsets: Vec<Vec<(Q, usize)>> = Vec::with_capacity(n + 1);
    let mut bond_dims: Vec<usize> = Vec::with_capacity(n + 1);
    for (bond_idx, bond) in lambda.iter().enumerate() {
        if bond_idx == n && two_sector_right {
            let mut map = Vec::with_capacity(bond.sectors.len());
            for &(q, _) in &bond.sectors {
                map.push((q, 0));
            }
            offsets.push(map);
            bond_dims.push(usize::from(!bond.sectors.is_empty()));
        } else {
            let mut off = 0usize;
            let mut map = Vec::with_capacity(bond.sectors.len());
            for &(q, ref s) in &bond.sectors {
                map.push((q, off));
                off += s.len();
            }
            offsets.push(map);
            bond_dims.push(off);
        }
    }

    if bond_dims.contains(&0) {
        require_weight([0.0, 0.0])?;
    }

    let mut total_elems = 0u128;
    for k in 0..n {
        total_elems =
            total_elems.saturating_add(2u128 * bond_dims[k] as u128 * bond_dims[k + 1] as u128);
    }
    if total_elems > workspace_cap {
        return Err(crate::backend::workspace_allocation_error(
            "mps",
            context,
            total_elems,
            limits,
        ));
    }

    let build_site = |k: usize| -> SiteTensor {
        let bl = bond_dims[k];
        let br = bond_dims[k + 1];
        let mut data = vec![ZERO; bl * 2 * br];
        let off_l = &offsets[k];
        let off_r = &offsets[k + 1];
        let phase = if k == 0 { global_phase } else { ONE };
        for blk in &left[k].blocks {
            let q_r = step.q_right(k, blk.q_left, blk.phys);
            let Ok(pl) = off_l.binary_search_by_key(&blk.q_left, |&(q, _)| q) else {
                continue;
            };
            let Ok(pr) = off_r.binary_search_by_key(&q_r, |&(q, _)| q) else {
                continue;
            };
            let base_l = off_l[pl].1;
            let base_r = off_r[pr].1;
            let phys = usize::from(blk.phys);
            for a in 0..blk.rows {
                let dst_off = (base_l + a) * (2 * br) + phys * br + base_r;
                let src_off = a * blk.cols;
                if phase == ONE {
                    data[dst_off..dst_off + blk.cols]
                        .copy_from_slice(&blk.data[src_off..src_off + blk.cols]);
                } else {
                    for b in 0..blk.cols {
                        data[dst_off + b] = blk.data[src_off + b] * phase;
                    }
                }
            }
        }
        if let Some(u) = post_1q.and_then(|slice| slice[k]) {
            let u00 = u[0][0];
            let u01 = u[0][1];
            let u10 = u[1][0];
            let u11 = u[1][1];
            for alpha in 0..bl {
                let base = alpha * (2 * br);
                for beta in 0..br {
                    let v0 = data[base + beta];
                    let v1 = data[base + br + beta];
                    data[base + beta] = u00 * v0 + u01 * v1;
                    data[base + br + beta] = u10 * v0 + u11 * v1;
                }
            }
        }
        SiteTensor {
            bond_left: bl,
            bond_right: br,
            data,
        }
    };

    #[cfg(feature = "parallel")]
    let sites: Vec<SiteTensor> = if n >= 16 && total_elems >= 1 << 16 {
        (0..n).into_par_iter().map(build_site).collect()
    } else {
        (0..n).map(build_site).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let sites: Vec<SiteTensor> = (0..n).map(build_site).collect();

    Ok(sites)
}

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

fn run_u1_sector_svd(
    n_sites: usize,
    left: &[SiteBlocks<u16>],
    right: &[SiteBlocks<u16>],
    lambda: &[BondLambda<u16>],
    task: U1SectorTask,
    ws: &mut U1WorkerScratch,
) -> SectorSvdOut<u16> {
    let k = task.left_site;
    let mut x_mat = Vec::new();
    build_two_site_sector(
        &right[k],
        &right[k + 1],
        task.gate,
        task.q_m,
        task.d_l0,
        task.d_l1,
        task.d_r0,
        task.d_r1,
        &mut x_mat,
        &mut ws.p01,
        &mut ws.p10,
    );

    let mut y_mat = Vec::new();
    if k + 1 < n_sites - 1 {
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
        task.d_l0,
        task.d_l1,
        task.d_r0,
        task.d_r1,
        x_mat,
        y_mat,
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
                run_u1_sector_svd(n_sites, left, right, lambda, tasks[tid], ws)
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

    /// Materialize the `U(1)` block-sparse MPS into dense `SiteTensor`s, folding
    /// `global_phase` into site 0.
    pub(super) fn to_dense_sites(
        &self,
        global_phase: Complex64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
    ) -> Result<Vec<SiteTensor>> {
        to_dense_sites_generic(
            self.n,
            &self.left,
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
