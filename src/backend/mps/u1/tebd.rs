//! `U(1)` block-sparse MPS representation, Hastings inversion-free parallel even/odd
//! TEBD, exact block-sparse recanonicalization, and dense materialization.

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

/// Singular values on one bond, partitioned by ascending `U(1)` charge `q`.
#[derive(Clone, Debug)]
pub(super) struct BondLambda {
    pub(super) sectors: Vec<(u16, Vec<f64>)>,
}

impl BondLambda {
    fn from_single(q: u16, s: Vec<f64>) -> Self {
        Self {
            sectors: vec![(q, s)],
        }
    }

    #[inline]
    pub(super) fn get(&self, q: u16) -> Option<&[f64]> {
        self.sectors
            .binary_search_by_key(&q, |&(sq, _)| sq)
            .ok()
            .map(|idx| self.sectors[idx].1.as_slice())
    }

    #[inline]
    pub(super) fn dim(&self, q: u16) -> usize {
        self.get(q).map_or(0, |s| s.len())
    }
}

/// One `(q_left, phys)` sector block of a site tensor, stored row-major (`rows * cols`).
#[derive(Clone, Debug)]
pub(super) struct ChargeBlock {
    pub(super) q_left: u16,
    pub(super) phys: u8,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) data: Vec<Complex64>,
}

impl ChargeBlock {
    #[inline(always)]
    pub(super) fn q_right(&self) -> u16 {
        self.q_left + u16::from(self.phys)
    }
}

/// All non-empty `(q_left, phys)` blocks on one site, sorted ascending by `(q_left, phys)`.
#[derive(Clone, Debug, Default)]
pub(super) struct SiteBlocks {
    pub(super) blocks: Vec<ChargeBlock>,
}

impl SiteBlocks {
    fn from_single(q_left: u16, phys: u8, val: Complex64) -> Self {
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
    pub(super) fn get(&self, q_left: u16, phys: u8) -> Option<&ChargeBlock> {
        self.blocks
            .binary_search_by_key(&(q_left, phys), |b| (b.q_left, b.phys))
            .ok()
            .map(|idx| &self.blocks[idx])
    }

    fn sort(&mut self) {
        self.blocks.sort_unstable_by_key(|b| (b.q_left, b.phys));
    }
}

/// Persistent scratch per worker allocated once per `U(1)` run and reused across layers.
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

/// `U(1)` total-`Sz` block-sparse Hastings canonical MPS (`0`-based bond indexing).
///
/// Site `k` sits between left bond `k` and right bond `k + 1`:
/// - `left[k]` holds `A[k] = Lambda[k] * Gamma[k]`
/// - `right[k]` holds `B[k] = Gamma[k] * Lambda[k + 1]`
/// - `lambda[0]` has `{0: [1.0]}`, `lambda[n]` has `{N: [1.0]}`.
pub(super) struct U1Mps {
    pub(super) n: usize,
    pub(super) left: Vec<SiteBlocks>,
    pub(super) right: Vec<SiteBlocks>,
    pub(super) lambda: Vec<BondLambda>,
}

/// Truncation accounting returned by one parallel layer.
pub(super) struct LayerReport {
    pub(super) peak_bond: usize,
    pub(super) sum_rel_d: f64,
    pub(super) sum_abs_delta: f64,
    pub(super) min_bond_norm: f64,
}

#[derive(Clone, Copy)]
struct SectorTask {
    pair_idx: usize,
    left_site: usize,
    gate: U1Gate2q,
    q_m: u16,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
    flops: usize,
}

#[derive(Default)]
struct SectorSvdOut {
    q_m: u16,
    m: usize,
    n: usize,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
    u: Vec<Complex64>,
    s: Vec<f64>,
    vt: Vec<Complex64>,
    x_mat: Vec<Complex64>,
    y_mat: Vec<Complex64>,
}

#[derive(Default)]
struct SectorUpdateOut {
    q_m: u16,
    left_blocks: Vec<ChargeBlock>,
    right_blocks_k: Vec<ChargeBlock>,
    left_blocks_k1: Vec<ChargeBlock>,
    right_blocks_k1: Vec<ChargeBlock>,
    lambda_s: Vec<f64>,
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

#[allow(clippy::too_many_arguments)]
fn build_two_site_sector(
    s_left: &SiteBlocks,
    s_right: &SiteBlocks,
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

fn run_sector_svd(mps: &U1Mps, task: SectorTask, ws: &mut U1WorkerScratch) -> SectorSvdOut {
    let k = task.left_site;
    let m = task.d_l0 + task.d_l1;
    let n = task.d_r0 + task.d_r1;

    let mut x_mat = Vec::new();
    build_two_site_sector(
        &mps.right[k],
        &mps.right[k + 1],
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
    if k + 1 < mps.n - 1 {
        build_two_site_sector(
            &mps.left[k],
            &mps.left[k + 1],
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

    let theta = scratch_slice(&mut ws.theta_col, m * n);
    let lam0 = if task.d_l0 > 0 {
        mps.lambda[k].get(task.q_m)
    } else {
        None
    };
    let lam1 = if task.d_l1 > 0 {
        mps.lambda[k].get(task.q_m - 1)
    } else {
        None
    };
    for col in 0..n {
        let base = col * m;
        if let Some(l0) = lam0 {
            for r0 in 0..task.d_l0 {
                theta[base + r0] = x_mat[r0 * n + col] * l0[r0];
            }
        }
        if let Some(l1) = lam1 {
            for r1 in 0..task.d_l1 {
                theta[base + task.d_l0 + r1] = x_mat[(task.d_l0 + r1) * n + col] * l1[r1];
            }
        }
    }

    let (u, s, vt) = if m == 1 && n == 1 {
        let z = theta[0];
        let norm = z.norm();
        let u_val = if norm > 0.0 { z / norm } else { ONE };
        (vec![u_val], vec![norm], vec![ONE])
    } else {
        svd_with_workspace_seq(&mut ws.svd, &ws.theta_col[..m * n], m, n);
        let rank = m.min(n);
        (
            ws.svd.result.u[..m * rank].to_vec(),
            ws.svd.result.s[..rank].to_vec(),
            ws.svd.result.vt[..rank * n].to_vec(),
        )
    };

    if k == 0 {
        x_mat.clear();
    }

    SectorSvdOut {
        q_m: task.q_m,
        m,
        n,
        d_l0: task.d_l0,
        d_l1: task.d_l1,
        d_r0: task.d_r0,
        d_r1: task.d_r1,
        u,
        s,
        vt,
        x_mat,
        y_mat,
    }
}

fn run_sector_update(
    n_sites: usize,
    left_site: usize,
    svd: &SectorSvdOut,
    r: usize,
    ws: &mut U1WorkerScratch,
) -> SectorUpdateOut {
    let mut out = SectorUpdateOut {
        q_m: svd.q_m,
        lambda_s: svd.s[..r].to_vec(),
        ..Default::default()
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
        let mut data = vec![ZERO; svd.d_l1 * r];
        for r1 in 0..svd.d_l1 {
            for c in 0..r {
                data[r1 * r + c] = svd.u[c * m + svd.d_l0 + r1];
            }
        }
        out.left_blocks.push(ChargeBlock {
            q_left: svd.q_m - 1,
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
        out.right_blocks_k.push(ChargeBlock {
            q_left: svd.q_m - 1,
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
        for blk in &mut self.left[site].blocks {
            let phase = d[usize::from(blk.phys)];
            if phase != ONE {
                for z in &mut blk.data {
                    *z *= phase;
                }
            }
        }
        for blk in &mut self.right[site].blocks {
            let phase = d[usize::from(blk.phys)];
            if phase != ONE {
                for z in &mut blk.data {
                    *z *= phase;
                }
            }
        }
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
        let num_pairs = layer.gates.len();
        let mut tasks = Vec::new();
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
                tasks.push(SectorTask {
                    pair_idx,
                    left_site,
                    gate,
                    q_m,
                    d_l0,
                    d_l1,
                    d_r0,
                    d_r1,
                    flops: m.saturating_mul(n).saturating_mul(k_min),
                });
            }
        }

        if workspace_elems > workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "two-qubit gate application",
                workspace_elems,
                limits,
            ));
        }

        // Stage A: parallel sector SVDs in LPT order so fast cores absorb the tail.
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        order.sort_unstable_by(|&a, &b| tasks[b].flops.cmp(&tasks[a].flops));

        let svd_slots: Vec<std::sync::Mutex<Option<SectorSvdOut>>> = (0..tasks.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        dispatch_dynamic(order.len(), workspaces, |pos, ws| {
            let tid = order[pos];
            let res = run_sector_svd(self, tasks[tid], ws);
            *svd_slots[tid].lock().unwrap() = Some(res);
        });

        let svd_outs: Vec<SectorSvdOut> = svd_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect();

        // Stage B: deterministic global truncation across sectors per bond.
        let mut pair_tasks: Vec<Vec<usize>> = vec![Vec::new(); num_pairs];
        for (tid, task) in tasks.iter().enumerate() {
            pair_tasks[task.pair_idx].push(tid);
        }

        let mut kept_per_task = vec![0usize; tasks.len()];
        let mut peak_bond = 1usize;
        let mut sum_rel_d = 0.0f64;
        let mut sum_abs_delta = 0.0f64;
        let mut min_bond_norm = f64::INFINITY;
        let mut all_s: Vec<(f64, u16, usize, usize)> = Vec::new();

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
        let mut active_tids: Vec<usize> = (0..tasks.len())
            .filter(|&tid| kept_per_task[tid] > 0)
            .collect();
        active_tids.sort_unstable_by(|&a, &b| tasks[b].flops.cmp(&tasks[a].flops));

        let upd_slots: Vec<std::sync::Mutex<Option<SectorUpdateOut>>> = (0..active_tids.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        let n_sites = self.n;
        dispatch_dynamic(active_tids.len(), workspaces, |pos, ws| {
            let tid = active_tids[pos];
            let res = run_sector_update(
                n_sites,
                tasks[tid].left_site,
                &svd_outs[tid],
                kept_per_task[tid],
                ws,
            );
            *upd_slots[pos].lock().unwrap() = Some(res);
        });

        let mut new_left_k: Vec<SiteBlocks> =
            (0..num_pairs).map(|_| SiteBlocks::default()).collect();
        let mut new_right_k: Vec<SiteBlocks> =
            (0..num_pairs).map(|_| SiteBlocks::default()).collect();
        let mut new_left_k1: Vec<SiteBlocks> =
            (0..num_pairs).map(|_| SiteBlocks::default()).collect();
        let mut new_right_k1: Vec<SiteBlocks> =
            (0..num_pairs).map(|_| SiteBlocks::default()).collect();
        let mut new_lambda: Vec<Vec<(u16, Vec<f64>)>> = vec![Vec::new(); num_pairs];

        for (pos, slot) in upd_slots.into_iter().enumerate() {
            let tid = active_tids[pos];
            let p = tasks[tid].pair_idx;
            let upd = slot.into_inner().unwrap().unwrap();
            new_left_k[p].blocks.extend(upd.left_blocks);
            new_right_k[p].blocks.extend(upd.right_blocks_k);
            new_left_k1[p].blocks.extend(upd.left_blocks_k1);
            new_right_k1[p].blocks.extend(upd.right_blocks_k1);
            new_lambda[p].push((upd.q_m, upd.lambda_s));
        }

        for (p, &(left_site, _)) in layer.gates.iter().enumerate() {
            new_left_k[p].sort();
            new_right_k[p].sort();
            new_left_k1[p].sort();
            new_right_k1[p].sort();
            new_lambda[p].sort_unstable_by_key(|&(q, _)| q);

            self.left[left_site] = std::mem::take(&mut new_left_k[p]);
            self.right[left_site] = std::mem::take(&mut new_right_k[p]);
            self.left[left_site + 1] = std::mem::take(&mut new_left_k1[p]);
            self.right[left_site + 1] = std::mem::take(&mut new_right_k1[p]);
            self.lambda[left_site + 1] = BondLambda {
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
    /// coupling, and unit norm without `Lambda` inversion when a deeply truncated chain
    /// nears the underflow floor.
    pub(super) fn recanonicalize_exact(
        &mut self,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<()> {
        let n = self.n;
        if n <= 1 {
            return Ok(());
        }

        // Pass 1: left to right block-sparse thin QR on `left[0..n - 1]`.
        let mut cur_left = std::mem::take(&mut self.left);
        let mut q_sites: Vec<SiteBlocks> = Vec::with_capacity(n - 1);

        for k in 0..n - 1 {
            let site_k = &cur_left[k];
            let mut right_qs: Vec<u16> = site_k.blocks.iter().map(|b| b.q_right()).collect();
            right_qs.sort_unstable();
            right_qs.dedup();

            #[derive(Default)]
            struct QrSectorOut {
                q_r: u16,
                q_blocks: Vec<ChargeBlock>,
                r_mat: Vec<Complex64>,
                rank: usize,
                cols: usize,
            }

            let qr_slots: Vec<std::sync::Mutex<Option<QrSectorOut>>> = right_qs
                .iter()
                .map(|_| std::sync::Mutex::new(None))
                .collect();

            dispatch_dynamic(right_qs.len(), workspaces, |idx, ws| {
                let q_r = right_qs[idx];
                let b0 = site_k.get(q_r, 0);
                let b1 = if q_r > 0 {
                    site_k.get(q_r - 1, 1)
                } else {
                    None
                };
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
                    let mut data = vec![ZERO; d_l1 * rank];
                    for r1 in 0..d_l1 {
                        for c in 0..rank {
                            data[r1 * rank + c] = ws.qr.q[c * rows + d_l0 + r1];
                        }
                    }
                    q_blocks.push(ChargeBlock {
                        q_left: q_r - 1,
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
            let mut r_map: Vec<(u16, usize, usize, Vec<Complex64>)> = Vec::new();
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
            .map(|z| z.norm_sqr())
            .sum();
        require_weight([norm_sq, 0.0])?;
        let inv_norm = 1.0 / norm_sq.sqrt();
        for blk in &mut center_k.blocks {
            for z in &mut blk.data {
                *z *= inv_norm;
            }
        }

        // Pass 2: right to left exact block-sparse SVD (`k = n - 1` down to `1`).
        let mut new_left: Vec<SiteBlocks> = (0..n).map(|_| SiteBlocks::default()).collect();
        let mut new_right: Vec<SiteBlocks> = (0..n).map(|_| SiteBlocks::default()).collect();
        let mut u_map: Vec<(u16, usize, usize, Vec<Complex64>)> = Vec::new();

        for k in (1..n).rev() {
            // For k < n - 1, form m_k = Q_k * u_map and center_k = m_k * lambda[k + 1].
            let m_k_opt = if k < n - 1 {
                let mut m_blocks = Vec::with_capacity(q_sites[k].blocks.len());
                let mut c_blocks = Vec::with_capacity(q_sites[k].blocks.len());
                for blk in &q_sites[k].blocks {
                    let q_r = blk.q_right();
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
                    let lam_r = self.lambda[k + 1]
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

            let mut left_qs: Vec<u16> = center_k.blocks.iter().map(|b| b.q_left).collect();
            left_qs.sort_unstable();
            left_qs.dedup();

            #[derive(Default)]
            struct SvdSiteOut {
                q_l: u16,
                d_l: usize,
                d_r0: usize,
                d_r1: usize,
                u_col: Vec<Complex64>,
                s: Vec<f64>,
                vt: Vec<Complex64>,
            }

            let svd_slots: Vec<std::sync::Mutex<Option<SvdSiteOut>>> = left_qs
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
                let (u_col, s, vt) = if d_l == 1 && cols == 1 {
                    let z = mat[0];
                    let norm = z.norm();
                    let u_val = if norm > 0.0 { z / norm } else { ONE };
                    (vec![u_val], vec![norm], vec![ONE])
                } else {
                    svd_with_workspace_seq(&mut ws.svd, &ws.theta_col[..d_l * cols], d_l, cols);
                    let rank = d_l.min(cols);
                    (
                        ws.svd.result.u[..d_l * rank].to_vec(),
                        ws.svd.result.s[..rank].to_vec(),
                        ws.svd.result.vt[..rank * cols].to_vec(),
                    )
                };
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

            let outs: Vec<SvdSiteOut> = svd_slots
                .into_iter()
                .map(|m| m.into_inner().unwrap().unwrap())
                .collect();

            // Keep all strictly positive singular values (at least 1 globally).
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

            self.lambda[k] = BondLambda {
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
            let q_r = blk.q_right();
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
            let lam_r = self.lambda[1]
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

        self.left = new_left;
        self.right = new_right;
        Ok(())
    }

    /// Materialize the `U(1)` block-sparse MPS into dense `SiteTensor`s, folding
    /// `global_phase` into site 0.
    pub(super) fn to_dense_sites(
        &self,
        global_phase: Complex64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
    ) -> Result<Vec<SiteTensor>> {
        let mut offsets: Vec<Vec<(u16, usize)>> = Vec::with_capacity(self.n + 1);
        let mut bond_dims: Vec<usize> = Vec::with_capacity(self.n + 1);
        for bond in &self.lambda {
            let mut off = 0usize;
            let mut map = Vec::with_capacity(bond.sectors.len());
            for &(q, ref s) in &bond.sectors {
                map.push((q, off));
                off += s.len();
            }
            offsets.push(map);
            bond_dims.push(off);
        }

        if bond_dims.contains(&0) {
            require_weight([0.0, 0.0])?;
        }

        let mut total_elems = 0u128;
        for k in 0..self.n {
            total_elems =
                total_elems.saturating_add(2u128 * bond_dims[k] as u128 * bond_dims[k + 1] as u128);
        }
        if total_elems > workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "U(1) dense materialization",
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
            for blk in &self.left[k].blocks {
                let Ok(pl) = off_l.binary_search_by_key(&blk.q_left, |&(q, _)| q) else {
                    continue;
                };
                let Ok(pr) = off_r.binary_search_by_key(&blk.q_right(), |&(q, _)| q) else {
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
            SiteTensor {
                bond_left: bl,
                bond_right: br,
                data,
            }
        };

        #[cfg(feature = "parallel")]
        let sites: Vec<SiteTensor> = if self.n >= 16 && total_elems >= 1 << 16 {
            (0..self.n).into_par_iter().map(build_site).collect()
        } else {
            (0..self.n).map(build_site).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let sites: Vec<SiteTensor> = (0..self.n).map(build_site).collect();

        Ok(sites)
    }
}
