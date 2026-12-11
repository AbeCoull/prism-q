//! Multi-symmetry (`U(1)^k` with `k <= 4` and `Z_2`) block-sparse MPS representation,
//! Hastings inversion-free parallel even/odd TEBD, exact block-sparse recanonicalization,
//! and dense materialization.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::detect_multi::{U1GateKind, U1MultiGate2q, Z2Gate2q};
use super::tebd::{LayerReport, U1WorkerScratch, add_scaled_submatrix, dispatch_dynamic};
use crate::backend::gemm::{gemm_col_adj_row_seq, gemm_nh_seq, gemm_nn_seq};
use crate::backend::mps::svd::{scratch_slice, svd_with_workspace_seq};
use crate::backend::mps::{ONE, SiteTensor, ZERO, require_weight};
use crate::error::Result;
use crate::limits::ResolvedLimits;

/// Packed 8-byte charge key holding either up to four `u16` `U(1)` component charges
/// (`k <= 4`) or a single `Z_2` parity bit (`0` or `1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) struct ChargeKey(u64);

const LANE_UNIT: [u64; 4] = [1u64 << 48, 1u64 << 32, 1u64 << 16, 1u64];
const LANE_SHIFT: [u32; 4] = [48, 32, 16, 0];

impl ChargeKey {
    pub(super) const ZERO: Self = Self(0);
    const Z2_ONE: Self = Self(1);

    #[inline(always)]
    fn add_comp(self, comp: u8) -> Self {
        Self(self.0 + LANE_UNIT[comp as usize])
    }

    #[inline(always)]
    fn sub_comp(self, comp: u8) -> Option<Self> {
        let idx = comp as usize;
        let lane = (self.0 >> LANE_SHIFT[idx]) & 0xFFFF;
        if lane > 0 {
            Some(Self(self.0 - LANE_UNIT[idx]))
        } else {
            None
        }
    }

    #[inline(always)]
    fn xor_z2(self) -> Self {
        Self(self.0 ^ 1)
    }
}

/// Singular values on one bond, partitioned by ascending [`ChargeKey`].
#[derive(Clone, Debug)]
struct MultiBondLambda {
    sectors: Vec<(ChargeKey, Vec<f64>)>,
}

impl MultiBondLambda {
    fn from_single(q: ChargeKey, s: Vec<f64>) -> Self {
        Self {
            sectors: vec![(q, s)],
        }
    }

    #[inline]
    fn get(&self, q: ChargeKey) -> Option<&[f64]> {
        self.sectors
            .binary_search_by_key(&q, |&(sq, _)| sq)
            .ok()
            .map(|idx| self.sectors[idx].1.as_slice())
    }

    #[inline]
    fn dim(&self, q: ChargeKey) -> usize {
        self.get(q).map_or(0, |s| s.len())
    }
}

/// One `(q_left, phys)` sector block of a site tensor, stored row-major (`rows * cols`).
#[derive(Clone, Debug)]
struct MultiChargeBlock {
    q_left: ChargeKey,
    phys: u8,
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

/// All non-empty `(q_left, phys)` blocks on one site, sorted ascending by `(q_left, phys)`.
#[derive(Clone, Debug, Default)]
struct MultiSiteBlocks {
    blocks: Vec<MultiChargeBlock>,
}

impl MultiSiteBlocks {
    fn from_single(q_left: ChargeKey, phys: u8, val: Complex64) -> Self {
        Self {
            blocks: vec![MultiChargeBlock {
                q_left,
                phys,
                rows: 1,
                cols: 1,
                data: vec![val],
            }],
        }
    }

    #[inline]
    fn get(&self, q_left: ChargeKey, phys: u8) -> Option<&MultiChargeBlock> {
        self.blocks
            .binary_search_by_key(&(q_left, phys), |b| (b.q_left, b.phys))
            .ok()
            .map(|idx| &self.blocks[idx])
    }

    fn sort(&mut self) {
        self.blocks.sort_unstable_by_key(|b| (b.q_left, b.phys));
    }
}

/// Multi-symmetry block-sparse Hastings canonical MPS for `U(1)^k` (`k in 2..=4`) or `Z_2`.
pub(super) struct MultiSymMps {
    n: usize,
    is_z2: bool,
    two_sector_right: bool,
    site_comp: Vec<u8>,
    left: Vec<MultiSiteBlocks>,
    right: Vec<MultiSiteBlocks>,
    lambda: Vec<MultiBondLambda>,
}

#[derive(Clone, Copy)]
enum TaskGate {
    U1Multi { gate: U1MultiGate2q, c_in_l: u8 },
    Z2 { gate: Z2Gate2q },
}

#[derive(Clone, Copy)]
struct MultiSectorTask {
    pair_idx: usize,
    left_site: usize,
    gate: TaskGate,
    q_m: ChargeKey,
    q_l1: Option<ChargeKey>,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
    flops: usize,
}

#[derive(Default)]
struct MultiSectorSvdOut {
    q_m: ChargeKey,
    q_l1: Option<ChargeKey>,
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
struct MultiSectorUpdateOut {
    q_m: ChargeKey,
    left_blocks: Vec<MultiChargeBlock>,
    right_blocks_k: Vec<MultiChargeBlock>,
    left_blocks_k1: Vec<MultiChargeBlock>,
    right_blocks_k1: Vec<MultiChargeBlock>,
    lambda_s: Vec<f64>,
}

/// Closed-form SVD for `1x1`, `1xN`, `Nx1`, and `2x2` blocks, falling back to the
/// workspace Jacobi/faer SVD for larger sectors.
#[inline]
fn svd_small_or_ws(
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

#[allow(clippy::too_many_arguments)]
fn build_two_site_u1_multi(
    s_left: &MultiSiteBlocks,
    s_right: &MultiSiteBlocks,
    gate: U1MultiGate2q,
    q_m: ChargeKey,
    q_l1_opt: Option<ChargeKey>,
    c_in_l: u8,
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

    // Quadrant (0, 1): q_L = q_m, q_R = q_m + e_{c_out_r}.
    if d_l0 > 0 && d_r1 > 0 {
        if gate.kind != U1GateKind::PhasedSwap
            && gate.g_mid[0][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 0), s_right.get(q_m, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l0 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (0, d_r0), prod, (d_l0, d_r1), gate.g_mid[0][0]);
        }
        if gate.kind != U1GateKind::Diagonal
            && gate.g_mid[0][1] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 1), s_right.get(q_m.add_comp(c_in_l), 0))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l0 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (0, d_r0), prod, (d_l0, d_r1), gate.g_mid[0][1]);
        }
    }

    // Quadrant (1, 0): q_L = q_m - e_{c_out_l}, q_R = q_m.
    if d_l1 > 0 && d_r0 > 0 {
        let q_prev = q_l1_opt.expect("q_l1 present when d_l1 > 0");
        if gate.kind != U1GateKind::Diagonal
            && gate.g_mid[1][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_prev, 0), s_right.get(q_prev, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l1 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (d_l0, 0), prod, (d_l1, d_r0), gate.g_mid[1][0]);
        }
        if gate.kind != U1GateKind::PhasedSwap
            && gate.g_mid[1][1] != ZERO
            && let (Some(bl), Some(br)) = (
                s_left.get(q_prev, 1),
                s_right.get(q_prev.add_comp(c_in_l), 0),
            )
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l1 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (d_l0, 0), prod, (d_l1, d_r0), gate.g_mid[1][1]);
        }
    }

    // Quadrant (1, 1): q_L = q_m - e_{c_out_l}, q_R = q_m + e_{c_out_r},
    // inner bond q_L + e_{c_in_l}.
    if d_l1 > 0 && d_r1 > 0 {
        let q_prev = q_l1_opt.expect("q_l1 present when d_l1 > 0");
        let q_mid_in = q_prev.add_comp(c_in_l);
        if let (Some(bl), Some(br)) = (s_left.get(q_prev, 1), s_right.get(q_mid_in, 1)) {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l1 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (d_l0, d_r0), prod, (d_l1, d_r1), gate.g11);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_two_site_z2(
    s_left: &MultiSiteBlocks,
    s_right: &MultiSiteBlocks,
    gate: Z2Gate2q,
    q_m: ChargeKey,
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
    let q_flip = q_m.xor_z2();
    out.clear();
    out.resize(m * n, ZERO);

    // Quadrant (0, 0): q_L = q_m, q_R = q_m.
    if d_l0 > 0 && d_r0 > 0 {
        if gate.g_even[0][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 0), s_right.get(q_m, 0))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l0 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (0, 0), prod, (d_l0, d_r0), gate.g_even[0][0]);
        }
        if !gate.is_diagonal
            && gate.g_even[0][1] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 1), s_right.get(q_flip, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l0 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (0, 0), prod, (d_l0, d_r0), gate.g_even[0][1]);
        }
    }

    // Quadrant (0, 1): q_L = q_m, q_R = q_flip.
    if d_l0 > 0 && d_r1 > 0 {
        if gate.g_odd[0][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 0), s_right.get(q_m, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l0 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (0, d_r0), prod, (d_l0, d_r1), gate.g_odd[0][0]);
        }
        if !gate.is_diagonal
            && gate.g_odd[0][1] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_m, 1), s_right.get(q_flip, 0))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l0 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l0, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (0, d_r0), prod, (d_l0, d_r1), gate.g_odd[0][1]);
        }
    }

    // Quadrant (1, 0): q_L = q_flip, q_R = q_m.
    if d_l1 > 0 && d_r0 > 0 {
        if !gate.is_diagonal
            && gate.g_odd[1][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_flip, 0), s_right.get(q_flip, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l1 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (d_l0, 0), prod, (d_l1, d_r0), gate.g_odd[1][0]);
        }
        if gate.g_odd[1][1] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_flip, 1), s_right.get(q_m, 0))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l1 * d_r0);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r0);
            add_scaled_submatrix(out, n, (d_l0, 0), prod, (d_l1, d_r0), gate.g_odd[1][1]);
        }
    }

    // Quadrant (1, 1): q_L = q_flip, q_R = q_flip.
    if d_l1 > 0 && d_r1 > 0 {
        if !gate.is_diagonal
            && gate.g_even[1][0] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_flip, 0), s_right.get(q_flip, 0))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p01, d_l1 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (d_l0, d_r0), prod, (d_l1, d_r1), gate.g_even[1][0]);
        }
        if gate.g_even[1][1] != ZERO
            && let (Some(bl), Some(br)) = (s_left.get(q_flip, 1), s_right.get(q_m, 1))
        {
            debug_assert_eq!(bl.cols, br.rows);
            let prod = scratch_slice(p10, d_l1 * d_r1);
            gemm_nn_seq(prod, &bl.data, &br.data, d_l1, bl.cols, d_r1);
            add_scaled_submatrix(out, n, (d_l0, d_r0), prod, (d_l1, d_r1), gate.g_even[1][1]);
        }
    }
}

fn run_multi_sector_svd(
    mps: &MultiSymMps,
    task: MultiSectorTask,
    ws: &mut U1WorkerScratch,
) -> MultiSectorSvdOut {
    let k = task.left_site;
    let m = task.d_l0 + task.d_l1;
    let n = task.d_r0 + task.d_r1;

    let mut x_mat = Vec::new();
    let mut y_mat = Vec::new();
    match task.gate {
        TaskGate::U1Multi { gate, c_in_l } => {
            build_two_site_u1_multi(
                &mps.right[k],
                &mps.right[k + 1],
                gate,
                task.q_m,
                task.q_l1,
                c_in_l,
                task.d_l0,
                task.d_l1,
                task.d_r0,
                task.d_r1,
                &mut x_mat,
                &mut ws.p01,
                &mut ws.p10,
            );
            if k + 1 < mps.n - 1 {
                build_two_site_u1_multi(
                    &mps.left[k],
                    &mps.left[k + 1],
                    gate,
                    task.q_m,
                    task.q_l1,
                    c_in_l,
                    task.d_l0,
                    task.d_l1,
                    task.d_r0,
                    task.d_r1,
                    &mut y_mat,
                    &mut ws.p01,
                    &mut ws.p10,
                );
            }
        }
        TaskGate::Z2 { gate } => {
            build_two_site_z2(
                &mps.right[k],
                &mps.right[k + 1],
                gate,
                task.q_m,
                task.d_l0,
                task.d_l1,
                task.d_r0,
                task.d_r1,
                &mut x_mat,
                &mut ws.p01,
                &mut ws.p10,
            );
            if k + 1 < mps.n - 1 {
                build_two_site_z2(
                    &mps.left[k],
                    &mps.left[k + 1],
                    gate,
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
        }
    }

    let theta = scratch_slice(&mut ws.theta_col, m * n);
    let lam0 = if task.d_l0 > 0 {
        mps.lambda[k].get(task.q_m)
    } else {
        None
    };
    let lam1 = if task.d_l1 > 0 {
        task.q_l1.and_then(|q| mps.lambda[k].get(q))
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

    let (u, s, vt) = svd_small_or_ws(m, n, ws);

    if k == 0 {
        x_mat.clear();
    }

    MultiSectorSvdOut {
        q_m: task.q_m,
        q_l1: task.q_l1,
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

fn run_multi_sector_update(
    n_sites: usize,
    left_site: usize,
    svd: &MultiSectorSvdOut,
    r: usize,
    ws: &mut U1WorkerScratch,
) -> MultiSectorUpdateOut {
    let mut out = MultiSectorUpdateOut {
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
        out.left_blocks.push(MultiChargeBlock {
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
        out.left_blocks.push(MultiChargeBlock {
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
        out.right_blocks_k1.push(MultiChargeBlock {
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
        out.right_blocks_k1.push(MultiChargeBlock {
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
        out.right_blocks_k.push(MultiChargeBlock {
            q_left: svd.q_m,
            phys: 0,
            rows: svd.d_l0,
            cols: r,
            data: b_left[..svd.d_l0 * r].to_vec(),
        });
    }
    if svd.d_l1 > 0 {
        let q_prev = svd.q_l1.expect("q_l1 present when d_l1 > 0");
        out.right_blocks_k.push(MultiChargeBlock {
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
        out.left_blocks_k1.push(MultiChargeBlock {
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
        out.left_blocks_k1.push(MultiChargeBlock {
            q_left: svd.q_m,
            phys: 1,
            rows: r,
            cols: svd.d_r1,
            data,
        });
    }

    out
}

impl MultiSymMps {
    #[inline(always)]
    fn q_right(&self, site: usize, q_left: ChargeKey, phys: u8) -> ChargeKey {
        if phys == 0 {
            q_left
        } else if self.is_z2 {
            q_left.xor_z2()
        } else {
            q_left.add_comp(self.site_comp[site])
        }
    }

    /// Construct the exact computational-basis product state for `U(1)^k` (`k in 2..=4`).
    pub(super) fn from_u1_basis_bits(init_bits: &[u8], init_site_comp: &[u8]) -> Self {
        let n = init_bits.len();
        let mut lambda = Vec::with_capacity(n + 1);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        let mut charge = ChargeKey::ZERO;
        lambda.push(MultiBondLambda::from_single(ChargeKey::ZERO, vec![1.0]));
        for (site, &bit) in init_bits.iter().enumerate() {
            left.push(MultiSiteBlocks::from_single(charge, bit, ONE));
            right.push(MultiSiteBlocks::from_single(charge, bit, ONE));
            if bit != 0 {
                charge = charge.add_comp(init_site_comp[site]);
            }
            lambda.push(MultiBondLambda::from_single(charge, vec![1.0]));
        }
        Self {
            n,
            is_z2: false,
            two_sector_right: false,
            site_comp: init_site_comp.to_vec(),
            left,
            right,
            lambda,
        }
    }

    /// Construct a `Z_2` block-sparse MPS from per-site product vectors in the symmetry
    /// frame. Uses a single-sector basis state when every site is pure `|0>` or `|1>`, or
    /// initializes a canonical 2-sector state when any site sits in a superposition.
    pub(super) fn from_z2_product_state(
        init_frame: &[[Complex64; 2]],
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<(Self, Complex64)> {
        const EPS_SQ: f64 = 1e-28;
        let n = init_frame.len();
        let all_basis = init_frame
            .iter()
            .all(|v| v[0].norm_sqr() <= EPS_SQ || v[1].norm_sqr() <= EPS_SQ);

        if all_basis {
            let mut lambda = Vec::with_capacity(n + 1);
            let mut left = Vec::with_capacity(n);
            let mut right = Vec::with_capacity(n);
            let mut charge = ChargeKey::ZERO;
            let mut phase = ONE;
            lambda.push(MultiBondLambda::from_single(ChargeKey::ZERO, vec![1.0]));
            for v in init_frame {
                let (bit, amp) = if v[1].norm_sqr() <= EPS_SQ {
                    (0u8, v[0])
                } else {
                    (1u8, v[1])
                };
                phase *= amp;
                left.push(MultiSiteBlocks::from_single(charge, bit, ONE));
                right.push(MultiSiteBlocks::from_single(charge, bit, ONE));
                if bit != 0 {
                    charge = charge.xor_z2();
                }
                lambda.push(MultiBondLambda::from_single(charge, vec![1.0]));
            }
            return Ok((
                Self {
                    n,
                    is_z2: true,
                    two_sector_right: false,
                    site_comp: Vec::new(),
                    left,
                    right,
                    lambda,
                },
                phase,
            ));
        }

        let mut left = Vec::with_capacity(n);
        let mut active = [true, false];
        for v in init_frame {
            let mut site = MultiSiteBlocks::default();
            let mut next_active = [false, false];
            let has0 = v[0].norm_sqr() > EPS_SQ;
            let has1 = v[1].norm_sqr() > EPS_SQ;
            for (ql_idx, &is_active) in active.iter().enumerate() {
                if !is_active {
                    continue;
                }
                let q_l = ChargeKey(ql_idx as u64);
                if has0 {
                    site.blocks.push(MultiChargeBlock {
                        q_left: q_l,
                        phys: 0,
                        rows: 1,
                        cols: 1,
                        data: vec![v[0]],
                    });
                    next_active[ql_idx] = true;
                }
                if has1 {
                    site.blocks.push(MultiChargeBlock {
                        q_left: q_l,
                        phys: 1,
                        rows: 1,
                        cols: 1,
                        data: vec![v[1]],
                    });
                    next_active[ql_idx ^ 1] = true;
                }
            }
            site.sort();
            left.push(site);
            active = next_active;
        }

        let mut lambda: Vec<MultiBondLambda> = (0..=n)
            .map(|_| MultiBondLambda {
                sectors: Vec::new(),
            })
            .collect();
        lambda[0] = MultiBondLambda::from_single(ChargeKey::ZERO, vec![1.0]);
        let mut right_sectors = Vec::with_capacity(2);
        if active[0] {
            right_sectors.push((ChargeKey::ZERO, vec![1.0]));
        }
        if active[1] {
            right_sectors.push((ChargeKey::Z2_ONE, vec![1.0]));
        }
        let two_sector_right = right_sectors.len() > 1;
        lambda[n] = MultiBondLambda {
            sectors: right_sectors,
        };

        let mut mps = Self {
            n,
            is_z2: true,
            two_sector_right,
            site_comp: Vec::new(),
            left,
            right: (0..n).map(|_| MultiSiteBlocks::default()).collect(),
            lambda,
        };
        mps.recanonicalize_exact(workspaces)?;
        Ok((mps, ONE))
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

    /// Apply one disjoint layer of adjacent `U(1)^k` two-qubit gates.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_u1_multi_layer(
        &mut self,
        gates: &[(usize, U1MultiGate2q)],
        max_bond_dim: usize,
        svd_epsilon: f64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<LayerReport> {
        let mut tasks = Vec::new();
        let mut left_qs = Vec::new();
        let mut workspace_elems = 0u128;

        for (pair_idx, &(left_site, gate)) in gates.iter().enumerate() {
            let c_in_l = self.site_comp[left_site];
            let c_in_r = self.site_comp[left_site + 1];
            let (c_out_l, c_out_r) = if gate.kind == U1GateKind::PhasedSwap {
                (c_in_r, c_in_l)
            } else {
                debug_assert!(
                    gate.kind != U1GateKind::Exchange || c_in_l == c_in_r,
                    "Exchange gate must act within one U(1) component"
                );
                (c_in_l, c_in_r)
            };

            left_qs.clear();
            for &(ql, _) in &self.lambda[left_site].sectors {
                left_qs.push(ql);
                left_qs.push(ql.add_comp(c_out_l));
            }
            left_qs.sort_unstable();
            left_qs.dedup();

            for &q_m in &left_qs {
                let d_r0 = self.lambda[left_site + 2].dim(q_m);
                let d_r1 = self.lambda[left_site + 2].dim(q_m.add_comp(c_out_r));
                let n = d_r0 + d_r1;
                if n == 0 {
                    continue;
                }
                let d_l0 = self.lambda[left_site].dim(q_m);
                let q_l1 = q_m.sub_comp(c_out_l);
                let d_l1 = q_l1.map_or(0, |q| self.lambda[left_site].dim(q));
                let m = d_l0 + d_l1;
                if m == 0 {
                    continue;
                }
                workspace_elems = workspace_elems.saturating_add(20u128 * m as u128 * n as u128);
                let k_min = m.min(n);
                tasks.push(MultiSectorTask {
                    pair_idx,
                    left_site,
                    gate: TaskGate::U1Multi { gate, c_in_l },
                    q_m,
                    q_l1,
                    d_l0,
                    d_l1,
                    d_r0,
                    d_r1,
                    flops: m.saturating_mul(n).saturating_mul(k_min),
                });
            }
        }

        let pair_sites: Vec<usize> = gates.iter().map(|&(s, _)| s).collect();
        let report = self.execute_sector_tasks(
            &pair_sites,
            tasks,
            workspace_elems,
            max_bond_dim,
            svd_epsilon,
            workspace_cap,
            limits,
            workspaces,
        )?;

        for &(left_site, gate) in gates {
            if gate.kind == U1GateKind::PhasedSwap {
                self.site_comp.swap(left_site, left_site + 1);
            }
        }

        Ok(report)
    }

    /// Apply one disjoint layer of adjacent `Z_2` two-qubit gates.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_z2_layer(
        &mut self,
        gates: &[(usize, Z2Gate2q)],
        max_bond_dim: usize,
        svd_epsilon: f64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<LayerReport> {
        let mut tasks = Vec::with_capacity(gates.len() * 2);
        let mut workspace_elems = 0u128;

        for (pair_idx, &(left_site, gate)) in gates.iter().enumerate() {
            for q_m in [ChargeKey::ZERO, ChargeKey::Z2_ONE] {
                let q_flip = q_m.xor_z2();
                let d_r0 = self.lambda[left_site + 2].dim(q_m);
                let d_r1 = self.lambda[left_site + 2].dim(q_flip);
                let n = d_r0 + d_r1;
                if n == 0 {
                    continue;
                }
                let d_l0 = self.lambda[left_site].dim(q_m);
                let d_l1 = self.lambda[left_site].dim(q_flip);
                let m = d_l0 + d_l1;
                if m == 0 {
                    continue;
                }
                workspace_elems = workspace_elems.saturating_add(20u128 * m as u128 * n as u128);
                let k_min = m.min(n);
                tasks.push(MultiSectorTask {
                    pair_idx,
                    left_site,
                    gate: TaskGate::Z2 { gate },
                    q_m,
                    q_l1: Some(q_flip),
                    d_l0,
                    d_l1,
                    d_r0,
                    d_r1,
                    flops: m.saturating_mul(n).saturating_mul(k_min),
                });
            }
        }

        let pair_sites: Vec<usize> = gates.iter().map(|&(s, _)| s).collect();
        self.execute_sector_tasks(
            &pair_sites,
            tasks,
            workspace_elems,
            max_bond_dim,
            svd_epsilon,
            workspace_cap,
            limits,
            workspaces,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_sector_tasks(
        &mut self,
        pair_sites: &[usize],
        tasks: Vec<MultiSectorTask>,
        workspace_elems: u128,
        max_bond_dim: usize,
        svd_epsilon: f64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<LayerReport> {
        if workspace_elems > workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "two-qubit gate application",
                workspace_elems,
                limits,
            ));
        }

        let num_pairs = pair_sites.len();

        // Stage A: parallel sector SVDs in LPT order.
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        order.sort_unstable_by(|&a, &b| tasks[b].flops.cmp(&tasks[a].flops));

        let svd_slots: Vec<std::sync::Mutex<Option<MultiSectorSvdOut>>> = (0..tasks.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        dispatch_dynamic(order.len(), workspaces, |pos, ws| {
            let tid = order[pos];
            let res = run_multi_sector_svd(self, tasks[tid], ws);
            *svd_slots[tid].lock().unwrap() = Some(res);
        });

        let svd_outs: Vec<MultiSectorSvdOut> = svd_slots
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
        let mut all_s: Vec<(f64, ChargeKey, usize, usize)> = Vec::new();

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

        let upd_slots: Vec<std::sync::Mutex<Option<MultiSectorUpdateOut>>> = (0..active_tids.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        let n_sites = self.n;
        dispatch_dynamic(active_tids.len(), workspaces, |pos, ws| {
            let tid = active_tids[pos];
            let res = run_multi_sector_update(
                n_sites,
                tasks[tid].left_site,
                &svd_outs[tid],
                kept_per_task[tid],
                ws,
            );
            *upd_slots[pos].lock().unwrap() = Some(res);
        });

        let mut new_left_k: Vec<MultiSiteBlocks> =
            (0..num_pairs).map(|_| MultiSiteBlocks::default()).collect();
        let mut new_right_k: Vec<MultiSiteBlocks> =
            (0..num_pairs).map(|_| MultiSiteBlocks::default()).collect();
        let mut new_left_k1: Vec<MultiSiteBlocks> =
            (0..num_pairs).map(|_| MultiSiteBlocks::default()).collect();
        let mut new_right_k1: Vec<MultiSiteBlocks> =
            (0..num_pairs).map(|_| MultiSiteBlocks::default()).collect();
        let mut new_lambda: Vec<Vec<(ChargeKey, Vec<f64>)>> = vec![Vec::new(); num_pairs];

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

        for (p, &left_site) in pair_sites.iter().enumerate() {
            new_left_k[p].sort();
            new_right_k[p].sort();
            new_left_k1[p].sort();
            new_right_k1[p].sort();
            new_lambda[p].sort_unstable_by_key(|&(q, _)| q);

            self.left[left_site] = std::mem::take(&mut new_left_k[p]);
            self.right[left_site] = std::mem::take(&mut new_right_k[p]);
            self.left[left_site + 1] = std::mem::take(&mut new_left_k1[p]);
            self.right[left_site + 1] = std::mem::take(&mut new_right_k1[p]);
            self.lambda[left_site + 1] = MultiBondLambda {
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
        let mut q_sites: Vec<MultiSiteBlocks> = Vec::with_capacity(n - 1);

        for k in 0..n - 1 {
            let site_k = &cur_left[k];
            let mut right_qs: Vec<ChargeKey> = site_k
                .blocks
                .iter()
                .map(|b| self.q_right(k, b.q_left, b.phys))
                .collect();
            right_qs.sort_unstable();
            right_qs.dedup();

            #[derive(Default)]
            struct QrSectorOut {
                q_r: ChargeKey,
                q_blocks: Vec<MultiChargeBlock>,
                r_mat: Vec<Complex64>,
                rank: usize,
                cols: usize,
            }

            let qr_slots: Vec<std::sync::Mutex<Option<QrSectorOut>>> = right_qs
                .iter()
                .map(|_| std::sync::Mutex::new(None))
                .collect();

            let is_z2 = self.is_z2;
            let comp_k = if is_z2 { 0 } else { self.site_comp[k] };

            dispatch_dynamic(right_qs.len(), workspaces, |idx, ws| {
                let q_r = right_qs[idx];
                let q_l1_opt = if is_z2 {
                    Some(q_r.xor_z2())
                } else {
                    q_r.sub_comp(comp_k)
                };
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
                    q_blocks.push(MultiChargeBlock {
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
                    q_blocks.push(MultiChargeBlock {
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

            let mut q_site = MultiSiteBlocks::default();
            let mut r_map: Vec<(ChargeKey, usize, usize, Vec<Complex64>)> = Vec::new();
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

            let mut next_blocks = Vec::with_capacity(cur_left[k + 1].blocks.len());
            for blk in &cur_left[k + 1].blocks {
                if let Ok(pos) = r_map.binary_search_by_key(&blk.q_left, |&(q, _, _, _)| q) {
                    let (_, rank, r_cols, ref r_mat) = r_map[pos];
                    debug_assert_eq!(r_cols, blk.rows);
                    let mut data = vec![ZERO; rank * blk.cols];
                    gemm_nn_seq(&mut data, r_mat, &blk.data, rank, r_cols, blk.cols);
                    next_blocks.push(MultiChargeBlock {
                        q_left: blk.q_left,
                        phys: blk.phys,
                        rows: rank,
                        cols: blk.cols,
                        data,
                    });
                }
            }
            cur_left[k + 1] = MultiSiteBlocks {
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
        let mut new_left: Vec<MultiSiteBlocks> =
            (0..n).map(|_| MultiSiteBlocks::default()).collect();
        let mut new_right: Vec<MultiSiteBlocks> =
            (0..n).map(|_| MultiSiteBlocks::default()).collect();
        let mut u_map: Vec<(ChargeKey, usize, usize, Vec<Complex64>)> = Vec::new();

        for k in (1..n).rev() {
            let m_k_opt = if k < n - 1 {
                let mut m_blocks = Vec::with_capacity(q_sites[k].blocks.len());
                let mut c_blocks = Vec::with_capacity(q_sites[k].blocks.len());
                for blk in &q_sites[k].blocks {
                    let q_r = self.q_right(k, blk.q_left, blk.phys);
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
                    m_blocks.push(MultiChargeBlock {
                        q_left: blk.q_left,
                        phys: blk.phys,
                        rows: blk.rows,
                        cols: u_cols,
                        data: m_data,
                    });
                    c_blocks.push(MultiChargeBlock {
                        q_left: blk.q_left,
                        phys: blk.phys,
                        rows: blk.rows,
                        cols: u_cols,
                        data: c_data,
                    });
                }
                let mut m_site = MultiSiteBlocks { blocks: m_blocks };
                m_site.sort();
                center_k = MultiSiteBlocks { blocks: c_blocks };
                center_k.sort();
                Some(m_site)
            } else {
                None
            };

            let mut left_qs: Vec<ChargeKey> = center_k.blocks.iter().map(|b| b.q_left).collect();
            left_qs.sort_unstable();
            left_qs.dedup();

            #[derive(Default)]
            struct SvdSiteOut {
                q_l: ChargeKey,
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

            let outs: Vec<SvdSiteOut> = svd_slots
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
            let mut r_site = MultiSiteBlocks::default();
            let mut l_site = MultiSiteBlocks::default();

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
                    r_site.blocks.push(MultiChargeBlock {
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
                    r_site.blocks.push(MultiChargeBlock {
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
                            l_site.blocks.push(MultiChargeBlock {
                                q_left: o.q_l,
                                phys,
                                rows: r,
                                cols: mb.cols,
                                data,
                            });
                        }
                    }
                } else {
                    if o.d_r0 > 0 {
                        let mut data = vec![ZERO; r * o.d_r0];
                        for c in 0..r {
                            let sc = o.s[c];
                            for j in 0..o.d_r0 {
                                data[c * o.d_r0 + j] = o.vt[c * cols + j] * sc;
                            }
                        }
                        l_site.blocks.push(MultiChargeBlock {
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
                        l_site.blocks.push(MultiChargeBlock {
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

            self.lambda[k] = MultiBondLambda {
                sectors: lam_sectors,
            };
            new_right[k] = r_site;
            new_left[k] = l_site;
            u_map = next_u_map;
        }

        // Site 0: left[0] = Q_0 * u_map, right[0] = left[0] * lambda[1].
        let mut l0 = MultiSiteBlocks::default();
        let mut r0 = MultiSiteBlocks::default();
        for blk in &q_sites[0].blocks {
            let q_r = self.q_right(0, blk.q_left, blk.phys);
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
            l0.blocks.push(MultiChargeBlock {
                q_left: blk.q_left,
                phys: blk.phys,
                rows: blk.rows,
                cols: u_cols,
                data: l_data,
            });
            r0.blocks.push(MultiChargeBlock {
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

    /// Materialize the multi-symmetry block-sparse MPS into dense `SiteTensor`s, folding
    /// `global_phase` into site 0 and applying any per-site trailing 1q unitary (such as
    /// `H`-frame un-conjugation or Pauli-X frame restoration).
    pub(super) fn to_dense_sites(
        &self,
        global_phase: Complex64,
        post_1q: Option<&[Option<[[Complex64; 2]; 2]>]>,
        workspace_cap: u128,
        limits: &ResolvedLimits,
    ) -> Result<Vec<SiteTensor>> {
        let mut offsets: Vec<Vec<(ChargeKey, usize)>> = Vec::with_capacity(self.n + 1);
        let mut bond_dims: Vec<usize> = Vec::with_capacity(self.n + 1);
        for (bond_idx, bond) in self.lambda.iter().enumerate() {
            if bond_idx == self.n && self.two_sector_right {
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
        for k in 0..self.n {
            total_elems =
                total_elems.saturating_add(2u128 * bond_dims[k] as u128 * bond_dims[k + 1] as u128);
        }
        if total_elems > workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "symmetry MPS dense materialization",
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
                let q_r = self.q_right(k, blk.q_left, blk.phys);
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
