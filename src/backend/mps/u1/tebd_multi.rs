//! Multi-symmetry (`U(1)^k` with `k <= 4` and `Z_2`) charge keys, specialized two-site
//! contraction kernels, and TEBD wrapper over the shared generic block-sparse core.

use num_complex::Complex64;

use super::detect_multi::{U1GateKind, U1MultiGate2q, Z2Gate2q};
use super::sample::{right_canonicalize_blocks_generic, sample_blocks_batched_generic};
use super::tebd::{
    BondLambda, ChargeBlock, ChargeStep, LayerReport, SectorSvdOut, SiteBlocks, TaskDesc,
    U1WorkerScratch, add_scaled_submatrix, apply_diag_1q_sites, execute_sector_tasks,
    finish_sector_svd, recanonicalize_exact_generic, sector_lambda_pair_conditioned,
    to_dense_sites_generic,
};
use crate::backend::gemm::gemm_nn_seq;
use crate::backend::mps::svd::scratch_slice;
use crate::backend::mps::{ONE, SiteTensor, ZERO};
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

struct Z2ChargeStep;

impl ChargeStep<ChargeKey> for Z2ChargeStep {
    #[inline(always)]
    fn q_right(&self, _site: usize, q_left: ChargeKey, phys: u8) -> ChargeKey {
        if phys == 0 { q_left } else { q_left.xor_z2() }
    }

    #[inline(always)]
    fn q_left_for_one(&self, _site: usize, q_r: ChargeKey) -> Option<ChargeKey> {
        Some(q_r.xor_z2())
    }
}

struct U1MultiChargeStep<'a>(&'a [u8]);

impl ChargeStep<ChargeKey> for U1MultiChargeStep<'_> {
    #[inline(always)]
    fn q_right(&self, site: usize, q_left: ChargeKey, phys: u8) -> ChargeKey {
        if phys == 0 {
            q_left
        } else {
            q_left.add_comp(self.0[site])
        }
    }

    #[inline(always)]
    fn q_left_for_one(&self, site: usize, q_r: ChargeKey) -> Option<ChargeKey> {
        q_r.sub_comp(self.0[site])
    }
}

/// Multi-symmetry block-sparse Hastings canonical MPS for `U(1)^k` (`k in 2..=4`) or `Z_2`.
pub(super) struct MultiSymMps {
    n: usize,
    is_z2: bool,
    two_sector_right: bool,
    site_comp: Vec<u8>,
    left: Vec<SiteBlocks<ChargeKey>>,
    right: Vec<SiteBlocks<ChargeKey>>,
    lambda: Vec<BondLambda<ChargeKey>>,
}

#[derive(Clone, Copy)]
enum TaskGate {
    U1Multi { gate: U1MultiGate2q, c_in_l: u8 },
    Z2 { gate: Z2Gate2q },
}

#[derive(Clone, Copy)]
struct MultiSectorTask {
    left_site: usize,
    gate: TaskGate,
    q_m: ChargeKey,
    q_l1: Option<ChargeKey>,
    q_r1: ChargeKey,
    d_l0: usize,
    d_l1: usize,
    d_r0: usize,
    d_r1: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_two_site_u1_multi(
    s_left: &SiteBlocks<ChargeKey>,
    s_right: &SiteBlocks<ChargeKey>,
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
    s_left: &SiteBlocks<ChargeKey>,
    s_right: &SiteBlocks<ChargeKey>,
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

#[allow(clippy::too_many_arguments)]
fn run_multi_sector_svd(
    n_sites: usize,
    left: &[SiteBlocks<ChargeKey>],
    right: &[SiteBlocks<ChargeKey>],
    lambda: &[BondLambda<ChargeKey>],
    task: MultiSectorTask,
    svd_epsilon: f64,
    max_bond_dim: usize,
    ws: &mut U1WorkerScratch,
) -> SectorSvdOut<ChargeKey> {
    let k = task.left_site;
    let m = task.d_l0 + task.d_l1;
    let n = task.d_r0 + task.d_r1;
    ws.x_row.clear();
    ws.x_row.reserve(m * n);

    let lam_r0 = if task.d_r0 > 0 {
        lambda[k + 2].get(task.q_m)
    } else {
        None
    };
    let lam_r1 = if task.d_r1 > 0 {
        lambda[k + 2].get(task.q_r1)
    } else {
        None
    };
    let need_y = k + 1 < n_sites - 1 && !sector_lambda_pair_conditioned(lam_r0, lam_r1);
    let mut y_mat = Vec::new();

    match task.gate {
        TaskGate::U1Multi { gate, c_in_l } => {
            build_two_site_u1_multi(
                &right[k],
                &right[k + 1],
                gate,
                task.q_m,
                task.q_l1,
                c_in_l,
                task.d_l0,
                task.d_l1,
                task.d_r0,
                task.d_r1,
                &mut ws.x_row,
                &mut ws.p01,
                &mut ws.p10,
            );
            if need_y {
                build_two_site_u1_multi(
                    &left[k],
                    &left[k + 1],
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
                &right[k],
                &right[k + 1],
                gate,
                task.q_m,
                task.d_l0,
                task.d_l1,
                task.d_r0,
                task.d_r1,
                &mut ws.x_row,
                &mut ws.p01,
                &mut ws.p10,
            );
            if need_y {
                build_two_site_z2(
                    &left[k],
                    &left[k + 1],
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

    finish_sector_svd(
        k,
        &lambda[k],
        task.q_m,
        task.q_l1,
        Some(task.q_r1),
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

impl MultiSymMps {
    /// Construct the exact computational-basis product state for `U(1)^k` (`k in 2..=4`).
    pub(super) fn from_u1_basis_bits(init_bits: &[u8], init_site_comp: &[u8]) -> Self {
        let n = init_bits.len();
        let mut lambda = Vec::with_capacity(n + 1);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        let mut charge = ChargeKey::ZERO;
        lambda.push(BondLambda::from_single(ChargeKey::ZERO, vec![1.0]));
        for (site, &bit) in init_bits.iter().enumerate() {
            left.push(SiteBlocks::from_single(charge, bit, ONE));
            right.push(SiteBlocks::from_single(charge, bit, ONE));
            if bit != 0 {
                charge = charge.add_comp(init_site_comp[site]);
            }
            lambda.push(BondLambda::from_single(charge, vec![1.0]));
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
            lambda.push(BondLambda::from_single(ChargeKey::ZERO, vec![1.0]));
            for v in init_frame {
                let (bit, amp) = if v[1].norm_sqr() <= EPS_SQ {
                    (0u8, v[0])
                } else {
                    (1u8, v[1])
                };
                phase *= amp;
                left.push(SiteBlocks::from_single(charge, bit, ONE));
                right.push(SiteBlocks::from_single(charge, bit, ONE));
                if bit != 0 {
                    charge = charge.xor_z2();
                }
                lambda.push(BondLambda::from_single(charge, vec![1.0]));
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
            let mut site = SiteBlocks::default();
            let mut next_active = [false, false];
            let has0 = v[0].norm_sqr() > EPS_SQ;
            let has1 = v[1].norm_sqr() > EPS_SQ;
            for (ql_idx, &is_active) in active.iter().enumerate() {
                if !is_active {
                    continue;
                }
                let q_l = ChargeKey(ql_idx as u64);
                if has0 {
                    site.blocks.push(ChargeBlock {
                        q_left: q_l,
                        phys: 0,
                        rows: 1,
                        cols: 1,
                        data: vec![v[0]],
                    });
                    next_active[ql_idx] = true;
                }
                if has1 {
                    site.blocks.push(ChargeBlock {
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

        let mut lambda: Vec<BondLambda<ChargeKey>> = (0..=n)
            .map(|_| BondLambda {
                sectors: Vec::new(),
            })
            .collect();
        lambda[0] = BondLambda::from_single(ChargeKey::ZERO, vec![1.0]);
        let mut right_sectors = Vec::with_capacity(2);
        if active[0] {
            right_sectors.push((ChargeKey::ZERO, vec![1.0]));
        }
        if active[1] {
            right_sectors.push((ChargeKey::Z2_ONE, vec![1.0]));
        }
        let two_sector_right = right_sectors.len() > 1;
        lambda[n] = BondLambda {
            sectors: right_sectors,
        };

        let mut mps = Self {
            n,
            is_z2: true,
            two_sector_right,
            site_comp: Vec::new(),
            left,
            right: (0..n).map(|_| SiteBlocks::default()).collect(),
            lambda,
        };
        mps.recanonicalize_exact(workspaces)?;
        Ok((mps, ONE))
    }

    /// Apply a diagonal single-qubit unitary `diag(d[0], d[1])` to `site` in place.
    pub(super) fn apply_diag_1q(&mut self, site: usize, d: [Complex64; 2]) {
        apply_diag_1q_sites(&mut self.left, &mut self.right, site, d);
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
        let mut task_descs = Vec::new();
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
                let q_r1 = q_m.add_comp(c_out_r);
                let d_r0 = self.lambda[left_site + 2].dim(q_m);
                let d_r1 = self.lambda[left_site + 2].dim(q_r1);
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
                    left_site,
                    gate: TaskGate::U1Multi { gate, c_in_l },
                    q_m,
                    q_l1,
                    q_r1,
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

        let pair_sites: Vec<usize> = gates.iter().map(|&(s, _)| s).collect();
        let n_sites = self.n;
        let report = execute_sector_tasks(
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
                run_multi_sector_svd(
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
        let mut task_descs = Vec::with_capacity(gates.len() * 2);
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
                    left_site,
                    gate: TaskGate::Z2 { gate },
                    q_m,
                    q_l1: Some(q_flip),
                    q_r1: q_flip,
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

        let pair_sites: Vec<usize> = gates.iter().map(|&(s, _)| s).collect();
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
                run_multi_sector_svd(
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
    /// coupling, and unit norm without `Lambda` inversion.
    pub(super) fn recanonicalize_exact(
        &mut self,
        workspaces: &mut [U1WorkerScratch],
    ) -> Result<()> {
        if self.is_z2 {
            recanonicalize_exact_generic(
                self.n,
                &mut self.left,
                &mut self.right,
                &mut self.lambda,
                &Z2ChargeStep,
                workspaces,
            )
        } else {
            let step = U1MultiChargeStep(&self.site_comp);
            recanonicalize_exact_generic(
                self.n,
                &mut self.left,
                &mut self.right,
                &mut self.lambda,
                &step,
                workspaces,
            )
        }
    }

    pub(super) fn two_sector_right(&self) -> bool {
        self.two_sector_right
    }

    /// Materialize the multi-symmetry block-sparse MPS into dense `SiteTensor`s from
    /// `self.right`, folding `global_phase` into site 0 and applying any per-site trailing
    /// 1q unitary (such as `H`-frame un-conjugation or Pauli-X frame restoration).
    pub(super) fn to_dense_sites(
        &self,
        global_phase: Complex64,
        post_1q: Option<&[Option<[[Complex64; 2]; 2]>]>,
        workspace_cap: u128,
        limits: &ResolvedLimits,
    ) -> Result<Vec<SiteTensor>> {
        if self.is_z2 {
            to_dense_sites_generic(
                self.n,
                &self.right,
                &self.lambda,
                self.two_sector_right,
                &Z2ChargeStep,
                global_phase,
                post_1q,
                workspace_cap,
                limits,
                "symmetry MPS dense materialization",
            )
        } else {
            let step = U1MultiChargeStep(&self.site_comp);
            to_dense_sites_generic(
                self.n,
                &self.right,
                &self.lambda,
                self.two_sector_right,
                &step,
                global_phase,
                post_1q,
                workspace_cap,
                limits,
                "symmetry MPS dense materialization",
            )
        }
    }

    pub(super) fn into_right_parts(self) -> (Vec<SiteBlocks<ChargeKey>>, Vec<u8>) {
        (self.right, self.site_comp)
    }
}

pub(super) fn right_canonicalize_u1_multi_blocks(
    right: &mut [SiteBlocks<ChargeKey>],
    site_comp: &[u8],
) {
    let step = U1MultiChargeStep(site_comp);
    right_canonicalize_blocks_generic(right, &step);
}

pub(super) fn sample_u1_multi_blocks_batched(
    right: &[SiteBlocks<ChargeKey>],
    site_comp: &[u8],
    site_to_logical: &[usize],
    samples: &mut crate::backend::BasisSamples,
    seed: u64,
) -> Result<()> {
    let step = U1MultiChargeStep(site_comp);
    sample_blocks_batched_generic(right, &step, site_to_logical, samples, seed)
}

pub(super) fn right_canonicalize_z2_blocks(right: &mut [SiteBlocks<ChargeKey>]) {
    right_canonicalize_blocks_generic(right, &Z2ChargeStep);
}

pub(super) fn sample_z2_blocks_batched(
    right: &[SiteBlocks<ChargeKey>],
    site_to_logical: &[usize],
    samples: &mut crate::backend::BasisSamples,
    seed: u64,
) -> Result<()> {
    sample_blocks_batched_generic(right, &Z2ChargeStep, site_to_logical, samples, seed)
}
