//! Temporal MPS, wire MPO zip-up contraction, and pinned to the causal mode compression.

use std::f64::consts::SQRT_2;

use super::{CombScratch, INIT_ZERO_VEC, SCHMIDT_REL_EPS};
use crate::backend::gemm::gemm_nn_f64;
use crate::backend::mpo::ptm::IDENTITY_PTM_1Q;
use crate::backend::tensor_linalg::{SvdWorkspace, svd_with_workspace_seq};

/// message `u -> v`, and `causal_for_vu[alpha] = u_ops[alpha][0][0]` for `v -> u`.
#[derive(Clone)]
pub(super) struct EdgeSchmidt {
    pub(super) u_ops: Vec<[[f64; 4]; 4]>,
    pub(super) v_ops: Vec<[[f64; 4]; 4]>,
    pub(super) causal_for_uv: Vec<f64>,
    pub(super) causal_for_vu: Vec<f64>,
}

impl EdgeSchmidt {
    pub(super) fn identity() -> Self {
        Self {
            u_ops: vec![IDENTITY_PTM_1Q],
            v_ops: vec![IDENTITY_PTM_1Q],
            causal_for_uv: vec![1.0],
            causal_for_vu: vec![1.0],
        }
    }

    pub(super) fn rank(&self) -> usize {
        self.u_ops.len()
    }

    pub(super) fn from_ptm_2q(ptm: &[[f64; 16]; 16]) -> Self {
        let mut mat = vec![0.0f64; 256];
        for r0 in 0..4 {
            for c0 in 0..4 {
                let row = r0 * 4 + c0;
                for r1 in 0..4 {
                    for c1 in 0..4 {
                        let col = r1 * 4 + c1;
                        mat[col * 16 + row] = ptm[r0 * 4 + r1][c0 * 4 + c1];
                    }
                }
            }
        }

        let mut ws = SvdWorkspace::<f64>::default();
        svd_with_workspace_seq(&mut ws, &mat, 16, 16);
        let res = &ws.result;
        let s0 = res.s.first().copied().unwrap_or(0.0);
        if s0 == 0.0 {
            return Self::identity();
        }
        let cutoff = s0 * SCHMIDT_REL_EPS;
        let rank = res.s.iter().take_while(|&&s| s > cutoff).count().max(1);

        let mut u_ops = Vec::with_capacity(rank);
        let mut v_ops = Vec::with_capacity(rank);
        let mut causal_for_uv = Vec::with_capacity(rank);
        let mut causal_for_vu = Vec::with_capacity(rank);
        for alpha in 0..rank {
            let root_s = res.s[alpha].sqrt();
            let mut u_op = [[0.0f64; 4]; 4];
            let mut v_op = [[0.0f64; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    let idx = r * 4 + c;
                    // `res.u` is 16 x k column-major; `res.vt` is k x 16 row-major.
                    u_op[r][c] = root_s * res.u[alpha * 16 + idx];
                    v_op[r][c] = root_s * res.vt[alpha * 16 + idx];
                }
            }
            causal_for_uv.push(v_op[0][0]);
            causal_for_vu.push(u_op[0][0]);
            u_ops.push(u_op);
            v_ops.push(v_op);
        }
        Self {
            u_ops,
            v_ops,
            causal_for_uv,
            causal_for_vu,
        }
    }
}

/// Real 1D temporal tensor site `(bond_left, phys, bond_right)` in row-major order.
#[derive(Clone)]
pub(super) struct TempSite {
    pub(super) bl: usize,
    pub(super) phys: usize,
    pub(super) br: usize,
    pub(super) data: Vec<f64>,
}

impl TempSite {
    #[inline(always)]
    pub(super) fn idx(&self, l: usize, p: usize, r: usize) -> usize {
        (l * self.phys + p) * self.br + r
    }
}

/// Real 1D temporal MPS representing one directed causal process tensor message `m_{u -> v}`.
#[derive(Clone)]
pub(super) struct TemporalMps {
    pub(super) sites: Vec<TempSite>,
}

impl TemporalMps {
    /// Trivial rank-1 Markovian product message initialized to the causal trace-preserving
    /// boundary (proportional to `v_tr^T A_alpha v_init` at each cycle) and normalized by trace
    /// against `causal_vecs`.
    pub(super) fn trivial(
        ranks: &[usize],
        ops_on_sender: &[&[[[f64; 4]; 4]]],
        causal_vecs: &[&[f64]],
    ) -> Self {
        let mut sites = Vec::with_capacity(ranks.len());
        for (t, &r) in ranks.iter().enumerate() {
            let mut data = vec![0.0; r];
            for (alpha, op) in ops_on_sender[t].iter().enumerate() {
                let mut val = 0.0;
                for c in 0..4 {
                    val += SQRT_2 * op[0][c] * INIT_ZERO_VEC[c];
                }
                data[alpha] = val;
            }
            let z: f64 = data.iter().zip(causal_vecs[t]).map(|(a, b)| a * b).sum();
            if z.abs() > 1e-15 {
                for x in &mut data {
                    *x /= z;
                }
            } else {
                let norm: f64 = data.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm > 1e-15 {
                    for x in &mut data {
                        *x /= norm;
                    }
                } else {
                    data[0] = 1.0;
                }
            }
            sites.push(TempSite {
                bl: 1,
                phys: r,
                br: 1,
                data,
            });
        }
        Self { sites }
    }

    pub(super) fn max_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.br).max().unwrap_or(1)
    }

    /// Canonical two sweep compression using Thin QR left canonicalization and
    /// right-to-left pinned to the causal mode SVD truncation.
    ///
    /// When `causal_vecs` is `Some(vecs)`, each site `t >= 1` pins the unit causal trace
    /// mode `u_0[p * br + 0] = vecs[t][p] / ||vecs[t]||` as row 0 of `V_new` and truncates
    /// only its orthogonal complement `M_perp = M - (M u_0) u_0^T`, preserving global
    /// trace-preserving causality identically at any `max_bond >= 1`.
    pub(super) fn compress_causal(
        &mut self,
        max_bond: usize,
        svd_eps: f64,
        causal_vecs: Option<&[&[f64]]>,
        scratch: &mut CombScratch,
    ) -> f64 {
        self.compress_inner(max_bond, svd_eps, causal_vecs, true, scratch)
    }

    /// Canonical two sweep compression without rescaling `site[0]`, preserving the exact
    /// linear scale of fluctuation vectors during deflated cycle transfer sweeps.
    pub(super) fn compress_unnormalized(
        &mut self,
        max_bond: usize,
        svd_eps: f64,
        scratch: &mut CombScratch,
    ) -> f64 {
        self.compress_inner(max_bond, svd_eps, None, false, scratch)
    }

    /// Exact Euclidean inner product `<self | other>` in `O(T * r * D^3)` time.
    pub(super) fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.sites.len(), other.sites.len());
        let mut env = vec![1.0f64];
        let mut cur_a = 1usize;
        let mut cur_b = 1usize;
        for (sa, sb) in self.sites.iter().zip(&other.sites) {
            debug_assert_eq!(sa.bl, cur_a);
            debug_assert_eq!(sb.bl, cur_b);
            debug_assert_eq!(sa.phys, sb.phys);
            let phys = sa.phys;
            let mut tmp = vec![0.0f64; sa.br * phys * cur_b];
            for la in 0..cur_a {
                for lb in 0..cur_b {
                    let ev = env[la * cur_b + lb];
                    if ev == 0.0 {
                        continue;
                    }
                    for p in 0..phys {
                        let a_base = (la * phys + p) * sa.br;
                        for ra in 0..sa.br {
                            let av = sa.data[a_base + ra];
                            if av != 0.0 {
                                tmp[(ra * phys + p) * cur_b + lb] += ev * av;
                            }
                        }
                    }
                }
            }
            let mut next_env = vec![0.0f64; sa.br * sb.br];
            for ra in 0..sa.br {
                for p in 0..phys {
                    let t_base = (ra * phys + p) * cur_b;
                    for lb in 0..cur_b {
                        let tv = tmp[t_base + lb];
                        if tv == 0.0 {
                            continue;
                        }
                        let b_base = (lb * phys + p) * sb.br;
                        let dst = &mut next_env[ra * sb.br..(ra + 1) * sb.br];
                        for (d, &bv) in dst.iter_mut().zip(&sb.data[b_base..b_base + sb.br]) {
                            *d += tv * bv;
                        }
                    }
                }
            }
            env = next_env;
            cur_a = sa.br;
            cur_b = sb.br;
        }
        debug_assert_eq!(env.len(), 1);
        env[0]
    }

    pub(super) fn norm_frob(&self) -> f64 {
        self.dot(self).max(0.0).sqrt()
    }

    pub(super) fn scale(&mut self, factor: f64) {
        if let Some(s0) = self.sites.first_mut() {
            for x in &mut s0.data {
                *x *= factor;
            }
        }
    }

    /// Exact direct sum linear combination `alpha * self + beta * other`.
    pub(super) fn add_scaled(&self, alpha: f64, other: &Self, beta: f64) -> Self {
        debug_assert_eq!(self.sites.len(), other.sites.len());
        let len = self.sites.len();
        if len == 1 {
            let sa = &self.sites[0];
            let sb = &other.sites[0];
            let data: Vec<f64> = sa
                .data
                .iter()
                .zip(&sb.data)
                .map(|(&a, &b)| alpha * a + beta * b)
                .collect();
            return Self {
                sites: vec![TempSite {
                    bl: 1,
                    phys: sa.phys,
                    br: 1,
                    data,
                }],
            };
        }
        let mut sites = Vec::with_capacity(len);
        for t in 0..len {
            let sa = &self.sites[t];
            let sb = &other.sites[t];
            debug_assert_eq!(sa.phys, sb.phys);
            let phys = sa.phys;
            let bl = if t == 0 { 1 } else { sa.bl + sb.bl };
            let br = if t + 1 == len { 1 } else { sa.br + sb.br };
            let mut data = vec![0.0f64; bl * phys * br];
            let scale_a = if t == 0 { alpha } else { 1.0 };
            let scale_b = if t == 0 { beta } else { 1.0 };
            for l in 0..sa.bl {
                for p in 0..phys {
                    for r in 0..sa.br {
                        data[(l * phys + p) * br + r] += scale_a * sa.data[sa.idx(l, p, r)];
                    }
                }
            }
            let l_off = if t == 0 { 0 } else { sa.bl };
            let r_off = if t + 1 == len { 0 } else { sa.br };
            for l in 0..sb.bl {
                for p in 0..phys {
                    for r in 0..sb.br {
                        data[((l + l_off) * phys + p) * br + (r + r_off)] +=
                            scale_b * sb.data[sb.idx(l, p, r)];
                    }
                }
            }
            sites.push(TempSite { bl, phys, br, data });
        }
        Self { sites }
    }

    fn compress_inner(
        &mut self,
        max_bond: usize,
        svd_eps: f64,
        causal_vecs: Option<&[&[f64]]>,
        normalize: bool,
        scratch: &mut CombScratch,
    ) -> f64 {
        let len = self.sites.len();
        if len == 0 {
            return 0.0;
        }
        if len == 1 {
            if !normalize {
                return 0.0;
            }
            let s0 = &mut self.sites[0];
            if let Some(cvecs) = causal_vecs {
                let z: f64 = s0.data.iter().zip(cvecs[0]).map(|(a, b)| a * b).sum();
                if z.abs() > 1e-15 {
                    for x in &mut s0.data {
                        *x /= z;
                    }
                    return 0.0;
                }
            }
            let norm: f64 = s0.data.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-30 {
                for x in &mut s0.data {
                    *x /= norm;
                }
            }
            return 0.0;
        }

        // Sweep 1 (left -> right): Thin QR left orthonormalization (5-10x faster than SVD).
        for t in 0..len - 1 {
            let bl = self.sites[t].bl;
            let phys = self.sites[t].phys;
            let br = self.sites[t].br;
            let m = bl * phys;
            let n = br;

            let mut col_a = vec![0.0f64; m * n];
            for row in 0..m {
                for col in 0..n {
                    col_a[col * m + row] = self.sites[t].data[row * n + col];
                }
            }
            scratch.qr.factorize_seq(&col_a, m, n);
            let rank = scratch.qr.rank;
            if rank == 0 {
                self.sites[t].br = 1;
                self.sites[t].data = vec![0.0f64; m];
                let next = &mut self.sites[t + 1];
                let next_cols = next.phys * next.br;
                next.bl = 1;
                next.data = vec![0.0f64; next_cols];
                continue;
            }
            let k_keep = rank;

            let mut new_left = vec![0.0f64; m * k_keep];
            for row in 0..m {
                for k in 0..k_keep {
                    new_left[row * k_keep + k] = scratch.qr.q[k * m + row];
                }
            }
            self.sites[t].br = k_keep;
            self.sites[t].data = new_left;

            // Absorb `R` (`k_keep x n`, row-major slice of reusable scratch) into `site[t + 1]`.
            let next = &mut self.sites[t + 1];
            let next_cols = next.phys * next.br;
            let mut merged = vec![0.0f64; k_keep * next_cols];
            gemm_nn_f64(
                &mut merged,
                &scratch.qr.r[..k_keep * n],
                &next.data,
                k_keep,
                n,
                next_cols,
            );
            next.bl = k_keep;
            next.data = merged;
        }

        // Sweep 2 (right -> left): pinned to the causal mode SVD truncation in right-canonical gauge.
        let mut max_discard = 0.0f64;
        let mut c_norms_prod = 1.0f64;

        for t in (1..len).rev() {
            let bl = self.sites[t].bl;
            let phys = self.sites[t].phys;
            let br = self.sites[t].br;
            let m = bl;
            let n = phys * br;

            // Check whether causal mode pinning applies at site `t`.
            let pin_vec: Option<Vec<f64>> = causal_vecs.and_then(|cvecs| {
                let cv = cvecs[t];
                let cn: f64 = cv.iter().map(|x| x * x).sum::<f64>().sqrt();
                if cn > 1e-15 {
                    c_norms_prod *= cn;
                    let mut u0 = vec![0.0f64; n];
                    for (p, &val) in cv.iter().enumerate().take(phys) {
                        u0[p * br] = val / cn;
                    }
                    Some(u0)
                } else {
                    None
                }
            });

            if let Some(u0) = pin_vec {
                // `mu0 = M * u_0` (length `m`), projected orthogonal complement `M_perp = M - mu0 * u0^T`.
                let mut mu0 = vec![0.0f64; m];
                for (row, mu0_val) in mu0.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for p in 0..phys {
                        let u0v = u0[p * br];
                        if u0v != 0.0 {
                            acc += self.sites[t].data[row * n + p * br] * u0v;
                        }
                    }
                    *mu0_val = acc;
                }
                let mu0_norm_sq: f64 = mu0.iter().map(|x| x * x).sum();

                let mut col_perp = vec![0.0f64; m * n];
                for row in 0..m {
                    let mv = mu0[row];
                    for col in 0..n {
                        col_perp[col * m + row] = self.sites[t].data[row * n + col] - mv * u0[col];
                    }
                }

                let mut k_rem = 0usize;
                let mut us_rem: Vec<f64> = Vec::new();
                let mut vt_rem: Vec<f64> = Vec::new();

                if max_bond > 1 {
                    svd_with_workspace_seq(&mut scratch.svd, &col_perp, m, n);
                    let res = &scratch.svd.result;
                    let s0 = res.s.first().copied().unwrap_or(0.0);
                    let s_ref = s0.max(mu0_norm_sq.sqrt());
                    let total_sq: f64 = mu0_norm_sq + res.s.iter().map(|&sv| sv * sv).sum::<f64>();

                    if s0 > 0.0 && s_ref > 0.0 {
                        let cut = svd_eps * s_ref;
                        k_rem = res
                            .s
                            .iter()
                            .take_while(|&&sv| sv > cut)
                            .count()
                            .min(max_bond - 1);
                    }
                    if total_sq > 0.0 && k_rem < res.s.len() {
                        let disc_sq: f64 = res.s[k_rem..].iter().map(|&sv| sv * sv).sum();
                        max_discard = max_discard.max(disc_sq / total_sq);
                    }

                    vt_rem = vec![0.0f64; k_rem * n];
                    for k in 0..k_rem {
                        vt_rem[k * n..(k + 1) * n].copy_from_slice(&res.vt[k * n..(k + 1) * n]);
                    }
                    us_rem = vec![0.0f64; m * k_rem];
                    for row in 0..m {
                        for k in 0..k_rem {
                            us_rem[row * k_rem + k] = res.u[k * m + row] * res.s[k];
                        }
                    }
                } else {
                    let perp_sq: f64 = col_perp.iter().map(|x| x * x).sum();
                    let total_sq = mu0_norm_sq + perp_sq;
                    if total_sq > 0.0 {
                        max_discard = max_discard.max(perp_sq / total_sq);
                    }
                }

                let k_keep = 1 + k_rem;
                let mut new_right = vec![0.0f64; k_keep * n];
                new_right[..n].copy_from_slice(&u0);
                if k_rem > 0 {
                    new_right[n..].copy_from_slice(&vt_rem);
                }
                self.sites[t].bl = k_keep;
                self.sites[t].data = new_right;

                let mut l_mat = vec![0.0f64; m * k_keep];
                for row in 0..m {
                    l_mat[row * k_keep] = mu0[row];
                    for k in 0..k_rem {
                        l_mat[row * k_keep + 1 + k] = us_rem[row * k_rem + k];
                    }
                }
                let prev = &mut self.sites[t - 1];
                let prev_rows = prev.bl * prev.phys;
                let mut merged = vec![0.0f64; prev_rows * k_keep];
                gemm_nn_f64(&mut merged, &prev.data, &l_mat, prev_rows, m, k_keep);
                prev.br = k_keep;
                prev.data = merged;
            } else {
                let mut col_a = vec![0.0f64; m * n];
                for row in 0..m {
                    for col in 0..n {
                        col_a[col * m + row] = self.sites[t].data[row * n + col];
                    }
                }
                svd_with_workspace_seq(&mut scratch.svd, &col_a, m, n);
                let res = &scratch.svd.result;
                let s0 = res.s.first().copied().unwrap_or(0.0);
                let total_sq: f64 = res.s.iter().map(|&sv| sv * sv).sum();
                let k_keep = if s0 > 0.0 {
                    let cut = svd_eps * s0;
                    res.s
                        .iter()
                        .take_while(|&&sv| sv > cut)
                        .count()
                        .min(max_bond)
                        .max(1)
                } else {
                    1
                };
                if total_sq > 0.0 && k_keep < res.s.len() {
                    let disc_sq: f64 = res.s[k_keep..].iter().map(|&sv| sv * sv).sum();
                    max_discard = max_discard.max(disc_sq / total_sq);
                }

                let mut new_right = vec![0.0f64; k_keep * n];
                new_right.copy_from_slice(&res.vt[..k_keep * n]);
                self.sites[t].bl = k_keep;
                self.sites[t].data = new_right;

                let mut us = vec![0.0f64; m * k_keep];
                for row in 0..m {
                    for k in 0..k_keep {
                        us[row * k_keep + k] = res.u[k * m + row] * res.s[k];
                    }
                }
                let prev = &mut self.sites[t - 1];
                let prev_rows = prev.bl * prev.phys;
                let mut merged = vec![0.0f64; prev_rows * k_keep];
                gemm_nn_f64(&mut merged, &prev.data, &us, prev_rows, m, k_keep);
                prev.br = k_keep;
                prev.data = merged;
            }
        }

        if !normalize {
            return max_discard;
        }

        // Normalize `site[0]` using exact causal trace `<c_0 (x) ... (x) c_{T-1} | m> = 1`,
        // fixing both physical scale and global sign `+1`.
        let s0 = &mut self.sites[0];
        if let Some(cvecs) = causal_vecs {
            let br0 = s0.br;
            let mut z = 0.0;
            for (p, &cv) in cvecs[0].iter().enumerate().take(s0.phys) {
                z += cv * s0.data[p * br0];
            }
            let total_z = z * c_norms_prod;
            if total_z.abs() > 1e-15 {
                let inv = 1.0 / total_z;
                for x in &mut s0.data {
                    *x *= inv;
                }
                return max_discard;
            }
        }
        let norm: f64 = s0.data.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-30 {
            let inv = 1.0 / norm;
            for x in &mut s0.data {
                *x *= inv;
            }
        }
        max_discard
    }
}

/// Real temporal MPO acting on a single qubit's 4D Pauli wire across `T` blocks.
///
/// Site `t` has shape `(bl, 4_out, 4_in, br)`, stored as `TempSite` with `phys = 16`
/// where `p = 4 * out + inp`.
#[derive(Clone)]
pub(super) struct WireMpo {
    pub(super) sites: Vec<TempSite>,
}

/// Causal covector for a 16-component `WireMpo` site (`p = 0` selects `out=0, inp=0`, i.e.,
/// the trace-preserving identity-to-identity block `<e_0 | M_t | e_0>`).
const WIRE_CAUSAL_VEC: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

impl WireMpo {
    pub(super) fn from_local_ptms(ptms: &[[[f64; 4]; 4]]) -> Self {
        let sites = ptms
            .iter()
            .map(|m| {
                let mut data = vec![0.0; 16];
                for out in 0..4 {
                    for inp in 0..4 {
                        data[out * 4 + inp] = m[out][inp];
                    }
                }
                TempSite {
                    bl: 1,
                    phys: 16,
                    br: 1,
                    data,
                }
            })
            .collect();
        Self { sites }
    }

    pub(super) fn max_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.br).max().unwrap_or(1)
    }

    #[allow(clippy::needless_range_loop)]
    pub(super) fn from_incoming_message(
        msg: &TemporalMps,
        ops: &[&[[[f64; 4]; 4]]],
        total_blocks: usize,
        shift: usize,
    ) -> Self {
        let mut sites = Vec::with_capacity(total_blocks);
        for blk in 0..total_blocks {
            if blk < shift || blk - shift >= msg.sites.len() {
                let mut data = vec![0.0; 16];
                for p in 0..4 {
                    data[p * 4 + p] = 1.0;
                }
                sites.push(TempSite {
                    bl: 1,
                    phys: 16,
                    br: 1,
                    data,
                });
            } else {
                let t = blk - shift;
                let ms = &msg.sites[t];
                let mut data = vec![0.0f64; ms.bl * 16 * ms.br];
                for l in 0..ms.bl {
                    for (alpha, op) in ops[t].iter().enumerate().take(ms.phys) {
                        for r in 0..ms.br {
                            let w = ms.data[ms.idx(l, alpha, r)];
                            if w == 0.0 {
                                continue;
                            }
                            for out in 0..4 {
                                for inp in 0..4 {
                                    let v = op[out][inp];
                                    if v != 0.0 {
                                        let p = out * 4 + inp;
                                        data[(l * 16 + p) * ms.br + r] += w * v;
                                    }
                                }
                            }
                        }
                    }
                }
                sites.push(TempSite {
                    bl: ms.bl,
                    phys: 16,
                    br: ms.br,
                    data,
                });
            }
        }
        Self { sites }
    }

    /// Compose `after * before` on the 4D wire.
    ///
    /// Uses an exact without SVDs fast path when either operand has bond dimension 1, and
    /// left-to-right zip-up SVD contraction (eliminating the `O(D_M^6)` Kronecker blowup)
    /// when both operands carry temporal memory bonds, followed by a pinned to the causal mode
    /// right-to-left compression sweep.
    #[allow(clippy::needless_range_loop)]
    pub(super) fn compose_and_compress(
        after: &Self,
        before: &Self,
        max_bond: usize,
        svd_eps: f64,
        scratch: &mut CombScratch,
    ) -> (Self, f64) {
        Self::compose_and_compress_inner(after, before, max_bond, svd_eps, true, scratch)
    }

    pub(super) fn compose_and_compress_unnormalized(
        after: &Self,
        before: &Self,
        max_bond: usize,
        svd_eps: f64,
        scratch: &mut CombScratch,
    ) -> (Self, f64) {
        Self::compose_and_compress_inner(after, before, max_bond, svd_eps, false, scratch)
    }

    #[allow(clippy::needless_range_loop)]
    fn compose_and_compress_inner(
        after: &Self,
        before: &Self,
        max_bond: usize,
        svd_eps: f64,
        normalize: bool,
        scratch: &mut CombScratch,
    ) -> (Self, f64) {
        debug_assert_eq!(after.sites.len(), before.sites.len());
        let len = after.sites.len();
        let a_max = after.max_bond_dim();
        let b_max = before.max_bond_dim();

        // Fast path: if either side is bond-1 (e.g., local PTMs or 1D/bridge vertices),
        // multiply 4x4 wire matrices directly with zero SVDs.
        if a_max == 1 || b_max == 1 {
            let mut sites = Vec::with_capacity(len);
            for t in 0..len {
                let a = &after.sites[t];
                let b = &before.sites[t];
                let bl = a.bl * b.bl;
                let br = a.br * b.br;
                let mut data = vec![0.0f64; bl * 16 * br];
                for la in 0..a.bl {
                    for lb in 0..b.bl {
                        let l = la * b.bl + lb;
                        for ra in 0..a.br {
                            for rb in 0..b.br {
                                let r = ra * b.br + rb;
                                for out in 0..4 {
                                    for mid in 0..4 {
                                        let av = a.data[a.idx(la, out * 4 + mid, ra)];
                                        if av == 0.0 {
                                            continue;
                                        }
                                        for inp in 0..4 {
                                            let bv = b.data[b.idx(lb, mid * 4 + inp, rb)];
                                            if bv != 0.0 {
                                                data[(l * 16 + out * 4 + inp) * br + r] += av * bv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                sites.push(TempSite {
                    bl,
                    phys: 16,
                    br,
                    data,
                });
            }
            if a_max.max(b_max) <= max_bond {
                return (WireMpo { sites }, 0.0);
            }
            let mut mps = TemporalMps { sites };
            let disc = if normalize {
                let cvecs: Vec<&[f64]> = vec![&WIRE_CAUSAL_VEC[..]; len];
                mps.compress_causal(max_bond, svd_eps, Some(&cvecs), scratch)
            } else {
                mps.compress_unnormalized(max_bond, svd_eps, scratch)
            };
            return (WireMpo { sites: mps.sites }, disc);
        }

        // General case (both operands have bond > 1): left-to-right zip-up SVD contraction.
        // Carry tensor `carry` has shape `(chi_prev, a.bl * b.bl)` row-major.
        let zip_cap = (max_bond * 2).max(max_bond);
        let mut carry = vec![1.0f64];
        let mut chi_prev = 1usize;
        let mut sites = Vec::with_capacity(len);
        let mut max_disc = 0.0f64;

        for t in 0..len {
            let a = &after.sites[t];
            let b = &before.sites[t];
            let abl = a.bl;
            let abr = a.br;
            let bbl = b.bl;
            let bbr = b.br;

            // Step 1: contract `carry[chi, la, lb]` with `B[lb, mid, inp, rb]` ->
            // `t1[chi, la, mid, inp, rb]`.
            let mut t1 = vec![0.0f64; chi_prev * abl * 16 * bbr];
            for chi in 0..chi_prev {
                for la in 0..abl {
                    let c_base = (chi * abl + la) * bbl;
                    let dst_base = (chi * abl + la) * 16 * bbr;
                    for lb in 0..bbl {
                        let cv = carry[c_base + lb];
                        if cv == 0.0 {
                            continue;
                        }
                        let b_src = &b.data[lb * 16 * bbr..(lb + 1) * 16 * bbr];
                        let dst = &mut t1[dst_base..dst_base + 16 * bbr];
                        for (d, &bv) in dst.iter_mut().zip(b_src) {
                            *d += cv * bv;
                        }
                    }
                }
            }

            // Step 2: contract `t1[chi, la, mid, inp, rb]` with `A[la, out, mid, ra]` ->
            // `theta[(chi, out, inp), (ra, rb)]` (row-major `m x n`).
            let m = chi_prev * 16;
            let n = abr * bbr;
            let mut theta = vec![0.0f64; m * n];
            for chi in 0..chi_prev {
                for la in 0..abl {
                    let t1_base = (chi * abl + la) * 16 * bbr;
                    for out in 0..4 {
                        for mid in 0..4 {
                            let a_row = &a.data
                                [a.idx(la, out * 4 + mid, 0)..a.idx(la, out * 4 + mid, 0) + abr];
                            for inp in 0..4 {
                                let t1_row = &t1[t1_base + (mid * 4 + inp) * bbr
                                    ..t1_base + (mid * 4 + inp + 1) * bbr];
                                let dst_row = &mut theta[(chi * 16 + out * 4 + inp) * n
                                    ..(chi * 16 + out * 4 + inp + 1) * n];
                                for ra in 0..abr {
                                    let av = a_row[ra];
                                    if av == 0.0 {
                                        continue;
                                    }
                                    let dst_slice = &mut dst_row[ra * bbr..(ra + 1) * bbr];
                                    for (d, &tv) in dst_slice.iter_mut().zip(t1_row) {
                                        *d += av * tv;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if t + 1 == len {
                debug_assert_eq!(n, 1);
                sites.push(TempSite {
                    bl: chi_prev,
                    phys: 16,
                    br: 1,
                    data: theta,
                });
            } else {
                // Step 3: thin SVD on `(m, n)` (column-major), keeping `chi_next <= zip_cap`.
                let mut col_theta = vec![0.0f64; m * n];
                for row in 0..m {
                    for col in 0..n {
                        col_theta[col * m + row] = theta[row * n + col];
                    }
                }
                svd_with_workspace_seq(&mut scratch.svd, &col_theta, m, n);
                let res = &scratch.svd.result;
                let s0 = res.s.first().copied().unwrap_or(0.0);
                let total_sq: f64 = res.s.iter().map(|&sv| sv * sv).sum();
                let chi_next = if s0 > 0.0 {
                    let cut = (svd_eps * 0.1) * s0;
                    res.s
                        .iter()
                        .take_while(|&&sv| sv > cut)
                        .count()
                        .min(zip_cap)
                        .max(1)
                } else {
                    1
                };
                if total_sq > 0.0 && chi_next < res.s.len() {
                    let disc_sq: f64 = res.s[chi_next..].iter().map(|&sv| sv * sv).sum();
                    max_disc = max_disc.max(disc_sq / total_sq);
                }

                let mut site_data = vec![0.0f64; m * chi_next];
                for row in 0..m {
                    for k in 0..chi_next {
                        site_data[row * chi_next + k] = res.u[k * m + row];
                    }
                }
                sites.push(TempSite {
                    bl: chi_prev,
                    phys: 16,
                    br: chi_next,
                    data: site_data,
                });

                carry = vec![0.0f64; chi_next * n];
                for k in 0..chi_next {
                    let sv = res.s[k];
                    for col in 0..n {
                        carry[k * n + col] = sv * res.vt[k * n + col];
                    }
                }
                chi_prev = chi_next;
            }
        }

        // Final right-to-left compression from `zip_cap -> max_bond`.
        let mut mps = TemporalMps { sites };
        let sweep_disc = if normalize {
            let cvecs: Vec<&[f64]> = vec![&WIRE_CAUSAL_VEC[..]; len];
            mps.compress_causal(max_bond, svd_eps, Some(&cvecs), scratch)
        } else {
            mps.compress_unnormalized(max_bond, svd_eps, scratch)
        };
        (WireMpo { sites: mps.sites }, max_disc.max(sweep_disc))
    }
}
