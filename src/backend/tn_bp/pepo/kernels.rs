//! Local real tensor algebra, Gram Hilbert-Schmidt BP, trace vector contraction, and
//! rank-1 Wedderburn trace leg pinning kernels for PEPO BP.

use smallvec::SmallVec;

use super::{
    EIGEN_PAIR_TOL, ENV_SQRT_REG, EdgeUpdateOutput, MAX_EIGEN_SWEEPS, PIN_COND_LIMIT,
    PIN_DENOM_FLOOR, PepoSite,
};
use crate::backend::gemm::{gemm_nn_f64_seq, gemm_nt_f64_seq};
use crate::backend::mpo::ptm::{
    fold_1q_channel_into_1q_ptm, fold_1q_channel_into_2q_ptm, fold_2q_channel_into_2q_ptm,
};
use crate::backend::tensor_linalg::{
    SvdWorkspace, ThinQr, scratch_slice, svd_with_workspace_seq, truncated_svd_rank,
};
use crate::backend::tn_bp::BondEdge;
use crate::circuit::noise::NoiseEvent;
use crate::error::Result;

#[derive(Default)]
pub(super) struct EdgeScratch {
    qr_u: ThinQr<f64>,
    qr_v: ThinQr<f64>,
    svd: SvdWorkspace<f64>,
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
    perm: Vec<f64>,
    mat_col: Vec<f64>,
    phi: Vec<f64>,
    theta: Vec<f64>,
    theta_col: Vec<f64>,
    p_col: Vec<f64>,
    p_row: Vec<f64>,
    l_fac: Vec<f64>,
    r_fac: Vec<f64>,
    s_vals: Vec<f64>,
    q_row: Vec<f64>,
    fac_rk: Vec<f64>,
    merged: Vec<f64>,
    last_layout: Vec<f64>,
    w_ext: Vec<f64>,
    w_ext_next: Vec<f64>,
    c_u: Vec<f64>,
    c_v: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evolve_edge_pair(
    edge_id: usize,
    u: usize,
    v: usize,
    slot_u: usize,
    slot_v: usize,
    ptm_uv: &[[f64; 16]; 16],
    mut site_u: PepoSite,
    mut site_v: PepoSite,
    msgs_hs_sqrt: &[[Vec<f64>; 2]],
    msgs_hs_inv_sqrt: &[[Vec<f64>; 2]],
    msgs_tr: &[[Vec<f64>; 2]],
    max_bond_dim: usize,
    svd_epsilon: f64,
    scratch: &mut EdgeScratch,
) -> EdgeUpdateOutput {
    let d_old = site_u.dims[slot_u];
    let d_u_ext = site_u.bond_prod() / d_old;
    let d_v_ext = site_v.bond_prod() / d_old;

    // 1. Gauge external legs of u, permute shared leg last, pack col-major, run thin QR.
    let len_u = site_u.data.len();
    gauge_external_legs_into(
        &site_u,
        slot_u,
        msgs_hs_sqrt,
        &mut scratch.buf_a,
        &mut scratch.buf_b,
    );
    let perm_u = scratch_slice(&mut scratch.perm, len_u);
    move_leg_to_last_4(perm_u, &scratch.buf_a[..len_u], &site_u.dims, slot_u);
    let mat_u_col = scratch_slice(&mut scratch.mat_col, d_u_ext * 4 * d_old);
    for p in 0..4 {
        for ext in 0..d_u_ext {
            let src = &perm_u[(p * d_u_ext + ext) * d_old..(p * d_u_ext + ext + 1) * d_old];
            for (b, &val) in src.iter().enumerate() {
                let col = p * d_old + b;
                mat_u_col[col * d_u_ext + ext] = val;
            }
        }
    }
    scratch.qr_u.factorize_seq(mat_u_col, d_u_ext, 4 * d_old);
    let r_u = scratch.qr_u.rank.max(1);

    // 2. Gauge external legs of v, permute shared leg last, pack col-major, run thin QR.
    let len_v = site_v.data.len();
    gauge_external_legs_into(
        &site_v,
        slot_v,
        msgs_hs_sqrt,
        &mut scratch.buf_a,
        &mut scratch.buf_b,
    );
    let perm_v = scratch_slice(&mut scratch.perm, len_v);
    move_leg_to_last_4(perm_v, &scratch.buf_a[..len_v], &site_v.dims, slot_v);
    let mat_v_col = scratch_slice(&mut scratch.mat_col, d_v_ext * 4 * d_old);
    for p in 0..4 {
        for ext in 0..d_v_ext {
            let src = &perm_v[(p * d_v_ext + ext) * d_old..(p * d_v_ext + ext + 1) * d_old];
            for (b, &val) in src.iter().enumerate() {
                let col = p * d_old + b;
                mat_v_col[col * d_v_ext + ext] = val;
            }
        }
    }
    scratch.qr_v.factorize_seq(mat_v_col, d_v_ext, 4 * d_old);
    let r_v = scratch.qr_v.rank.max(1);

    // 3. Contract R_u (r_u * 4 x d_old) * R_v^T (d_old x r_v * 4) -> Phi [(a_u, p_u), (a_v, p_v)].
    let m = r_u * 4;
    let n = r_v * 4;
    let phi = scratch_slice(&mut scratch.phi, m * n);
    if scratch.qr_u.rank > 0 && scratch.qr_v.rank > 0 {
        gemm_nt_f64_seq(
            phi,
            &scratch.qr_u.r[..m * d_old],
            &scratch.qr_v.r[..n * d_old],
            m,
            d_old,
            n,
        );
    } else {
        phi.fill(0.0);
    }

    // 4. Apply 16x16 PTM into Theta [a_u * 4 + p_u', a_v * 4 + p_v'].
    let theta = scratch_slice(&mut scratch.theta, m * n);
    for au in 0..r_u {
        let row_base = au * 4;
        for av in 0..r_v {
            let col_base = av * 4;
            let mut in_vec = [0.0f64; 16];
            for pu in 0..4 {
                let phi_row = (row_base + pu) * n + col_base;
                for pv in 0..4 {
                    in_vec[pu * 4 + pv] = phi[phi_row + pv];
                }
            }
            for pu_p in 0..4 {
                let out_row = (row_base + pu_p) * n + col_base;
                for pv_p in 0..4 {
                    let ptm_row = &ptm_uv[pu_p * 4 + pv_p];
                    let mut acc = 0.0;
                    for k in 0..16 {
                        acc += ptm_row[k] * in_vec[k];
                    }
                    theta[out_row + pv_p] = acc;
                }
            }
        }
    }

    // 5. Factorize Theta with Rank-1 Wedderburn trace-leg pinning when truncating.
    let (d_new, discarded) = if m.min(n) > max_bond_dim {
        build_reduced_trace_vec_into(
            &site_u,
            slot_u,
            msgs_hs_inv_sqrt,
            msgs_tr,
            &scratch.qr_u.q,
            d_u_ext,
            r_u,
            &mut scratch.w_ext,
            &mut scratch.w_ext_next,
            &mut scratch.c_u,
        );
        build_reduced_trace_vec_into(
            &site_v,
            slot_v,
            msgs_hs_inv_sqrt,
            msgs_tr,
            &scratch.qr_v.q,
            d_v_ext,
            r_v,
            &mut scratch.w_ext,
            &mut scratch.w_ext_next,
            &mut scratch.c_v,
        );
        factorize_theta_wedderburn(m, n, max_bond_dim, svd_epsilon, scratch)
    } else {
        factorize_theta_svd(m, n, max_bond_dim, svd_epsilon, scratch)
    };

    // 6. Absorb L into Q_u (un-gauging external legs) and R_fac into Q_v in place.
    rebuild_site_from_qr_into(
        &scratch.qr_u.q[..d_u_ext * r_u],
        &scratch.l_fac[..m * d_new],
        d_u_ext,
        r_u,
        d_new,
        &mut site_u,
        slot_u,
        msgs_hs_inv_sqrt,
        true,
        &mut scratch.q_row,
        &mut scratch.fac_rk,
        &mut scratch.merged,
        &mut scratch.last_layout,
        &mut scratch.buf_a,
    );
    rebuild_site_from_qr_into(
        &scratch.qr_v.q[..d_v_ext * r_v],
        &scratch.r_fac[..d_new * n],
        d_v_ext,
        r_v,
        d_new,
        &mut site_v,
        slot_v,
        msgs_hs_inv_sqrt,
        false,
        &mut scratch.q_row,
        &mut scratch.fac_rk,
        &mut scratch.merged,
        &mut scratch.last_layout,
        &mut scratch.buf_a,
    );

    // Warm-start diagonal HS-BP message from the kept singular weights.
    let s_vals = &scratch.s_vals[..d_new];
    let mut hs_msg = vec![0.0; d_new * d_new];
    let mut hs_sqrt = vec![0.0; d_new * d_new];
    let mut hs_inv_sqrt = vec![0.0; d_new * d_new];
    let s_sum: f64 = s_vals.iter().sum();
    if s_sum > 1e-30 && s_sum.is_finite() {
        let inv = 1.0 / s_sum;
        let floor = (s_vals.iter().copied().fold(0.0, f64::max) * inv * ENV_SQRT_REG).max(1e-30);
        for (i, &sv) in s_vals.iter().enumerate() {
            let val = (sv * inv).max(0.0);
            let sq = val.max(floor).sqrt();
            hs_msg[i * d_new + i] = val;
            hs_sqrt[i * d_new + i] = sq;
            hs_inv_sqrt[i * d_new + i] = 1.0 / sq;
        }
    } else {
        let diag = 1.0 / d_new as f64;
        let sq = diag.sqrt();
        let inv_sq = 1.0 / sq;
        for i in 0..d_new {
            hs_msg[i * d_new + i] = diag;
            hs_sqrt[i * d_new + i] = sq;
            hs_inv_sqrt[i * d_new + i] = inv_sq;
        }
    }

    EdgeUpdateOutput {
        edge_id,
        u,
        v,
        site_u,
        site_v,
        d_new,
        discarded,
        hs_msg,
        hs_sqrt,
        hs_inv_sqrt,
    }
}

fn gauge_external_legs_into(
    site: &PepoSite,
    skip_slot: usize,
    msgs_hs_sqrt: &[[Vec<f64>; 2]],
    cur: &mut Vec<f64>,
    next: &mut Vec<f64>,
) {
    let len = site.data.len();
    cur.resize(len, 0.0);
    cur[..len].copy_from_slice(&site.data);
    next.resize(len, 0.0);
    for (j, leg) in site.neighbors.iter().enumerate() {
        if j == skip_slot || site.dims[j] <= 1 {
            continue;
        }
        let d_j = site.dims[j];
        let r = &msgs_hs_sqrt[leg.edge][1 - leg.side];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        apply_leg_matrix_f64(
            &mut next[..len],
            &cur[..len],
            4 * outer_bonds,
            d_j,
            inner,
            r,
        );
        std::mem::swap(cur, next);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_reduced_trace_vec_into(
    site: &PepoSite,
    skip_slot: usize,
    msgs_hs_inv_sqrt: &[[Vec<f64>; 2]],
    msgs_tr: &[[Vec<f64>; 2]],
    q_col: &[f64],
    d_ext: usize,
    rank: usize,
    w_ext: &mut Vec<f64>,
    w_ext_next: &mut Vec<f64>,
    out_c: &mut Vec<f64>,
) {
    // External trace weight vector w_ext = kron_{j != skip_slot} (R_inv_j * c_{nbr_j -> site}).
    w_ext.clear();
    w_ext.push(1.0);
    let mut leg_w: SmallVec<[f64; 32]> = SmallVec::new();
    for (j, leg) in site.neighbors.iter().enumerate() {
        if j == skip_slot {
            continue;
        }
        let d_j = site.dims[j];
        let c_in = &msgs_tr[leg.edge][1 - leg.side];
        leg_w.clear();
        if d_j > 1 {
            let r_inv = &msgs_hs_inv_sqrt[leg.edge][1 - leg.side];
            for r in 0..d_j {
                let row = &r_inv[r * d_j..(r + 1) * d_j];
                leg_w.push(dot_slice(row, c_in));
            }
        } else {
            leg_w.extend_from_slice(c_in);
        }
        w_ext_next.clear();
        w_ext_next.reserve(w_ext.len() * leg_w.len());
        for &a in w_ext.iter() {
            for &b in &leg_w {
                w_ext_next.push(a * b);
            }
        }
        std::mem::swap(w_ext, w_ext_next);
    }
    debug_assert_eq!(w_ext.len(), d_ext);

    out_c.resize(rank * 4, 0.0);
    out_c[..rank * 4].fill(0.0);
    for a in 0..rank {
        let q_a = &q_col[a * d_ext..(a + 1) * d_ext];
        out_c[a * 4] = dot_slice(w_ext, q_a);
    }
}

fn factorize_theta_wedderburn(
    m: usize,
    n: usize,
    max_bond_dim: usize,
    svd_epsilon: f64,
    scratch: &mut EdgeScratch,
) -> (usize, f64) {
    // p_col = Theta * c_v (len m), p_row = c_u^T * Theta (len n), denom = c_u^T * p_col.
    let theta = &scratch.theta[..m * n];
    let c_u = &scratch.c_u[..m];
    let c_v = &scratch.c_v[..n];
    let p_col = scratch_slice(&mut scratch.p_col, m);
    for (i, row) in theta.chunks_exact(n).enumerate() {
        p_col[i] = dot_slice(row, c_v);
    }
    let p_row = scratch_slice(&mut scratch.p_row, n);
    p_row.fill(0.0);
    for (i, row) in theta.chunks_exact(n).enumerate() {
        let cu = c_u[i];
        if cu != 0.0 {
            for (dst, &val) in p_row.iter_mut().zip(row) {
                *dst += cu * val;
            }
        }
    }
    let denom = dot_slice(c_u, p_col);
    let alpha = l2_norm_slice(p_col);
    let beta = l2_norm_slice(p_row);
    let theta_frob = l2_norm_slice(theta);

    if !denom.is_finite()
        || denom.abs() <= PIN_DENOM_FLOOR * theta_frob.max(1.0)
        || alpha <= 1e-30
        || beta <= 1e-30
    {
        return factorize_theta_svd(m, n, max_bond_dim, svd_epsilon, scratch);
    }

    let s0 = (alpha * beta) / denom.abs();
    if !s0.is_finite() || (theta_frob > 0.0 && s0 > PIN_COND_LIMIT * theta_frob) {
        return factorize_theta_svd(m, n, max_bond_dim, svd_epsilon, scratch);
    }

    let inv_alpha = 1.0 / alpha;
    let sign = if denom >= 0.0 { 1.0 } else { -1.0 };
    let inv_beta = sign / beta;
    let sq0 = s0.sqrt();

    if max_bond_dim == 1 {
        let l_fac = scratch_slice(&mut scratch.l_fac, m);
        let r_fac = scratch_slice(&mut scratch.r_fac, n);
        for i in 0..m {
            l_fac[i] = p_col[i] * inv_alpha * sq0;
        }
        for j in 0..n {
            r_fac[j] = p_row[j] * inv_beta * sq0;
        }
        let inv_denom = 1.0 / denom;
        let mut rem_sq = 0.0;
        for i in 0..m {
            let row = &theta[i * n..(i + 1) * n];
            let pc = p_col[i] * inv_denom;
            for j in 0..n {
                let d = row[j] - pc * p_row[j];
                rem_sq += d * d;
            }
        }
        let total_sq = theta_frob * theta_frob;
        let discarded = if total_sq > 0.0 {
            (rem_sq / total_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        scratch.s_vals.clear();
        scratch.s_vals.push(s0);
        return (1, discarded);
    }

    // Deflate rank-1 pinned trace component in column-major order for svd_with_workspace_seq.
    let inv_denom = 1.0 / denom;
    let theta_rem_col = scratch_slice(&mut scratch.theta_col, m * n);
    for i in 0..m {
        let src = &theta[i * n..(i + 1) * n];
        let pc = p_col[i] * inv_denom;
        for j in 0..n {
            theta_rem_col[j * m + i] = src[j] - pc * p_row[j];
        }
    }

    svd_with_workspace_seq(&mut scratch.svd, theta_rem_col, m, n);
    let svd = &scratch.svd.result;
    let rem_cap = max_bond_dim - 1;
    let rem_total_sq: f64 = svd.s.iter().map(|s| s * s).sum();
    let keep_rem = if svd.s.is_empty() || svd.s[0] <= svd_epsilon * s0.max(1e-30) {
        0
    } else {
        truncated_svd_rank(&svd.s, svd_epsilon, rem_cap)
    };
    let rem_discard_sq: f64 = svd.s[keep_rem..].iter().map(|s| s * s).sum();
    let total_sq = (theta_frob * theta_frob).max(rem_total_sq);
    let discarded = if total_sq > 0.0 {
        (rem_discard_sq / total_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let d_new = 1 + keep_rem;
    let l_fac = scratch_slice(&mut scratch.l_fac, m * d_new);
    let r_fac = scratch_slice(&mut scratch.r_fac, d_new * n);
    scratch.s_vals.clear();
    scratch.s_vals.push(s0);

    for i in 0..m {
        l_fac[i * d_new] = p_col[i] * inv_alpha * sq0;
    }
    for j in 0..n {
        r_fac[j] = p_row[j] * inv_beta * sq0;
    }

    for k in 0..keep_rem {
        let sk = svd.s[k];
        let sq = sk.sqrt();
        scratch.s_vals.push(sk);
        let u_col = &svd.u[k * m..(k + 1) * m];
        for i in 0..m {
            l_fac[i * d_new + (k + 1)] = u_col[i] * sq;
        }
        let vt_row = &svd.vt[k * n..(k + 1) * n];
        let dst_row = &mut r_fac[(k + 1) * n..(k + 2) * n];
        for (dst, &val) in dst_row.iter_mut().zip(vt_row) {
            *dst = val * sq;
        }
    }

    (d_new, discarded)
}

fn factorize_theta_svd(
    m: usize,
    n: usize,
    max_bond_dim: usize,
    svd_epsilon: f64,
    scratch: &mut EdgeScratch,
) -> (usize, f64) {
    let theta = &scratch.theta[..m * n];
    let theta_col = scratch_slice(&mut scratch.theta_col, m * n);
    for i in 0..m {
        let src = &theta[i * n..(i + 1) * n];
        for j in 0..n {
            theta_col[j * m + i] = src[j];
        }
    }
    svd_with_workspace_seq(&mut scratch.svd, theta_col, m, n);
    let svd = &scratch.svd.result;
    let d_new = truncated_svd_rank(&svd.s, svd_epsilon, max_bond_dim).max(1);
    let total_sq: f64 = svd.s.iter().map(|s| s * s).sum();
    let drop_sq: f64 = svd.s[d_new.min(svd.s.len())..].iter().map(|s| s * s).sum();
    let discarded = if total_sq > 0.0 {
        (drop_sq / total_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let full_k = svd.s.len();
    let l_fac = scratch_slice(&mut scratch.l_fac, m * d_new);
    let r_fac = scratch_slice(&mut scratch.r_fac, d_new * n);
    l_fac.fill(0.0);
    r_fac.fill(0.0);
    scratch.s_vals.clear();

    for k in 0..d_new.min(full_k) {
        let sk = svd.s[k];
        let sq = sk.sqrt();
        scratch.s_vals.push(sk);
        let u_col = &svd.u[k * m..(k + 1) * m];
        for i in 0..m {
            l_fac[i * d_new + k] = u_col[i] * sq;
        }
        let vt_row = &svd.vt[k * n..(k + 1) * n];
        let dst_row = &mut r_fac[k * n..(k + 1) * n];
        for (dst, &val) in dst_row.iter_mut().zip(vt_row) {
            *dst = val * sq;
        }
    }
    while scratch.s_vals.len() < d_new {
        scratch.s_vals.push(0.0);
    }

    (d_new, discarded)
}

#[allow(clippy::too_many_arguments)]
fn rebuild_site_from_qr_into(
    q_col: &[f64],
    fac: &[f64],
    d_ext: usize,
    rank: usize,
    d_new: usize,
    site: &mut PepoSite,
    slot: usize,
    msgs_hs_inv_sqrt: &[[Vec<f64>; 2]],
    is_left: bool,
    q_row_buf: &mut Vec<f64>,
    fac_rk_buf: &mut Vec<f64>,
    merged_buf: &mut Vec<f64>,
    last_layout_buf: &mut Vec<f64>,
    tmp_buf: &mut Vec<f64>,
) {
    // Convert Q from column-major (d_ext x rank) to row-major (d_ext x rank).
    let q_row = scratch_slice(q_row_buf, d_ext * rank);
    for a in 0..rank {
        let col = &q_col[a * d_ext..(a + 1) * d_ext];
        for ext in 0..d_ext {
            q_row[ext * rank + a] = col[ext];
        }
    }

    // Prepare factor as row-major [rank, 4 * d_new] with col = p * d_new + b.
    let cols = 4 * d_new;
    let fac_rk: &[f64] = if is_left {
        // fac is already [rank * 4, d_new] == [rank, 4 * d_new].
        fac
    } else {
        // fac is [d_new, rank * 4]; transpose to [rank, 4 * d_new].
        let t = scratch_slice(fac_rk_buf, rank * cols);
        let n = rank * 4;
        for b in 0..d_new {
            let row = &fac[b * n..(b + 1) * n];
            for a in 0..rank {
                for p in 0..4 {
                    t[a * cols + p * d_new + b] = row[a * 4 + p];
                }
            }
        }
        t
    };

    // merged[ext, p, b] = sum_a q_row[ext, a] * fac_rk[a, p * d_new + b].
    let merged = scratch_slice(merged_buf, d_ext * cols);
    gemm_nn_f64_seq(merged, q_row, fac_rk, d_ext, rank, cols);

    // Transpose [d_ext, 4, d_new] -> [4, d_ext, d_new].
    let new_len = 4 * d_ext * d_new;
    let last_layout = scratch_slice(last_layout_buf, new_len);
    for ext in 0..d_ext {
        for p in 0..4 {
            let src = &merged[ext * cols + p * d_new..ext * cols + (p + 1) * d_new];
            let dst = &mut last_layout[(p * d_ext + ext) * d_new..(p * d_ext + ext + 1) * d_new];
            dst.copy_from_slice(src);
        }
    }

    site.dims[slot] = d_new;
    site.data.resize(new_len, 0.0);
    move_last_to_leg_4(&mut site.data, last_layout, &site.dims, slot);

    let mut has_ext = false;
    for (j, leg) in site.neighbors.iter().enumerate() {
        if j == slot || site.dims[j] <= 1 {
            continue;
        }
        if !has_ext {
            tmp_buf.resize(new_len, 0.0);
            has_ext = true;
        }
        let d_j = site.dims[j];
        let r_inv = &msgs_hs_inv_sqrt[leg.edge][1 - leg.side];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        apply_leg_matrix_f64(
            &mut tmp_buf[..new_len],
            &site.data,
            4 * outer_bonds,
            d_j,
            inner,
            r_inv,
        );
        site.data.copy_from_slice(&tmp_buf[..new_len]);
    }
}

pub(super) fn compute_gram_hs_outgoing(
    site: &PepoSite,
    target_slot: usize,
    msgs_hs_sqrt: &[[Vec<f64>; 2]],
) -> Vec<f64> {
    let d_out = site.dims[target_slot];
    let deg = site.neighbors.len();
    if d_out == 1 {
        return vec![1.0];
    }
    let mut cur = site.data.clone();
    let mut next = vec![0.0; cur.len()];
    for j in 0..deg {
        if j == target_slot || site.dims[j] <= 1 {
            continue;
        }
        let leg = site.neighbors[j];
        let r = &msgs_hs_sqrt[leg.edge][1 - leg.side];
        let d_j = site.dims[j];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        apply_leg_matrix_f64(&mut next, &cur, 4 * outer_bonds, d_j, inner, r);
        std::mem::swap(&mut cur, &mut next);
    }

    let len = cur.len();
    let cols = len / d_out;
    let mut perm = vec![0.0; len];
    move_leg_to_outermost_4(&mut perm, &cur, &site.dims, target_slot);

    let mut gram = vec![0.0; d_out * d_out];
    gemm_nt_f64_seq(&mut gram, &perm, &perm, d_out, cols, d_out);
    symmetrize_and_normalize_trace_real(&mut gram, d_out);
    gram
}

pub(super) fn compute_tr_outgoing(
    site: &PepoSite,
    target_slot: usize,
    msgs_tr: &[[Vec<f64>; 2]],
) -> Vec<f64> {
    let mut v = contract_site_tr_except(site, 0, target_slot, msgs_tr);
    normalize_vec(&mut v);
    v
}

pub(super) fn contract_site_tr_all(
    site: &PepoSite,
    p_idx: usize,
    msgs_tr: &[[Vec<f64>; 2]],
) -> f64 {
    contract_site_tr_all_with(site, p_idx, msgs_tr, &[])
}

pub(super) fn contract_site_tr_all_with(
    site: &PepoSite,
    p_idx: usize,
    msgs_tr: &[[Vec<f64>; 2]],
    overrides: &[(usize, &[f64])],
) -> f64 {
    let bp = site.bond_prod();
    let slice = &site.data[p_idx * bp..(p_idx + 1) * bp];
    if site.neighbors.is_empty() {
        return slice[0];
    }
    let mut cur = slice.to_vec();
    let mut rem_len = bp;
    for (j, leg) in site.neighbors.iter().enumerate() {
        let d_j = site.dims[j];
        let inner = rem_len / d_j;
        let vec_in = overrides
            .iter()
            .find(|&&(slot, _)| slot == j)
            .map_or(&msgs_tr[leg.edge][1 - leg.side][..], |&(_, v)| v);
        let mut next = vec![0.0; inner];
        for (a, &w) in vec_in.iter().enumerate().take(d_j) {
            if w != 0.0 {
                let row = &cur[a * inner..(a + 1) * inner];
                for (dst, &val) in next.iter_mut().zip(row) {
                    *dst += w * val;
                }
            }
        }
        cur = next;
        rem_len = inner;
    }
    cur[0]
}

pub(super) fn contract_site_tr_except(
    site: &PepoSite,
    p_idx: usize,
    exclude_slot: usize,
    msgs_tr: &[[Vec<f64>; 2]],
) -> Vec<f64> {
    contract_site_tr_except_with(site, p_idx, exclude_slot, msgs_tr, &[])
}

pub(super) fn contract_site_tr_except_with(
    site: &PepoSite,
    p_idx: usize,
    exclude_slot: usize,
    msgs_tr: &[[Vec<f64>; 2]],
    overrides: &[(usize, &[f64])],
) -> Vec<f64> {
    let bp = site.bond_prod();
    let slice = &site.data[p_idx * bp..(p_idx + 1) * bp];
    let d_out = site.dims[exclude_slot];
    let deg = site.neighbors.len();
    if deg == 1 {
        return slice.to_vec();
    }

    // Contract legs before exclude_slot from outermost inward -> shape [d_out, inner_after].
    let mut cur = slice.to_vec();
    let mut rem = bp;
    for (j, leg) in site.neighbors.iter().enumerate().take(exclude_slot) {
        let d_j = site.dims[j];
        let inner = rem / d_j;
        let vec_in = overrides
            .iter()
            .find(|&&(slot, _)| slot == j)
            .map_or(&msgs_tr[leg.edge][1 - leg.side][..], |&(_, v)| v);
        let mut next = vec![0.0; inner];
        for (a, &w) in vec_in.iter().enumerate().take(d_j) {
            if w != 0.0 {
                let row = &cur[a * inner..(a + 1) * inner];
                for (dst, &val) in next.iter_mut().zip(row) {
                    *dst += w * val;
                }
            }
        }
        cur = next;
        rem = inner;
    }

    // Now cur has shape [d_out, rem / d_out]; contract remaining legs j > exclude_slot.
    let mut inner_rem = rem / d_out;
    for j in (exclude_slot + 1)..deg {
        let leg = site.neighbors[j];
        let d_j = site.dims[j];
        let next_inner = inner_rem / d_j;
        let vec_in = overrides
            .iter()
            .find(|&&(slot, _)| slot == j)
            .map_or(&msgs_tr[leg.edge][1 - leg.side][..], |&(_, v)| v);
        let mut next = vec![0.0; d_out * next_inner];
        for o in 0..d_out {
            let src_o = &cur[o * inner_rem..(o + 1) * inner_rem];
            let dst_o = &mut next[o * next_inner..(o + 1) * next_inner];
            for (a, &w) in vec_in.iter().enumerate().take(d_j) {
                if w != 0.0 {
                    let row = &src_o[a * next_inner..(a + 1) * next_inner];
                    for (dst, &val) in dst_o.iter_mut().zip(row) {
                        *dst += w * val;
                    }
                }
            }
        }
        cur = next;
        inner_rem = next_inner;
    }
    debug_assert_eq!(cur.len(), d_out);
    cur
}

pub(super) fn run_exact_tree_tr_bp(
    sites: &[PepoSite],
    edges: &[BondEdge],
    msgs_tr: &mut [[Vec<f64>; 2]],
) {
    let n = sites.len();
    let mut visited = vec![false; n];
    let mut parent: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut bfs_order = Vec::with_capacity(n);

    for root in 0..n {
        if visited[root] {
            continue;
        }
        visited[root] = true;
        let start = bfs_order.len();
        bfs_order.push(root);
        let mut head = start;
        while head < bfs_order.len() {
            let u = bfs_order[head];
            head += 1;
            for leg in &sites[u].neighbors {
                let v = edges[leg.edge].endpoints[1 - leg.side];
                if !visited[v] {
                    visited[v] = true;
                    parent[v] = Some((u, leg.edge));
                    bfs_order.push(v);
                }
            }
        }
    }

    // Pass 1: leaves to root.
    for &u in bfs_order.iter().rev() {
        if let Some((_, edge_id)) = parent[u] {
            let slot = sites[u]
                .neighbors
                .iter()
                .position(|l| l.edge == edge_id)
                .unwrap();
            let leg = sites[u].neighbors[slot];
            let cand = compute_tr_outgoing(&sites[u], slot, msgs_tr);
            msgs_tr[leg.edge][leg.side] = cand;
        }
    }
    // Pass 2: root to leaves.
    for &u in &bfs_order {
        let par_edge = parent[u].map(|(_, e)| e);
        for (slot, leg) in sites[u].neighbors.iter().enumerate() {
            if Some(leg.edge) == par_edge {
                continue;
            }
            let cand = compute_tr_outgoing(&sites[u], slot, msgs_tr);
            msgs_tr[leg.edge][leg.side] = cand;
        }
    }
}

pub(super) fn is_acyclic(sites: &[PepoSite], edges: &[BondEdge]) -> bool {
    let n = sites.len();
    if edges.is_empty() {
        return true;
    }
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut components = 0usize;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        stack.push(start);
        while let Some(u) = stack.pop() {
            for leg in &sites[u].neighbors {
                let v = edges[leg.edge].endpoints[1 - leg.side];
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    edges.len() + components == n
}

pub(super) fn greedy_vertex_coloring(sites: &[PepoSite], edges: &[BondEdge]) -> Vec<Vec<usize>> {
    let n = sites.len();
    let mut color = vec![usize::MAX; n];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut used = Vec::new();
    for u in 0..n {
        if sites[u].neighbors.is_empty() {
            continue;
        }
        used.clear();
        for leg in &sites[u].neighbors {
            let v = edges[leg.edge].endpoints[1 - leg.side];
            if color[v] != usize::MAX {
                used.push(color[v]);
            }
        }
        let mut c = 0;
        while used.contains(&c) {
            c += 1;
        }
        color[u] = c;
        if c == groups.len() {
            groups.push(Vec::new());
        }
        groups[c].push(u);
    }
    groups
}

/// Real symmetric matrix `sqrt(M)` and `M^{-1/2}` via cyclic Jacobi EVD with relative floor.
pub(super) fn symmetric_psd_sqrt_and_inv(mat: &[f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    if dim == 1 {
        let ev = mat[0].max(1e-30);
        let s = ev.sqrt();
        return (vec![s], vec![1.0 / s]);
    }
    let mut a = vec![0.0; dim * dim];
    for i in 0..dim {
        a[i * dim + i] = mat[i * dim + i];
        for j in (i + 1)..dim {
            let avg = 0.5 * (mat[i * dim + j] + mat[j * dim + i]);
            a[i * dim + j] = avg;
            a[j * dim + i] = avg;
        }
    }
    let mut v = vec![0.0; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }

    for _ in 0..MAX_EIGEN_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                let mag = apq.abs();
                if mag > max_off {
                    max_off = mag;
                }
                if mag <= EIGEN_PAIR_TOL {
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
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;

                for k in 0..dim {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * dim + p];
                    let akq = a[k * dim + q];
                    let np = c * akp - s * akq;
                    let nq = s * akp + c * akq;
                    a[k * dim + p] = np;
                    a[p * dim + k] = np;
                    a[k * dim + q] = nq;
                    a[q * dim + k] = nq;
                }
                for k in 0..dim {
                    let vkp = v[k * dim + p];
                    let vkq = v[k * dim + q];
                    v[k * dim + p] = c * vkp - s * vkq;
                    v[k * dim + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= EIGEN_PAIR_TOL {
            break;
        }
    }

    let mut max_ev = 0.0f64;
    for i in 0..dim {
        max_ev = max_ev.max(a[i * dim + i]);
    }
    let floor = (max_ev * ENV_SQRT_REG).max(1e-30);
    let mut sqrt_ev = vec![0.0; dim];
    let mut inv_sqrt_ev = vec![0.0; dim];
    for i in 0..dim {
        let lam = a[i * dim + i].max(floor);
        let s = lam.sqrt();
        sqrt_ev[i] = s;
        inv_sqrt_ev[i] = 1.0 / s;
    }

    let mut r = vec![0.0; dim * dim];
    let mut r_inv = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut sum_r = 0.0;
            let mut sum_inv = 0.0;
            for k in 0..dim {
                let prod = v[i * dim + k] * v[j * dim + k];
                sum_r += prod * sqrt_ev[k];
                sum_inv += prod * inv_sqrt_ev[k];
            }
            r[i * dim + j] = sum_r;
            r[j * dim + i] = sum_r;
            r_inv[i * dim + j] = sum_inv;
            r_inv[j * dim + i] = sum_inv;
        }
    }
    (r, r_inv)
}

pub(super) fn symmetrize_and_normalize_trace_real(mat: &mut [f64], dim: usize) {
    let mut tr = 0.0;
    for i in 0..dim {
        tr += mat[i * dim + i];
        for j in (i + 1)..dim {
            let avg = 0.5 * (mat[i * dim + j] + mat[j * dim + i]);
            mat[i * dim + j] = avg;
            mat[j * dim + i] = avg;
        }
    }
    if tr > 1e-30 && tr.is_finite() {
        let inv = 1.0 / tr;
        for x in mat.iter_mut() {
            *x *= inv;
        }
    } else {
        mat.fill(0.0);
        let diag = 1.0 / dim as f64;
        for i in 0..dim {
            mat[i * dim + i] = diag;
        }
    }
}

fn apply_leg_matrix_f64(
    dst: &mut [f64],
    src: &[f64],
    outer: usize,
    dim: usize,
    inner: usize,
    mat: &[f64],
) {
    debug_assert_eq!(src.len(), outer * dim * inner);
    debug_assert_eq!(dst.len(), outer * dim * inner);
    debug_assert_eq!(mat.len(), dim * dim);
    if dim == 1 {
        let s = mat[0];
        if (s - 1.0).abs() < 1e-15 {
            dst.copy_from_slice(src);
        } else {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x * s;
            }
        }
        return;
    }
    if inner == 1 {
        gemm_nn_f64_seq(dst, src, mat, outer, dim, dim);
        return;
    }
    // mat is symmetric (R or R_inv), so mat^T * src_blk == mat * src_blk.
    let block = dim * inner;
    for (dst_blk, src_blk) in dst.chunks_exact_mut(block).zip(src.chunks_exact(block)) {
        gemm_nn_f64_seq(dst_blk, mat, src_blk, dim, dim, inner);
    }
}

fn move_leg_to_last_4(dst: &mut [f64], src: &[f64], dims: &[usize], leg: usize) {
    let deg = dims.len();
    if leg + 1 == deg {
        dst.copy_from_slice(src);
        return;
    }
    let outer_bonds: usize = dims[..leg].iter().product();
    let d = dims[leg];
    let inner: usize = dims[leg + 1..].iter().product();
    let outer = 4 * outer_bonds;
    let stride = d * inner;
    for o in 0..outer {
        let src_o = &src[o * stride..(o + 1) * stride];
        let dst_o = &mut dst[o * stride..(o + 1) * stride];
        for k in 0..d {
            let src_k = &src_o[k * inner..(k + 1) * inner];
            for (i, &val) in src_k.iter().enumerate() {
                dst_o[i * d + k] = val;
            }
        }
    }
}

fn move_last_to_leg_4(dst: &mut [f64], src: &[f64], dims: &[usize], leg: usize) {
    let deg = dims.len();
    if leg + 1 == deg {
        dst.copy_from_slice(src);
        return;
    }
    let outer_bonds: usize = dims[..leg].iter().product();
    let d = dims[leg];
    let inner: usize = dims[leg + 1..].iter().product();
    let outer = 4 * outer_bonds;
    let stride = d * inner;
    for o in 0..outer {
        let src_o = &src[o * stride..(o + 1) * stride];
        let dst_o = &mut dst[o * stride..(o + 1) * stride];
        for k in 0..d {
            let dst_k = &mut dst_o[k * inner..(k + 1) * inner];
            for (i, out) in dst_k.iter_mut().enumerate() {
                *out = src_o[i * d + k];
            }
        }
    }
}

fn move_leg_to_outermost_4(dst: &mut [f64], src: &[f64], dims: &[usize], leg: usize) {
    let outer_bonds: usize = dims[..leg].iter().product();
    let d = dims[leg];
    let inner: usize = dims[leg + 1..].iter().product();
    let outer = 4 * outer_bonds;
    let row_len = outer * inner;
    if inner == 1 {
        for o in 0..outer {
            let src_o = &src[o * d..(o + 1) * d];
            for (k, &val) in src_o.iter().enumerate() {
                dst[k * outer + o] = val;
            }
        }
        return;
    }
    for o in 0..outer {
        let src_o = o * d * inner;
        let dst_o = o * inner;
        for k in 0..d {
            let src_start = src_o + k * inner;
            let dst_start = k * row_len + dst_o;
            dst[dst_start..dst_start + inner].copy_from_slice(&src[src_start..src_start + inner]);
        }
    }
}

pub(super) fn fold_trailing_into_1q_ptm(
    ptm: &mut [[f64; 4]; 4],
    q0: usize,
    events: &[NoiseEvent],
    start: usize,
    consumed_mask: &mut u64,
) -> Result<bool> {
    let mut folded = false;
    let mut blocked = false;
    for (j, next) in events.iter().enumerate().skip(start) {
        if j >= 64 {
            break;
        }
        if (*consumed_mask & (1u64 << j)) != 0 {
            continue;
        }
        if !blocked && next.qubits.len() == 1 && next.qubits[0] == q0 {
            fold_1q_channel_into_1q_ptm(ptm, &next.channel)?;
            *consumed_mask |= 1u64 << j;
            folded = true;
        } else if next.qubits.contains(&q0) {
            blocked = true;
        }
    }
    Ok(folded)
}

pub(super) fn fold_trailing_into_2q_ptm(
    ptm: &mut [[f64; 16]; 16],
    q0: usize,
    q1: usize,
    events: &[NoiseEvent],
    start: usize,
    consumed_mask: &mut u64,
) -> Result<()> {
    let mut blocked_q0 = false;
    let mut blocked_q1 = false;
    for (j, next) in events.iter().enumerate().skip(start) {
        if j >= 64 {
            break;
        }
        if (*consumed_mask & (1u64 << j)) != 0 {
            continue;
        }
        match next.qubits.as_slice() {
            &[q] if q == q0 => {
                if !blocked_q0 {
                    fold_1q_channel_into_2q_ptm(ptm, &next.channel, false)?;
                    *consumed_mask |= 1u64 << j;
                }
            }
            &[q] if q == q1 => {
                if !blocked_q1 {
                    fold_1q_channel_into_2q_ptm(ptm, &next.channel, true)?;
                    *consumed_mask |= 1u64 << j;
                }
            }
            &[a, b] if a == q0 && b == q1 => {
                if !blocked_q0 && !blocked_q1 {
                    fold_2q_channel_into_2q_ptm(ptm, &next.channel, false)?;
                    *consumed_mask |= 1u64 << j;
                } else {
                    blocked_q0 = true;
                    blocked_q1 = true;
                }
            }
            &[a, b] if a == q1 && b == q0 => {
                if !blocked_q0 && !blocked_q1 {
                    fold_2q_channel_into_2q_ptm(ptm, &next.channel, true)?;
                    *consumed_mask |= 1u64 << j;
                } else {
                    blocked_q0 = true;
                    blocked_q1 = true;
                }
            }
            qs => {
                if qs.contains(&q0) {
                    blocked_q0 = true;
                }
                if qs.contains(&q1) {
                    blocked_q1 = true;
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
pub(super) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline(always)]
pub(super) fn l2_norm_slice(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

pub(super) fn normalize_vec(v: &mut [f64]) {
    let norm = l2_norm_slice(v);
    if norm > 1e-30 && norm.is_finite() {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    } else if !v.is_empty() {
        v.fill(0.0);
        v[0] = 1.0;
    }
}

pub(super) fn align_unit_vec_sign(reference: &[f64], cand: &[f64]) -> Vec<f64> {
    if dot_slice(reference, cand) < 0.0 {
        cand.iter().map(|&x| -x).collect()
    } else {
        cand.to_vec()
    }
}

pub(super) fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

pub(super) fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    l2_diff(a, b)
}
