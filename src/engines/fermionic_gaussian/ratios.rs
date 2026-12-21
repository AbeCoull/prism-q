//! Low-rank overlap ratio evaluators and rank-2 skew-symmetric Woodbury updates.

use num_complex::Complex64;

use super::overlap::OverlapMeta;
use super::pfaffian::{PfaffianScratch, pfaffian_4x4};
use super::state::GaussianBranch;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Compute `<phi_r | (D_p (x) D_q) | phi_s> / <phi_r | phi_s>` via the exact
/// 4x4 Pfaffian Matrix Determinant Lemma from `W = M_tilde_{rs}^{-1}`, where
/// `D_p = diag(dp0, dp1)` and `D_q = diag(dq0, dq1)` act on distinct modes `p, q`.
#[allow(clippy::too_many_arguments)]
pub fn diag_2q_ratio_from_inv(
    r: &GaussianBranch,
    s: &GaussianBranch,
    meta: &OverlapMeta,
    w: &[Complex64],
    p: usize,
    dp: [Complex64; 2],
    q: usize,
    dq: [Complex64; 2],
    scratch: &mut PfaffianScratch,
) -> Complex64 {
    let m = meta.m;
    match (meta.u_pair(p), meta.u_pair(q)) {
        // Case 1: both p and q in U -> O(1), 10 flops!
        (Some((ap, bp)), Some((aq, bq))) => {
            let xp = usize::from(r.pivot.get(p));
            let xq = usize::from(r.pivot.get(q));
            let lp0 = dp[xp];
            let lp1 = dp[1 - xp];
            let lq0 = dq[xq];
            let lq1 = dq[1 - xq];
            let del_p = lp0 - lp1;
            let del_q = lq0 - lq1;

            let w_ap_bp = w[ap * m + bp];
            let w_aq_bq = w[aq * m + bq];
            // Pf(W_{ap, aq, bp, bq}) (note: order is (ap, aq, bp, bq) regardless of p < q
            // because swapping p <-> q swaps (ap <-> aq) and (bp <-> bq), an even perm!).
            let pf_4 = pfaffian_4x4(
                w[ap * m + aq],
                w[ap * m + bp],
                w[ap * m + bq],
                w[aq * m + bp],
                w[aq * m + bq],
                w[bp * m + bq],
            );

            lp1 * lq1 - del_p * lq1 * w_ap_bp - lp1 * del_q * w_aq_bq - del_p * del_q * pf_4
        }
        // Case 2: one in U, one in D -> O(m^2) matvec + 4x4 Pfaffian.
        (Some((au, bu)), None) => {
            diag_u_d_ratio_from_inv(r, s, meta, w, p, au, bu, dp, q, dq, scratch)
        }
        (None, Some((au, bu))) => {
            diag_u_d_ratio_from_inv(r, s, meta, w, q, au, bu, dq, p, dp, scratch)
        }
        // Case 3: both p and q in D -> O(m^2) two matvecs + 4x4 Pfaffian.
        (None, None) => diag_d_d_ratio_from_inv(r, s, meta, w, p, dp, q, dq, scratch),
    }
}

#[allow(clippy::too_many_arguments)]
fn diag_u_d_ratio_from_inv(
    r: &GaussianBranch,
    s: &GaussianBranch,
    meta: &OverlapMeta,
    w: &[Complex64],
    u_mode: usize,
    au: usize,
    bu: usize,
    du: [Complex64; 2],
    d_mode: usize,
    dd: [Complex64; 2],
    scratch: &mut PfaffianScratch,
) -> Complex64 {
    let m = meta.m;
    scratch.ensure_size(m);
    let cd = meta.d_index(d_mode).expect("d_mode must be in D");

    let xu = usize::from(r.pivot.get(u_mode));
    let lu0 = du[xu];
    let lu1 = du[1 - xu];
    let del_u = lu0 - lu1;

    // For d_mode in D: r supplies eta when bit == x^{(s)}, s supplies eta when bit == x^{(r)}.
    let xr_d = usize::from(r.pivot.get(d_mode));
    let xs_d = usize::from(s.pivot.get(d_mode));
    let lam_r = dd[xs_d];
    let lam_s = dd[xr_d];

    let n = meta.n;
    let u = meta.u;
    let v = &mut scratch.v_buf[..m];
    v.fill(ZERO);
    let row_r = d_mode * n;
    let row_s = d_mode * n;
    let dr_scale = lam_r - ONE;
    let ds_scale = lam_s - ONE;

    for (a, &qa) in meta.u_modes.iter().enumerate() {
        v[a] = dr_scale * (-r.z[row_r + qa].conj());
        v[u + a] = ds_scale * s.z[row_s + qa];
    }
    for (j, &qj) in meta.d_modes.iter().enumerate() {
        if qj != d_mode {
            v[2 * u + j] = dr_scale * (-r.z[row_r + qj].conj()) + ds_scale * s.z[row_s + qj];
        }
    }

    // Term 1: lu1 * <I (x) D_d> / <I> = lu1 * (1 - (W v)[cd]) = lu1 * (1 + v^T W_{:, cd}).
    // Wait: (W v)[cd] = sum_k W[cd, k] v[k].
    let mut wv_cd_full = ZERO;
    let row_cd = &w[cd * m..cd * m + m];
    for k in 0..m {
        wv_cd_full += row_cd[k] * v[k];
    }
    let term1 = lu1 * (ONE - wv_cd_full);

    if del_u == ZERO {
        return term1;
    }

    // Term 2: del_u * <Pi_{0_tilde, u} (x) D_d> / <I>.
    // Zero v[au] and v[bu] because rows/cols au, bu are deleted by Pi_{0_tilde, u}.
    let v_au = v[au];
    let v_bu = v[bu];
    v[au] = ZERO;
    v[bu] = ZERO;

    // Need (W v)[au], (W v)[bu], (W v)[cd].
    let mut wv_au = ZERO;
    let mut wv_bu = ZERO;
    let mut wv_cd = ZERO;
    let row_au = &w[au * m..au * m + m];
    let row_bu = &w[bu * m..bu * m + m];
    for k in 0..m {
        let vk = v[k];
        if vk != ZERO {
            wv_au += row_au[k] * vk;
            wv_bu += row_bu[k] * vk;
            wv_cd += row_cd[k] * vk;
        }
    }
    v[au] = v_au;
    v[bu] = v_bu;

    // U = [e_au, e_bu, e_cd, v_tilde], Q = K_0 + U^T W U.
    // (U^T W U)_{01} = W[au, bu], (02) = W[au, cd], (03) = (W v_tilde)[au]
    // (12) = W[bu, cd], (13) = (W v_tilde)[bu], (23) = (W v_tilde)[cd] - 1 (from K_0).
    let term2 = del_u
        * pfaffian_4x4(
            w[au * m + bu],
            w[au * m + cd],
            wv_au,
            w[bu * m + cd],
            wv_bu,
            wv_cd - ONE,
        );

    term1 + term2
}

#[allow(clippy::too_many_arguments)]
fn diag_d_d_ratio_from_inv(
    r: &GaussianBranch,
    s: &GaussianBranch,
    meta: &OverlapMeta,
    w: &[Complex64],
    p: usize,
    dp: [Complex64; 2],
    q: usize,
    dq: [Complex64; 2],
    scratch: &mut PfaffianScratch,
) -> Complex64 {
    let m = meta.m;
    scratch.ensure_size(m);
    let cp = meta.d_index(p).expect("p must be in D");
    let cq = meta.d_index(q).expect("q must be in D");

    let xr_p = usize::from(r.pivot.get(p));
    let xs_p = usize::from(s.pivot.get(p));
    let lam_pr = dp[xs_p];
    let lam_ps = dp[xr_p];

    let xr_q = usize::from(r.pivot.get(q));
    let xs_q = usize::from(s.pivot.get(q));
    let lam_qr = dq[xs_q];
    let lam_qs = dq[xr_q];

    let n = meta.n;
    let u = meta.u;
    let vp = &mut scratch.v_buf[..m];
    let vq = &mut scratch.v2_buf[..m];
    vp.fill(ZERO);
    vq.fill(ZERO);

    let dpr = lam_pr - ONE;
    let dps = lam_ps - ONE;
    let dqr = lam_qr - ONE;
    let dqs = lam_qs - ONE;

    for (a, &qa) in meta.u_modes.iter().enumerate() {
        vp[a] = dpr * (-r.z[p * n + qa].conj());
        vp[u + a] = dps * s.z[p * n + qa];
        vq[a] = dqr * (-r.z[q * n + qa].conj());
        vq[u + a] = dqs * s.z[q * n + qa];
    }
    for (j, &qj) in meta.d_modes.iter().enumerate() {
        if qj != p && qj != q {
            vp[2 * u + j] = dpr * (-r.z[p * n + qj].conj()) + dps * s.z[p * n + qj];
            vq[2 * u + j] = dqr * (-r.z[q * n + qj].conj()) + dqs * s.z[q * n + qj];
        }
    }

    // Cross entry delta_pq = (lam_pr * lam_qr - 1) (Z_r^dag)_{pq} + (lam_ps * lam_qs - 1) (Z_s)_{pq}.
    let zr_pq_dag = -r.z[p * n + q].conj();
    let zs_pq = s.z[p * n + q];
    let delta_pq = (lam_pr * lam_qr - ONE) * zr_pq_dag + (lam_ps * lam_qs - ONE) * zs_pq;

    // U = [e_cp, vp, e_cq, vq]. Need:
    // (01) = (W vp)[cp] - 1
    // (02) = W[cp, cq]
    // (03) = (W vq)[cp]
    // (12) = vp^T W[:, cq] = -(W vp)[cq]
    // (13) = vp^T W vq + delta_pq
    // (23) = (W vq)[cq] - 1
    let mut wvp_cp = ZERO;
    let mut wvp_cq = ZERO;
    let mut wvq_cp = ZERO;
    let mut wvq_cq = ZERO;
    let row_cp = &w[cp * m..cp * m + m];
    let row_cq = &w[cq * m..cq * m + m];
    for k in 0..m {
        let vpk = vp[k];
        let vqk = vq[k];
        if vpk != ZERO {
            wvp_cp += row_cp[k] * vpk;
            wvp_cq += row_cq[k] * vpk;
        }
        if vqk != ZERO {
            wvq_cp += row_cp[k] * vqk;
            wvq_cq += row_cq[k] * vqk;
        }
    }

    // Compute vp^T W vq = sum_i vp[i] * (W vq)[i].
    let mut vp_w_vq = ZERO;
    for i in 0..m {
        let vpi = vp[i];
        if vpi == ZERO {
            continue;
        }
        let row_i = &w[i * m..i * m + m];
        let mut s_i = ZERO;
        for j in 0..m {
            s_i += row_i[j] * vq[j];
        }
        vp_w_vq += vpi * s_i;
    }

    pfaffian_4x4(
        wvp_cp - ONE,
        w[cp * m + cq],
        wvq_cp,
        -wvp_cq,
        vp_w_vq + delta_pq,
        wvq_cq - ONE,
    )
}

/// Apply an in-place rank-2 Woodbury update `W' = W + (u w^T - w u^T) / denom`
/// on the leading `m_cur x m_cur` submatrix of `w` (stored row-major with row stride `stride`).
/// Uses zero-alloc `faer` AVX2+FMA `matmul` when `parallel` is enabled and `16 <= m_cur <= 512`.
#[inline]
pub fn woodbury_rank2_compact(
    w: &mut [Complex64],
    stride: usize,
    m_cur: usize,
    u_vec: &[Complex64],
    w_vec: &[Complex64],
    denom: Complex64,
) {
    if m_cur == 0 {
        return;
    }
    let inv_d = ONE / denom;

    #[cfg(feature = "parallel")]
    if (24..=256).contains(&m_cur) {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};

        // Row-major W[i, j] viewed column-major is W^T[j, i].
        // (u w^T - w u^T)^T = w u^T - u w^T = [w, -u] * [u^T; w^T].
        let mut lhs_arr = [ZERO; 512];
        let mut rhs_arr = [ZERO; 512];
        for i in 0..m_cur {
            lhs_arr[i] = w_vec[i];
            lhs_arr[m_cur + i] = -u_vec[i];
            rhs_arr[2 * i] = u_vec[i];
            rhs_arr[2 * i + 1] = w_vec[i];
        }
        let lhs = MatRef::from_column_major_slice(&lhs_arr[..2 * m_cur], m_cur, 2);
        let rhs = MatRef::from_column_major_slice(&rhs_arr[..2 * m_cur], 2, m_cur);
        let full = MatMut::from_column_major_slice_mut(&mut w[..stride * m_cur], stride, m_cur);
        let dst = full.subrows_mut(0, m_cur);
        matmul(dst, Accum::Add, lhs, rhs, inv_d, Par::Seq);
        return;
    }

    let u_s = &u_vec[..m_cur];
    let w_s = &w_vec[..m_cur];
    for i in 0..m_cur {
        let ui = u_s[i] * inv_d;
        let wi = w_s[i] * inv_d;
        let row = &mut w[i * stride..i * stride + m_cur];
        for j in 0..m_cur {
            row[j] += ui * w_s[j] - wi * u_s[j];
        }
    }
}

/// Apply an in-place rank-2 Woodbury update `W' = W + (u w^T - w u^T) / denom`
/// Apply an in-place rank-2 Woodbury update `W' = W + (u w^T - w u^T) / denom`
/// on a skew-symmetric matrix stored in packed column-major strict upper triangle
/// (`W[i, j]` for `0 <= i < j < m_cur` at `j * (j - 1) / 2 + i`).
///
/// Every column `0..j` is contiguous in memory, reducing memory traffic by 2x-8x
/// relative to full stride-`m` storage as `m_cur` shrinks.
#[inline]
pub fn woodbury_rank2_packed(
    w: &mut [Complex64],
    m_cur: usize,
    u_vec: &[Complex64],
    w_vec: &[Complex64],
    denom: Complex64,
) {
    if m_cur < 2 {
        return;
    }
    let inv_d = ONE / denom;
    let u_s = &u_vec[..m_cur];
    let w_s = &w_vec[..m_cur];
    for j in 1..m_cur {
        let wj = w_s[j] * inv_d;
        let uj = u_s[j] * inv_d;
        if wj == ZERO && uj == ZERO {
            continue;
        }
        let col_start = j * (j - 1) / 2;
        let col = &mut w[col_start..col_start + j];
        for i in 0..j {
            col[i] += u_s[i] * wj - w_s[i] * uj;
        }
    }
}

/// Swap rows and columns `a` and `b` in a skew-symmetric matrix stored in packed
/// column-major strict upper triangle (`W[i, j]` at `j * (j - 1) / 2 + i`).
#[inline]
pub fn swap_skew_packed(w: &mut [Complex64], m_cur: usize, a: usize, b: usize) {
    if a == b {
        return;
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    debug_assert!(hi < m_cur);
    let hi_off = hi * (hi - 1) / 2;
    if lo > 0 {
        let lo_off = lo * (lo - 1) / 2;
        let (head, tail) = w.split_at_mut(hi_off);
        head[lo_off..lo_off + lo].swap_with_slice(&mut tail[..lo]);
    }
    w[hi_off + lo] = -w[hi_off + lo];
    for r in (lo + 1)..hi {
        let idx_lr = r * (r - 1) / 2 + lo;
        let idx_rh = hi_off + r;
        let old_lr = w[idx_lr];
        let old_rh = w[idx_rh];
        w[idx_lr] = -old_rh;
        w[idx_rh] = -old_lr;
    }
    for c in (hi + 1)..m_cur {
        let col_c = c * (c - 1) / 2;
        w.swap(col_c + lo, col_c + hi);
    }
}

/// Exact transition matrix element `<phi_r | A_p B_q | phi_s> / <phi_r | phi_s>`
/// for distinct modes `p != q`, where `A_p in {c_p, c_p^dag}` and `B_q in {c_q, c_q^dag}`
/// (in physical fermionic operators `c, c^dag`, NOT particle-hole `c_tilde`),
/// computed from `W = M_tilde_{rs}^{-1}`.
///
/// `left_dag` is `true` for `c_p^dag`, `false` for `c_p`.
/// `right_dag` is `true` for `c_q^dag`, `false` for `c_q`.
#[allow(clippy::too_many_arguments)]
pub fn fermionic_bilinear_ratio_from_inv(
    r: &GaussianBranch,
    s: &GaussianBranch,
    meta: &OverlapMeta,
    w: &[Complex64],
    p: usize,
    left_dag: bool,
    q: usize,
    right_dag: bool,
    scratch: &mut PfaffianScratch,
) -> Complex64 {
    debug_assert_ne!(p, q);
    let m = meta.m;
    // Map physical (c_p, c_p^dag) to branch r particle-hole operators (c_tilde_{r,p}, c_tilde_{r,p}^dag):
    // if x^{(r)}_p == 0: c_p = c_tilde_p, c_p^dag = c_tilde_p^dag.
    // if x^{(r)}_p == 1: c_p = c_tilde_p^dag, c_p^dag = c_tilde_p.
    let p_tilde_dag = left_dag ^ r.pivot.get(p);
    let q_tilde_dag = right_dag ^ r.pivot.get(q);

    // Fast path when both p and q are in U: O(1) lookup!
    if let (Some((ap, bp)), Some((aq, bq))) = (meta.u_pair(p), meta.u_pair(q)) {
        let idx_l = if p_tilde_dag { bp } else { ap };
        let idx_r = if q_tilde_dag { bq } else { aq };
        return -w[idx_l * m + idx_r];
    }

    scratch.ensure_size(m);
    let n = meta.n;
    let u = meta.u;

    // Build left form ell(A) and right form rr(B), then return -ell^T W rr.
    enum Form<'a> {
        Basis(usize),
        Vec(&'a [Complex64]),
    }

    let left_basis = match meta.u_pair(p) {
        Some((ap, bp)) => Some(if p_tilde_dag { bp } else { ap }),
        None => {
            if !p_tilde_dag {
                Some(meta.d_index(p).unwrap())
            } else {
                // ell(c_tilde_{r,p}^dag) = -rho_p
                let v = &mut scratch.v_buf[..m];
                v.fill(ZERO);
                let row_r = p * n;
                for (a, &qa) in meta.u_modes.iter().enumerate() {
                    v[a] = r.z[row_r + qa].conj();
                }
                for (j, &qj) in meta.d_modes.iter().enumerate() {
                    if qj != p {
                        v[2 * u + j] = r.z[row_r + qj].conj();
                    }
                }
                None
            }
        }
    };

    let right_basis = match meta.u_pair(q) {
        Some((aq, bq)) => Some(if q_tilde_dag { bq } else { aq }),
        None => {
            if !q_tilde_dag {
                Some(meta.d_index(q).unwrap())
            } else {
                // rr(c_tilde_{r,q}^dag) = +sigma_q
                let v2 = &mut scratch.v2_buf[..m];
                v2.fill(ZERO);
                let row_s = q * n;
                for (a, &qa) in meta.u_modes.iter().enumerate() {
                    v2[u + a] = s.z[row_s + qa];
                }
                for (j, &qj) in meta.d_modes.iter().enumerate() {
                    if qj != q {
                        v2[2 * u + j] = s.z[row_s + qj];
                    }
                }
                None
            }
        }
    };

    let left_form = match left_basis {
        Some(idx) => Form::Basis(idx),
        None => Form::Vec(&scratch.v_buf[..m]),
    };
    let right_form = match right_basis {
        Some(idx) => Form::Basis(idx),
        None => Form::Vec(&scratch.v2_buf[..m]),
    };

    match (left_form, right_form) {
        (Form::Basis(il), Form::Basis(ir)) => -w[il * m + ir],
        (Form::Basis(il), Form::Vec(rr)) => {
            let row = &w[il * m..il * m + m];
            let mut sum = ZERO;
            for k in 0..m {
                sum += row[k] * rr[k];
            }
            -sum
        }
        (Form::Vec(ll), Form::Basis(ir)) => {
            // -ll^T W[:, ir] = +sum_k ll[k] * W[ir, k] (by skew-symmetry).
            let row = &w[ir * m..ir * m + m];
            let mut sum = ZERO;
            for k in 0..m {
                sum += ll[k] * row[k];
            }
            sum
        }
        (Form::Vec(ll), Form::Vec(rr)) => {
            let mut sum = ZERO;
            for i in 0..m {
                let li = ll[i];
                if li == ZERO {
                    continue;
                }
                let row = &w[i * m..i * m + m];
                let mut dot = ZERO;
                for j in 0..m {
                    dot += row[j] * rr[j];
                }
                sum += li * dot;
            }
            -sum
        }
    }
}

/// Exact transition ratio `<phi_r | Z_p | phi_s> / <phi_r | phi_s>` from `W_{rs}`.
pub fn z_ratio_from_inv(
    r: &GaussianBranch,
    _s: &GaussianBranch,
    meta: &OverlapMeta,
    w: &[Complex64],
    p: usize,
) -> Complex64 {
    let m = meta.m;
    if let Some((ap, bp)) = meta.u_pair(p) {
        // <Pi_{0_tilde}> = -W[ap, bp], <Pi_{1_tilde}> = 1 + W[ap, bp].
        // <Z_tilde> = <Pi_{0_tilde}> - <Pi_{1_tilde}> = -1 - 2 W[ap, bp].
        let z_tilde = -ONE - 2.0 * w[ap * m + bp];
        if r.pivot.get(p) { -z_tilde } else { z_tilde }
    } else {
        // p in D: <c_tilde_r^dag c_tilde_r> = rho_p^T W[:, cp] = -sum_k rho_p[k] W[cp, k].
        let cp = meta.d_index(p).unwrap();
        let row_w = &w[cp * m..cp * m + m];
        let n = meta.n;
        let u = meta.u;
        let row_r = p * n;
        let mut n_tilde = ZERO;
        for (a, &qa) in meta.u_modes.iter().enumerate() {
            let rho_a = -r.z[row_r + qa].conj();
            n_tilde -= rho_a * row_w[a];
        }
        for (j, &qj) in meta.d_modes.iter().enumerate() {
            if qj != p {
                let rho_j = -r.z[row_r + qj].conj();
                n_tilde -= rho_j * row_w[2 * u + j];
            }
        }
        // <Z_tilde> = 1 - 2 <n_tilde>.
        let z_tilde = ONE - 2.0 * n_tilde;
        if r.pivot.get(p) { -z_tilde } else { z_tilde }
    }
}
