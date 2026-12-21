//! Exact reduced-Pfaffian overlaps and skew-symmetric overlap matrix inversion.

use num_complex::Complex64;

#[cfg(feature = "parallel")]
use super::pfaffian::FaerMem;
use super::pfaffian::{
    LogComplex, PfaffianScratch, pfaffian_and_inverse_in_place, pfaffian_parlett_reid_in_place,
};
use super::state::GaussianBranch;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Indexing metadata of the reduced overlap matrix `M_tilde_{rs}` for pair `(r, s)`.
#[derive(Debug, Clone)]
pub struct OverlapMeta {
    pub n: usize,
    pub u: usize,
    pub d: usize,
    pub m: usize,
    /// `u_modes[0..u]` in ascending order.
    pub u_modes: Vec<usize>,
    /// `d_modes[0..d]` in ascending order.
    pub d_modes: Vec<usize>,
    /// For each mode `k in 0..n`: `Some(pos)` in `0..u` if `k in U`, else `None`.
    pub u_pos: Vec<Option<usize>>,
    /// For each mode `k in 0..n`: `Some(pos)` in `0..d` if `k in D`, else `None`.
    pub d_pos: Vec<Option<usize>>,
    /// Exact sign factor `s_JW(x^{(r)}, x^{(s)}) * (-1)^{u(u-1)/2 + d(d-1)/2}`.
    pub prefactor_sign: f64,
    /// Combined pivot amplitude `alpha_r^* * alpha_s`.
    pub alpha_prod: LogComplex,
}

impl OverlapMeta {
    /// Mode `k in U` has Grassmann indices `(a_k, b_k) = (pos, u + pos)`.
    #[inline]
    pub fn u_pair(&self, k: usize) -> Option<(usize, usize)> {
        self.u_pos[k].map(|p| (p, self.u + p))
    }

    /// Mode `k in D` has Grassmann index `c_k = 2u + pos`.
    #[inline]
    pub fn d_index(&self, k: usize) -> Option<usize> {
        self.d_pos[k].map(|p| 2 * self.u + p)
    }
}

/// Populate the strict upper triangle (and full matrix when `full == true`) of
/// the reduced overlap matrix `M_tilde_{rs}` of size `m = 2u + d = 2n - d`.
///
/// Returns `None` if pivots `x^{(r)}` and `x^{(s)}` have opposite fermion parity
/// (in which case `<phi_r | phi_s> == 0` identically).
pub fn build_overlap_matrix(
    r: &GaussianBranch,
    s: &GaussianBranch,
    out_mat: &mut Vec<Complex64>,
    full: bool,
) -> Option<OverlapMeta> {
    let n = r.n;
    debug_assert_eq!(n, s.n);

    let mut u_modes = Vec::with_capacity(n);
    let mut d_modes = Vec::with_capacity(n);
    let mut u_pos = vec![None; n];
    let mut d_pos = vec![None; n];

    for k in 0..n {
        if r.pivot.get(k) == s.pivot.get(k) {
            u_pos[k] = Some(u_modes.len());
            u_modes.push(k);
        } else {
            d_pos[k] = Some(d_modes.len());
            d_modes.push(k);
        }
    }

    let d = d_modes.len();
    if d % 2 == 1 {
        return None;
    }
    let u = u_modes.len();
    let m = 2 * u + d;

    let m2 = m * m;
    if out_mat.len() < m2 {
        out_mat.resize(m2, ZERO);
    }
    out_mat[..m2].fill(ZERO);

    let zr = &r.z;
    let zs = &s.z;

    // (1, 1): (Z_r^dag)_{UU} where (Z_r^dag)_{pq} = -(Z_r)_{pq}^*.
    for a in 0..u {
        let pa = u_modes[a];
        let row_r = pa * n;
        let row_out = a * m;
        for b in (a + 1)..u {
            let val = -zr[row_r + u_modes[b]].conj();
            out_mat[row_out + b] = val;
            if full {
                out_mat[b * m + a] = -val;
            }
        }
        // (1, 2): +I_u
        out_mat[row_out + (u + a)] = ONE;
        if full {
            out_mat[(u + a) * m + a] = -ONE;
        }
        // (1, 3): +(Z_r^dag)_{UD}
        for (j, &qj) in d_modes.iter().enumerate() {
            let val = -zr[row_r + qj].conj();
            out_mat[row_out + (2 * u + j)] = val;
            if full {
                out_mat[(2 * u + j) * m + a] = -val;
            }
        }
    }

    // (2, 2): (Z_s)_{UU} and (2, 3): +(Z_s)_{UD}
    for a in 0..u {
        let pa = u_modes[a];
        let row_s = pa * n;
        let row_out = (u + a) * m;
        for b in (a + 1)..u {
            let val = zs[row_s + u_modes[b]];
            out_mat[row_out + (u + b)] = val;
            if full {
                out_mat[(u + b) * m + (u + a)] = -val;
            }
        }
        for (j, &qj) in d_modes.iter().enumerate() {
            let val = zs[row_s + qj];
            out_mat[row_out + (2 * u + j)] = val;
            if full {
                out_mat[(2 * u + j) * m + (u + a)] = -val;
            }
        }
    }

    // (3, 3): (Z_r^dag)_{DD} + (Z_s)_{DD}
    for i in 0..d {
        let pi = d_modes[i];
        let row_r = pi * n;
        let row_s = pi * n;
        let row_out = (2 * u + i) * m;
        for j in (i + 1)..d {
            let qj = d_modes[j];
            let val = -zr[row_r + qj].conj() + zs[row_s + qj];
            out_mat[row_out + (2 * u + j)] = val;
            if full {
                out_mat[(2 * u + j) * m + (2 * u + i)] = -val;
            }
        }
    }

    let jw_sign = r.pivot.jw_pivot_sign(&s.pivot);
    let parity_exp = (u * u.saturating_sub(1)) / 2 + (d * d.saturating_sub(1)) / 2;
    let perm_sign = if parity_exp % 2 == 1 { -1.0 } else { 1.0 };
    let prefactor_sign = jw_sign * perm_sign;

    let alpha_r = LogComplex::from_log_polar(r.log_abs_alpha, r.phase_alpha).conj();
    let alpha_s = LogComplex::from_log_polar(s.log_abs_alpha, s.phase_alpha);
    let alpha_prod = alpha_r.mul(alpha_s);

    Some(OverlapMeta {
        n,
        u,
        d,
        m,
        u_modes,
        d_modes,
        u_pos,
        d_pos,
        prefactor_sign,
        alpha_prod,
    })
}

/// Exact inner product `<phi_r | phi_s>` in log-scaled form using zero-alloc scratch.
pub fn overlap_log(
    r: &GaussianBranch,
    s: &GaussianBranch,
    scratch: &mut PfaffianScratch,
) -> LogComplex {
    let n = r.n;
    debug_assert_eq!(n, s.n);

    scratch.u_indices.clear();
    scratch.d_indices.clear();
    for k in 0..n {
        if r.pivot.get(k) == s.pivot.get(k) {
            scratch.u_indices.push(k);
        } else {
            scratch.d_indices.push(k);
        }
    }
    let d = scratch.d_indices.len();
    if d % 2 == 1 {
        return LogComplex::zero();
    }
    let u = scratch.u_indices.len();
    let m = 2 * u + d;
    scratch.ensure_size(m);

    let m2 = m * m;
    scratch.mat[..m2].fill(ZERO);

    let zr = &r.z;
    let zs = &s.z;

    for a in 0..u {
        let pa = scratch.u_indices[a];
        let row_r = pa * n;
        let row_out = a * m;
        for b in (a + 1)..u {
            let pb = scratch.u_indices[b];
            scratch.mat[row_out + b] = -zr[row_r + pb].conj();
        }
        scratch.mat[row_out + (u + a)] = ONE;
        for j in 0..d {
            let qj = scratch.d_indices[j];
            scratch.mat[row_out + (2 * u + j)] = -zr[row_r + qj].conj();
        }
    }

    for a in 0..u {
        let pa = scratch.u_indices[a];
        let row_s = pa * n;
        let row_out = (u + a) * m;
        for b in (a + 1)..u {
            let pb = scratch.u_indices[b];
            scratch.mat[row_out + (u + b)] = zs[row_s + pb];
        }
        for j in 0..d {
            let qj = scratch.d_indices[j];
            scratch.mat[row_out + (2 * u + j)] = zs[row_s + qj];
        }
    }

    for i in 0..d {
        let pi = scratch.d_indices[i];
        let row_r = pi * n;
        let row_s = pi * n;
        let row_out = (2 * u + i) * m;
        for j in (i + 1)..d {
            let qj = scratch.d_indices[j];
            scratch.mat[row_out + (2 * u + j)] = -zr[row_r + qj].conj() + zs[row_s + qj];
        }
    }

    // Move `mat` temporarily out of scratch to avoid aliasing while borrowing scratch.
    let mut mat_tmp = std::mem::take(&mut scratch.mat);
    let pf = pfaffian_parlett_reid_in_place(&mut mat_tmp, m, scratch);
    scratch.mat = mat_tmp;

    if pf.is_zero {
        return LogComplex::zero();
    }

    let jw_sign = r.pivot.jw_pivot_sign(&s.pivot);
    let parity_exp = (u * u.saturating_sub(1)) / 2 + (d * d.saturating_sub(1)) / 2;
    let perm_sign = if parity_exp % 2 == 1 { -1.0 } else { 1.0 };

    let alpha_r = LogComplex::from_log_polar(r.log_abs_alpha, r.phase_alpha).conj();
    let alpha_s = LogComplex::from_log_polar(s.log_abs_alpha, s.phase_alpha);

    alpha_r.mul(alpha_s).mul(pf).mul_sign(jw_sign * perm_sign)
}

/// Exact inner product `<phi_r | phi_s>` as `Complex64`.
#[inline]
pub fn overlap_complex(
    r: &GaussianBranch,
    s: &GaussianBranch,
    scratch: &mut PfaffianScratch,
) -> Complex64 {
    overlap_log(r, s, scratch).to_complex()
}

/// Sequential zero-allocation `faer` partial-pivoting LU + matrix inverse on a
/// `dim x dim` column-major matrix (`lu_col` is overwritten in place; inverse is
/// written to `inv_col`). Explicitly passes `Par::Seq` to avoid nested Rayon
/// contention when invoked inside outer pair-parallel loops.
#[cfg(feature = "parallel")]
fn faer_invert_col_major_seq(
    lu_col: &mut [Complex64],
    inv_col: &mut [Complex64],
    dim: usize,
    perm_fwd: &mut [usize],
    perm_bwd: &mut [usize],
    mem: &mut FaerMem,
) -> bool {
    use faer::linalg::lu::partial_pivoting::{factor, inverse};
    use faer::{MatMut, Par, Spec};

    let req_lu =
        factor::lu_in_place_scratch::<usize, Complex64>(dim, dim, Par::Seq, Spec::default());
    let req_inv = inverse::inverse_scratch::<usize, Complex64>(dim, Par::Seq);
    let req = req_lu.or(req_inv);
    let stack = mem.ensure(req);

    let mut lu_mat = MatMut::from_column_major_slice_mut(&mut lu_col[..dim * dim], dim, dim);
    let (_, perm) = factor::lu_in_place(
        lu_mat.as_mut(),
        &mut perm_fwd[..dim],
        &mut perm_bwd[..dim],
        Par::Seq,
        stack,
        Spec::default(),
    );

    let mut max_u = 0.0f64;
    let mut min_u = f64::INFINITY;
    for i in 0..dim {
        let d = lu_mat[(i, i)].norm();
        if d > max_u {
            max_u = d;
        }
        if d < min_u {
            min_u = d;
        }
    }
    if !max_u.is_finite() || min_u < 1e-10 * max_u.max(1.0) {
        return false;
    }

    let inv_mat = MatMut::from_column_major_slice_mut(&mut inv_col[..dim * dim], dim, dim);
    inverse::inverse(
        inv_mat,
        lu_mat.as_ref(),
        lu_mat.as_ref(),
        perm,
        Par::Seq,
        stack,
    );
    true
}

/// Fast sequential zero-alloc `u x u` block-Schur `faer` inversion of `M_tilde_{rs}`
/// for any `d >= 0` with `d <= u / 2`:
/// - `M_{11} = [[A, I_u], [-I_u, B]]`, `M_{11}^{-1} = [[B Q, -Q^T], [Q, Q A]]`, `Q = (I_u + A B)^{-1}`
/// - For `d > 0`: `Y = M_{11}^{-1} C`, `S = E + C^T Y` (`d x d`), `W_{22} = S^{-1}`,
///   `W_{12} = -Y W_{22}`, `W_{21} = -W_{12}^T`, `W_{11} = M_{11}^{-1} - W_{12} Y^T`.
///
/// Reduces inversion cost by ~4x-8x compared to a full `(2u+d) x (2u+d)` LU, with
/// automatic fallback to full LU if `I_u + A B` or `S` is poorly conditioned.
#[cfg(feature = "parallel")]
fn invert_block_schur_faer(
    r: &GaussianBranch,
    s: &GaussianBranch,
    meta: &OverlapMeta,
    scratch: &mut PfaffianScratch,
    inv_out: &mut [Complex64],
) -> bool {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef, Par};

    let n = meta.n;
    let u = meta.u;
    let d = meta.d;
    let m = meta.m;
    if u == 0 {
        return false;
    }
    scratch.ensure_faer(m);

    let u2 = u * u;
    let two_u = 2 * u;

    // Fill column-major A = (Z_r^dag)_{UU} in faer_buf1[..u2], B = (Z_s)_{UU} in faer_buf2[..u2].
    for col in 0..u {
        let qb = meta.u_modes[col];
        let col_off = col * u;
        for row in 0..u {
            let pa = meta.u_modes[row];
            scratch.faer_buf1[col_off + row] = -r.z[pa * n + qb].conj();
            scratch.faer_buf2[col_off + row] = s.z[pa * n + qb];
        }
    }

    // K = I_u + A * B in faer_buf3[..u2].
    scratch.faer_buf3[..u2].fill(ZERO);
    for i in 0..u {
        scratch.faer_buf3[i * u + i] = ONE;
    }
    {
        let a_ref = MatRef::from_column_major_slice(&scratch.faer_buf1[..u2], u, u);
        let b_ref = MatRef::from_column_major_slice(&scratch.faer_buf2[..u2], u, u);
        let k_mut = MatMut::from_column_major_slice_mut(&mut scratch.faer_buf3[..u2], u, u);
        matmul(k_mut, Accum::Add, a_ref, b_ref, ONE, Par::Seq);
    }

    // Q = K^{-1} in faer_buf4[..u2].
    if !faer_invert_col_major_seq(
        &mut scratch.faer_buf3[..u2],
        &mut scratch.faer_buf4[..u2],
        u,
        &mut scratch.faer_perm_fwd,
        &mut scratch.faer_perm_bwd,
        &mut scratch.faer_mem,
    ) {
        return false;
    }

    // BQ = B * Q in faer_buf5[..u2], QA = Q * A in faer_buf6[..u2].
    {
        let a_ref = MatRef::from_column_major_slice(&scratch.faer_buf1[..u2], u, u);
        let b_ref = MatRef::from_column_major_slice(&scratch.faer_buf2[..u2], u, u);
        let q_ref = MatRef::from_column_major_slice(&scratch.faer_buf4[..u2], u, u);
        let bq_mut = MatMut::from_column_major_slice_mut(&mut scratch.faer_buf5[..u2], u, u);
        let qa_mut = MatMut::from_column_major_slice_mut(&mut scratch.faer_buf6[..u2], u, u);
        matmul(bq_mut, Accum::Replace, b_ref, q_ref, ONE, Par::Seq);
        matmul(qa_mut, Accum::Replace, q_ref, a_ref, ONE, Par::Seq);
    }

    if d == 0 {
        // Fill row-major skew-symmetric W = [[B Q, -Q^T], [Q, Q A]].
        let q = &scratch.faer_buf4[..u2];
        let bq = &scratch.faer_buf5[..u2];
        let qa = &scratch.faer_buf6[..u2];
        for i in 0..u {
            let row_top = i * m;
            let row_bot = (u + i) * m;
            for j in 0..u {
                let tl = if i == j {
                    ZERO
                } else {
                    0.5 * (bq[j * u + i] - bq[i * u + j])
                };
                let br = if i == j {
                    ZERO
                } else {
                    0.5 * (qa[j * u + i] - qa[i * u + j])
                };
                let tr = -q[i * u + j]; // -Q[(j, i)]
                let bl = q[j * u + i]; // +Q[(i, j)]
                inv_out[row_top + j] = tl;
                inv_out[row_top + (u + j)] = tr;
                inv_out[row_bot + j] = bl;
                inv_out[row_bot + (u + j)] = br;
            }
        }
        return true;
    }

    // General d > 0 block-Schur completion.
    let c_len = two_u * d;
    if scratch.faer_aux1.len() < c_len {
        scratch.faer_aux1.resize(c_len, ZERO);
        scratch.faer_aux2.resize(c_len, ZERO);
        scratch.faer_aux3.resize(c_len, ZERO);
    }

    // Build column-major C = [C1; C2] (2u x d) in faer_aux1[..c_len].
    for j in 0..d {
        let qj = meta.d_modes[j];
        let col_off = j * two_u;
        for a in 0..u {
            let pa = meta.u_modes[a];
            scratch.faer_aux1[col_off + a] = -r.z[pa * n + qj].conj();
            scratch.faer_aux1[col_off + u + a] = s.z[pa * n + qj];
        }
    }

    // Assemble M_{11}^{-1} (2u x 2u column-major) in faer_buf1[..4*u2].
    let m11_len = two_u * two_u;
    for j in 0..u {
        let col_l = j * two_u;
        let col_r = (u + j) * two_u;
        for i in 0..u {
            let tl = if i == j {
                ZERO
            } else {
                0.5 * (scratch.faer_buf5[j * u + i] - scratch.faer_buf5[i * u + j])
            };
            let br = if i == j {
                ZERO
            } else {
                0.5 * (scratch.faer_buf6[j * u + i] - scratch.faer_buf6[i * u + j])
            };
            scratch.faer_buf1[col_l + i] = tl;
            scratch.faer_buf1[col_r + i] = -scratch.faer_buf4[i * u + j];
            scratch.faer_buf1[col_l + u + i] = scratch.faer_buf4[j * u + i];
            scratch.faer_buf1[col_r + u + i] = br;
        }
    }

    // Y = M_{11}^{-1} * C (2u x d) in faer_aux2[..c_len].
    {
        let m11_ref = MatRef::from_column_major_slice(&scratch.faer_buf1[..m11_len], two_u, two_u);
        let c_ref = MatRef::from_column_major_slice(&scratch.faer_aux1[..c_len], two_u, d);
        let y_mut = MatMut::from_column_major_slice_mut(&mut scratch.faer_aux2[..c_len], two_u, d);
        matmul(y_mut, Accum::Replace, m11_ref, c_ref, ONE, Par::Seq);
    }

    // S = E + C^T * Y (d x d column-major) in faer_buf3[..d*d].
    let d2 = d * d;
    for j in 0..d {
        let qj = meta.d_modes[j];
        let col_off = j * d;
        for i in 0..d {
            let pi = meta.d_modes[i];
            scratch.faer_buf3[col_off + i] = if i == j {
                ZERO
            } else {
                -r.z[pi * n + qj].conj() + s.z[pi * n + qj]
            };
        }
    }
    {
        let c_ref = MatRef::from_column_major_slice(&scratch.faer_aux1[..c_len], two_u, d);
        let y_ref = MatRef::from_column_major_slice(&scratch.faer_aux2[..c_len], two_u, d);
        let s_mut = MatMut::from_column_major_slice_mut(&mut scratch.faer_buf3[..d2], d, d);
        matmul(s_mut, Accum::Add, c_ref.transpose(), y_ref, ONE, Par::Seq);
    }

    // W_{22} = S^{-1} (d x d) in faer_buf4[..d2].
    if !faer_invert_col_major_seq(
        &mut scratch.faer_buf3[..d2],
        &mut scratch.faer_buf4[..d2],
        d,
        &mut scratch.faer_perm_fwd,
        &mut scratch.faer_perm_bwd,
        &mut scratch.faer_mem,
    ) {
        return false;
    }

    // W_{12} = -Y * W_{22} (2u x d) in faer_aux3[..c_len].
    // W_{11} = M_{11}^{-1} - W_{12} * Y^T (2u x 2u) in-place in faer_buf1[..m11_len].
    {
        let y_ref = MatRef::from_column_major_slice(&scratch.faer_aux2[..c_len], two_u, d);
        let w22_ref = MatRef::from_column_major_slice(&scratch.faer_buf4[..d2], d, d);
        let w12_mut =
            MatMut::from_column_major_slice_mut(&mut scratch.faer_aux3[..c_len], two_u, d);
        matmul(w12_mut, Accum::Replace, y_ref, w22_ref, -ONE, Par::Seq);

        let w12_ref = MatRef::from_column_major_slice(&scratch.faer_aux3[..c_len], two_u, d);
        let w11_mut =
            MatMut::from_column_major_slice_mut(&mut scratch.faer_buf1[..m11_len], two_u, two_u);
        matmul(
            w11_mut,
            Accum::Add,
            w12_ref,
            y_ref.transpose(),
            -ONE,
            Par::Seq,
        );
    }

    // Copy skew-symmetrized blocks into row-major inv_out[..m*m].
    let w11 = &scratch.faer_buf1[..m11_len];
    let w12 = &scratch.faer_aux3[..c_len];
    let w22 = &scratch.faer_buf4[..d2];

    for i in 0..two_u {
        inv_out[i * m + i] = ZERO;
        for j in (i + 1)..two_u {
            let val = 0.5 * (w11[j * two_u + i] - w11[i * two_u + j]);
            inv_out[i * m + j] = val;
            inv_out[j * m + i] = -val;
        }
        for j in 0..d {
            let val = w12[j * two_u + i];
            inv_out[i * m + (two_u + j)] = val;
            inv_out[(two_u + j) * m + i] = -val;
        }
    }
    for i in 0..d {
        inv_out[(two_u + i) * m + (two_u + i)] = ZERO;
        for j in (i + 1)..d {
            let val = 0.5 * (w22[j * d + i] - w22[i * d + j]);
            inv_out[(two_u + i) * m + (two_u + j)] = val;
            inv_out[(two_u + j) * m + (two_u + i)] = -val;
        }
    }
    true
}

/// Fast sequential zero-alloc `m x m` `faer` AVX2+FMA inversion of a general
/// skew-symmetric `M_tilde_{rs}` (fallback when `d > u / 2` or `I_u + A B` is singular).
#[cfg(feature = "parallel")]
fn invert_general_skew_faer(
    mat_full: &[Complex64],
    m: usize,
    scratch: &mut PfaffianScratch,
    inv_out: &mut [Complex64],
) -> bool {
    scratch.ensure_faer(m);
    let m2 = m * m;
    // Row-major M copied into faer_buf1 viewed column-major is M^T = -M, so inv(M^T) = -M^{-1}.
    scratch.faer_buf1[..m2].copy_from_slice(&mat_full[..m2]);
    if !faer_invert_col_major_seq(
        &mut scratch.faer_buf1[..m2],
        &mut scratch.faer_buf2[..m2],
        m,
        &mut scratch.faer_perm_fwd,
        &mut scratch.faer_perm_bwd,
        &mut scratch.faer_mem,
    ) {
        return false;
    }
    // inv_mt[(j, i)] = inv_buf[i * m + j] = (M^T)^{-1}_{j, i} = (M^{-1})_{i, j} = W[i, j]!
    let inv_mt = &scratch.faer_buf2[..m2];
    for i in 0..m {
        inv_out[i * m + i] = ZERO;
        for j in (i + 1)..m {
            let val = 0.5 * (inv_mt[i * m + j] - inv_mt[j * m + i]);
            inv_out[i * m + j] = val;
            inv_out[j * m + i] = -val;
        }
    }
    true
}

/// Fast inverse-only computation `W_{rs} = M_tilde_{rs}^{-1}` when `<phi_r | phi_s>`
/// is already known (e.g. invariant across unitary Gaussian layers), skipping Pfaffian
/// computation completely!
pub fn inverse_only_for_known_overlap(
    r: &GaussianBranch,
    s: &GaussianBranch,
    known_ov: Complex64,
    scratch: &mut PfaffianScratch,
    inv_out: &mut Vec<Complex64>,
) -> Option<(OverlapMeta, bool)> {
    if known_ov.norm() < 1e-13 {
        return None;
    }
    let mut mat_tmp = std::mem::take(&mut scratch.mat);
    let meta = match build_overlap_matrix(r, s, &mut mat_tmp, true) {
        Some(m) => m,
        None => {
            scratch.mat = mat_tmp;
            return None;
        }
    };
    let m = meta.m;
    if inv_out.len() < m * m {
        inv_out.resize(m * m, ZERO);
    }

    #[cfg(feature = "parallel")]
    {
        let ok = if m >= 16 {
            let block_ok = meta.d <= meta.u / 2
                && invert_block_schur_faer(r, s, &meta, scratch, &mut inv_out[..m * m]);
            if block_ok {
                true
            } else {
                invert_general_skew_faer(&mat_tmp, m, scratch, &mut inv_out[..m * m])
            }
        } else {
            let (_pf, inv_ok) = pfaffian_and_inverse_in_place(&mut mat_tmp, m, scratch, inv_out);
            inv_ok
        };
        scratch.mat = mat_tmp;
        Some((meta, ok))
    }

    #[cfg(not(feature = "parallel"))]
    {
        let (_pf, ok) = pfaffian_and_inverse_in_place(&mut mat_tmp, m, scratch, inv_out);
        scratch.mat = mat_tmp;
        Some((meta, ok))
    }
}

/// Exact overlap `<phi_r | phi_s>` plus inverse `W_{rs} = M_tilde_{rs}^{-1}`
/// when `M_tilde_{rs}` is well-conditioned.
pub fn overlap_and_inverse(
    r: &GaussianBranch,
    s: &GaussianBranch,
    scratch: &mut PfaffianScratch,
    inv_out: &mut Vec<Complex64>,
) -> Option<(LogComplex, OverlapMeta, bool)> {
    let mut mat_tmp = std::mem::take(&mut scratch.mat);
    let meta = match build_overlap_matrix(r, s, &mut mat_tmp, true) {
        Some(m) => m,
        None => {
            scratch.mat = mat_tmp;
            return None;
        }
    };
    let m = meta.m;
    if inv_out.len() < m * m {
        inv_out.resize(m * m, ZERO);
    }

    #[cfg(feature = "parallel")]
    if m >= 16 {
        let block_ok = meta.d <= meta.u / 2
            && invert_block_schur_faer(r, s, &meta, scratch, &mut inv_out[..m * m]);
        let invertible = if block_ok {
            true
        } else {
            invert_general_skew_faer(&mat_tmp, m, scratch, &mut inv_out[..m * m])
        };
        let pf = pfaffian_parlett_reid_in_place(&mut mat_tmp, m, scratch);
        scratch.mat = mat_tmp;
        let ov = meta.alpha_prod.mul(pf).mul_sign(meta.prefactor_sign);
        return Some((ov, meta, invertible && !pf.is_zero));
    }

    let (pf, invertible) = pfaffian_and_inverse_in_place(&mut mat_tmp, m, scratch, inv_out);
    scratch.mat = mat_tmp;

    let ov = meta.alpha_prod.mul(pf).mul_sign(meta.prefactor_sign);
    Some((ov, meta, invertible))
}
