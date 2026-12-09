//! Real `f64` thin QR and thin SVD kernels for the Pauli-basis MPO engine.

use crate::backend::NORM_CLAMP_MIN;
use crate::backend::mps::scratch_slice;
#[cfg(feature = "parallel")]
use crate::backend::mps::{
    WeightSide, ensure_mem_stack, tridiag_probe_residual, truncated_svd_rank,
};

#[cfg(feature = "parallel")]
const QR_FAER_MIN_ELEMS: usize = 4096;
#[cfg(feature = "parallel")]
const CHOL_QR_MIN_ELEMS: usize = 4096;
#[cfg(feature = "parallel")]
const CHOL_QR_MIN_DIAG_RATIO: f64 = 1e-6;
#[cfg(feature = "parallel")]
const CHOL_QR_SINGLE_PASS_RATIO: f64 = 0.95;
#[cfg(feature = "parallel")]
const GRAM_SVD_MIN_ELEMS: usize = 4096;
#[cfg(feature = "parallel")]
const GRAM_EIG_RATIO_FLOOR: f64 = 1e-11;
#[cfg(feature = "parallel")]
const GRAM_EPS_THRESHOLD_FLOOR: f64 = 1e-5;
#[cfg(feature = "parallel")]
const FULL_RANK_SHIFT_FLOOR: f64 = 1e-7;
#[cfg(feature = "parallel")]
const SVD_PROBE_TOL: f64 = 1e-12;

const JACOBI_MAX_SWEEPS: usize = 100;
const JACOBI_REL_TOL: f64 = 1e-15;
const QR_MAX_PASSES: usize = 3;
const QR_PASS_RETAIN: f64 = 0.5;
const QR_RANK_REL_TOL: f64 = 1e-14;

#[cfg(feature = "parallel")]
fn chol_diag_ratio_f64(l: &[f64], dim: usize) -> Option<f64> {
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0f64;
    for i in 0..dim {
        let d = l[i * dim + i];
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    if max_d > 0.0 {
        Some(min_d / max_d)
    } else {
        None
    }
}

/// Trace and Frobenius norm of a symmetric lower-triangular column-major Gram matrix `g` (`n x n`).
#[cfg(feature = "parallel")]
fn gram_trace_and_frob_f64(g_col_major: &[f64], n: usize) -> Option<(f64, f64)> {
    let mut trace = 0.0f64;
    let mut frob_sq = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j];
        if !d.is_finite() || d < 0.0 {
            return None;
        }
        trace += d;
        frob_sq += d * d;
        for i in (j + 1)..n {
            let v = g_col_major[j * n + i];
            if !v.is_finite() {
                return None;
            }
            frob_sq += 2.0 * v * v;
        }
    }
    (trace.is_finite() && frob_sq.is_finite()).then_some((trace, frob_sq.sqrt()))
}

/// Frobenius distance `||G / (tr(G)/n) - I||_F` for a symmetric lower-triangular
/// column-major Gram matrix `g`, certifying `kappa_2(A) <= sqrt((1+d)/(1-d))`
/// (Yamamoto et al., ETNA 2015) before admitting the 1-pass CholeskyQR shortcut.
#[cfg(feature = "parallel")]
fn gram_scaled_dist_to_identity_frob_f64(g_col_major: &[f64], n: usize, trace: f64) -> Option<f64> {
    if n == 0 || !trace.is_finite() || trace <= 0.0 {
        return None;
    }
    let inv_scale = n as f64 / trace;
    let mut dist_sq = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j] * inv_scale;
        if !d.is_finite() {
            return None;
        }
        let diff = d - 1.0;
        dist_sq += diff * diff;
        for i in (j + 1)..n {
            let v = g_col_major[j * n + i] * inv_scale;
            if !v.is_finite() {
                return None;
            }
            dist_sq += 2.0 * v * v;
        }
    }
    dist_sq.is_finite().then_some(dist_sq.sqrt())
}

/// Frobenius distance `||G - I||_F` for a symmetric lower-triangular column-major Gram matrix `g`.
#[cfg(feature = "parallel")]
fn gram_dist_to_identity_frob_f64(g_col_major: &[f64], n: usize) -> Option<f64> {
    let mut dist_sq = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j];
        if !d.is_finite() {
            return None;
        }
        let diff = d - 1.0;
        dist_sq += diff * diff;
        for i in (j + 1)..n {
            let v = g_col_major[j * n + i];
            if !v.is_finite() {
                return None;
            }
            dist_sq += 2.0 * v * v;
        }
    }
    dist_sq.is_finite().then_some(dist_sq.sqrt())
}

#[inline]
fn l2_norm_f64(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Real thin QR factorization with reusable buffers: `q` is column-major `rows x rank`,
/// `r` is row-major `rank x cols`.
#[derive(Default)]
pub(super) struct RealThinQr {
    pub(super) q: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) rank: usize,
    v: Vec<f64>,
    #[cfg(feature = "parallel")]
    qr_work: Vec<f64>,
    #[cfg(feature = "parallel")]
    q_coeff: Vec<f64>,
    #[cfg(feature = "parallel")]
    chol_l1: Vec<f64>,
    #[cfg(feature = "parallel")]
    chol_l2: Vec<f64>,
    #[cfg(feature = "parallel")]
    chol_l3: Vec<f64>,
    #[cfg(feature = "parallel")]
    chol_g_save: Vec<f64>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
}

impl RealThinQr {
    pub(super) fn factorize(&mut self, a: &[f64], rows: usize, cols: usize) {
        #[cfg(feature = "parallel")]
        if rows * cols >= QR_FAER_MIN_ELEMS {
            self.factorize_faer(a, rows, cols);
            return;
        }
        self.factorize_gram_schmidt(a, rows, cols);
    }

    #[cfg(feature = "parallel")]
    fn factorize_faer(&mut self, a: &[f64], rows: usize, cols: usize) {
        use faer::dyn_stack::StackReq;
        use faer::linalg::householder::{
            apply_block_householder_sequence_on_the_left_in_place_scratch,
            apply_block_householder_sequence_on_the_left_in_place_with_conj,
        };
        use faer::linalg::qr::no_pivoting::factor::{
            qr_in_place, qr_in_place_scratch, recommended_block_size,
        };
        use faer::{Conj, MatMut, MatRef};

        let k = rows.min(cols);
        let block_size = recommended_block_size::<f64>(rows, cols);
        let par = faer::get_global_parallelism();

        let qr_work = scratch_slice(&mut self.qr_work, rows * cols);
        qr_work.copy_from_slice(&a[..rows * cols]);
        let q_coeff = scratch_slice(&mut self.q_coeff, block_size * k);
        q_coeff.fill(0.0);

        let req = StackReq::any_of(&[
            qr_in_place_scratch::<f64>(rows, cols, block_size, par, Default::default()),
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                rows, block_size, k,
            ),
        ]);
        let stack = ensure_mem_stack(&mut self.faer_scratch, req);

        qr_in_place(
            MatMut::from_column_major_slice_mut(qr_work, rows, cols),
            MatMut::from_column_major_slice_mut(q_coeff, block_size, k),
            par,
            stack,
            Default::default(),
        );

        let r = scratch_slice(&mut self.r, k * cols);
        r.fill(0.0);
        for (j, col) in qr_work[..rows * cols].chunks_exact(rows).enumerate() {
            for (i, &val) in col.iter().take(k.min(j + 1)).enumerate() {
                r[i * cols + j] = val;
            }
        }

        let q = scratch_slice(&mut self.q, rows * k);
        q.fill(0.0);
        for i in 0..k {
            q[i * rows + i] = 1.0;
        }
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            MatRef::from_column_major_slice(qr_work, rows, cols).subcols(0, k),
            MatRef::from_column_major_slice(q_coeff, block_size, k),
            Conj::No,
            MatMut::from_column_major_slice_mut(q, rows, k),
            par,
            stack,
        );
        self.rank = k;
    }

    /// Direct row-major adaptive real CholeskyQR2 -> Shifted CholeskyQR3 (Fukaya et al.,
    /// SISC 2020) for a rightward gauge move on `a_row` (`rows` by `cols` row-major,
    /// `rows >= cols`). On `true`, `self.q[..rows * cols]` holds row-major `Q`
    /// (`Q^T Q = I` to `<= 1e-14`), `self.r[..cols * cols]` holds the column-major
    /// lower triangle `L = R^T`, and `self.rank == cols`.
    #[cfg(feature = "parallel")]
    pub(super) fn try_cholesky_qr_right(
        &mut self,
        a_row: &[f64],
        rows: usize,
        cols: usize,
    ) -> bool {
        self.try_cholesky_qr_core(a_row, cols, rows, false)
    }

    /// Direct row-major adaptive real CholeskyQR2 -> Shifted CholeskyQR3 for a leftward
    /// gauge move on `a_row` (`bond` by `rows` row-major, `rows >= bond`). On `true`,
    /// `self.q[..bond * rows]` holds row-major `Q` (`Q Q^T = I` to `<= 1e-14`),
    /// `self.r[..bond * bond]` holds the column-major lower triangle `L` with
    /// `L Q = A`, and `self.rank == bond`.
    #[cfg(feature = "parallel")]
    pub(super) fn try_cholesky_qr_left(&mut self, a_row: &[f64], bond: usize, rows: usize) -> bool {
        self.try_cholesky_qr_core(a_row, bond, rows, true)
    }

    /// Unified adaptive real CholeskyQR1/2 -> sCholQR3 kernel.
    #[cfg(feature = "parallel")]
    fn try_cholesky_qr_core(&mut self, a_row: &[f64], k: usize, m: usize, row_major: bool) -> bool {
        use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
        use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
        use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
        use faer::{Accum, MatMut, MatRef};

        const U_F64: f64 = f64::EPSILON * 0.5; // 2^-53
        const ORTHO_GUARD_TOL: f64 = 0.1;

        if m < k || k == 0 || m * k < CHOL_QR_MIN_ELEMS {
            return false;
        }
        let par = faer::get_global_parallelism();
        let req = cholesky_in_place_scratch::<f64>(k, par, Default::default());
        let stack = ensure_mem_stack(&mut self.faer_scratch, req);

        #[inline]
        fn view_ref(buf: &[f64], k: usize, m: usize, row_major: bool) -> MatRef<'_, f64> {
            if row_major {
                MatRef::from_row_major_slice(buf, k, m)
            } else {
                MatRef::from_column_major_slice(buf, k, m)
            }
        }
        #[inline]
        fn view_mut(buf: &mut [f64], k: usize, m: usize, row_major: bool) -> MatMut<'_, f64> {
            if row_major {
                MatMut::from_row_major_slice_mut(buf, k, m)
            } else {
                MatMut::from_column_major_slice_mut(buf, k, m)
            }
        }

        let kk = k * k;
        let len = m * k;
        let a_slice = &a_row[..len];

        // Form G1 = M * M^T (lower triangle) once and save a copy in case we need sCholQR3.
        let l1 = scratch_slice(&mut self.chol_l1, kk);
        let a_mat = view_ref(a_slice, k, m, row_major);
        tri_matmul(
            MatMut::from_column_major_slice_mut(l1, k, k),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat,
            BlockStructure::Rectangular,
            a_mat.transpose(),
            BlockStructure::Rectangular,
            1.0,
            par,
        );
        let Some((g1_trace, g1_frob)) = gram_trace_and_frob_f64(l1, k) else {
            return false;
        };
        if g1_trace <= 0.0 {
            return false;
        }
        let g_save = scratch_slice(&mut self.chol_g_save, kk);
        g_save.copy_from_slice(l1);

        let q = scratch_slice(&mut self.q, len);
        let l2 = scratch_slice(&mut self.chol_l2, kk);
        let r_out = scratch_slice(&mut self.r, kk);

        // --- Fast path: unshifted CholeskyQR1 / CholeskyQR2 (kappa <= ~1e6) ---
        let unshifted_ok = cholesky_in_place(
            MatMut::from_column_major_slice_mut(l1, k, k),
            Default::default(),
            par,
            stack,
            Default::default(),
        )
        .is_ok();
        if unshifted_ok
            && let Some(ratio) = chol_diag_ratio_f64(l1, k)
            && ratio >= CHOL_QR_MIN_DIAG_RATIO
        {
            q.copy_from_slice(a_slice);
            solve_lower_triangular_in_place(
                MatRef::from_column_major_slice(l1, k, k),
                view_mut(q, k, m, row_major),
                par,
            );
            if ratio >= CHOL_QR_SINGLE_PASS_RATIO
                && gram_scaled_dist_to_identity_frob_f64(g_save, k, g1_trace)
                    .is_some_and(|d| d <= ORTHO_GUARD_TOL)
            {
                r_out.copy_from_slice(l1);
                self.rank = k;
                return true;
            }
            let q_mat = view_ref(q, k, m, row_major);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l2, k, k),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_mat,
                BlockStructure::Rectangular,
                q_mat.transpose(),
                BlockStructure::Rectangular,
                1.0,
                par,
            );
            if gram_dist_to_identity_frob_f64(l2, k).is_some_and(|d| d <= ORTHO_GUARD_TOL)
                && cholesky_in_place(
                    MatMut::from_column_major_slice_mut(l2, k, k),
                    Default::default(),
                    par,
                    stack,
                    Default::default(),
                )
                .is_ok()
            {
                solve_lower_triangular_in_place(
                    MatRef::from_column_major_slice(l2, k, k),
                    view_mut(q, k, m, row_major),
                    par,
                );
                tri_matmul(
                    MatMut::from_column_major_slice_mut(r_out, k, k),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    MatRef::from_column_major_slice(l1, k, k),
                    BlockStructure::TriangularLower,
                    MatRef::from_column_major_slice(l2, k, k),
                    BlockStructure::TriangularLower,
                    1.0,
                    par,
                );
                self.rank = k;
                return true;
            }
        }

        // --- Ill-conditioned path: Shifted CholeskyQR3 (1e6 < kappa <= ~1e14) ---
        // Fukaya et al. (SISC 2020) real shift: s = 11 * (m*k + k*(k+1)) * u * min(tr(G1), ||G1||_F).
        l1.copy_from_slice(g_save);
        let shift = 11.0 * ((m * k + k * (k + 1)) as f64) * U_F64 * g1_trace.min(g1_frob);
        if !shift.is_finite() || shift <= 0.0 {
            return false;
        }
        for i in 0..k {
            l1[i * k + i] += shift;
        }
        if cholesky_in_place(
            MatMut::from_column_major_slice_mut(l1, k, k),
            Default::default(),
            par,
            stack,
            Default::default(),
        )
        .is_err()
        {
            return false;
        }
        q.copy_from_slice(a_slice);
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(l1, k, k),
            view_mut(q, k, m, row_major),
            par,
        );

        // Pass 2 (unshifted): G2 = Q1 * Q1^T.
        {
            let q_mat = view_ref(q, k, m, row_major);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l2, k, k),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_mat,
                BlockStructure::Rectangular,
                q_mat.transpose(),
                BlockStructure::Rectangular,
                1.0,
                par,
            );
        }
        let Some((g2_trace, _)) = gram_trace_and_frob_f64(l2, k) else {
            return false;
        };
        if g2_trace > 1.1 * k as f64 {
            return false;
        }
        if cholesky_in_place(
            MatMut::from_column_major_slice_mut(l2, k, k),
            Default::default(),
            par,
            stack,
            Default::default(),
        )
        .is_err()
            || chol_diag_ratio_f64(l2, k).is_none_or(|r2| r2 < 1e-8)
        {
            return false;
        }
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(l2, k, k),
            view_mut(q, k, m, row_major),
            par,
        );

        // Pass 3 (unshifted): G3 = Q2 * Q2^T. Guard ||G3 - I||_F <= 0.1.
        let l3 = scratch_slice(&mut self.chol_l3, kk);
        {
            let q_mat = view_ref(q, k, m, row_major);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l3, k, k),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_mat,
                BlockStructure::Rectangular,
                q_mat.transpose(),
                BlockStructure::Rectangular,
                1.0,
                par,
            );
        }
        if gram_dist_to_identity_frob_f64(l3, k).is_none_or(|d| d > ORTHO_GUARD_TOL) {
            return false;
        }
        if cholesky_in_place(
            MatMut::from_column_major_slice_mut(l3, k, k),
            Default::default(),
            par,
            stack,
            Default::default(),
        )
        .is_err()
        {
            return false;
        }
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(l3, k, k),
            view_mut(q, k, m, row_major),
            par,
        );

        // R = L1 * L2 * L3 (reuse g_save as temporary L1 * L2 buffer).
        tri_matmul(
            MatMut::from_column_major_slice_mut(g_save, k, k),
            BlockStructure::TriangularLower,
            Accum::Replace,
            MatRef::from_column_major_slice(l1, k, k),
            BlockStructure::TriangularLower,
            MatRef::from_column_major_slice(l2, k, k),
            BlockStructure::TriangularLower,
            1.0,
            par,
        );
        tri_matmul(
            MatMut::from_column_major_slice_mut(r_out, k, k),
            BlockStructure::TriangularLower,
            Accum::Replace,
            MatRef::from_column_major_slice(g_save, k, k),
            BlockStructure::TriangularLower,
            MatRef::from_column_major_slice(l3, k, k),
            BlockStructure::TriangularLower,
            1.0,
            par,
        );

        self.rank = k;
        true
    }

    fn factorize_gram_schmidt(&mut self, a: &[f64], rows: usize, cols: usize) {
        let rank_cap = rows.min(cols);
        let q = scratch_slice(&mut self.q, rows * rank_cap);
        let r = scratch_slice(&mut self.r, rank_cap * cols);
        let v = scratch_slice(&mut self.v, rows);
        r.fill(0.0);
        let mut rank = 0usize;

        for j in 0..cols {
            v.copy_from_slice(&a[j * rows..j * rows + rows]);
            let col_norm = l2_norm_f64(v);
            let mut prev = col_norm;
            let mut residual = col_norm;
            for _ in 0..QR_MAX_PASSES {
                for i in 0..rank {
                    let basis = &q[i * rows..i * rows + rows];
                    let dot: f64 = basis.iter().zip(v.iter()).map(|(&b, &x)| b * x).sum();
                    for (&b, x) in basis.iter().zip(v.iter_mut()) {
                        *x -= dot * b;
                    }
                    r[i * cols + j] += dot;
                }
                residual = l2_norm_f64(v);
                if residual > QR_PASS_RETAIN * prev {
                    break;
                }
                prev = residual;
            }
            if rank < rank_cap && residual > QR_RANK_REL_TOL * col_norm {
                let inv = 1.0 / residual;
                for (out, &x) in q[rank * rows..rank * rows + rows].iter_mut().zip(v.iter()) {
                    *out = x * inv;
                }
                r[rank * cols + j] = residual;
                rank += 1;
            }
        }
        if rank == 0 {
            q[..rows].fill(0.0);
            q[0] = 1.0;
            rank = 1;
        }
        self.rank = rank;
    }
}

/// Real thin SVD result: `A = U * diag(S) * VT` (`u` col-major `m x k`, `vt` row-major `k x n`).
#[derive(Default)]
pub(super) struct RealSvdResult {
    pub(super) u: Vec<f64>,
    pub(super) u_rows: usize,
    pub(super) s: Vec<f64>,
    pub(super) vt: Vec<f64>,
    pub(super) vt_cols: usize,
}

#[derive(Default)]
pub(super) struct RealSvdWorkspace {
    pub(super) result: RealSvdResult,
    #[cfg(feature = "parallel")]
    probe_x: Vec<f64>,
    #[cfg(feature = "parallel")]
    probe_r: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_hh: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_diag: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_offdiag: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_eigvals: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_u: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_iso: Vec<f64>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
    jacobi_work: Vec<f64>,
    jacobi_v: Vec<f64>,
    jacobi_s: Vec<f64>,
    jacobi_u: Vec<f64>,
    jacobi_order: Vec<usize>,
}

pub(super) fn svd_real_into(ws: &mut RealSvdWorkspace, a: &[f64], m: usize, n: usize) {
    #[cfg(feature = "parallel")]
    if m * n >= 256 {
        if faer_svd_real(ws, a, m, n, true) {
            return;
        }
        if faer_svd_real(ws, a, m, n, false) {
            return;
        }
    }
    svd_real_jacobi_into(ws, a, m, n);
}

#[cfg(feature = "parallel")]
fn faer_svd_real(
    ws: &mut RealSvdWorkspace,
    a: &[f64],
    m: usize,
    n: usize,
    divide_and_conquer: bool,
) -> bool {
    use faer::diag::DiagMut;
    use faer::linalg::svd::{self as faer_svd, ComputeSvdVectors, SvdParams};
    use faer::{Auto, MatMut, MatRef};

    let k = m.min(n);
    let par = faer::get_global_parallelism();
    let mut params = <SvdParams as Auto<f64>>::auto();
    if !divide_and_conquer {
        params.recursion_threshold = usize::MAX;
    }
    let req = faer_svd::svd_scratch::<f64>(
        m,
        n,
        ComputeSvdVectors::Thin,
        ComputeSvdVectors::Thin,
        par,
        params.into(),
    );
    let stack = ensure_mem_stack(&mut ws.faer_scratch, req);

    ws.result.u_rows = m;
    ws.result.vt_cols = n;
    ws.result.s.resize(k, 0.0);
    ws.result.u.resize(m * k, 0.0);
    ws.result.vt.resize(k * n, 0.0);

    // faer writes column-major V (n x k); element (j, i) at i * n + j is already row-major V^T.
    let ok = faer_svd::svd(
        MatRef::from_column_major_slice(a, m, n),
        DiagMut::from_slice_mut(&mut ws.result.s[..k]),
        Some(MatMut::from_column_major_slice_mut(
            &mut ws.result.u[..m * k],
            m,
            k,
        )),
        Some(MatMut::from_column_major_slice_mut(
            &mut ws.result.vt[..k * n],
            n,
            k,
        )),
        par,
        stack,
        params.into(),
    )
    .is_ok();

    if !ok
        || !ws.result.s.iter().all(|x| x.is_finite())
        || !ws.result.u.iter().all(|x| x.is_finite())
        || !ws.result.vt.iter().all(|x| x.is_finite())
    {
        return false;
    }

    real_probe_residual(&mut ws.probe_x, &mut ws.probe_r, a, &ws.result) <= SVD_PROBE_TOL
}

#[cfg(feature = "parallel")]
fn real_probe_residual(
    probe_x: &mut Vec<f64>,
    residual: &mut Vec<f64>,
    a: &[f64],
    r: &RealSvdResult,
) -> f64 {
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    let (m, n) = (r.u_rows, r.vt_cols);
    if m == 0 || n == 0 {
        return 0.0;
    }
    if probe_x.len() < n {
        let start = probe_x.len();
        probe_x.extend((start..n).map(|j| (j as f64 * GOLDEN_ANGLE).cos()));
    }
    let x = &probe_x[..n];
    residual.clear();
    residual.resize(m, 0.0);
    let mut a_norm_sqr = 0.0;
    let mut x_norm_sqr = 0.0;
    for (col, &xj) in a.chunks_exact(m).zip(x) {
        x_norm_sqr += xj * xj;
        for (out, &aij) in residual.iter_mut().zip(col) {
            *out += aij * xj;
            a_norm_sqr += aij * aij;
        }
    }
    for (g, &sg) in r.s.iter().enumerate() {
        let row = &r.vt[g * n..(g + 1) * n];
        let y: f64 = row.iter().zip(x).map(|(&v, &xv)| v * xv).sum::<f64>() * sg;
        for (out, &ug) in residual.iter_mut().zip(&r.u[g * m..(g + 1) * m]) {
            *out -= ug * y;
        }
    }
    let scale = (a_norm_sqr * x_norm_sqr).sqrt();
    if scale > 0.0 {
        l2_norm_f64(residual) / scale
    } else {
        0.0
    }
}

/// Compute row-major `out = R * rhs` for column-major lower triangular `l_col_major = R^T`
/// (`k` by `k`) and row-major `rhs` (`k` by `width`).
#[cfg(feature = "parallel")]
pub(super) fn absorb_upper_right_f64(
    out: &mut [f64],
    l_col_major: &[f64],
    rhs: &[f64],
    k: usize,
    width: usize,
) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let par = faer::get_global_parallelism();
    tri_matmul(
        MatMut::from_column_major_slice_mut(out, width, k),
        BlockStructure::Rectangular,
        Accum::Replace,
        MatRef::from_column_major_slice(rhs, width, k),
        BlockStructure::Rectangular,
        MatRef::from_column_major_slice(l_col_major, k, k),
        BlockStructure::TriangularLower,
        1.0,
        par,
    );
}

/// Compute row-major `out = lhs * L` for row-major `lhs` (`rows_left` by `k`) and
/// column-major lower triangular `l_col_major` (`k` by `k`).
#[cfg(feature = "parallel")]
pub(super) fn absorb_lower_left_f64(
    out: &mut [f64],
    lhs: &[f64],
    l_col_major: &[f64],
    rows_left: usize,
    k: usize,
) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let par = faer::get_global_parallelism();
    tri_matmul(
        MatMut::from_column_major_slice_mut(out, k, rows_left),
        BlockStructure::Rectangular,
        Accum::Replace,
        MatRef::from_column_major_slice(l_col_major, k, k).transpose(),
        BlockStructure::TriangularUpper,
        MatRef::from_column_major_slice(lhs, k, rows_left),
        BlockStructure::Rectangular,
        1.0,
        par,
    );
}

/// Shifted Cholesky full-rank certificate for an unsaturated real two-site MPO cut
/// (`min(m, n) <= max_bond_dim`).
#[cfg(feature = "parallel")]
pub(super) fn try_full_rank_no_svd_real(
    ws: &mut RealSvdWorkspace,
    a: &[f64],
    (m, n, bond_mid): (usize, usize, usize),
    svd_epsilon: f64,
    max_bond_dim: usize,
    sites: (&mut Vec<f64>, &mut Vec<f64>),
) -> Option<(usize, WeightSide)> {
    use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let dim = m.min(n);
    if m * n < GRAM_SVD_MIN_ELEMS || dim < 2 || dim > max_bond_dim || 16 * bond_mid < dim {
        return None;
    }

    let par = faer::get_global_parallelism();
    let req = cholesky_in_place_scratch::<f64>(dim, par, Default::default());
    let stack = ensure_mem_stack(&mut ws.faer_scratch, req);

    let gram = scratch_slice(&mut ws.gram, dim * dim);
    let a_mat = MatRef::from_column_major_slice(a, m, n);
    let left_smaller = m <= n;
    if left_smaller {
        tri_matmul(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat,
            BlockStructure::Rectangular,
            a_mat.transpose(),
            BlockStructure::Rectangular,
            1.0,
            par,
        );
    } else {
        tri_matmul(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat.transpose(),
            BlockStructure::Rectangular,
            a_mat,
            BlockStructure::Rectangular,
            1.0,
            par,
        );
    }

    let mut trace = 0.0f64;
    for i in 0..dim {
        let d = gram[i * dim + i];
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        trace += d;
    }
    if trace <= 0.0 {
        return None;
    }
    let shift_rel = svd_epsilon.max(FULL_RANK_SHIFT_FLOOR);
    let delta = shift_rel * shift_rel * trace;
    for i in 0..dim {
        gram[i * dim + i] -= delta;
    }

    if cholesky_in_place(
        MatMut::from_column_major_slice_mut(gram, dim, dim),
        Default::default(),
        par,
        stack,
        Default::default(),
    )
    .is_err()
    {
        return None;
    }

    let (left_data, right_data) = sites;
    if left_smaller {
        left_data.resize(m * m, 0.0);
        left_data.fill(0.0);
        for i in 0..m {
            left_data[i * m + i] = 1.0;
        }
        right_data.resize(m * n, 0.0);
        for c in 0..n {
            let col = &a[c * m..(c + 1) * m];
            for (r, &val) in col.iter().enumerate() {
                right_data[r * n + c] = val;
            }
        }
        Some((m, WeightSide::Right))
    } else {
        left_data.resize(m * n, 0.0);
        for c in 0..n {
            let col = &a[c * m..(c + 1) * m];
            for (r, &val) in col.iter().enumerate() {
                left_data[r * n + c] = val;
            }
        }
        right_data.resize(n * n, 0.0);
        right_data.fill(0.0);
        for i in 0..n {
            right_data[i * n + i] = 1.0;
        }
        Some((n, WeightSide::Left))
    }
}

/// One-sided real symmetric Gram EVD for a truncating two-site MPO cut
/// (`min(m, n) > max_bond_dim`).
#[cfg(feature = "parallel")]
pub(super) fn try_gram_evd_factor_real(
    ws: &mut RealSvdWorkspace,
    a: &[f64],
    (m, n, bond_mid): (usize, usize, usize),
    weight: WeightSide,
    svd_epsilon: f64,
    max_bond_dim: usize,
) -> Option<(usize, WeightSide)> {
    use faer::diag::{DiagMut, DiagRef};
    use faer::dyn_stack::StackReq;
    use faer::linalg::evd::{
        ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd_scratch, tridiag,
        tridiagonal_self_adjoint_evd,
    };
    use faer::linalg::householder::{
        apply_block_householder_sequence_on_the_left_in_place_scratch,
        apply_block_householder_sequence_on_the_left_in_place_with_conj,
    };
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::linalg::qr::no_pivoting::factor::recommended_block_size;
    use faer::{Accum, Auto, Conj, MatMut, MatRef};

    let dim = m.min(n);
    if m * n < GRAM_SVD_MIN_ELEMS
        || dim <= max_bond_dim
        || max_bond_dim == 0
        || 16 * bond_mid <= max_bond_dim
    {
        return None;
    }
    let actual_weight = if m < n {
        WeightSide::Right
    } else if n < m {
        WeightSide::Left
    } else {
        weight
    };
    let k_cap = max_bond_dim;

    let par = faer::get_global_parallelism();
    let bs = recommended_block_size::<f64>(dim, dim);
    let real_params = <SelfAdjointEvdParams as Auto<f64>>::auto();

    let req = StackReq::any_of(&[
        tridiag::tridiag_in_place_scratch::<f64>(dim, par, real_params.tridiag.into()),
        self_adjoint_evd_scratch::<f64>(dim, ComputeEigenvectors::Yes, par, real_params.into()),
        apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(dim - 1, bs, k_cap),
    ]);
    let stack = ensure_mem_stack(&mut ws.faer_scratch, req);

    let gram = scratch_slice(&mut ws.gram, dim * dim);
    let a_mat = MatRef::from_column_major_slice(a, m, n);
    match actual_weight {
        WeightSide::Right => tri_matmul(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat,
            BlockStructure::Rectangular,
            a_mat.transpose(),
            BlockStructure::Rectangular,
            1.0,
            par,
        ),
        WeightSide::Left => tri_matmul(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat.transpose(),
            BlockStructure::Rectangular,
            a_mat,
            BlockStructure::Rectangular,
            1.0,
            par,
        ),
    }

    let hh = scratch_slice(&mut ws.gram_hh, bs * (dim - 1));
    tridiag::tridiag_in_place(
        MatMut::from_column_major_slice_mut(gram, dim, dim),
        MatMut::from_column_major_slice_mut(hh, bs, dim - 1),
        par,
        stack,
        real_params.tridiag.into(),
    );

    let gram_diag = scratch_slice(&mut ws.gram_diag, dim);
    let gram_offdiag = scratch_slice(&mut ws.gram_offdiag, dim - 1);
    for i in 0..dim {
        gram_diag[i] = gram[i * dim + i];
        if i + 1 < dim {
            gram_offdiag[i] = gram[i * dim + (i + 1)];
        }
    }

    let eigvals = scratch_slice(&mut ws.gram_eigvals, dim);
    let u_real = scratch_slice(&mut ws.gram_u, dim * dim);
    if tridiagonal_self_adjoint_evd(
        DiagRef::from_slice(gram_diag),
        DiagRef::from_slice(gram_offdiag),
        DiagMut::from_slice_mut(eigvals),
        Some(MatMut::from_column_major_slice_mut(u_real, dim, dim)),
        par,
        stack,
        real_params.into(),
    )
    .is_err()
    {
        return None;
    }

    if !eigvals.iter().all(|x| x.is_finite()) {
        return None;
    }
    let lam_max = eigvals[dim - 1];
    if lam_max <= 0.0 {
        return None;
    }

    ws.result.s.resize(dim, 0.0);
    for (i, dst) in ws.result.s[..dim].iter_mut().enumerate() {
        *dst = eigvals[dim - 1 - i].max(0.0).sqrt();
    }
    let chi_new = truncated_svd_rank(&ws.result.s, svd_epsilon, max_bond_dim);
    if chi_new < k_cap && svd_epsilon < GRAM_EPS_THRESHOLD_FLOOR {
        return None;
    }
    let lam_cut = eigvals[dim - chi_new];
    let min_ratio = GRAM_EIG_RATIO_FLOOR.max((svd_epsilon * 2.0).powi(2));
    if lam_cut < min_ratio * lam_max {
        return None;
    }

    if tridiag_probe_residual(
        &mut ws.probe_x,
        &mut ws.probe_r,
        gram_diag,
        gram_offdiag,
        eigvals,
        u_real,
    ) > SVD_PROBE_TOL
    {
        return None;
    }

    let iso = scratch_slice(&mut ws.gram_iso, dim * chi_new);
    for col in 0..chi_new {
        let src_col = dim - 1 - col;
        iso[col * dim..(col + 1) * dim]
            .copy_from_slice(&u_real[src_col * dim..(src_col + 1) * dim]);
    }

    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        MatRef::from_column_major_slice(gram, dim, dim).submatrix(1, 0, dim - 1, dim - 1),
        MatRef::from_column_major_slice(hh, bs, dim - 1),
        Conj::No,
        MatMut::from_column_major_slice_mut(iso, dim, chi_new).subrows_mut(1, dim - 1),
        par,
        stack,
    );

    if !iso.iter().all(|x| x.is_finite()) {
        return None;
    }
    Some((chi_new, actual_weight))
}

/// Write both MPO sites directly from [`try_gram_evd_factor_real`]'s kept isometry
/// `ws.gram_iso` and the two-site matrix `a` (`m` by `n`, column-major).
#[cfg(feature = "parallel")]
pub(super) fn write_gram_evd_sites_real(
    ws: &RealSvdWorkspace,
    a: &[f64],
    m: usize,
    n: usize,
    chi_new: usize,
    weight: WeightSide,
    sites: (&mut Vec<f64>, &mut Vec<f64>),
) {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef};

    let (left_data, right_data) = sites;
    let bl = m / 4;
    let par = faer::get_global_parallelism();
    let a_mat = MatRef::from_column_major_slice(a, m, n);
    match weight {
        WeightSide::Right => {
            let iso = &ws.gram_iso[..m * chi_new];
            super::fill_isometry_left(left_data, iso, m, bl, chi_new);
            right_data.resize(chi_new * n, 0.0);
            // Row-major right = U^T * A <=> column-major right^T = A^T * U.
            let u_mat = MatRef::from_column_major_slice(iso, m, chi_new);
            matmul(
                MatMut::from_column_major_slice_mut(&mut right_data[..chi_new * n], n, chi_new),
                Accum::Replace,
                a_mat.transpose(),
                u_mat,
                1.0,
                par,
            );
        }
        WeightSide::Left => {
            let iso = &ws.gram_iso[..n * chi_new];
            right_data.resize(chi_new * n, 0.0);
            right_data.copy_from_slice(iso);
            left_data.resize(m * chi_new, 0.0);
            // Row-major left = A * V <=> column-major left^T = V^T * A^T.
            let v_mat = MatRef::from_column_major_slice(iso, n, chi_new);
            matmul(
                MatMut::from_column_major_slice_mut(&mut left_data[..m * chi_new], chi_new, m),
                Accum::Replace,
                v_mat.transpose(),
                a_mat.transpose(),
                1.0,
                par,
            );
        }
    }
}

/// Real one-sided Jacobi thin SVD fallback (for small matrices and `--no-default-features`).
fn svd_real_jacobi_into(ws: &mut RealSvdWorkspace, a: &[f64], m: usize, n: usize) {
    let transposed = m < n;
    let (work_m, work_n) = if transposed { (n, m) } else { (m, n) };

    let work = scratch_slice(&mut ws.jacobi_work, work_m * work_n);
    if transposed {
        for c in 0..n {
            for r in 0..m {
                work[r * n + c] = a[c * m + r];
            }
        }
    } else {
        work.copy_from_slice(&a[..m * n]);
    }

    let v = scratch_slice(&mut ws.jacobi_v, work_n * work_n);
    v.fill(0.0);
    for i in 0..work_n {
        v[i * work_n + i] = 1.0;
    }

    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut converged = true;
        for p in 0..work_n {
            for q in (p + 1)..work_n {
                let mut app = 0.0;
                let mut aqq = 0.0;
                let mut apq = 0.0;
                let p_off = p * work_m;
                let q_off = q * work_m;
                for r in 0..work_m {
                    let wp = work[p_off + r];
                    let wq = work[q_off + r];
                    app += wp * wp;
                    aqq += wq * wq;
                    apq += wp * wq;
                }
                if apq.abs() <= JACOBI_REL_TOL * (app * aqq).sqrt() {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..work_m {
                    let wp = work[p_off + r];
                    let wq = work[q_off + r];
                    work[p_off + r] = c * wp - s * wq;
                    work[q_off + r] = s * wp + c * wq;
                }
                let vp_off = p * work_n;
                let vq_off = q * work_n;
                for r in 0..work_n {
                    let vp = v[vp_off + r];
                    let vq = v[vq_off + r];
                    v[vp_off + r] = c * vp - s * vq;
                    v[vq_off + r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    ws.jacobi_s.clear();
    let ju = scratch_slice(&mut ws.jacobi_u, work_m * work_n);
    for col in 0..work_n {
        let col_slice = &work[col * work_m..(col + 1) * work_m];
        let sigma = l2_norm_f64(col_slice);
        ws.jacobi_s.push(sigma);
        let dst = &mut ju[col * work_m..(col + 1) * work_m];
        if sigma > NORM_CLAMP_MIN {
            let inv = 1.0 / sigma;
            for (d, &x) in dst.iter_mut().zip(col_slice) {
                *d = x * inv;
            }
        } else {
            dst.fill(0.0);
        }
    }

    ws.jacobi_order.clear();
    ws.jacobi_order.extend(0..work_n);
    ws.jacobi_order.sort_by(|&a, &b| {
        ws.jacobi_s[b]
            .partial_cmp(&ws.jacobi_s[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let k = work_n;
    ws.result.u_rows = m;
    ws.result.vt_cols = n;
    ws.result.s.clear();
    ws.result.u.resize(m * k, 0.0);
    ws.result.vt.resize(k * n, 0.0);

    for (new_idx, &old_idx) in ws.jacobi_order.iter().enumerate() {
        ws.result.s.push(ws.jacobi_s[old_idx]);
        if transposed {
            // A^T = U_w S V_w^T => A = V_w S U_w^T.
            ws.result.u[new_idx * m..(new_idx + 1) * m]
                .copy_from_slice(&v[old_idx * work_n..(old_idx + 1) * work_n]);
            ws.result.vt[new_idx * n..(new_idx + 1) * n]
                .copy_from_slice(&ju[old_idx * work_m..(old_idx + 1) * work_m]);
        } else {
            ws.result.u[new_idx * m..(new_idx + 1) * m]
                .copy_from_slice(&ju[old_idx * work_m..(old_idx + 1) * work_m]);
            ws.result.vt[new_idx * n..(new_idx + 1) * n]
                .copy_from_slice(&v[old_idx * work_n..(old_idx + 1) * work_n]);
        }
    }
}
