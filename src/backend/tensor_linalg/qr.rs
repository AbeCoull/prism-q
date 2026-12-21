//! Thin QR factorization (CholeskyQR2, blocked Householder QR, and modified Gram-Schmidt)
//! and triangular factor absorption, generic over `Complex64` and `f64`.

#[cfg(feature = "parallel")]
use super::{
    CHOL_QR_MIN_DIAG_RATIO, CHOL_QR_MIN_ELEMS, CHOL_QR_SINGLE_PASS_RATIO, ensure_mem_stack,
};
use super::{QR_MAX_PASSES, QR_PASS_RETAIN, QR_RANK_REL_TOL, TensorScalar, l2_norm, scratch_slice};
#[cfg(feature = "parallel")]
use crate::backend::gemm::faer_par;

/// Thin QR factorization: after [`ThinQr::factorize`], `q` holds `rank`
/// orthonormal columns of length `rows` in column-major order, `r` is `rank`
/// by `cols` in row-major order, and `q * r` reproduces the input. The
/// buffers are grow-only scratch held across steps.
pub(crate) struct ThinQr<T: TensorScalar> {
    pub(crate) q: Vec<T>,
    pub(crate) r: Vec<T>,
    v: Vec<T>,
    #[cfg(feature = "parallel")]
    qr_work: Vec<T>,
    #[cfg(feature = "parallel")]
    q_coeff: Vec<T>,
    #[cfg(feature = "parallel")]
    chol_l1: Vec<T>,
    #[cfg(feature = "parallel")]
    chol_l2: Vec<T>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
    pub(crate) rank: usize,
    /// Squared weight the last [`ThinQr::factorize`] left with dropped columns,
    /// relative to the whole input. Test-only.
    #[cfg(test)]
    pub(crate) discarded: f64,
}

impl<T: TensorScalar> Default for ThinQr<T> {
    fn default() -> Self {
        Self {
            q: Vec::new(),
            r: Vec::new(),
            v: Vec::new(),
            #[cfg(feature = "parallel")]
            qr_work: Vec::new(),
            #[cfg(feature = "parallel")]
            q_coeff: Vec::new(),
            #[cfg(feature = "parallel")]
            chol_l1: Vec::new(),
            #[cfg(feature = "parallel")]
            chol_l2: Vec::new(),
            #[cfg(feature = "parallel")]
            faer_scratch: None,
            rank: 0,
            #[cfg(test)]
            discarded: 0.0,
        }
    }
}

#[cfg(feature = "parallel")]
fn chol_diag_ratio<T: TensorScalar>(l_col_major: &[T], n: usize) -> Option<f64> {
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0f64;
    for i in 0..n {
        let d = l_col_major[i * n + i].real();
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    (max_d > 0.0).then_some(min_d / max_d)
}

/// Diagonal trace of a Hermitian/symmetric lower-triangular column-major Gram matrix `g` (`n x n`).
#[cfg(feature = "parallel")]
fn gram_trace<T: TensorScalar>(g_col_major: &[T], n: usize) -> Option<f64> {
    let mut trace = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j].real();
        if !d.is_finite() || d < 0.0 {
            return None;
        }
        trace += d;
    }
    trace.is_finite().then_some(trace)
}

/// Scale-safe trace and Frobenius norm of a Hermitian/symmetric lower-triangular
/// column-major Gram matrix `g`. Scales by `1 / max(diag(g))` before squaring so
/// `||A||` down to `~1e-153` and up to `~1e+153` never underflow/overflow `||G||_F`.
#[cfg(feature = "parallel")]
fn gram_trace_and_frob_scaled<T: TensorScalar>(g_col_major: &[T], n: usize) -> Option<(f64, f64)> {
    let mut trace = 0.0f64;
    let mut max_d = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j].real();
        if !d.is_finite() || d < 0.0 {
            return None;
        }
        trace += d;
        max_d = max_d.max(d);
    }
    if !trace.is_finite() || max_d <= 0.0 {
        return None;
    }
    let inv_max = 1.0 / max_d;
    if !inv_max.is_finite() {
        return None;
    }
    let inv_max_t = T::from_real(inv_max);
    let mut frob_scaled_sq = 0.0f64;
    for j in 0..n {
        let d_scaled = g_col_major[j * n + j].real() * inv_max;
        frob_scaled_sq += d_scaled * d_scaled;
        for i in (j + 1)..n {
            let v = (g_col_major[j * n + i] * inv_max_t).norm_sqr();
            frob_scaled_sq += 2.0 * v;
        }
    }
    let frob = frob_scaled_sq.sqrt() * max_d;
    frob.is_finite().then_some((trace, frob))
}

/// Checks `||G - I||_F^2 <= tol_sq` for a Hermitian/symmetric lower-triangular
/// column-major Gram matrix `g`, checking diagonals first (`O(k)`) and aborting
/// early per column (also rejecting `NaN`/`Inf` in the single comparison).
#[cfg(feature = "parallel")]
fn gram_within_identity_tol<T: TensorScalar>(g_col_major: &[T], n: usize, tol_sq: f64) -> bool {
    let mut dist_sq = 0.0f64;
    for j in 0..n {
        let diff = g_col_major[j * n + j].real() - 1.0;
        dist_sq += diff * diff;
    }
    if !dist_sq.is_finite() || dist_sq > tol_sq {
        return false;
    }
    for j in 0..n {
        let col_start = j * n;
        for i in (j + 1)..n {
            dist_sq += 2.0 * g_col_major[col_start + i].norm_sqr();
        }
        if !dist_sq.is_finite() || dist_sq > tol_sq {
            return false;
        }
    }
    true
}

/// Scale-safe check `||G / (tr(G)/n) - I||_F^2 <= tol_sq` for a Hermitian/symmetric
/// lower-triangular Gram matrix `g`, certifying `kappa_2(A) <= sqrt((1+tol)/(1-tol))`
/// (Yamamoto et al., ETNA 2015) before admitting the 1-pass CholeskyQR shortcut.
#[cfg(feature = "parallel")]
fn gram_scaled_within_identity_tol<T: TensorScalar>(
    g_col_major: &[T],
    n: usize,
    tol_sq: f64,
) -> bool {
    if n == 0 {
        return false;
    }
    let Some(trace) = gram_trace(g_col_major, n) else {
        return false;
    };
    if trace <= 0.0 {
        return false;
    }
    let inv_scale = n as f64 / trace;
    if !inv_scale.is_finite() {
        return false;
    }
    let inv_scale_t = T::from_real(inv_scale);
    let mut dist_sq = 0.0f64;
    for j in 0..n {
        let diff = g_col_major[j * n + j].real() * inv_scale - 1.0;
        dist_sq += diff * diff;
    }
    if !dist_sq.is_finite() || dist_sq > tol_sq {
        return false;
    }
    for j in 0..n {
        let col_start = j * n;
        for i in (j + 1)..n {
            dist_sq += 2.0 * (g_col_major[col_start + i] * inv_scale_t).norm_sqr();
        }
        if !dist_sq.is_finite() || dist_sq > tol_sq {
            return false;
        }
    }
    true
}

impl<T: TensorScalar> ThinQr<T> {
    /// Factorize a column-major `rows` by `cols` matrix by blocked Householder QR
    /// above `T::QR_FAER_MIN_ELEMS` (when `parallel` is enabled) or modified Gram-Schmidt.
    pub(crate) fn factorize(&mut self, a: &[T], rows: usize, cols: usize) {
        #[cfg(feature = "parallel")]
        if rows * cols >= T::QR_FAER_MIN_ELEMS {
            let work = rows * cols * rows.min(cols);
            let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
            self.factorize_faer_par(a, rows, cols, par);
            return;
        }
        self.factorize_gram_schmidt(a, rows, cols)
    }

    /// Factorize via thin QR on the calling thread (`Par::Seq`).
    pub(crate) fn factorize_seq(&mut self, a: &[T], rows: usize, cols: usize) {
        #[cfg(feature = "parallel")]
        if rows * cols >= 4096 {
            self.factorize_faer_par(a, rows, cols, faer::Par::Seq);
            return;
        }
        self.factorize_gram_schmidt(a, rows, cols)
    }

    #[cfg(feature = "parallel")]
    fn factorize_faer_par(&mut self, a: &[T], rows: usize, cols: usize, par: faer::Par) {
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
        let block_size = recommended_block_size::<T>(rows, cols);

        let qr_work = scratch_slice(&mut self.qr_work, rows * cols);
        qr_work.copy_from_slice(&a[..rows * cols]);
        let q_coeff = scratch_slice(&mut self.q_coeff, block_size * k);
        q_coeff.fill(T::ZERO);

        let req = StackReq::any_of(&[
            qr_in_place_scratch::<T>(rows, cols, block_size, par, Default::default()),
            apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(rows, block_size, k),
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
        r.fill(T::ZERO);
        for (j, col) in qr_work[..rows * cols].chunks_exact(rows).enumerate() {
            for (i, &val) in col.iter().take(k.min(j + 1)).enumerate() {
                r[i * cols + j] = val;
            }
        }

        let q = scratch_slice(&mut self.q, rows * k);
        q.fill(T::ZERO);
        for i in 0..k {
            q[i * rows + i] = T::ONE;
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
        #[cfg(test)]
        {
            self.discarded = 0.0;
        }
    }

    /// Direct row-major adaptive CholeskyQR2 -> Shifted CholeskyQR3 (Fukaya et al.,
    /// SISC 2020) for a rightward gauge move on `a_row` (`rows` by `cols` row-major,
    /// `rows >= cols`). On `true`, `self.q[..rows * cols]` holds row-major `Q`
    /// (`Q^H Q = I` to `<= 1e-14`), `self.r[..cols * cols]` holds the column-major
    /// lower triangle `L = R^T`, and `self.rank == cols`. Returns `false` when
    /// numerically rank-deficient (`kappa(A) > ~1e14`) so Householder QR takes over.
    #[cfg(feature = "parallel")]
    pub(crate) fn try_cholesky_qr_right(&mut self, a_row: &[T], rows: usize, cols: usize) -> bool {
        let work = rows * cols * cols;
        let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
        self.try_cholesky_qr_core_par(a_row, cols, rows, false, par)
    }

    /// Sequential (`Par::Seq`) variant of [`Self::try_cholesky_qr_right`], safe inside an
    /// outer Rayon loop without nested parallelism.
    #[cfg(feature = "parallel")]
    pub(crate) fn try_cholesky_qr_right_seq(
        &mut self,
        a_row: &[T],
        rows: usize,
        cols: usize,
    ) -> bool {
        self.try_cholesky_qr_core_par(a_row, cols, rows, false, faer::Par::Seq)
    }

    /// Direct row-major adaptive CholeskyQR2 -> Shifted CholeskyQR3 for a leftward
    /// gauge move on `a_row` (`bond` by `rows` row-major, `rows >= bond`). On `true`,
    /// `self.q[..bond * rows]` holds row-major `Q` (`Q Q^H = I` to `<= 1e-14`),
    /// `self.r[..bond * bond]` holds the column-major lower triangle `L` with
    /// `L Q = A`, and `self.rank == bond`.
    #[cfg(feature = "parallel")]
    pub(crate) fn try_cholesky_qr_left(&mut self, a_row: &[T], bond: usize, rows: usize) -> bool {
        let work = rows * bond * bond;
        let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
        self.try_cholesky_qr_core_par(a_row, bond, rows, true, par)
    }

    /// Unified adaptive CholeskyQR1/2 -> sCholQR3 kernel, generic over `Complex64` and `f64`.
    ///
    /// Views `a_row` as a `k` by `m` matrix `M` (`m >= k`):
    ///
    /// - `row_major = false` (rightward move): `M = A^T` (`cols x rows` col-major),
    ///   so `G = M M^H = (A^H A)^* = L L^H` and `Q^T = L^{-1} A^T`.
    /// - `row_major = true` (leftward move): `M = A` (`bond x rows` row-major),
    ///   so `G = M M^H = A A^H = L L^H` and `Q = L^{-1} A`.
    ///
    /// In both layouts, `M = L_1 L_2 (L_3) Q_final`, so `self.r` is always the
    /// column-major lower-triangular product `L_1 * L_2 (* L_3)`.
    #[cfg(feature = "parallel")]
    fn try_cholesky_qr_core_par(
        &mut self,
        a_row: &[T],
        k: usize,
        m: usize,
        row_major: bool,
        par: faer::Par,
    ) -> bool {
        use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
        use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
        use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
        use faer::{Accum, MatMut, MatRef};

        const U_F64: f64 = f64::EPSILON * 0.5; // 2^-53
        const ORTHO_GUARD_TOL: f64 = 0.1;
        const ORTHO_GUARD_TOL_SQ: f64 = ORTHO_GUARD_TOL * ORTHO_GUARD_TOL;

        if m < k || k == 0 || m * k < CHOL_QR_MIN_ELEMS {
            return false;
        }
        let req = cholesky_in_place_scratch::<T>(k, par, Default::default());

        #[inline]
        fn view_ref<T>(buf: &[T], k: usize, m: usize, row_major: bool) -> MatRef<'_, T> {
            if row_major {
                MatRef::from_row_major_slice(buf, k, m)
            } else {
                MatRef::from_column_major_slice(buf, k, m)
            }
        }
        #[inline]
        fn view_mut<T>(buf: &mut [T], k: usize, m: usize, row_major: bool) -> MatMut<'_, T> {
            if row_major {
                MatMut::from_row_major_slice_mut(buf, k, m)
            } else {
                MatMut::from_column_major_slice_mut(buf, k, m)
            }
        }

        let kk = k * k;
        let len = m * k;
        let a_slice = &a_row[..len];

        // Outcome of the core factorization before optional zero-copy `self.r <-> self.chol_l1` swap.
        enum Done {
            Failed,
            ResultInR,
            ResultInL1,
        }

        let done = {
            let stack = ensure_mem_stack(&mut self.faer_scratch, req);

            // Form G1 = M * M^H (lower triangle) into `self.r` (unused until return) and copy to `l1`,
            // avoiding any extra scratch buffer beyond `chol_l1` and `chol_l2`.
            let r_out = scratch_slice(&mut self.r, kk);
            let a_mat = view_ref(a_slice, k, m, row_major);
            tri_matmul(
                MatMut::from_column_major_slice_mut(r_out, k, k),
                BlockStructure::TriangularLower,
                Accum::Replace,
                a_mat,
                BlockStructure::Rectangular,
                a_mat.adjoint(),
                BlockStructure::Rectangular,
                T::ONE,
                par,
            );
            let l1 = scratch_slice(&mut self.chol_l1, kk);
            l1.copy_from_slice(r_out);

            let q = scratch_slice(&mut self.q, len);
            let l2 = scratch_slice(&mut self.chol_l2, kk);

            // --- Fast path: unshifted CholeskyQR1 / CholeskyQR2 (kappa <= ~1e6) ---
            let unshifted_ok = cholesky_in_place(
                MatMut::from_column_major_slice_mut(l1, k, k),
                Default::default(),
                par,
                stack,
                Default::default(),
            )
            .is_ok();
            let mut fast_done = Done::Failed;
            if unshifted_ok
                && let Some(ratio) = chol_diag_ratio(l1, k)
                && ratio >= CHOL_QR_MIN_DIAG_RATIO
            {
                q.copy_from_slice(a_slice);
                solve_lower_triangular_in_place(
                    MatRef::from_column_major_slice(l1, k, k),
                    view_mut(q, k, m, row_major),
                    par,
                );
                if ratio >= CHOL_QR_SINGLE_PASS_RATIO
                    && gram_scaled_within_identity_tol(r_out, k, ORTHO_GUARD_TOL_SQ)
                {
                    fast_done = Done::ResultInL1;
                } else {
                    let q_mat = view_ref(q, k, m, row_major);
                    tri_matmul(
                        MatMut::from_column_major_slice_mut(l2, k, k),
                        BlockStructure::TriangularLower,
                        Accum::Replace,
                        q_mat,
                        BlockStructure::Rectangular,
                        q_mat.adjoint(),
                        BlockStructure::Rectangular,
                        T::ONE,
                        par,
                    );
                    if gram_within_identity_tol(l2, k, ORTHO_GUARD_TOL_SQ)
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
                            T::ONE,
                            par,
                        );
                        fast_done = Done::ResultInR;
                    }
                }
            }

            if !matches!(fast_done, Done::Failed) {
                fast_done
            } else {
                // --- Ill-conditioned path: Shifted CholeskyQR3 (1e6 < kappa <= ~1e14) ---
                // Fukaya et al. (SISC 2020) shift (11 for real, 16 with complex margin):
                // s = c * (m * k + k * (k + 1)) * u * min(tr(G1), ||G1||_F).
                let Some((g1_trace, g1_frob)) = gram_trace_and_frob_scaled(r_out, k) else {
                    return false;
                };
                let shift_coeff = if T::IS_COMPLEX { 16.0 } else { 11.0 };
                let shift =
                    shift_coeff * ((m * k + k * (k + 1)) as f64) * U_F64 * g1_trace.min(g1_frob);
                if !shift.is_finite() || shift <= 0.0 {
                    return false;
                }
                l1.copy_from_slice(r_out);
                for i in 0..k {
                    l1[i * k + i].sub_real(-shift);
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

                // Pass 2 (unshifted): G2 = Q1 * Q1^H. Diagonal trace guard tr(G2) <= 1.1 * k.
                {
                    let q_mat = view_ref(q, k, m, row_major);
                    tri_matmul(
                        MatMut::from_column_major_slice_mut(l2, k, k),
                        BlockStructure::TriangularLower,
                        Accum::Replace,
                        q_mat,
                        BlockStructure::Rectangular,
                        q_mat.adjoint(),
                        BlockStructure::Rectangular,
                        T::ONE,
                        par,
                    );
                }
                if gram_trace(l2, k).is_none_or(|tr| tr > 1.1 * k as f64) {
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
                    || chol_diag_ratio(l2, k).is_none_or(|r2| r2 < 1e-8)
                {
                    return false;
                }
                solve_lower_triangular_in_place(
                    MatRef::from_column_major_slice(l2, k, k),
                    view_mut(q, k, m, row_major),
                    par,
                );

                // Fold L12 = L1 * L2 into dead r_out (G1) so l1 and l2 are free for Pass 3.
                tri_matmul(
                    MatMut::from_column_major_slice_mut(r_out, k, k),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    MatRef::from_column_major_slice(l1, k, k),
                    BlockStructure::TriangularLower,
                    MatRef::from_column_major_slice(l2, k, k),
                    BlockStructure::TriangularLower,
                    T::ONE,
                    par,
                );

                // Pass 3 (unshifted): G3 = Q2 * Q2^H into reused l2. Guard ||G3 - I||_F <= 0.1
                // catches every rank-deficient / silent-noise failure and guarantees O(u)
                // orthogonality and backward stability of R = L1 * L2 * L3.
                {
                    let q_mat = view_ref(q, k, m, row_major);
                    tri_matmul(
                        MatMut::from_column_major_slice_mut(l2, k, k),
                        BlockStructure::TriangularLower,
                        Accum::Replace,
                        q_mat,
                        BlockStructure::Rectangular,
                        q_mat.adjoint(),
                        BlockStructure::Rectangular,
                        T::ONE,
                        par,
                    );
                }
                if !gram_within_identity_tol(l2, k, ORTHO_GUARD_TOL_SQ) {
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
                {
                    return false;
                }
                solve_lower_triangular_in_place(
                    MatRef::from_column_major_slice(l2, k, k),
                    view_mut(q, k, m, row_major),
                    par,
                );

                // R = (L1 * L2) * L3 into dead l1, then swap into self.r below (zero copy).
                tri_matmul(
                    MatMut::from_column_major_slice_mut(l1, k, k),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    MatRef::from_column_major_slice(r_out, k, k),
                    BlockStructure::TriangularLower,
                    MatRef::from_column_major_slice(l2, k, k),
                    BlockStructure::TriangularLower,
                    T::ONE,
                    par,
                );
                Done::ResultInL1
            }
        };

        match done {
            Done::Failed => return false,
            Done::ResultInR => {}
            Done::ResultInL1 => std::mem::swap(&mut self.r, &mut self.chol_l1),
        }

        self.rank = k;
        #[cfg(test)]
        {
            self.discarded = 0.0;
        }
        true
    }

    fn factorize_gram_schmidt(&mut self, a: &[T], rows: usize, cols: usize) {
        let rank_cap = rows.min(cols);
        let q = scratch_slice(&mut self.q, rows * rank_cap);
        let r = scratch_slice(&mut self.r, rank_cap * cols);
        let v = scratch_slice(&mut self.v, rows);
        r.fill(T::ZERO);
        let mut rank = 0usize;
        #[cfg(test)]
        let (mut total, mut dropped) = (0.0f64, 0.0f64);

        for j in 0..cols {
            v.copy_from_slice(&a[j * rows..j * rows + rows]);
            let column_norm = l2_norm(v);
            #[cfg(test)]
            {
                total += column_norm * column_norm;
            }
            let mut previous = column_norm;
            let mut residual = column_norm;
            for _ in 0..QR_MAX_PASSES {
                for i in 0..rank {
                    let basis = &q[i * rows..i * rows + rows];
                    // Four accumulators avoid a loop-carried floating point chain.
                    let mut acc = [T::ZERO; 4];
                    let (basis_quads, basis_rest) = basis.as_chunks::<4>();
                    let (v_quads, v_rest) = v.as_chunks::<4>();
                    for (b4, x4) in basis_quads.iter().zip(v_quads) {
                        for k in 0..4 {
                            acc[k] += b4[k].conj() * x4[k];
                        }
                    }
                    for (b, x) in basis_rest.iter().zip(v_rest) {
                        acc[0] += b.conj() * *x;
                    }
                    let dot = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                    for (b, x) in basis.iter().zip(v.iter_mut()) {
                        *x -= dot * *b;
                    }
                    r[i * cols + j] += dot;
                }
                residual = l2_norm(v);
                if residual > QR_PASS_RETAIN * previous {
                    break;
                }
                previous = residual;
            }

            if rank < rank_cap && residual > QR_RANK_REL_TOL * column_norm {
                let inv = 1.0 / residual;
                for (out, &x) in q[rank * rows..rank * rows + rows].iter_mut().zip(v.iter()) {
                    *out = x.scale_real(inv);
                }
                r[rank * cols + j] = T::from_real(residual);
                rank += 1;
            } else {
                #[cfg(test)]
                {
                    dropped += residual * residual;
                }
            }
        }
        #[cfg(test)]
        {
            self.discarded = if total > 0.0 { dropped / total } else { 0.0 };
        }

        if rank == 0 {
            q[..rows].fill(T::ZERO);
            q[0] = T::ONE;
            rank = 1;
        }

        self.rank = rank;
    }
}

/// Compute row-major `out = R * rhs` where `R = L^T` for column-major lower
/// triangular `l_col_major` (`k` by `k`) and row-major `rhs` (`k` by `width`).
#[cfg(feature = "parallel")]
pub(crate) fn absorb_upper_right<T: TensorScalar>(
    out: &mut [T],
    l_col_major: &[T],
    rhs: &[T],
    k: usize,
    width: usize,
) {
    let work = k * k * width;
    let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
    absorb_upper_right_par(out, l_col_major, rhs, k, width, par);
}

/// Sequential (`Par::Seq`) variant of [`absorb_upper_right`].
#[cfg(feature = "parallel")]
pub(crate) fn absorb_upper_right_seq<T: TensorScalar>(
    out: &mut [T],
    l_col_major: &[T],
    rhs: &[T],
    k: usize,
    width: usize,
) {
    absorb_upper_right_par(out, l_col_major, rhs, k, width, faer::Par::Seq);
}

#[cfg(feature = "parallel")]
fn absorb_upper_right_par<T: TensorScalar>(
    out: &mut [T],
    l_col_major: &[T],
    rhs: &[T],
    k: usize,
    width: usize,
    par: faer::Par,
) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    // Row-major out = R * rhs <=> column-major out^T = rhs^T * R^T = rhs^T * L.
    tri_matmul(
        MatMut::from_column_major_slice_mut(out, width, k),
        BlockStructure::Rectangular,
        Accum::Replace,
        MatRef::from_column_major_slice(rhs, width, k),
        BlockStructure::Rectangular,
        MatRef::from_column_major_slice(l_col_major, k, k),
        BlockStructure::TriangularLower,
        T::ONE,
        par,
    );
}

/// Compute row-major `out = lhs * L` for row-major `lhs` (`rows_left` by `k`)
/// and column-major lower triangular `l_col_major` (`k` by `k`).
#[cfg(feature = "parallel")]
pub(crate) fn absorb_lower_left<T: TensorScalar>(
    out: &mut [T],
    lhs: &[T],
    l_col_major: &[T],
    rows_left: usize,
    k: usize,
) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let work = rows_left * k * k;
    let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
    // Row-major out = lhs * L <=> column-major out^T = L^T * lhs^T.
    tri_matmul(
        MatMut::from_column_major_slice_mut(out, k, rows_left),
        BlockStructure::Rectangular,
        Accum::Replace,
        MatRef::from_column_major_slice(l_col_major, k, k).transpose(),
        BlockStructure::TriangularUpper,
        MatRef::from_column_major_slice(lhs, k, rows_left),
        BlockStructure::Rectangular,
        T::ONE,
        par,
    );
}
