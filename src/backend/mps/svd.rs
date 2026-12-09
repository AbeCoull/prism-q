//! Thin SVD and thin QR for the MPS chain, plus the site-fill helpers the
//! two-site update and the gauge moves factorize through.

use num_complex::Complex64;

use super::{ONE, SVD_RESOLUTION, ZERO};
use crate::linalg::{JacobiWorkspace, svd_jacobi_into};
pub use crate::linalg::{SvdResult, svd_jacobi};

/// Grow-only scratch and result buffers for [`svd_with_workspace`] and
/// [`svd_singular_values_with_workspace`], kept across gates so steady-state
/// cuts allocate nothing.
#[derive(Default)]
pub(crate) struct SvdWorkspace {
    pub(crate) result: SvdResult,
    #[cfg(feature = "parallel")]
    s_cplx: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    probe_x: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    probe_residual: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    gram: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    gram_hh: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    gram_diag: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_offdiag: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_eigvals: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_u_real: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_scale: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    gram_iso: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    gram_probe_x: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_probe_r: Vec<f64>,
    jacobi: JacobiWorkspace,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
}

#[cfg(feature = "parallel")]
pub(in crate::backend) fn ensure_mem_stack(
    slot: &mut Option<faer::dyn_stack::MemBuffer>,
    req: faer::dyn_stack::StackReq,
) -> &mut faer::dyn_stack::MemStack {
    use faer::dyn_stack::{MemBuffer, MemStack};
    let needs_alloc = slot
        .as_mut()
        .is_none_or(|buf| !MemStack::new(buf).can_hold(req));
    if needs_alloc {
        *slot = Some(MemBuffer::new(req));
    }
    MemStack::new(slot.as_mut().expect("buffer initialized above"))
}

/// Thin SVD through faer when the `parallel` feature is on and `m * n >= 256`,
/// one-sided Jacobi otherwise.
#[doc(hidden)]
pub fn svd(a: &[Complex64], m: usize, n: usize) -> SvdResult {
    let mut ws = SvdWorkspace::default();
    svd_with_workspace(&mut ws, a, m, n);
    ws.result
}

/// Thin SVD into `ws.result`, reusing `ws`'s scratch allocations.
pub(crate) fn svd_with_workspace(ws: &mut SvdWorkspace, a: &[Complex64], m: usize, n: usize) {
    #[cfg(feature = "parallel")]
    if m * n >= 256 {
        svd_faer_into_par(ws, a, m, n, faer::get_global_parallelism());
        return;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, true);
}

/// Thin SVD into `ws.result` on the calling thread (`Par::Seq`), safe to invoke inside an
/// outer Rayon loop without nested parallelism.
pub(super) fn svd_with_workspace_seq(ws: &mut SvdWorkspace, a: &[Complex64], m: usize, n: usize) {
    #[cfg(feature = "parallel")]
    if m * n >= 256 {
        svd_faer_into_par(ws, a, m, n, faer::Par::Seq);
        return;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, true);
}

/// Singular values only into `ws.result.s`, skipping singular vector computation.
///
/// Uses bidiagonal QR iteration (`divide_and_conquer = false`) with
/// `ComputeSvdVectors::No`: without singular vectors `probe_residual` cannot
/// guard against faer divide-and-conquer error (`~1e-8`) on rank-deficient
/// graded spectra, and bidiagonal QR iteration without vector accumulation
/// runs in `O(k^2)`.
pub(crate) fn svd_singular_values_with_workspace<'a>(
    ws: &'a mut SvdWorkspace,
    a: &[Complex64],
    m: usize,
    n: usize,
) -> &'a [f64] {
    #[cfg(feature = "parallel")]
    if m * n >= 256 && faer_svd_core(ws, a, m, n, false, false, faer::get_global_parallelism()) {
        return &ws.result.s;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, false);
    &ws.result.s
}

/// Singular values only of column-major `a` (`m` by `n`), in descending order.
pub(crate) fn svd_singular_values(a: &[Complex64], m: usize, n: usize) -> Vec<f64> {
    let mut ws = SvdWorkspace::default();
    svd_singular_values_with_workspace(&mut ws, a, m, n);
    ws.result.s
}

/// Return a length-`len` window of `buf`, growing it only past its high-water
/// mark, so a steady-state call allocates and clears nothing. Callers
/// overwrite every element of the window before reading it.
#[inline(always)]
pub(in crate::backend) fn scratch_slice<T: Copy + Default>(
    buf: &mut Vec<T>,
    len: usize,
) -> &mut [T] {
    if buf.len() < len {
        buf.resize(len, T::default());
    }
    &mut buf[..len]
}

/// Orthogonalization passes a column gets before it is accepted or dropped.
const QR_MAX_PASSES: usize = 3;
/// Element count from which [`ThinQr`] factorizes through faer's blocked
/// Householder QR instead of Gram-Schmidt. Swept on `mps/brickwork_d24`: the
/// 64 by 256 class and up gains 7% to 9% on the cap-256 rows, while 128 by 64
/// (8192) sent to faer costs 9% to 15% on the cap-64 rows.
#[cfg(feature = "parallel")]
const QR_FAER_MIN_ELEMS: usize = 16384;
/// Element count from which [`ThinQr`] tries direct BLAS-3 CholeskyQR2 on the
/// row-major site tensor before falling back to Householder QR.
#[cfg(feature = "parallel")]
const CHOL_QR_MIN_ELEMS: usize = 4096;
/// Minimum Cholesky diagonal ratio `min(diag(L)) / max(diag(L))` admitted by
/// CholeskyQR2 (`cond(A) <= 1e6`). Below this, Householder QR takes over.
#[cfg(feature = "parallel")]
const CHOL_QR_MIN_DIAG_RATIO: f64 = 1e-6;
/// Cholesky diagonal ratio above which one pass already holds `|Q^H Q - I| <= 1e-14`.
#[cfg(feature = "parallel")]
const CHOL_QR_SINGLE_PASS_RATIO: f64 = 0.95;
/// Element count from which [`try_gram_evd_cut`] tries one-sided Gram EVD.
#[cfg(feature = "parallel")]
const GRAM_SVD_MIN_ELEMS: usize = 4096;
/// Minimum squared singular-value ratio `lambda_cut / lambda_max` admitted by
/// one-sided Gram EVD (`s_cut / s_max >= 3.16e-6`, leaving >= 5 digits on the
/// smallest kept eigenvalue and full `f64` Frobenius accuracy on `U (U^H A)`).
#[cfg(feature = "parallel")]
const GRAM_EIG_RATIO_FLOOR: f64 = 1e-11;
/// Minimum `svd_epsilon` at which a threshold cut (`chi_new < max_bond_dim`)
/// can be decided directly from squared Gram eigenvalues (`eps^2 >= 1e-10 >> u`).
#[cfg(feature = "parallel")]
const GRAM_EPS_THRESHOLD_FLOOR: f64 = 1e-5;
/// Relative shift floor used by the shifted-Cholesky full-rank certificate.
#[cfg(feature = "parallel")]
const FULL_RANK_SHIFT_FLOOR: f64 = 1e-7;
/// A pass leaving the residual above this fraction of its norm before the
/// pass has cancelled nothing significant, so the direction has settled.
const QR_PASS_RETAIN: f64 = 0.5;
/// Relative floor below which a column adds no direction to `Q`: what is left
/// of it is the rounding noise of the columns before it, and a normalized
/// noise vector is not orthogonal to them.
const QR_RANK_REL_TOL: f64 = 1e-14;
/// Thin QR factorization: after [`ThinQr::factorize`], `q` holds `rank`
/// orthonormal columns of length `rows` in column-major order, `r` is `rank`
/// by `cols` in row-major order, and `q · r` reproduces the input. The
/// buffers are grow-only scratch held across steps, so what lies past the
/// stated extent is stale.
#[derive(Default)]
pub(crate) struct ThinQr {
    pub(crate) q: Vec<Complex64>,
    pub(crate) r: Vec<Complex64>,
    v: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    qr_work: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    q_coeff: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    chol_l1: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    chol_l2: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    chol_l3: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    chol_g_save: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
    pub(crate) rank: usize,
    /// Squared weight the last [`ThinQr::factorize`] left with the columns it
    /// dropped, relative to the whole input. A column is dropped only where
    /// the columns before it already span it, so this reads the factorization's
    /// own rounding. Test-only: the walk runs one to three times per two-qubit
    /// gate and no shipped path reads this.
    #[cfg(test)]
    pub(super) discarded: f64,
}

pub(super) fn l2_norm(v: &[Complex64]) -> f64 {
    v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

impl ThinQr {
    /// Factorize a column-major `rows` by `cols` matrix by modified
    /// Gram-Schmidt, reorthogonalizing a column until a pass stops shrinking
    /// it.
    ///
    /// A gauge move wants the isometry rather than the spectrum, and one
    /// Gram-Schmidt pass with reorthogonalization reaches it at rounding where
    /// [`svd`] sweeps to convergence.
    pub(crate) fn factorize(&mut self, a: &[Complex64], rows: usize, cols: usize) {
        #[cfg(feature = "parallel")]
        if rows * cols >= QR_FAER_MIN_ELEMS {
            self.factorize_faer_par(a, rows, cols, faer::get_global_parallelism());
            return;
        }
        self.factorize_gram_schmidt(a, rows, cols)
    }

    /// Factorize via thin QR on the calling thread (`Par::Seq`).
    pub(super) fn factorize_seq(&mut self, a: &[Complex64], rows: usize, cols: usize) {
        #[cfg(feature = "parallel")]
        if rows * cols >= 4096 {
            self.factorize_faer_par(a, rows, cols, faer::Par::Seq);
            return;
        }
        self.factorize_gram_schmidt(a, rows, cols)
    }

    /// Blocked Householder QR through faer, for the shapes where Gram-Schmidt's
    /// column-at-a-time projections lose to a blocked reflector sweep.
    #[cfg(feature = "parallel")]
    fn factorize_faer_par(&mut self, a: &[Complex64], rows: usize, cols: usize, par: faer::Par) {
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
        let block_size = recommended_block_size::<Complex64>(rows, cols);

        let qr_work = scratch_slice(&mut self.qr_work, rows * cols);
        qr_work.copy_from_slice(&a[..rows * cols]);
        let q_coeff = scratch_slice(&mut self.q_coeff, block_size * k);
        q_coeff.fill(ZERO);

        let req = StackReq::any_of(&[
            qr_in_place_scratch::<Complex64>(rows, cols, block_size, par, Default::default()),
            apply_block_householder_sequence_on_the_left_in_place_scratch::<Complex64>(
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
        r.fill(ZERO);
        for (j, col) in qr_work[..rows * cols].chunks_exact(rows).enumerate() {
            for (i, &val) in col.iter().take(k.min(j + 1)).enumerate() {
                r[i * cols + j] = val;
            }
        }

        let q = scratch_slice(&mut self.q, rows * k);
        q.fill(ZERO);
        for i in 0..k {
            q[i * rows + i] = ONE;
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
    pub(super) fn try_cholesky_qr_right(
        &mut self,
        a_row: &[Complex64],
        rows: usize,
        cols: usize,
    ) -> bool {
        self.try_cholesky_qr_core(a_row, cols, rows, false)
    }

    /// Direct row-major adaptive CholeskyQR2 -> Shifted CholeskyQR3 for a leftward
    /// gauge move on `a_row` (`bond` by `rows` row-major, `rows >= bond`). On `true`,
    /// `self.q[..bond * rows]` holds row-major `Q` (`Q Q^H = I` to `<= 1e-14`),
    /// `self.r[..bond * bond]` holds the column-major lower triangle `L` with
    /// `L Q = A`, and `self.rank == bond`.
    #[cfg(feature = "parallel")]
    pub(super) fn try_cholesky_qr_left(
        &mut self,
        a_row: &[Complex64],
        bond: usize,
        rows: usize,
    ) -> bool {
        self.try_cholesky_qr_core(a_row, bond, rows, true)
    }

    /// Unified adaptive CholeskyQR1/2 -> sCholQR3 kernel.
    ///
    /// Views `a_row` as a `k` by `m` matrix `M` (`m >= k`):
    /// - `row_major = false` (rightward move): `M = A^T` (`cols x rows` col-major),
    ///   so `G = M M^H = (A^H A)^* = L L^H` and `Q^T = L^{-1} A^T`.
    /// - `row_major = true` (leftward move): `M = A` (`bond x rows` row-major),
    ///   so `G = M M^H = A A^H = L L^H` and `Q = L^{-1} A`.
    /// In both layouts, `M = L_1 L_2 (L_3) Q_final`, so `self.r` is always the
    /// column-major lower-triangular product `L_1 * L_2 (* L_3)`.
    #[cfg(feature = "parallel")]
    fn try_cholesky_qr_core(
        &mut self,
        a_row: &[Complex64],
        k: usize,
        m: usize,
        row_major: bool,
    ) -> bool {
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
        let req = cholesky_in_place_scratch::<Complex64>(k, par, Default::default());
        let stack = ensure_mem_stack(&mut self.faer_scratch, req);

        #[inline]
        fn view_ref(
            buf: &[Complex64],
            k: usize,
            m: usize,
            row_major: bool,
        ) -> MatRef<'_, Complex64> {
            if row_major {
                MatRef::from_row_major_slice(buf, k, m)
            } else {
                MatRef::from_column_major_slice(buf, k, m)
            }
        }
        #[inline]
        fn view_mut(
            buf: &mut [Complex64],
            k: usize,
            m: usize,
            row_major: bool,
        ) -> MatMut<'_, Complex64> {
            if row_major {
                MatMut::from_row_major_slice_mut(buf, k, m)
            } else {
                MatMut::from_column_major_slice_mut(buf, k, m)
            }
        }

        let kk = k * k;
        let len = m * k;
        let a_slice = &a_row[..len];

        // Form G1 = M * M^H (lower triangle) once and save a copy in case we need sCholQR3.
        let l1 = scratch_slice(&mut self.chol_l1, kk);
        let a_mat = view_ref(a_slice, k, m, row_major);
        tri_matmul(
            MatMut::from_column_major_slice_mut(l1, k, k),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat,
            BlockStructure::Rectangular,
            a_mat.adjoint(),
            BlockStructure::Rectangular,
            ONE,
            par,
        );
        let Some((g1_trace, g1_frob)) = gram_trace_and_frob(l1, k) else {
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
                && gram_scaled_dist_to_identity_frob(g_save, k, g1_trace)
                    .is_some_and(|d| d <= ORTHO_GUARD_TOL)
            {
                r_out.copy_from_slice(l1);
                self.rank = k;
                #[cfg(test)]
                {
                    self.discarded = 0.0;
                }
                return true;
            }
            let q_mat = view_ref(q, k, m, row_major);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l2, k, k),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_mat,
                BlockStructure::Rectangular,
                q_mat.adjoint(),
                BlockStructure::Rectangular,
                ONE,
                par,
            );
            if gram_dist_to_identity_frob(l2, k).is_some_and(|d| d <= ORTHO_GUARD_TOL)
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
                    ONE,
                    par,
                );
                self.rank = k;
                #[cfg(test)]
                {
                    self.discarded = 0.0;
                }
                return true;
            }
        }

        // --- Ill-conditioned path: Shifted CholeskyQR3 (1e6 < kappa <= ~1e14) ---
        // Restore saved G1 and add Fukaya et al. (2020) shift with complex margin (16 vs 11):
        // s = 16 * (m * k + k * (k + 1)) * u * min(tr(G1), ||G1||_F).
        l1.copy_from_slice(g_save);
        let shift = 16.0 * ((m * k + k * (k + 1)) as f64) * U_F64 * g1_trace.min(g1_frob);
        if !shift.is_finite() || shift <= 0.0 {
            return false;
        }
        for i in 0..k {
            l1[i * k + i].re += shift;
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

        // Pass 2 (unshifted): G2 = Q1 * Q1^H. Guard tr(G2) <= 1.1 * k (no norm blowup).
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
                ONE,
                par,
            );
        }
        let Some((g2_trace, _)) = gram_trace_and_frob(l2, k) else {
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
            || chol_diag_ratio(l2, k).is_none_or(|r2| r2 < 1e-8)
        {
            return false;
        }
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(l2, k, k),
            view_mut(q, k, m, row_major),
            par,
        );

        // Pass 3 (unshifted): G3 = Q2 * Q2^H. Airtight guard ||G3 - I||_F <= 0.1 catches
        // every rank-deficient / silent-noise failure and guarantees O(u) orthogonality
        // AND O(u) backward stability of R = L1 * L2 * L3.
        let l3 = scratch_slice(&mut self.chol_l3, kk);
        {
            let q_mat = view_ref(q, k, m, row_major);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l3, k, k),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_mat,
                BlockStructure::Rectangular,
                q_mat.adjoint(),
                BlockStructure::Rectangular,
                ONE,
                par,
            );
        }
        if gram_dist_to_identity_frob(l3, k).is_none_or(|d| d > ORTHO_GUARD_TOL) {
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
            ONE,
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
            ONE,
            par,
        );

        self.rank = k;
        #[cfg(test)]
        {
            self.discarded = 0.0;
        }
        true
    }

    fn factorize_gram_schmidt(&mut self, a: &[Complex64], rows: usize, cols: usize) {
        let rank_cap = rows.min(cols);
        let q = scratch_slice(&mut self.q, rows * rank_cap);
        let r = scratch_slice(&mut self.r, rank_cap * cols);
        let v = scratch_slice(&mut self.v, rows);
        r.fill(ZERO);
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
                    // Four accumulators: one would be a loop-carried floating
                    // point chain the compiler cannot reassociate.
                    let mut acc = [ZERO; 4];
                    let (basis_quads, basis_rest) = basis.as_chunks::<4>();
                    let (v_quads, v_rest) = v.as_chunks::<4>();
                    for (b4, x4) in basis_quads.iter().zip(v_quads) {
                        for k in 0..4 {
                            acc[k] += b4[k].conj() * x4[k];
                        }
                    }
                    for (b, x) in basis_rest.iter().zip(v_rest) {
                        acc[0] += b.conj() * x;
                    }
                    let dot = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                    for (b, x) in basis.iter().zip(v.iter_mut()) {
                        *x -= dot * b;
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
                for (out, x) in q[rank * rows..rank * rows + rows].iter_mut().zip(v.iter()) {
                    *out = x * inv;
                }
                r[rank * cols + j] = Complex64::new(residual, 0.0);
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
            // A numerically zero matrix offers no direction to keep. The basis
            // column keeps `q` an isometry and leaves `r` zero, so the product
            // is still zero.
            q[..rows].fill(ZERO);
            q[0] = ONE;
            rank = 1;
        }

        self.rank = rank;
    }
}

/// Most singular values a two-site cut carries. The pair bonds give
/// `2 * bl.min(br)`, and the middle bond gives `4 * bond_mid`, because the
/// contraction factors through it at rank `bond_mid` and a 4x4 gate is a sum of
/// at most four products that each lift the rank by one factor.
pub(super) fn cut_rank(bond_left: usize, bond_mid: usize, bond_right: usize) -> u128 {
    (2 * bond_left.min(bond_right)).min(4 * bond_mid) as u128
}

/// Most singular values any cut of an `n`-site block decomposition carries:
/// the cut after site `k` splits `(bond_left, 2^n, bond_right)` into
/// `bond_left * 2^(k+1)` rows against `bond_right * 2^(n-k-1)` columns.
pub(super) fn widest_block_cut(bond_left: usize, bond_right: usize, n: usize) -> u128 {
    (0..n - 1)
        .map(|k| ((bond_left as u128) << (k + 1)).min((bond_right as u128) << (n - 1 - k)))
        .max()
        .unwrap_or(0)
}

/// Whether keeping `chi` of `singular_values` drops one above
/// [`SVD_RESOLUTION`] of the largest.
pub(super) fn discards_resolvable_weight(singular_values: &[f64], chi: usize) -> bool {
    match (singular_values.first(), singular_values.get(chi)) {
        (Some(&s_max), Some(&next)) => next > SVD_RESOLUTION * s_max,
        _ => false,
    }
}

pub(in crate::backend) fn truncated_svd_rank(
    singular_values: &[f64],
    epsilon: f64,
    max_bond_dim: usize,
) -> usize {
    let s_max = singular_values.first().copied().unwrap_or(0.0);
    let threshold = epsilon * s_max;
    singular_values
        .iter()
        .take_while(|&&s| s > threshold)
        .count()
        .max(1)
        .min(max_bond_dim)
}

/// Reshape `chi` orthonormal columns of length `stride` into a site of shape
/// `(bond_left, 2, chi)`, whose row index packs `alpha * 2 + i` and whose
/// column index is the site's right bond.
///
/// Sized rather than cleared, here and in the three helpers below: every
/// element is written, so a buffer handed back by a site it is about to
/// overwrite costs neither an allocation nor a memset.
pub(super) fn fill_isometry_site_data(
    out: &mut Vec<Complex64>,
    columns: &[Complex64],
    stride: usize,
    bond_left: usize,
    chi: usize,
) {
    out.resize(bond_left * 2 * chi, ZERO);
    for alpha in 0..bond_left {
        for i in 0..2 {
            let r = alpha * 2 + i;
            for gamma in 0..chi {
                out[alpha * (2 * chi) + i * chi + gamma] = columns[gamma * stride + r];
            }
        }
    }
}

pub(super) fn fill_scaled_vt_data(
    out: &mut Vec<Complex64>,
    svd_result: &SvdResult,
    chi: usize,
    physical_dim: usize,
    bond_right: usize,
) {
    out.resize(chi * physical_dim * bond_right, ZERO);
    for gamma in 0..chi {
        let s_val = Complex64::new(svd_result.s[gamma], 0.0);
        for s in 0..physical_dim {
            for beta in 0..bond_right {
                let c = s * bond_right + beta;
                out[gamma * (physical_dim * bond_right) + s * bond_right + beta] =
                    s_val * svd_result.vt[gamma * svd_result.vt_cols + c];
            }
        }
    }
}

/// Which site of an adjacent pair carries the singular weight after a
/// two-site update. The partner comes out an isometry, so the weight site is
/// the orthogonality center the update leaves behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum WeightSide {
    Left,
    Right,
}

/// Write `U · diag(S)` into a site of shape `(bond_left, 2, chi)`, the mirror
/// of [`fill_scaled_vt_data`].
pub(super) fn fill_scaled_u_site_data(
    out: &mut Vec<Complex64>,
    svd_result: &SvdResult,
    bond_left: usize,
    chi: usize,
) {
    out.resize(bond_left * 2 * chi, ZERO);
    for alpha in 0..bond_left {
        for i in 0..2 {
            let r = alpha * 2 + i;
            for gamma in 0..chi {
                out[alpha * (2 * chi) + i * chi + gamma] =
                    svd_result.u[gamma * svd_result.u_rows + r] * svd_result.s[gamma];
            }
        }
    }
}

/// Write the first `chi` rows of V† into a site of shape
/// `(chi, physical_dim, bond_right)`. The rows are orthonormal, so the site
/// carries no weight, the mirror of [`fill_isometry_site_data`].
pub(super) fn fill_vt_site_data(
    out: &mut Vec<Complex64>,
    svd_result: &SvdResult,
    chi: usize,
    physical_dim: usize,
    bond_right: usize,
) {
    let row_len = physical_dim * bond_right;
    out.resize(chi * row_len, ZERO);
    for gamma in 0..chi {
        let src = gamma * svd_result.vt_cols;
        out[gamma * row_len..gamma * row_len + row_len]
            .copy_from_slice(&svd_result.vt[src..src + row_len]);
    }
}

/// Compute thin SVD using the faer library (SIMD-accelerated bidiag + D&C).
///
/// faer's divide-and-conquer stage can return `Ok` on a rank-deficient input
/// with NaN singular vectors, or with finite ones that miss the input by 1e-8,
/// so output that is non-finite or fails a probe product is recomputed by QR
/// iteration on the bidiagonal, and by [`svd_jacobi`] if that fails too.
#[cfg(feature = "parallel")]
#[doc(hidden)]
pub fn svd_faer(a: &[Complex64], m: usize, n: usize) -> SvdResult {
    let mut ws = SvdWorkspace::default();
    svd_faer_into_par(&mut ws, a, m, n, faer::get_global_parallelism());
    ws.result
}

#[cfg(feature = "parallel")]
fn svd_faer_into_par(ws: &mut SvdWorkspace, a: &[Complex64], m: usize, n: usize, par: faer::Par) {
    if faer_svd_core(ws, a, m, n, true, true, par) {
        return;
    }
    if faer_svd_core(ws, a, m, n, false, true, par) {
        return;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, true);
}

#[cfg(feature = "parallel")]
fn faer_svd_core(
    ws: &mut SvdWorkspace,
    a: &[Complex64],
    m: usize,
    n: usize,
    divide_and_conquer: bool,
    compute_vectors: bool,
    par: faer::Par,
) -> bool {
    use faer::diag::DiagMut;
    use faer::linalg::svd::{self as faer_svd, ComputeSvdVectors, SvdParams};
    use faer::{Auto, MatMut, MatRef};

    let k = m.min(n);
    let mut params = <SvdParams as Auto<Complex64>>::auto();
    if !divide_and_conquer {
        params.recursion_threshold = usize::MAX;
    }
    let vec_mode = if compute_vectors {
        ComputeSvdVectors::Thin
    } else {
        ComputeSvdVectors::No
    };
    let req = faer_svd::svd_scratch::<Complex64>(m, n, vec_mode, vec_mode, par, params.into());
    let stack = ensure_mem_stack(&mut ws.faer_scratch, req);

    ws.s_cplx.resize(k, ZERO);
    ws.result.s.resize(k, 0.0);

    let ok = if compute_vectors {
        ws.result.u_rows = m;
        ws.result.vt_cols = n;
        ws.result.u.resize(m * k, ZERO);
        ws.result.vt.resize(k * n, ZERO);
        faer_svd::svd(
            MatRef::from_column_major_slice(a, m, n),
            DiagMut::from_slice_mut(&mut ws.s_cplx[..k]),
            Some(MatMut::from_column_major_slice_mut(
                &mut ws.result.u[..m * k],
                m,
                k,
            )),
            // faer writes column-major V (n x k); indexing (j, i) at i * n + j matches
            // row-major V^H (k x n) once conjugated in place below.
            Some(MatMut::from_column_major_slice_mut(
                &mut ws.result.vt[..k * n],
                n,
                k,
            )),
            par,
            stack,
            params.into(),
        )
        .is_ok()
    } else {
        faer_svd::svd(
            MatRef::from_column_major_slice(a, m, n),
            DiagMut::from_slice_mut(&mut ws.s_cplx[..k]),
            None,
            None,
            par,
            stack,
            params.into(),
        )
        .is_ok()
    };

    if !ok {
        return false;
    }

    for (dst, src) in ws.result.s[..k].iter_mut().zip(&ws.s_cplx[..k]) {
        *dst = src.re;
    }
    if !ws.result.s.iter().all(|x| x.is_finite()) {
        return false;
    }

    if !compute_vectors {
        return true;
    }

    for z in &mut ws.result.vt[..k * n] {
        *z = z.conj();
    }

    let finite = |z: &Complex64| z.re.is_finite() && z.im.is_finite();
    if !(ws.result.u.iter().all(finite) && ws.result.vt.iter().all(finite)) {
        return false;
    }

    probe_residual_with_scratch(&mut ws.probe_x, &mut ws.probe_residual, a, &ws.result)
        <= SVD_PROBE_TOL
}

/// Largest probe residual a faer factorization may leave before the next
/// fallback recomputes it. Sound factorizations up to 512 wide read under 2e-15;
/// faer's divide-and-conquer on rank-64 cuts 128 and 256 wide reads 5e-9 to 1e-7.
#[cfg(feature = "parallel")]
const SVD_PROBE_TOL: f64 = 1e-12;

/// `|A x - U S V^H x| / (|A|_F |x|)` for a fixed unit-modulus probe `x`: one
/// matrix-vector product, about `1 / k` of the factorization it checks.
#[cfg(feature = "parallel")]
fn probe_residual_with_scratch(
    probe_x: &mut Vec<Complex64>,
    residual: &mut Vec<Complex64>,
    a: &[Complex64],
    r: &SvdResult,
) -> f64 {
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    let (m, n) = (r.u_rows, r.vt_cols);
    if m == 0 || n == 0 {
        return 0.0;
    }
    if probe_x.len() < n {
        let start = probe_x.len();
        probe_x.extend((start..n).map(|j| Complex64::from_polar(1.0, j as f64 * GOLDEN_ANGLE)));
    }
    let x = &probe_x[..n];
    residual.clear();
    residual.resize(m, ZERO);
    let mut a_norm_sqr = 0.0;
    for (col, &xj) in a.chunks_exact(m).zip(x) {
        for (out, &aij) in residual.iter_mut().zip(col) {
            *out += aij * xj;
            a_norm_sqr += aij.norm_sqr();
        }
    }
    for (g, &sg) in r.s.iter().enumerate() {
        let row = &r.vt[g * n..(g + 1) * n];
        let y = row.iter().zip(x).map(|(v, x)| v * x).sum::<Complex64>() * sg;
        for (out, &ug) in residual.iter_mut().zip(&r.u[g * m..(g + 1) * m]) {
            *out -= ug * y;
        }
    }
    let scale = (a_norm_sqr * n as f64).sqrt();
    if scale > 0.0 {
        l2_norm(residual) / scale
    } else {
        0.0
    }
}

#[cfg(feature = "parallel")]
fn chol_diag_ratio(l_col_major: &[Complex64], n: usize) -> Option<f64> {
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0f64;
    for i in 0..n {
        let d = l_col_major[i * n + i].re;
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    (max_d > 0.0).then_some(min_d / max_d)
}

/// Trace and Frobenius norm of a Hermitian lower-triangular column-major Gram matrix `g` (`n x n`).
#[cfg(feature = "parallel")]
fn gram_trace_and_frob(g_col_major: &[Complex64], n: usize) -> Option<(f64, f64)> {
    let mut trace = 0.0f64;
    let mut frob_sq = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j].re;
        if !d.is_finite() || d < 0.0 {
            return None;
        }
        trace += d;
        frob_sq += d * d;
        for i in (j + 1)..n {
            let v = g_col_major[j * n + i].norm_sqr();
            if !v.is_finite() {
                return None;
            }
            frob_sq += 2.0 * v;
        }
    }
    (trace.is_finite() && frob_sq.is_finite()).then_some((trace, frob_sq.sqrt()))
}

/// Frobenius distance `||G / (tr(G)/n) - I||_F` for a Hermitian lower-triangular
/// column-major Gram matrix `g`, certifying `kappa_2(A) <= sqrt((1+d)/(1-d))`
/// (Yamamoto et al., ETNA 2015) before admitting the 1-pass CholeskyQR shortcut.
#[cfg(feature = "parallel")]
fn gram_scaled_dist_to_identity_frob(
    g_col_major: &[Complex64],
    n: usize,
    trace: f64,
) -> Option<f64> {
    if n == 0 || !trace.is_finite() || trace <= 0.0 {
        return None;
    }
    let inv_scale = n as f64 / trace;
    let mut dist_sq = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j].re * inv_scale;
        if !d.is_finite() {
            return None;
        }
        let diff = d - 1.0;
        dist_sq += diff * diff;
        for i in (j + 1)..n {
            let v = g_col_major[j * n + i].norm_sqr() * (inv_scale * inv_scale);
            if !v.is_finite() {
                return None;
            }
            dist_sq += 2.0 * v;
        }
    }
    dist_sq.is_finite().then_some(dist_sq.sqrt())
}

/// Frobenius distance `||G - I||_F` for a Hermitian lower-triangular column-major Gram matrix `g`.
#[cfg(feature = "parallel")]
fn gram_dist_to_identity_frob(g_col_major: &[Complex64], n: usize) -> Option<f64> {
    let mut dist_sq = 0.0f64;
    for j in 0..n {
        let d = g_col_major[j * n + j].re;
        if !d.is_finite() {
            return None;
        }
        let diff = d - 1.0;
        dist_sq += diff * diff;
        for i in (j + 1)..n {
            let v = g_col_major[j * n + i].norm_sqr();
            if !v.is_finite() {
                return None;
            }
            dist_sq += 2.0 * v;
        }
    }
    dist_sq.is_finite().then_some(dist_sq.sqrt())
}

/// Compute row-major `out = R * rhs` where `R = L^T` for column-major lower
/// triangular `l_col_major` (`k` by `k`) and row-major `rhs` (`k` by `width`).
#[cfg(feature = "parallel")]
pub(super) fn absorb_upper_right(
    out: &mut [Complex64],
    l_col_major: &[Complex64],
    rhs: &[Complex64],
    k: usize,
    width: usize,
) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let par = faer::get_global_parallelism();
    // Row-major out = R * rhs <=> column-major out^T = rhs^T * R^T = rhs^T * L.
    tri_matmul(
        MatMut::from_column_major_slice_mut(out, width, k),
        BlockStructure::Rectangular,
        Accum::Replace,
        MatRef::from_column_major_slice(rhs, width, k),
        BlockStructure::Rectangular,
        MatRef::from_column_major_slice(l_col_major, k, k),
        BlockStructure::TriangularLower,
        ONE,
        par,
    );
}

/// Compute row-major `out = lhs * L` for row-major `lhs` (`rows_left` by `k`)
/// and column-major lower triangular `l_col_major` (`k` by `k`).
#[cfg(feature = "parallel")]
pub(super) fn absorb_lower_left(
    out: &mut [Complex64],
    lhs: &[Complex64],
    l_col_major: &[Complex64],
    rows_left: usize,
    k: usize,
) {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let par = faer::get_global_parallelism();
    // Row-major out = lhs * L <=> column-major out^T = L^T * lhs^T.
    tri_matmul(
        MatMut::from_column_major_slice_mut(out, k, rows_left),
        BlockStructure::Rectangular,
        Accum::Replace,
        MatRef::from_column_major_slice(l_col_major, k, k).transpose(),
        BlockStructure::TriangularUpper,
        MatRef::from_column_major_slice(lhs, k, rows_left),
        BlockStructure::Rectangular,
        ONE,
        par,
    );
}

#[cfg(feature = "parallel")]
pub(in crate::backend) fn tridiag_probe_residual(
    probe_x: &mut Vec<f64>,
    residual: &mut Vec<f64>,
    diag: &[f64],
    offdiag: &[f64],
    eigvals: &[f64],
    u_real: &[f64],
) -> f64 {
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    let n = diag.len();
    if n == 0 {
        return 0.0;
    }
    if probe_x.len() < n {
        let start = probe_x.len();
        probe_x.extend((start..n).map(|j| (j as f64 * GOLDEN_ANGLE).cos()));
    }
    let x = &probe_x[..n];
    residual.clear();
    residual.resize(n, 0.0);

    let mut t_norm_sqr = 0.0;
    let mut x_norm_sqr = 0.0;
    for i in 0..n {
        let xi = x[i];
        x_norm_sqr += xi * xi;
        let di = diag[i];
        t_norm_sqr += di * di;
        let mut acc = di * xi;
        if i > 0 {
            let e = offdiag[i - 1];
            acc += e * x[i - 1];
            t_norm_sqr += e * e;
        }
        if i + 1 < n {
            let e = offdiag[i];
            acc += e * x[i + 1];
            t_norm_sqr += e * e;
        }
        residual[i] = acc;
    }
    for (j, &lam) in eigvals.iter().enumerate() {
        let col = &u_real[j * n..(j + 1) * n];
        let dot: f64 = col.iter().zip(x).map(|(&u, &xv)| u * xv).sum();
        let coeff = lam * dot;
        for (r, &u) in residual.iter_mut().zip(col) {
            *r -= coeff * u;
        }
    }
    let scale = (t_norm_sqr * x_norm_sqr).sqrt();
    if scale > 0.0 {
        residual.iter().map(|r| r * r).sum::<f64>().sqrt() / scale
    } else {
        0.0
    }
}

/// Shifted-Cholesky full-rank certificate for an unsaturated cut (`min(m, n) <= max_bond_dim`).
///
/// Forms `G = A A^H` (when `m <= n`) or `G = A^H A` (when `n < m`), subtracts
/// `delta * I` with `delta = max(svd_epsilon, FULL_RANK_SHIFT_FLOOR)^2 * Tr(G)`,
/// and runs Cholesky. If `G - delta * I` is SPD, every singular value of `A`
/// exceeds `sqrt(delta) >= svd_epsilon * ||A||_F >= svd_epsilon * s_1`, so the
/// exact truncated rank is `min(m, n)` with zero discarded weight, and placing
/// the identity on the smaller side and `A` on the larger side is an exact
/// canonical decomposition with zero numerical error.
#[cfg(feature = "parallel")]
pub(super) fn try_full_rank_no_svd(
    ws: &mut SvdWorkspace,
    a: &[Complex64],
    (m, n, bond_mid): (usize, usize, usize),
    svd_epsilon: f64,
    max_bond_dim: usize,
    sites: (&mut Vec<Complex64>, &mut Vec<Complex64>),
) -> Option<(usize, WeightSide)> {
    use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let dim = m.min(n);
    if m * n < GRAM_SVD_MIN_ELEMS || dim < 2 || dim > max_bond_dim || 4 * bond_mid < dim {
        return None;
    }

    let par = faer::get_global_parallelism();
    let req = cholesky_in_place_scratch::<Complex64>(dim, par, Default::default());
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
            a_mat.adjoint(),
            BlockStructure::Rectangular,
            ONE,
            par,
        );
    } else {
        tri_matmul(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat.adjoint(),
            BlockStructure::Rectangular,
            a_mat,
            BlockStructure::Rectangular,
            ONE,
            par,
        );
    }

    let mut trace = 0.0f64;
    for i in 0..dim {
        let d = gram[i * dim + i].re;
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
        gram[i * dim + i].re -= delta;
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
        left_data.resize(m * m, ZERO);
        left_data.fill(ZERO);
        for i in 0..m {
            left_data[i * m + i] = ONE;
        }
        right_data.resize(m * n, ZERO);
        for c in 0..n {
            let col = &a[c * m..(c + 1) * m];
            for (r, &val) in col.iter().enumerate() {
                right_data[r * n + c] = val;
            }
        }
        Some((m, WeightSide::Right))
    } else {
        left_data.resize(m * n, ZERO);
        for c in 0..n {
            let col = &a[c * m..(c + 1) * m];
            for (r, &val) in col.iter().enumerate() {
                left_data[r * n + c] = val;
            }
        }
        right_data.resize(n * n, ZERO);
        right_data.fill(ZERO);
        for i in 0..n {
            right_data[i * n + i] = ONE;
        }
        Some((n, WeightSide::Left))
    }
}

/// One-sided Gram EVD for a truncating two-site cut (`min(m, n) > max_bond_dim`).
///
/// Forms the lower triangle of the smaller Gram matrix `G = A A^H` (`m <= n`) or
/// `G = A^H A` (`n < m`), tridiagonalizes `G`, solves the real tridiagonal EVD,
/// and back-transforms only the `chi_new` kept eigenvectors into `ws.gram_iso`.
/// Returns `Some((chi_new, actual_weight))` with `ws.result.s` populated when
/// the kept spectrum is safely above the Gram precision floor; returns `None` to
/// fall back to [`svd_faer_into`].
#[cfg(feature = "parallel")]
pub(super) fn try_gram_evd_factor(
    ws: &mut SvdWorkspace,
    a: &[Complex64],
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
        || 4 * bond_mid <= max_bond_dim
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
    let bs = recommended_block_size::<Complex64>(dim, dim);
    let cplx_params = <SelfAdjointEvdParams as Auto<Complex64>>::auto();
    let real_params = <SelfAdjointEvdParams as Auto<f64>>::auto();

    let req = StackReq::any_of(&[
        tridiag::tridiag_in_place_scratch::<Complex64>(dim, par, cplx_params.tridiag.into()),
        self_adjoint_evd_scratch::<f64>(dim, ComputeEigenvectors::Yes, par, real_params.into()),
        apply_block_householder_sequence_on_the_left_in_place_scratch::<Complex64>(
            dim - 1,
            bs,
            k_cap,
        ),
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
            a_mat.adjoint(),
            BlockStructure::Rectangular,
            ONE,
            par,
        ),
        WeightSide::Left => tri_matmul(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_mat.adjoint(),
            BlockStructure::Rectangular,
            a_mat,
            BlockStructure::Rectangular,
            ONE,
            par,
        ),
    }

    let hh = scratch_slice(&mut ws.gram_hh, bs * (dim - 1));
    tridiag::tridiag_in_place(
        MatMut::from_column_major_slice_mut(gram, dim, dim),
        MatMut::from_column_major_slice_mut(hh, bs, dim - 1),
        par,
        stack,
        cplx_params.tridiag.into(),
    );

    ws.gram_diag.resize(dim, 0.0);
    ws.gram_offdiag.resize(dim - 1, 0.0);
    ws.gram_scale.resize(dim, ONE);
    ws.gram_scale[0] = ONE;
    for i in 0..dim {
        ws.gram_diag[i] = gram[i * dim + i].re;
        if i + 1 < dim {
            let sub = gram[i * dim + (i + 1)];
            ws.gram_offdiag[i] = sub.norm();
            let z = sub * ws.gram_scale[i];
            let norm = z.norm();
            ws.gram_scale[i + 1] = if norm > 0.0 { z / norm } else { ONE };
        }
    }

    ws.gram_eigvals.resize(dim, 0.0);
    ws.gram_u_real.resize(dim * dim, 0.0);
    if tridiagonal_self_adjoint_evd(
        DiagRef::from_slice(&ws.gram_diag[..dim]),
        DiagRef::from_slice(&ws.gram_offdiag[..dim - 1]),
        DiagMut::from_slice_mut(&mut ws.gram_eigvals[..dim]),
        Some(MatMut::from_column_major_slice_mut(
            &mut ws.gram_u_real[..dim * dim],
            dim,
            dim,
        )),
        par,
        stack,
        real_params.into(),
    )
    .is_err()
    {
        return None;
    }

    let eigvals = &ws.gram_eigvals[..dim];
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
        &mut ws.gram_probe_x,
        &mut ws.gram_probe_r,
        &ws.gram_diag[..dim],
        &ws.gram_offdiag[..dim - 1],
        eigvals,
        &ws.gram_u_real[..dim * dim],
    ) > SVD_PROBE_TOL
    {
        return None;
    }

    let iso = scratch_slice(&mut ws.gram_iso, dim * chi_new);
    let u_real = &ws.gram_u_real[..dim * dim];
    let scale = &ws.gram_scale[..dim];
    for col in 0..chi_new {
        let src_col = dim - 1 - col;
        let src = &u_real[src_col * dim..(src_col + 1) * dim];
        let dst = &mut iso[col * dim..(col + 1) * dim];
        for row in 0..dim {
            dst[row] = scale[row] * src[row];
        }
    }

    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        MatRef::from_column_major_slice(gram, dim, dim).submatrix(1, 0, dim - 1, dim - 1),
        MatRef::from_column_major_slice(hh, bs, dim - 1),
        Conj::No,
        MatMut::from_column_major_slice_mut(iso, dim, chi_new).subrows_mut(1, dim - 1),
        par,
        stack,
    );

    if !iso.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return None;
    }
    Some((chi_new, actual_weight))
}

/// Write both sites directly from [`try_gram_evd_factor`]'s kept isometry
/// `ws.gram_iso` and the two-site matrix `a` (`m` by `n`, column-major),
/// forming the weighted side with one BLAS-3 GEMM and no division by `S`.
#[cfg(feature = "parallel")]
pub(super) fn write_gram_evd_sites(
    ws: &SvdWorkspace,
    a: &[Complex64],
    m: usize,
    n: usize,
    chi_new: usize,
    weight: WeightSide,
    sites: (&mut Vec<Complex64>, &mut Vec<Complex64>),
) {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef};

    let (left_data, right_data) = sites;
    let bl = m / 2;
    let par = faer::get_global_parallelism();
    let a_mat = MatRef::from_column_major_slice(a, m, n);
    match weight {
        WeightSide::Right => {
            let iso = &ws.gram_iso[..m * chi_new];
            fill_isometry_site_data(left_data, iso, m, bl, chi_new);
            right_data.resize(chi_new * n, ZERO);
            // Row-major right = U^H * A <=> column-major right^T = A^T * U^*.
            let u_mat = MatRef::from_column_major_slice(iso, m, chi_new);
            matmul(
                MatMut::from_column_major_slice_mut(&mut right_data[..chi_new * n], n, chi_new),
                Accum::Replace,
                a_mat.transpose(),
                u_mat.conjugate(),
                ONE,
                par,
            );
        }
        WeightSide::Left => {
            let iso = &ws.gram_iso[..n * chi_new];
            right_data.resize(chi_new * n, ZERO);
            for (dst, &src) in right_data[..chi_new * n].iter_mut().zip(iso) {
                *dst = src.conj();
            }
            left_data.resize(m * chi_new, ZERO);
            // Row-major left = A * V <=> column-major left^T = V^T * A^T.
            let v_mat = MatRef::from_column_major_slice(iso, n, chi_new);
            matmul(
                MatMut::from_column_major_slice_mut(&mut left_data[..m * chi_new], chi_new, m),
                Accum::Replace,
                v_mat.transpose(),
                a_mat.transpose(),
                ONE,
                par,
            );
        }
    }
}
