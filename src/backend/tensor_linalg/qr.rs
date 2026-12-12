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

    /// Direct row-major CholeskyQR2 for a rightward gauge move on `a_row` (`rows` by
    /// `cols` row-major, `rows >= cols`). On `true`, `self.q[..rows * cols]` holds
    /// row-major `Q` (`Q^H Q = I` to `<= 1e-14`), `self.r[..cols * cols]` holds the
    /// column-major lower triangle `L = R^T`, and `self.rank == cols`.
    #[cfg(feature = "parallel")]
    pub(crate) fn try_cholesky_qr_right(&mut self, a_row: &[T], rows: usize, cols: usize) -> bool {
        use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
        use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
        use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
        use faer::{Accum, MatMut, MatRef};

        if rows < cols || cols == 0 || rows * cols < CHOL_QR_MIN_ELEMS {
            return false;
        }
        let work = rows * cols * cols;
        let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
        let req = cholesky_in_place_scratch::<T>(cols, par, Default::default());
        let stack = ensure_mem_stack(&mut self.faer_scratch, req);

        // Viewing row-major A (rows x cols) as column-major gives A^T (cols x rows).
        // G_bar = A^T * (A^T)^H = (A^H A)^* = L1 * L1^H, so R1 = L1^T and Q1^T = L1^{-1} A^T.
        let l1 = scratch_slice(&mut self.chol_l1, cols * cols);
        let a_cm = MatRef::from_column_major_slice(&a_row[..rows * cols], cols, rows);
        tri_matmul(
            MatMut::from_column_major_slice_mut(l1, cols, cols),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_cm,
            BlockStructure::Rectangular,
            a_cm.adjoint(),
            BlockStructure::Rectangular,
            T::ONE,
            par,
        );
        if cholesky_in_place(
            MatMut::from_column_major_slice_mut(l1, cols, cols),
            Default::default(),
            par,
            stack,
            Default::default(),
        )
        .is_err()
        {
            return false;
        }

        let Some(ratio) = chol_diag_ratio(l1, cols) else {
            return false;
        };
        if ratio < CHOL_QR_MIN_DIAG_RATIO {
            return false;
        }

        let q = scratch_slice(&mut self.q, rows * cols);
        q.copy_from_slice(&a_row[..rows * cols]);
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(l1, cols, cols),
            MatMut::from_column_major_slice_mut(q, cols, rows),
            par,
        );

        let r_out = scratch_slice(&mut self.r, cols * cols);
        if ratio < CHOL_QR_SINGLE_PASS_RATIO {
            let l2 = scratch_slice(&mut self.chol_l2, cols * cols);
            let q_cm = MatRef::from_column_major_slice(q, cols, rows);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l2, cols, cols),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_cm,
                BlockStructure::Rectangular,
                q_cm.adjoint(),
                BlockStructure::Rectangular,
                T::ONE,
                par,
            );
            if cholesky_in_place(
                MatMut::from_column_major_slice_mut(l2, cols, cols),
                Default::default(),
                par,
                stack,
                Default::default(),
            )
            .is_err()
                || chol_diag_ratio(l2, cols).is_none_or(|r2| r2 < 0.1)
            {
                return false;
            }
            solve_lower_triangular_in_place(
                MatRef::from_column_major_slice(l2, cols, cols),
                MatMut::from_column_major_slice_mut(q, cols, rows),
                par,
            );
            tri_matmul(
                MatMut::from_column_major_slice_mut(r_out, cols, cols),
                BlockStructure::TriangularLower,
                Accum::Replace,
                MatRef::from_column_major_slice(l1, cols, cols),
                BlockStructure::TriangularLower,
                MatRef::from_column_major_slice(l2, cols, cols),
                BlockStructure::TriangularLower,
                T::ONE,
                par,
            );
        } else {
            r_out.copy_from_slice(l1);
        }

        self.rank = cols;
        #[cfg(test)]
        {
            self.discarded = 0.0;
        }
        true
    }

    /// Direct row-major CholeskyQR2 for a leftward gauge move on `a_row` (`bond` by
    /// `rows` row-major, `rows >= bond`). On `true`, `self.q[..bond * rows]` holds
    /// row-major `Q` (`Q Q^H = I` to `<= 1e-14`), `self.r[..bond * bond]` holds the
    /// column-major lower triangle `L` with `L Q = A`, and `self.rank == bond`.
    #[cfg(feature = "parallel")]
    pub(crate) fn try_cholesky_qr_left(&mut self, a_row: &[T], bond: usize, rows: usize) -> bool {
        use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
        use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
        use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
        use faer::{Accum, MatMut, MatRef};

        if rows < bond || bond == 0 || bond * rows < CHOL_QR_MIN_ELEMS {
            return false;
        }
        let work = bond * rows * bond;
        let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
        let req = cholesky_in_place_scratch::<T>(bond, par, Default::default());
        let stack = ensure_mem_stack(&mut self.faer_scratch, req);

        // M = A * A^H = L1 * L1^H, Q1 = L1^{-1} A.
        let l1 = scratch_slice(&mut self.chol_l1, bond * bond);
        let a_rm = MatRef::from_row_major_slice(&a_row[..bond * rows], bond, rows);
        tri_matmul(
            MatMut::from_column_major_slice_mut(l1, bond, bond),
            BlockStructure::TriangularLower,
            Accum::Replace,
            a_rm,
            BlockStructure::Rectangular,
            a_rm.adjoint(),
            BlockStructure::Rectangular,
            T::ONE,
            par,
        );
        if cholesky_in_place(
            MatMut::from_column_major_slice_mut(l1, bond, bond),
            Default::default(),
            par,
            stack,
            Default::default(),
        )
        .is_err()
        {
            return false;
        }

        let Some(ratio) = chol_diag_ratio(l1, bond) else {
            return false;
        };
        if ratio < CHOL_QR_MIN_DIAG_RATIO {
            return false;
        }

        let q = scratch_slice(&mut self.q, bond * rows);
        q.copy_from_slice(&a_row[..bond * rows]);
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(l1, bond, bond),
            MatMut::from_row_major_slice_mut(q, bond, rows),
            par,
        );

        let r_out = scratch_slice(&mut self.r, bond * bond);
        if ratio < CHOL_QR_SINGLE_PASS_RATIO {
            let l2 = scratch_slice(&mut self.chol_l2, bond * bond);
            let q_rm = MatRef::from_row_major_slice(q, bond, rows);
            tri_matmul(
                MatMut::from_column_major_slice_mut(l2, bond, bond),
                BlockStructure::TriangularLower,
                Accum::Replace,
                q_rm,
                BlockStructure::Rectangular,
                q_rm.adjoint(),
                BlockStructure::Rectangular,
                T::ONE,
                par,
            );
            if cholesky_in_place(
                MatMut::from_column_major_slice_mut(l2, bond, bond),
                Default::default(),
                par,
                stack,
                Default::default(),
            )
            .is_err()
                || chol_diag_ratio(l2, bond).is_none_or(|r2| r2 < 0.1)
            {
                return false;
            }
            solve_lower_triangular_in_place(
                MatRef::from_column_major_slice(l2, bond, bond),
                MatMut::from_row_major_slice_mut(q, bond, rows),
                par,
            );
            tri_matmul(
                MatMut::from_column_major_slice_mut(r_out, bond, bond),
                BlockStructure::TriangularLower,
                Accum::Replace,
                MatRef::from_column_major_slice(l1, bond, bond),
                BlockStructure::TriangularLower,
                MatRef::from_column_major_slice(l2, bond, bond),
                BlockStructure::TriangularLower,
                T::ONE,
                par,
            );
        } else {
            r_out.copy_from_slice(l1);
        }

        self.rank = bond;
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
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let work = k * k * width;
    let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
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
