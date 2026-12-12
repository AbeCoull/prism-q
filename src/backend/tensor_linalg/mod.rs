//! Shared dense tensor linear algebra and canonical form helpers for MPS (`Complex64`)
//! and MPO (`f64`) chains.

mod canonical;
mod qr;
mod svd;

use num_complex::Complex64;

#[cfg(feature = "parallel")]
use crate::backend::gemm::faer_par;
use crate::backend::gemm::{gemm_nh, gemm_nn, gemm_nn_f64, gemm_nt_f64};
use crate::linalg::{JacobiScalar, SvdResult};

#[cfg(test)]
pub(crate) use canonical::shift_center_right;
pub(crate) use canonical::{
    CanonicalScratch, ChainSite, establish_center, invalidate_center_unless, move_center,
    prepare_center, shift_center_left,
};
pub(crate) use qr::ThinQr;
#[cfg(feature = "parallel")]
pub(crate) use qr::{absorb_lower_left, absorb_upper_right};
pub(crate) use svd::{
    SvdWorkspace, svd_singular_values, svd_singular_values_with_workspace, svd_with_workspace,
    svd_with_workspace_seq,
};
#[cfg(feature = "parallel")]
pub(crate) use svd::{
    svd_faer_into_par, try_full_rank_no_svd, try_gram_evd_factor, write_gram_evd_sites,
};

/// Element count from which thin SVD switches from Jacobi to faer.
#[cfg(feature = "parallel")]
pub(super) const FAER_SVD_MIN_ELEMS: usize = 256;

/// Orthogonalization passes a column gets before it is accepted or dropped.
pub(super) const QR_MAX_PASSES: usize = 3;

/// Element count from which [`ThinQr`] tries direct BLAS-3 CholeskyQR2 on the
/// row-major site tensor before falling back to Householder QR.
#[cfg(feature = "parallel")]
pub(super) const CHOL_QR_MIN_ELEMS: usize = 4096;

/// Minimum Cholesky diagonal ratio `min(diag(L)) / max(diag(L))` admitted by
/// CholeskyQR2 (`cond(A) <= 1e6`). Below this, Householder QR takes over.
#[cfg(feature = "parallel")]
pub(super) const CHOL_QR_MIN_DIAG_RATIO: f64 = 1e-6;

/// Cholesky diagonal ratio above which one pass already holds `|Q^H Q - I| <= 1e-14`.
#[cfg(feature = "parallel")]
pub(super) const CHOL_QR_SINGLE_PASS_RATIO: f64 = 0.95;

/// Element count from which [`try_gram_evd_factor`] tries one-sided Gram EVD.
#[cfg(feature = "parallel")]
pub(super) const GRAM_SVD_MIN_ELEMS: usize = 4096;

/// Minimum squared singular-value ratio `lambda_cut / lambda_max` admitted by
/// one-sided Gram EVD (`s_cut / s_max >= 3.16e-6`, leaving at least 5 digits on the
/// smallest kept eigenvalue and full `f64` Frobenius accuracy on `U (U^H A)`).
#[cfg(feature = "parallel")]
pub(super) const GRAM_EIG_RATIO_FLOOR: f64 = 1e-11;

/// Minimum `svd_epsilon` at which a threshold cut (`chi_new < max_bond_dim`)
/// can be decided directly from squared Gram eigenvalues (`eps^2 >= 1e-10 >> u`).
#[cfg(feature = "parallel")]
pub(super) const GRAM_EPS_THRESHOLD_FLOOR: f64 = 1e-5;

/// Relative shift floor used by the shifted-Cholesky full-rank certificate.
#[cfg(feature = "parallel")]
pub(super) const FULL_RANK_SHIFT_FLOOR: f64 = 1e-7;

/// Largest probe residual a faer factorization may leave before the next
/// fallback recomputes it.
#[cfg(feature = "parallel")]
pub(super) const SVD_PROBE_TOL: f64 = 1e-12;

/// A pass leaving the residual above this fraction of its norm before the
/// pass has cancelled little, so the direction has settled.
pub(super) const QR_PASS_RETAIN: f64 = 0.5;

/// Relative floor below which a column adds no direction to `Q`.
pub(super) const QR_RANK_REL_TOL: f64 = 1e-14;

#[cfg(feature = "parallel")]
pub(super) const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

/// Which site of an adjacent pair carries the singular weight after a
/// two-site update. The partner comes out an isometry, so the weight site is
/// the orthogonality center the update leaves behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeightSide {
    Left,
    Right,
}

#[cfg(feature = "parallel")]
pub(crate) trait FaerScalarBound: faer::traits::ComplexField<Real = f64> {}

#[cfg(feature = "parallel")]
impl FaerScalarBound for Complex64 {}

#[cfg(feature = "parallel")]
impl FaerScalarBound for f64 {}

#[cfg(not(feature = "parallel"))]
pub(crate) trait FaerScalarBound {}

#[cfg(not(feature = "parallel"))]
impl FaerScalarBound for Complex64 {}

#[cfg(not(feature = "parallel"))]
impl FaerScalarBound for f64 {}

/// Scalar contract monomorphized over `Complex64` (MPS) and `f64` (MPO).
pub(crate) trait TensorScalar: JacobiScalar + FaerScalarBound + std::iter::Sum {
    const IS_COMPLEX: bool;
    /// Element count from which [`ThinQr::factorize`] switches from Gram-Schmidt to faer QR.
    #[cfg(feature = "parallel")]
    const QR_FAER_MIN_ELEMS: usize;

    #[cfg(feature = "parallel")]
    type SvdDiagScratch: Default;
    #[cfg(feature = "parallel")]
    type GramScaleScratch: Default;

    #[cfg(feature = "parallel")]
    fn real(self) -> f64;
    fn from_real(x: f64) -> Self;
    #[cfg(feature = "parallel")]
    fn sub_real(&mut self, delta: f64);
    #[cfg(feature = "parallel")]
    fn is_finite(self) -> bool;

    #[cfg(feature = "parallel")]
    fn probe_entry(j: usize) -> Self;

    fn gemm_nn(out: &mut [Self], x: &[Self], y: &[Self], m: usize, k: usize, n: usize);
    fn gemm_nh(out: &mut [Self], x: &[Self], y: &[Self], m: usize, k: usize, n: usize);

    #[cfg(feature = "parallel")]
    fn run_faer_svd(
        a: &[Self],
        dims: (usize, usize),
        opts: (bool, bool),
        par: faer::Par,
        s_scratch: &mut Self::SvdDiagScratch,
        faer_scratch: &mut Option<faer::dyn_stack::MemBuffer>,
        result: &mut SvdResult<Self>,
    ) -> bool;

    #[cfg(feature = "parallel")]
    fn run_tridiag_in_place(
        gram: &mut [Self],
        hh: &mut [Self],
        dim: usize,
        bs: usize,
        par: faer::Par,
        stack: &mut faer::dyn_stack::MemStack,
    );

    #[cfg(feature = "parallel")]
    fn tridiag_scratch_req(dim: usize, par: faer::Par) -> faer::dyn_stack::StackReq;

    #[cfg(feature = "parallel")]
    fn extract_tridiag_and_scale(
        gram: &[Self],
        dim: usize,
        diag: &mut Vec<f64>,
        offdiag: &mut Vec<f64>,
        scale: &mut Self::GramScaleScratch,
    );

    #[cfg(feature = "parallel")]
    fn lift_tridiag_eigenvectors(
        u_real: &[f64],
        scale: &Self::GramScaleScratch,
        dim: usize,
        chi_new: usize,
        iso: &mut [Self],
    );

    #[cfg(feature = "parallel")]
    fn write_gram_evd_pair(
        iso: &[Self],
        a: &[Self],
        dims: (usize, usize),
        chi_new: usize,
        weight: WeightSide,
        sites: (&mut Vec<Self>, &mut Vec<Self>),
    );
}

impl TensorScalar for Complex64 {
    const IS_COMPLEX: bool = true;
    // Swept on `mps/brickwork_d24`: the 64 by 256 class and up gains 7% to 9% on
    // cap-256 rows, while 128 by 64 (8192) sent to faer costs 9% to 15% on cap-64 rows.
    #[cfg(feature = "parallel")]
    const QR_FAER_MIN_ELEMS: usize = 16384;

    #[cfg(feature = "parallel")]
    type SvdDiagScratch = Vec<Complex64>;
    #[cfg(feature = "parallel")]
    type GramScaleScratch = Vec<Complex64>;

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn real(self) -> f64 {
        self.re
    }

    #[inline(always)]
    fn from_real(x: f64) -> Self {
        Complex64::new(x, 0.0)
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn sub_real(&mut self, delta: f64) {
        self.re -= delta;
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn probe_entry(j: usize) -> Self {
        Complex64::from_polar(1.0, j as f64 * GOLDEN_ANGLE)
    }

    #[inline(always)]
    fn gemm_nn(out: &mut [Self], x: &[Self], y: &[Self], m: usize, k: usize, n: usize) {
        gemm_nn(out, x, y, m, k, n);
    }

    #[inline(always)]
    fn gemm_nh(out: &mut [Self], x: &[Self], y: &[Self], m: usize, k: usize, n: usize) {
        gemm_nh(out, x, y, m, k, n);
    }

    #[cfg(feature = "parallel")]
    fn run_faer_svd(
        a: &[Self],
        (m, n): (usize, usize),
        (divide_and_conquer, compute_vectors): (bool, bool),
        par: faer::Par,
        s_scratch: &mut Self::SvdDiagScratch,
        faer_scratch: &mut Option<faer::dyn_stack::MemBuffer>,
        result: &mut SvdResult<Self>,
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
        let stack = ensure_mem_stack(faer_scratch, req);

        s_scratch.resize(k, Self::ZERO);
        result.s.resize(k, 0.0);

        let ok = if compute_vectors {
            result.u_rows = m;
            result.vt_cols = n;
            result.u.resize(m * k, Self::ZERO);
            result.vt.resize(k * n, Self::ZERO);
            faer_svd::svd(
                MatRef::from_column_major_slice(a, m, n),
                DiagMut::from_slice_mut(&mut s_scratch[..k]),
                Some(MatMut::from_column_major_slice_mut(
                    &mut result.u[..m * k],
                    m,
                    k,
                )),
                // faer writes column-major V (n x k); indexing (j, i) at i * n + j matches
                // row-major V^H (k x n) once conjugated in place below.
                Some(MatMut::from_column_major_slice_mut(
                    &mut result.vt[..k * n],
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
                DiagMut::from_slice_mut(&mut s_scratch[..k]),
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

        for (dst, src) in result.s[..k].iter_mut().zip(&s_scratch[..k]) {
            *dst = src.re;
        }
        if compute_vectors {
            for z in &mut result.vt[..k * n] {
                *z = z.conj();
            }
        }
        true
    }

    #[cfg(feature = "parallel")]
    fn run_tridiag_in_place(
        gram: &mut [Self],
        hh: &mut [Self],
        dim: usize,
        bs: usize,
        par: faer::Par,
        stack: &mut faer::dyn_stack::MemStack,
    ) {
        use faer::linalg::evd::{SelfAdjointEvdParams, tridiag};
        use faer::{Auto, MatMut};

        let params = <SelfAdjointEvdParams as Auto<Complex64>>::auto();
        tridiag::tridiag_in_place(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            MatMut::from_column_major_slice_mut(hh, bs, dim - 1),
            par,
            stack,
            params.tridiag.into(),
        );
    }

    #[cfg(feature = "parallel")]
    fn tridiag_scratch_req(dim: usize, par: faer::Par) -> faer::dyn_stack::StackReq {
        use faer::Auto;
        use faer::linalg::evd::{SelfAdjointEvdParams, tridiag};

        let params = <SelfAdjointEvdParams as Auto<Complex64>>::auto();
        tridiag::tridiag_in_place_scratch::<Complex64>(dim, par, params.tridiag.into())
    }

    #[cfg(feature = "parallel")]
    fn extract_tridiag_and_scale(
        gram: &[Self],
        dim: usize,
        diag: &mut Vec<f64>,
        offdiag: &mut Vec<f64>,
        scale: &mut Self::GramScaleScratch,
    ) {
        diag.resize(dim, 0.0);
        offdiag.resize(dim - 1, 0.0);
        scale.resize(dim, Self::ONE);
        scale[0] = Self::ONE;
        for i in 0..dim {
            diag[i] = gram[i * dim + i].re;
            if i + 1 < dim {
                let sub = gram[i * dim + (i + 1)];
                offdiag[i] = sub.norm();
                let z = sub * scale[i];
                let norm = z.norm();
                scale[i + 1] = if norm > 0.0 { z / norm } else { Self::ONE };
            }
        }
    }

    #[cfg(feature = "parallel")]
    fn lift_tridiag_eigenvectors(
        u_real: &[f64],
        scale: &Self::GramScaleScratch,
        dim: usize,
        chi_new: usize,
        iso: &mut [Self],
    ) {
        let scale = &scale[..dim];
        for col in 0..chi_new {
            let src_col = dim - 1 - col;
            let src = &u_real[src_col * dim..(src_col + 1) * dim];
            let dst = &mut iso[col * dim..(col + 1) * dim];
            for row in 0..dim {
                dst[row] = scale[row] * src[row];
            }
        }
    }

    #[cfg(feature = "parallel")]
    fn write_gram_evd_pair(
        iso: &[Self],
        a: &[Self],
        (m, n): (usize, usize),
        chi_new: usize,
        weight: WeightSide,
        (left_data, right_data): (&mut Vec<Self>, &mut Vec<Self>),
    ) {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};

        let par = faer_par(m * n * chi_new);
        let a_mat = MatRef::from_column_major_slice(a, m, n);
        match weight {
            WeightSide::Right => {
                let iso = &iso[..m * chi_new];
                fill_isometry_left(left_data, iso, m, m, chi_new);
                right_data.resize(chi_new * n, Self::ZERO);
                // Row-major right = U^H * A <=> column-major right^T = A^T * U^*.
                let u_mat = MatRef::from_column_major_slice(iso, m, chi_new);
                matmul(
                    MatMut::from_column_major_slice_mut(&mut right_data[..chi_new * n], n, chi_new),
                    Accum::Replace,
                    a_mat.transpose(),
                    u_mat.conjugate(),
                    Self::ONE,
                    par,
                );
            }
            WeightSide::Left => {
                let iso = &iso[..n * chi_new];
                right_data.resize(chi_new * n, Self::ZERO);
                for (dst, &src) in right_data[..chi_new * n].iter_mut().zip(iso) {
                    *dst = src.conj();
                }
                left_data.resize(m * chi_new, Self::ZERO);
                // Row-major left = A * V <=> column-major left^T = V^T * A^T.
                let v_mat = MatRef::from_column_major_slice(iso, n, chi_new);
                matmul(
                    MatMut::from_column_major_slice_mut(&mut left_data[..m * chi_new], chi_new, m),
                    Accum::Replace,
                    v_mat.transpose(),
                    a_mat.transpose(),
                    Self::ONE,
                    par,
                );
            }
        }
    }
}

impl TensorScalar for f64 {
    const IS_COMPLEX: bool = false;
    #[cfg(feature = "parallel")]
    const QR_FAER_MIN_ELEMS: usize = 4096;

    #[cfg(feature = "parallel")]
    type SvdDiagScratch = ();
    #[cfg(feature = "parallel")]
    type GramScaleScratch = ();

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn real(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_real(x: f64) -> Self {
        x
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn sub_real(&mut self, delta: f64) {
        *self -= delta;
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn probe_entry(j: usize) -> Self {
        (j as f64 * GOLDEN_ANGLE).cos()
    }

    #[inline(always)]
    fn gemm_nn(out: &mut [Self], x: &[Self], y: &[Self], m: usize, k: usize, n: usize) {
        gemm_nn_f64(out, x, y, m, k, n);
    }

    #[inline(always)]
    fn gemm_nh(out: &mut [Self], x: &[Self], y: &[Self], m: usize, k: usize, n: usize) {
        gemm_nt_f64(out, x, y, m, k, n);
    }

    #[cfg(feature = "parallel")]
    fn run_faer_svd(
        a: &[Self],
        (m, n): (usize, usize),
        (divide_and_conquer, compute_vectors): (bool, bool),
        par: faer::Par,
        _s_scratch: &mut Self::SvdDiagScratch,
        faer_scratch: &mut Option<faer::dyn_stack::MemBuffer>,
        result: &mut SvdResult<Self>,
    ) -> bool {
        use faer::diag::DiagMut;
        use faer::linalg::svd::{self as faer_svd, ComputeSvdVectors, SvdParams};
        use faer::{Auto, MatMut, MatRef};

        let k = m.min(n);
        let mut params = <SvdParams as Auto<f64>>::auto();
        if !divide_and_conquer {
            params.recursion_threshold = usize::MAX;
        }
        let vec_mode = if compute_vectors {
            ComputeSvdVectors::Thin
        } else {
            ComputeSvdVectors::No
        };
        let req = faer_svd::svd_scratch::<f64>(m, n, vec_mode, vec_mode, par, params.into());
        let stack = ensure_mem_stack(faer_scratch, req);

        result.s.resize(k, 0.0);

        if compute_vectors {
            result.u_rows = m;
            result.vt_cols = n;
            result.u.resize(m * k, 0.0);
            result.vt.resize(k * n, 0.0);
            faer_svd::svd(
                MatRef::from_column_major_slice(a, m, n),
                DiagMut::from_slice_mut(&mut result.s[..k]),
                Some(MatMut::from_column_major_slice_mut(
                    &mut result.u[..m * k],
                    m,
                    k,
                )),
                // faer writes column-major V (n x k), which equals row-major V^T (k x n).
                Some(MatMut::from_column_major_slice_mut(
                    &mut result.vt[..k * n],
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
                DiagMut::from_slice_mut(&mut result.s[..k]),
                None,
                None,
                par,
                stack,
                params.into(),
            )
            .is_ok()
        }
    }

    #[cfg(feature = "parallel")]
    fn run_tridiag_in_place(
        gram: &mut [Self],
        hh: &mut [Self],
        dim: usize,
        bs: usize,
        par: faer::Par,
        stack: &mut faer::dyn_stack::MemStack,
    ) {
        use faer::linalg::evd::{SelfAdjointEvdParams, tridiag};
        use faer::{Auto, MatMut};

        let params = <SelfAdjointEvdParams as Auto<f64>>::auto();
        tridiag::tridiag_in_place(
            MatMut::from_column_major_slice_mut(gram, dim, dim),
            MatMut::from_column_major_slice_mut(hh, bs, dim - 1),
            par,
            stack,
            params.tridiag.into(),
        );
    }

    #[cfg(feature = "parallel")]
    fn tridiag_scratch_req(dim: usize, par: faer::Par) -> faer::dyn_stack::StackReq {
        use faer::Auto;
        use faer::linalg::evd::{SelfAdjointEvdParams, tridiag};

        let params = <SelfAdjointEvdParams as Auto<f64>>::auto();
        tridiag::tridiag_in_place_scratch::<f64>(dim, par, params.tridiag.into())
    }

    #[cfg(feature = "parallel")]
    fn extract_tridiag_and_scale(
        gram: &[Self],
        dim: usize,
        diag: &mut Vec<f64>,
        offdiag: &mut Vec<f64>,
        _scale: &mut Self::GramScaleScratch,
    ) {
        diag.resize(dim, 0.0);
        offdiag.resize(dim - 1, 0.0);
        for i in 0..dim {
            diag[i] = gram[i * dim + i];
            if i + 1 < dim {
                offdiag[i] = gram[i * dim + (i + 1)];
            }
        }
    }

    #[cfg(feature = "parallel")]
    fn lift_tridiag_eigenvectors(
        u_real: &[f64],
        _scale: &Self::GramScaleScratch,
        dim: usize,
        chi_new: usize,
        iso: &mut [Self],
    ) {
        for col in 0..chi_new {
            let src_col = dim - 1 - col;
            let src = &u_real[src_col * dim..(src_col + 1) * dim];
            iso[col * dim..(col + 1) * dim].copy_from_slice(src);
        }
    }

    #[cfg(feature = "parallel")]
    fn write_gram_evd_pair(
        iso: &[Self],
        a: &[Self],
        (m, n): (usize, usize),
        chi_new: usize,
        weight: WeightSide,
        (left_data, right_data): (&mut Vec<Self>, &mut Vec<Self>),
    ) {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};

        let par = faer_par(m * n * chi_new);
        let a_mat = MatRef::from_column_major_slice(a, m, n);
        match weight {
            WeightSide::Right => {
                let iso = &iso[..m * chi_new];
                fill_isometry_left(left_data, iso, m, m, chi_new);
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
                let iso = &iso[..n * chi_new];
                right_data.resize(chi_new * n, 0.0);
                right_data[..chi_new * n].copy_from_slice(iso);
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
}

/// Return a length-`len` window of `buf`, growing it only past its high-water
/// mark, so a steady-state call allocates and clears nothing. Callers
/// overwrite every element of the window before reading it.
#[inline(always)]
pub(crate) fn scratch_slice<T: Copy + Default>(buf: &mut Vec<T>, len: usize) -> &mut [T] {
    if buf.len() < len {
        buf.resize(len, T::default());
    }
    &mut buf[..len]
}

#[inline]
pub(crate) fn l2_norm<T: TensorScalar>(v: &[T]) -> f64 {
    v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

pub(crate) fn truncated_svd_rank(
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

#[cfg(feature = "parallel")]
pub(crate) fn ensure_mem_stack(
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

#[cfg(feature = "parallel")]
pub(crate) fn tridiag_probe_residual(
    probe_x: &mut Vec<f64>,
    residual: &mut Vec<f64>,
    diag: &[f64],
    offdiag: &[f64],
    eigvals: &[f64],
    u_real: &[f64],
) -> f64 {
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

/// Reshape `chi` orthonormal columns of column-major `columns` (column stride `stride`)
/// into row-major `(total_rows, chi)` site storage.
pub(crate) fn fill_isometry_left<T: TensorScalar>(
    out: &mut Vec<T>,
    columns: &[T],
    stride: usize,
    total_rows: usize,
    chi: usize,
) {
    out.resize(total_rows * chi, T::ZERO);
    const TILE: usize = 16;
    for r0 in (0..total_rows).step_by(TILE) {
        let r_end = (r0 + TILE).min(total_rows);
        for c0 in (0..chi).step_by(TILE) {
            let c_end = (c0 + TILE).min(chi);
            for r in r0..r_end {
                let dst = &mut out[r * chi + c0..r * chi + c_end];
                for (offset, d) in dst.iter_mut().enumerate() {
                    *d = columns[(c0 + offset) * stride + r];
                }
            }
        }
    }
}

/// Write `U * diag(S)` into row-major `(total_rows, chi)` site storage.
pub(crate) fn fill_scaled_u_left<T: TensorScalar>(
    out: &mut Vec<T>,
    svd_result: &SvdResult<T>,
    total_rows: usize,
    chi: usize,
) {
    let stride = svd_result.u_rows;
    out.resize(total_rows * chi, T::ZERO);
    const TILE: usize = 16;
    for r0 in (0..total_rows).step_by(TILE) {
        let r_end = (r0 + TILE).min(total_rows);
        for c0 in (0..chi).step_by(TILE) {
            let c_end = (c0 + TILE).min(chi);
            for r in r0..r_end {
                let dst = &mut out[r * chi + c0..r * chi + c_end];
                for (offset, d) in dst.iter_mut().enumerate() {
                    let gamma = c0 + offset;
                    *d = svd_result.u[gamma * stride + r].scale_real(svd_result.s[gamma]);
                }
            }
        }
    }
}

/// Write the first `chi` rows of `V^H` (each of width `row_len`) into right site storage.
pub(crate) fn fill_vt_right<T: TensorScalar>(
    out: &mut Vec<T>,
    svd_result: &SvdResult<T>,
    chi: usize,
    row_len: usize,
) {
    out.resize(chi * row_len, T::ZERO);
    if svd_result.vt_cols == row_len {
        out.copy_from_slice(&svd_result.vt[..chi * row_len]);
    } else {
        for gamma in 0..chi {
            let src = gamma * svd_result.vt_cols;
            out[gamma * row_len..(gamma + 1) * row_len]
                .copy_from_slice(&svd_result.vt[src..src + row_len]);
        }
    }
}

/// Write `diag(S) * V^H` (first `chi` rows of width `row_len`) into right site storage.
pub(crate) fn fill_scaled_vt_right<T: TensorScalar>(
    out: &mut Vec<T>,
    svd_result: &SvdResult<T>,
    chi: usize,
    row_len: usize,
) {
    out.resize(chi * row_len, T::ZERO);
    for gamma in 0..chi {
        let s = svd_result.s[gamma];
        let src = &svd_result.vt[gamma * svd_result.vt_cols..gamma * svd_result.vt_cols + row_len];
        let dst = &mut out[gamma * row_len..(gamma + 1) * row_len];
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = v.scale_real(s);
        }
    }
}
