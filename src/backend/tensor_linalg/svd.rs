//! Thin SVD, residual probe, shifted-Cholesky full-rank certificate, and one-sided
//! Gram EVD, generic over `Complex64` (MPS) and `f64` (MPO).

#[cfg(feature = "parallel")]
use crate::backend::gemm::faer_par;
use crate::linalg::{JacobiWorkspace, SvdResult, svd_jacobi_into};

use super::TensorScalar;
#[cfg(feature = "parallel")]
use super::{
    FAER_SVD_MIN_ELEMS, FULL_RANK_SHIFT_FLOOR, GRAM_EIG_RATIO_FLOOR, GRAM_EPS_THRESHOLD_FLOOR,
    GRAM_SVD_MIN_ELEMS, SVD_PROBE_TOL, WeightSide, ensure_mem_stack, l2_norm, scratch_slice,
    tridiag_probe_residual, truncated_svd_rank,
};

/// Grow-only scratch and result buffers for [`svd_with_workspace`] and
/// [`svd_singular_values_with_workspace`], kept across gates so steady-state
/// cuts allocate nothing.
pub(crate) struct SvdWorkspace<T: TensorScalar> {
    pub(crate) result: SvdResult<T>,
    #[cfg(feature = "parallel")]
    s_scratch: T::SvdDiagScratch,
    #[cfg(feature = "parallel")]
    probe_x: Vec<T>,
    #[cfg(feature = "parallel")]
    probe_residual: Vec<T>,
    #[cfg(feature = "parallel")]
    gram: Vec<T>,
    #[cfg(feature = "parallel")]
    gram_hh: Vec<T>,
    #[cfg(feature = "parallel")]
    gram_diag: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_offdiag: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_eigvals: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_u_real: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_scale: T::GramScaleScratch,
    #[cfg(feature = "parallel")]
    gram_iso: Vec<T>,
    #[cfg(feature = "parallel")]
    gram_probe_x: Vec<f64>,
    #[cfg(feature = "parallel")]
    gram_probe_r: Vec<f64>,
    jacobi: JacobiWorkspace<T>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
}

impl<T: TensorScalar> Default for SvdWorkspace<T> {
    fn default() -> Self {
        Self {
            result: SvdResult::default(),
            #[cfg(feature = "parallel")]
            s_scratch: T::SvdDiagScratch::default(),
            #[cfg(feature = "parallel")]
            probe_x: Vec::new(),
            #[cfg(feature = "parallel")]
            probe_residual: Vec::new(),
            #[cfg(feature = "parallel")]
            gram: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_hh: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_diag: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_offdiag: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_eigvals: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_u_real: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_scale: T::GramScaleScratch::default(),
            #[cfg(feature = "parallel")]
            gram_iso: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_probe_x: Vec::new(),
            #[cfg(feature = "parallel")]
            gram_probe_r: Vec::new(),
            jacobi: JacobiWorkspace::default(),
            #[cfg(feature = "parallel")]
            faer_scratch: None,
        }
    }
}

/// Thin SVD into `ws.result`, reusing `ws`'s scratch allocations.
pub(crate) fn svd_with_workspace<T: TensorScalar>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    m: usize,
    n: usize,
) {
    #[cfg(feature = "parallel")]
    if m * n >= FAER_SVD_MIN_ELEMS {
        let work = m * n * m.min(n);
        let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
        svd_faer_into_par(ws, a, m, n, par);
        return;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, true);
}

/// Thin SVD into `ws.result` on the calling thread (`Par::Seq`), safe inside an
/// outer Rayon loop without nested parallelism.
pub(crate) fn svd_with_workspace_seq<T: TensorScalar>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    m: usize,
    n: usize,
) {
    #[cfg(feature = "parallel")]
    if m * n >= FAER_SVD_MIN_ELEMS {
        svd_faer_into_par(ws, a, m, n, faer::Par::Seq);
        return;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, true);
}

/// Singular values only into `ws.result.s`, skipping singular vector computation.
pub(crate) fn svd_singular_values_with_workspace<'a, T: TensorScalar>(
    ws: &'a mut SvdWorkspace<T>,
    a: &[T],
    m: usize,
    n: usize,
) -> &'a [f64] {
    #[cfg(feature = "parallel")]
    if m * n >= FAER_SVD_MIN_ELEMS {
        let work = m * n * m.min(n);
        let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
        if faer_svd_core(ws, a, m, n, false, false, par) {
            return &ws.result.s;
        }
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, false);
    &ws.result.s
}

/// Singular values only of column-major `a` (`m` by `n`), in descending order.
pub(crate) fn svd_singular_values<T: TensorScalar>(a: &[T], m: usize, n: usize) -> Vec<f64> {
    let mut ws = SvdWorkspace::default();
    svd_singular_values_with_workspace(&mut ws, a, m, n);
    ws.result.s
}

#[cfg(feature = "parallel")]
pub(crate) fn svd_faer_into_par<T: TensorScalar>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    m: usize,
    n: usize,
    par: faer::Par,
) {
    if faer_svd_core(ws, a, m, n, true, true, par) {
        return;
    }
    if faer_svd_core(ws, a, m, n, false, true, par) {
        return;
    }
    svd_jacobi_into(&mut ws.jacobi, &mut ws.result, a, m, n, true);
}

#[cfg(feature = "parallel")]
fn faer_svd_core<T: TensorScalar>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    m: usize,
    n: usize,
    divide_and_conquer: bool,
    compute_vectors: bool,
    par: faer::Par,
) -> bool {
    if !T::run_faer_svd(
        a,
        (m, n),
        (divide_and_conquer, compute_vectors),
        par,
        &mut ws.s_scratch,
        &mut ws.faer_scratch,
        &mut ws.result,
    ) {
        return false;
    }

    if !ws.result.s.iter().all(|x| x.is_finite()) {
        return false;
    }
    if !compute_vectors {
        return true;
    }
    if !(ws.result.u.iter().all(|z| z.is_finite()) && ws.result.vt.iter().all(|z| z.is_finite())) {
        return false;
    }

    probe_residual_with_scratch(&mut ws.probe_x, &mut ws.probe_residual, a, &ws.result)
        <= SVD_PROBE_TOL
}

/// `|A x - U S V^H x| / (|A|_F |x|)` for a deterministic probe `x`.
#[cfg(feature = "parallel")]
fn probe_residual_with_scratch<T: TensorScalar>(
    probe_x: &mut Vec<T>,
    residual: &mut Vec<T>,
    a: &[T],
    r: &SvdResult<T>,
) -> f64 {
    let (m, n) = (r.u_rows, r.vt_cols);
    if m == 0 || n == 0 {
        return 0.0;
    }
    if probe_x.len() < n {
        let start = probe_x.len();
        probe_x.extend((start..n).map(T::probe_entry));
    }
    let x = &probe_x[..n];
    residual.clear();
    residual.resize(m, T::ZERO);
    let mut a_norm_sqr = 0.0;
    let mut x_norm_sqr = 0.0;
    for (col, &xj) in a.chunks_exact(m).zip(x) {
        if !T::IS_COMPLEX {
            x_norm_sqr += xj.norm_sqr();
        }
        for (out, &aij) in residual.iter_mut().zip(col) {
            *out += aij * xj;
            a_norm_sqr += aij.norm_sqr();
        }
    }
    for (g, &sg) in r.s.iter().enumerate() {
        let row = &r.vt[g * n..(g + 1) * n];
        let y = row
            .iter()
            .zip(x)
            .map(|(&v, &xv)| v * xv)
            .sum::<T>()
            .scale_real(sg);
        for (out, &ug) in residual.iter_mut().zip(&r.u[g * m..(g + 1) * m]) {
            *out -= ug * y;
        }
    }
    let x_sq = if T::IS_COMPLEX { n as f64 } else { x_norm_sqr };
    let scale = (a_norm_sqr * x_sq).sqrt();
    if scale > 0.0 {
        l2_norm(residual) / scale
    } else {
        0.0
    }
}

/// Shifted-Cholesky full-rank certificate for an unsaturated cut (`min(m, n) <= max_bond_dim`).
///
/// Forms `G = A A^H` (`m <= n`) or `G = A^H A` (`n < m`), subtracts
/// `delta * I` with `delta = max(svd_epsilon, FULL_RANK_SHIFT_FLOOR)^2 * Tr(G)`,
/// and runs Cholesky. When SPD, every singular value exceeds `svd_epsilon * ||A||_F`,
/// so placing the identity on the smaller side and `A` on the larger side is exact.
#[cfg(feature = "parallel")]
pub(crate) fn try_full_rank_no_svd<T: TensorScalar, const PHYS_DIM: usize>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    (m, n, bond_mid): (usize, usize, usize),
    svd_epsilon: f64,
    max_bond_dim: usize,
    sites: (&mut Vec<T>, &mut Vec<T>),
) -> Option<(usize, WeightSide)> {
    use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
    use faer::{Accum, MatMut, MatRef};

    let dim = m.min(n);
    if m * n < GRAM_SVD_MIN_ELEMS
        || dim < 2
        || dim > max_bond_dim
        || (PHYS_DIM * PHYS_DIM) * bond_mid < dim
    {
        return None;
    }

    let work = m * n * dim;
    let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
    let req = cholesky_in_place_scratch::<T>(dim, par, Default::default());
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
            T::ONE,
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
            T::ONE,
            par,
        );
    }

    let mut trace = 0.0f64;
    for i in 0..dim {
        let d = gram[i * dim + i].real();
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
        gram[i * dim + i].sub_real(delta);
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
        left_data.resize(m * m, T::ZERO);
        left_data.fill(T::ZERO);
        for i in 0..m {
            left_data[i * m + i] = T::ONE;
        }
        right_data.resize(m * n, T::ZERO);
        for c in 0..n {
            let col = &a[c * m..(c + 1) * m];
            for (r, &val) in col.iter().enumerate() {
                right_data[r * n + c] = val;
            }
        }
        Some((m, WeightSide::Right))
    } else {
        left_data.resize(m * n, T::ZERO);
        for c in 0..n {
            let col = &a[c * m..(c + 1) * m];
            for (r, &val) in col.iter().enumerate() {
                left_data[r * n + c] = val;
            }
        }
        right_data.resize(n * n, T::ZERO);
        right_data.fill(T::ZERO);
        for i in 0..n {
            right_data[i * n + i] = T::ONE;
        }
        Some((n, WeightSide::Left))
    }
}

/// One-sided Gram EVD for a truncating two-site cut (`min(m, n) > max_bond_dim`).
#[cfg(feature = "parallel")]
pub(crate) fn try_gram_evd_factor<T: TensorScalar, const PHYS_DIM: usize>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    (m, n, bond_mid): (usize, usize, usize),
    weight: WeightSide,
    svd_epsilon: f64,
    max_bond_dim: usize,
) -> Option<(usize, WeightSide)> {
    let dim = m.min(n);
    if dim <= max_bond_dim || (PHYS_DIM * PHYS_DIM) * bond_mid <= max_bond_dim {
        return None;
    }
    let work = m * n * dim;
    let par = faer_par(if T::IS_COMPLEX { work } else { work >> 2 });
    try_gram_evd_factor_par(ws, a, (m, n), weight, svd_epsilon, max_bond_dim, par)
}

/// Sequential (`Par::Seq`) one-sided Gram EVD for Hastings TEBD, populating both
/// `ws.result.u` (`m x chi_new`, column-major), `ws.result.vt` (`chi_new x n`,
/// row-major), and `ws.result.s` (`min(m, n)`) when `lam_cut / lam_max >= GRAM_EIG_RATIO_FLOOR`.
/// Returns `Some(chi_new)` on success or `None` to fall back to [`svd_with_workspace_seq`].
#[cfg(feature = "parallel")]
pub(crate) fn try_gram_evd_factor_seq(
    ws: &mut SvdWorkspace<num_complex::Complex64>,
    a: &[num_complex::Complex64],
    m: usize,
    n: usize,
    svd_epsilon: f64,
    max_bond_dim: usize,
) -> Option<usize> {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef, Par};
    use num_complex::Complex64;

    let (chi_new, actual_weight) = try_gram_evd_factor_par(
        ws,
        a,
        (m, n),
        WeightSide::Right,
        svd_epsilon,
        max_bond_dim,
        Par::Seq,
    )?;

    let a_mat = MatRef::from_column_major_slice(a, m, n);
    ws.result.u_rows = m;
    ws.result.vt_cols = n;
    ws.result.u.resize(m * chi_new, Complex64::ZERO);
    ws.result.vt.resize(chi_new * n, Complex64::ZERO);

    match actual_weight {
        WeightSide::Right => {
            let u_iso = &ws.gram_iso[..m * chi_new];
            ws.result.u[..m * chi_new].copy_from_slice(u_iso);
            // Row-major W = U^H * A <=> column-major W^T = A^T * U^*.
            let u_mat = MatRef::from_column_major_slice(u_iso, m, chi_new);
            matmul(
                MatMut::from_column_major_slice_mut(&mut ws.result.vt[..chi_new * n], n, chi_new),
                Accum::Replace,
                a_mat.transpose(),
                u_mat.conjugate(),
                Complex64::ONE,
                Par::Seq,
            );
            for (i, row) in ws.result.vt[..chi_new * n].chunks_exact_mut(n).enumerate() {
                let sigma = l2_norm(row);
                if !sigma.is_finite() || sigma <= 0.0 {
                    return None;
                }
                ws.result.s[i] = sigma;
                let inv = 1.0 / sigma;
                for z in row.iter_mut() {
                    *z *= inv;
                }
            }
        }
        WeightSide::Left => {
            let v_iso = &ws.gram_iso[..n * chi_new];
            for (dst, &src) in ws.result.vt[..chi_new * n].iter_mut().zip(v_iso) {
                *dst = src.conj();
            }
            // Column-major W = A * V.
            let v_mat = MatRef::from_column_major_slice(v_iso, n, chi_new);
            matmul(
                MatMut::from_column_major_slice_mut(&mut ws.result.u[..m * chi_new], m, chi_new),
                Accum::Replace,
                a_mat,
                v_mat,
                Complex64::ONE,
                Par::Seq,
            );
            for (i, col) in ws.result.u[..m * chi_new].chunks_exact_mut(m).enumerate() {
                let sigma = l2_norm(col);
                if !sigma.is_finite() || sigma <= 0.0 {
                    return None;
                }
                ws.result.s[i] = sigma;
                let inv = 1.0 / sigma;
                for z in col.iter_mut() {
                    *z *= inv;
                }
            }
        }
    }

    Some(chi_new)
}

#[cfg(feature = "parallel")]
fn try_gram_evd_factor_par<T: TensorScalar>(
    ws: &mut SvdWorkspace<T>,
    a: &[T],
    (m, n): (usize, usize),
    weight: WeightSide,
    svd_epsilon: f64,
    max_bond_dim: usize,
    par: faer::Par,
) -> Option<(usize, WeightSide)> {
    use faer::diag::{DiagMut, DiagRef};
    use faer::dyn_stack::StackReq;
    use faer::linalg::evd::{
        ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd_scratch,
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
    let k_cap = max_bond_dim.min(dim);
    if m * n < GRAM_SVD_MIN_ELEMS || dim < 2 || k_cap == 0 {
        return None;
    }
    let actual_weight = if m < n {
        WeightSide::Right
    } else if n < m {
        WeightSide::Left
    } else {
        weight
    };

    let bs = recommended_block_size::<T>(dim, dim);
    let real_params = <SelfAdjointEvdParams as Auto<f64>>::auto();

    let req = StackReq::any_of(&[
        T::tridiag_scratch_req(dim, par),
        self_adjoint_evd_scratch::<f64>(dim, ComputeEigenvectors::Yes, par, real_params.into()),
        apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(dim - 1, bs, k_cap),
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
            T::ONE,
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
            T::ONE,
            par,
        ),
    }

    let hh = scratch_slice(&mut ws.gram_hh, bs * (dim - 1));
    T::run_tridiag_in_place(gram, hh, dim, bs, par, stack);

    T::extract_tridiag_and_scale(
        gram,
        dim,
        &mut ws.gram_diag,
        &mut ws.gram_offdiag,
        &mut ws.gram_scale,
    );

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
    T::lift_tridiag_eigenvectors(
        &ws.gram_u_real[..dim * dim],
        &ws.gram_scale,
        dim,
        chi_new,
        iso,
    );

    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        MatRef::from_column_major_slice(gram, dim, dim).submatrix(1, 0, dim - 1, dim - 1),
        MatRef::from_column_major_slice(hh, bs, dim - 1),
        Conj::No,
        MatMut::from_column_major_slice_mut(iso, dim, chi_new).subrows_mut(1, dim - 1),
        par,
        stack,
    );

    if !iso.iter().all(|z| z.is_finite()) {
        return None;
    }
    Some((chi_new, actual_weight))
}

/// Write both sites directly from [`try_gram_evd_factor`]'s kept isometry
/// `ws.gram_iso` and the two-site matrix `a` (`m` by `n`, column-major).
#[cfg(feature = "parallel")]
pub(crate) fn write_gram_evd_sites<T: TensorScalar>(
    ws: &SvdWorkspace<T>,
    a: &[T],
    m: usize,
    n: usize,
    chi_new: usize,
    weight: WeightSide,
    sites: (&mut Vec<T>, &mut Vec<T>),
) {
    T::write_gram_evd_pair(&ws.gram_iso, a, (m, n), chi_new, weight, sites);
}
