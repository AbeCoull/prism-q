//! Thin SVD, thin QR, and site fill wrappers for MPS backed by
//! [`crate::backend::tensor_linalg`].

use num_complex::Complex64;

use super::SVD_RESOLUTION;
#[cfg(test)]
pub(super) use crate::backend::tensor_linalg::l2_norm;
pub(crate) use crate::backend::tensor_linalg::{
    WeightSide, scratch_slice, svd_singular_values, svd_singular_values_with_workspace,
    svd_with_workspace, svd_with_workspace_seq, truncated_svd_rank,
};
#[cfg(all(feature = "parallel", test))]
pub(super) use crate::backend::tensor_linalg::{absorb_lower_left, absorb_upper_right};
#[cfg(feature = "parallel")]
pub(super) use crate::backend::tensor_linalg::{
    absorb_upper_right_seq, try_gram_evd_factor_seq, write_gram_evd_sites,
};
pub use crate::linalg::{SvdResult, svd_jacobi};

/// Complex thin SVD workspace used across MPS, TN-BP, supersite, and bMPS.
pub(crate) type SvdWorkspace = crate::backend::tensor_linalg::SvdWorkspace<Complex64>;

/// Complex thin QR workspace used across MPS, TN-BP, supersite, and bMPS.
pub(crate) type ThinQr = crate::backend::tensor_linalg::ThinQr<Complex64>;

/// Thin SVD through faer when the `parallel` feature is on and `m * n >= 256`,
/// one-sided Jacobi otherwise.
#[doc(hidden)]
pub fn svd(a: &[Complex64], m: usize, n: usize) -> SvdResult {
    let mut ws = SvdWorkspace::default();
    svd_with_workspace(&mut ws, a, m, n);
    ws.result
}

/// Compute thin SVD using the faer library (SIMD-accelerated bidiag + D&C).
#[cfg(feature = "parallel")]
#[doc(hidden)]
pub fn svd_faer(a: &[Complex64], m: usize, n: usize) -> SvdResult {
    let mut ws = SvdWorkspace::default();
    crate::backend::tensor_linalg::svd_faer_into_par(
        &mut ws,
        a,
        m,
        n,
        crate::backend::gemm::faer_par(m * n * m.min(n)),
    );
    ws.result
}

/// Most singular values a two-site cut carries: `min(2 * min(bl, br), 4 * bond_mid)`.
pub(super) fn cut_rank(bond_left: usize, bond_mid: usize, bond_right: usize) -> u128 {
    (2 * bond_left.min(bond_right)).min(4 * bond_mid) as u128
}

/// Most singular values any cut of an `n`-site block decomposition carries.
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

#[inline]
pub(super) fn fill_isometry_site_data(
    out: &mut Vec<Complex64>,
    columns: &[Complex64],
    stride: usize,
    bond_left: usize,
    chi: usize,
) {
    crate::backend::tensor_linalg::fill_isometry_left(out, columns, stride, bond_left * 2, chi);
}

#[inline]
pub(super) fn fill_scaled_vt_data(
    out: &mut Vec<Complex64>,
    svd_result: &SvdResult,
    chi: usize,
    physical_dim: usize,
    bond_right: usize,
) {
    crate::backend::tensor_linalg::fill_scaled_vt_right(
        out,
        svd_result,
        chi,
        physical_dim * bond_right,
    );
}

#[inline]
pub(super) fn fill_scaled_u_site_data(
    out: &mut Vec<Complex64>,
    svd_result: &SvdResult,
    bond_left: usize,
    chi: usize,
) {
    crate::backend::tensor_linalg::fill_scaled_u_left(out, svd_result, bond_left * 2, chi);
}

#[inline]
pub(super) fn fill_vt_site_data(
    out: &mut Vec<Complex64>,
    svd_result: &SvdResult,
    chi: usize,
    physical_dim: usize,
    bond_right: usize,
) {
    crate::backend::tensor_linalg::fill_vt_right(out, svd_result, chi, physical_dim * bond_right);
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn try_full_rank_no_svd(
    ws: &mut SvdWorkspace,
    a: &[Complex64],
    dims: (usize, usize, usize),
    svd_epsilon: f64,
    max_bond_dim: usize,
    sites: (&mut Vec<Complex64>, &mut Vec<Complex64>),
) -> Option<(usize, WeightSide)> {
    crate::backend::tensor_linalg::try_full_rank_no_svd::<Complex64, 2>(
        ws,
        a,
        dims,
        svd_epsilon,
        max_bond_dim,
        sites,
    )
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn try_gram_evd_factor(
    ws: &mut SvdWorkspace,
    a: &[Complex64],
    dims: (usize, usize, usize),
    weight: WeightSide,
    svd_epsilon: f64,
    max_bond_dim: usize,
) -> Option<(usize, WeightSide)> {
    crate::backend::tensor_linalg::try_gram_evd_factor::<Complex64, 2>(
        ws,
        a,
        dims,
        weight,
        svd_epsilon,
        max_bond_dim,
    )
}
