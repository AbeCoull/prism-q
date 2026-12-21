//! Exact observable expectation evaluators on fermionic Gaussian superpositions.

use num_complex::Complex64;

use crate::pauli::{PauliAxis, PauliTerm};

use super::compress::{GramCache, build_gram_exact, upper_idx};
use super::lower::majorana_ortho_from_blocks;
use super::overlap::overlap_complex;
use super::pfaffian::PfaffianScratch;
use super::ratios::{diag_2q_ratio_from_inv, fermionic_bilinear_ratio_from_inv, z_ratio_from_inv};
use super::state::{BranchScratch, GaussianBranch};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const I: Complex64 = Complex64::new(0.0, 1.0);

/// Ensure `GramCache` is populated with live `W_{rs}` for `O(R^2)` observable queries.
pub fn ensure_observable_cache(branches: &[GaussianBranch], cache: &mut GramCache) {
    if !cache.inv_valid || cache.r_len != branches.len() {
        cache.rebuild_exact(branches);
    }
}

/// Exact `<psi | Z_q | psi> / <psi | psi>` in `O(R^2)` from cached `W_{rs}`.
pub fn expectation_z(
    branches: &[GaussianBranch],
    coeffs: &[Complex64],
    q: usize,
    cache: &mut GramCache,
) -> f64 {
    if branches.is_empty() {
        return 0.0;
    }
    if branches.len() == 1 {
        return branches[0].magnetization(q);
    }
    ensure_observable_cache(branches, cache);
    let r_len = branches.len();
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut pf_scratch = PfaffianScratch::with_capacity(2 * branches[0].n);

    for r in 0..r_len {
        for s in r..r_len {
            let weight = coeffs[r].conj() * coeffs[s];
            let ov = cache.gram[r * r_len + s];
            let mult = if r == s { 1.0 } else { 2.0 };
            den += mult * (weight * ov).re;

            let mat_elem = if let Some(pinv) = &cache.pairs[upper_idx(r, s, r_len)]
                && pinv.invertible
            {
                pinv.ov * z_ratio_from_inv(&branches[r], &branches[s], &pinv.meta, &pinv.inv_w, q)
            } else {
                let mut bs = branches[s].clone();
                bs.apply_z(q);
                overlap_complex(&branches[r], &bs, &mut pf_scratch)
            };
            num += mult * (weight * mat_elem).re;
        }
    }
    if den.abs() > 1e-30 { num / den } else { 0.0 }
}

/// Exact `<psi | Z_p Z_q | psi> / <psi | psi>` (`p != q`) in `O(R^2)` from cached `W_{rs}`.
pub fn expectation_zz(
    branches: &[GaussianBranch],
    coeffs: &[Complex64],
    p: usize,
    q: usize,
    cache: &mut GramCache,
) -> f64 {
    debug_assert_ne!(p, q);
    if branches.is_empty() {
        return 0.0;
    }
    ensure_observable_cache(branches, cache);
    let r_len = branches.len();
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut pf_scratch = PfaffianScratch::with_capacity(2 * branches[0].n);

    for r in 0..r_len {
        for s in r..r_len {
            let weight = coeffs[r].conj() * coeffs[s];
            let ov = cache.gram[r * r_len + s];
            let mult = if r == s { 1.0 } else { 2.0 };
            den += mult * (weight * ov).re;

            let mat_elem = if let Some(pinv) = &cache.pairs[upper_idx(r, s, r_len)]
                && pinv.invertible
            {
                let ratio = diag_2q_ratio_from_inv(
                    &branches[r],
                    &branches[s],
                    &pinv.meta,
                    &pinv.inv_w,
                    p,
                    [ONE, -ONE],
                    q,
                    [ONE, -ONE],
                    &mut pf_scratch,
                );
                pinv.ov * ratio
            } else {
                let mut bs = branches[s].clone();
                bs.apply_z(p);
                bs.apply_z(q);
                overlap_complex(&branches[r], &bs, &mut pf_scratch)
            };
            num += mult * (weight * mat_elem).re;
        }
    }
    if den.abs() > 1e-30 { num / den } else { 0.0 }
}

/// Exact arbitrary weight-`O(n)` non-local Jordan-Wigner string expectation
/// `<psi | A_i Z_{i+1}..Z_{j-1} B_j | psi> / <psi | psi>` (`i < j`, `A, B in {X, Y}`)
/// in `O(R^2)` from cached `W_{rs}`, with exact unitary Gaussian fallback for singular pairs.
pub fn expectation_jw_string(
    branches: &[GaussianBranch],
    coeffs: &[Complex64],
    i: usize,
    j: usize,
    axis_i: PauliAxis,
    axis_j: PauliAxis,
    cache: &mut GramCache,
) -> f64 {
    assert!(i < j, "JW string requires i < j");
    assert!(
        matches!(axis_i, PauliAxis::X | PauliAxis::Y)
            && matches!(axis_j, PauliAxis::X | PauliAxis::Y),
        "JW string endpoints must be X or Y"
    );
    if branches.is_empty() {
        return 0.0;
    }

    if branches.len() == 1 {
        let m = 2 * branches[0].n;
        let g = &branches[0].gamma;
        return match (axis_i, axis_j) {
            (PauliAxis::X, PauliAxis::X) => g[(2 * i + 1) * m + (2 * j)],
            (PauliAxis::Y, PauliAxis::Y) => -g[(2 * i) * m + (2 * j + 1)],
            (PauliAxis::X, PauliAxis::Y) => g[(2 * i + 1) * m + (2 * j + 1)],
            (PauliAxis::Y, PauliAxis::X) => -g[(2 * i) * m + (2 * j)],
            _ => unreachable!(),
        };
    }

    ensure_observable_cache(branches, cache);
    let r_len = branches.len();
    let n = branches[0].n;

    let (g_op, h_op) = match (axis_i, axis_j) {
        (PauliAxis::X, PauliAxis::X) => ([[ZERO, ONE], [ONE, ZERO]], [[ZERO, ONE], [ONE, ZERO]]),
        (PauliAxis::Y, PauliAxis::Y) => ([[ZERO, -ONE], [-ONE, ZERO]], [[ZERO, ONE], [ONE, ZERO]]),
        (PauliAxis::X, PauliAxis::Y) => ([[ZERO, -I], [I, ZERO]], [[ZERO, -I], [I, ZERO]]),
        (PauliAxis::Y, PauliAxis::X) => ([[ZERO, -I], [I, ZERO]], [[ZERO, I], [-I, ZERO]]),
        _ => unreachable!(),
    };
    let ortho_op = majorana_ortho_from_blocks(&g_op, &h_op);

    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut pf_scratch = PfaffianScratch::with_capacity(2 * n);
    let mut b_scratch = BranchScratch::with_qubits(n);

    for r in 0..r_len {
        for s in r..r_len {
            let weight = coeffs[r].conj() * coeffs[s];
            let ov = cache.gram[r * r_len + s];
            let mult = if r == s { 1.0 } else { 2.0 };
            den += mult * (weight * ov).re;

            let mat_elem = if let Some(pinv) = &cache.pairs[upper_idx(r, s, r_len)]
                && pinv.invertible
            {
                let cc = fermionic_bilinear_ratio_from_inv(
                    &branches[r],
                    &branches[s],
                    &pinv.meta,
                    &pinv.inv_w,
                    i,
                    false,
                    j,
                    false,
                    &mut pf_scratch,
                );
                let cd = fermionic_bilinear_ratio_from_inv(
                    &branches[r],
                    &branches[s],
                    &pinv.meta,
                    &pinv.inv_w,
                    i,
                    false,
                    j,
                    true,
                    &mut pf_scratch,
                );
                let dc = fermionic_bilinear_ratio_from_inv(
                    &branches[r],
                    &branches[s],
                    &pinv.meta,
                    &pinv.inv_w,
                    i,
                    true,
                    j,
                    false,
                    &mut pf_scratch,
                );
                let dd = fermionic_bilinear_ratio_from_inv(
                    &branches[r],
                    &branches[s],
                    &pinv.meta,
                    &pinv.inv_w,
                    i,
                    true,
                    j,
                    true,
                    &mut pf_scratch,
                );

                let ratio = match (axis_i, axis_j) {
                    (PauliAxis::X, PauliAxis::X) => dc - cd + dd - cc,
                    (PauliAxis::Y, PauliAxis::Y) => dc - cd - dd + cc,
                    (PauliAxis::X, PauliAxis::Y) => I * (dd + cc - cd - dc),
                    (PauliAxis::Y, PauliAxis::X) => I * (dd + dc + cd + cc),
                    _ => unreachable!(),
                };
                pinv.ov * ratio
            } else {
                let mut bs = branches[s].clone();
                bs.apply_two_mode_gaussian(i, j, &g_op, &h_op, &ortho_op, &mut b_scratch);
                overlap_complex(&branches[r], &bs, &mut pf_scratch)
            };
            num += mult * (weight * mat_elem).re;
        }
    }
    if den.abs() > 1e-30 { num / den } else { 0.0 }
}

/// Exact `<psi | P | psi> / <psi | psi>` for any Pauli product `terms`.
///
/// Dispatches `I`, `Z_q`, `Z_p Z_q`, and contiguous Jordan-Wigner strings
/// `A_i Z_{i+1}..Z_{j-1} B_j` (`A, B in {X, Y}`) to `O(R^2)` fast paths.
/// Returns `0.0` in `O(1)` for parity-flipping strings (odd count of `X`/`Y`)
/// on fixed-parity states, and evaluates arbitrary even-parity Pauli strings
/// via exact single-branch Gaussian conjugation and reduced-Pfaffian overlaps.
pub fn expectation_pauli(
    branches: &[GaussianBranch],
    coeffs: &[Complex64],
    terms: &[PauliTerm],
    cache: &mut GramCache,
) -> f64 {
    if branches.is_empty() {
        return 0.0;
    }

    let mut active: smallvec::SmallVec<[(usize, PauliAxis); 8]> =
        terms.iter().map(|t| (t.qubit, t.axis)).collect();
    if active.is_empty() {
        return 1.0;
    }
    active.sort_unstable_by_key(|&(q, _)| q);

    if let [(q, PauliAxis::Z)] = active.as_slice() {
        return expectation_z(branches, coeffs, *q, cache);
    }
    if let [(p, PauliAxis::Z), (q, PauliAxis::Z)] = active.as_slice() {
        return expectation_zz(branches, coeffs, *p, *q, cache);
    }

    let xy_count = active
        .iter()
        .filter(|&&(_, ax)| matches!(ax, PauliAxis::X | PauliAxis::Y))
        .count();
    if xy_count % 2 == 1 {
        return 0.0;
    }

    if xy_count == 2 {
        let i = active[0].0;
        let j = active[active.len() - 1].0;
        let axis_i = active[0].1;
        let axis_j = active[active.len() - 1].1;
        let is_jw = active.len() == (j - i + 1)
            && matches!(axis_i, PauliAxis::X | PauliAxis::Y)
            && matches!(axis_j, PauliAxis::X | PauliAxis::Y)
            && active[1..active.len() - 1]
                .iter()
                .enumerate()
                .all(|(k, &(q, ax))| q == i + 1 + k && ax == PauliAxis::Z);
        if is_jw {
            return expectation_jw_string(branches, coeffs, i, j, axis_i, axis_j, cache);
        }
    }

    let num_y = active.iter().filter(|&&(_, ax)| ax == PauliAxis::Y).count();
    let scalar_phase = match num_y % 4 {
        0 => ONE,
        1 => I,
        2 => -ONE,
        _ => -I,
    };

    let transformed: Vec<GaussianBranch> = branches
        .iter()
        .map(|br| {
            let mut b = br.clone();
            for &(q, ax) in &active {
                match ax {
                    PauliAxis::Z => b.apply_z(q),
                    PauliAxis::X => b.apply_x(q),
                    PauliAxis::Y => {
                        b.apply_z(q);
                        b.apply_x(q);
                    }
                }
            }
            b
        })
        .collect();

    let r_len = branches.len();
    let n = branches[0].n;
    let mut pf_scratch = PfaffianScratch::with_capacity(2 * n);

    if r_len == 1 {
        let ov = scalar_phase * overlap_complex(&branches[0], &transformed[0], &mut pf_scratch);
        let den = overlap_complex(&branches[0], &branches[0], &mut pf_scratch).re;
        return if den.abs() > 1e-30 { ov.re / den } else { 0.0 };
    }

    if !cache.gram_valid || cache.r_len != r_len {
        let gram = build_gram_exact(branches);
        cache.r_len = r_len;
        cache.gram = gram;
        cache.gram_valid = true;
        cache.inv_valid = false;
    }

    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for r in 0..r_len {
        for s in r..r_len {
            let weight = coeffs[r].conj() * coeffs[s];
            let mult = if r == s { 1.0 } else { 2.0 };
            den += mult * (weight * cache.gram[r * r_len + s]).re;
            let elem =
                scalar_phase * overlap_complex(&branches[r], &transformed[s], &mut pf_scratch);
            num += mult * (weight * elem).re;
        }
    }
    if den.abs() > 1e-30 { num / den } else { 0.0 }
}
