//! Orthogonality center management and gauge moves shared by MPS and MPO chains.

use super::{TensorScalar, ThinQr, WeightSide, fill_isometry_left, scratch_slice};
#[cfg(feature = "parallel")]
use super::{absorb_lower_left, absorb_upper_right};

/// Rank-3 site tensor of shape `(bond_left, PHYS_DIM, bond_right)` in row-major order.
#[derive(Clone)]
pub(crate) struct ChainSite<T> {
    pub(crate) bond_left: usize,
    pub(crate) bond_right: usize,
    pub(crate) data: Vec<T>,
}

/// Scratch buffers and optional test counters threaded through gauge move helpers.
pub(crate) struct CanonicalScratch<'a, T: TensorScalar> {
    pub(crate) qr: &'a mut ThinQr<T>,
    pub(crate) mat: &'a mut Vec<T>,
    pub(crate) absorb: &'a mut Vec<T>,
    #[cfg(test)]
    pub(crate) qr_discarded: Option<&'a mut f64>,
    #[cfg(test)]
    pub(crate) center_steps: Option<&'a mut usize>,
}

/// Drop the recorded center unless the write lands on it.
#[inline(always)]
pub(crate) fn invalidate_center_unless(center: &mut Option<usize>, site: usize) {
    if *center != Some(site) {
        *center = None;
    }
}

/// Walk the orthogonality center to `to`, one site at a time.
pub(crate) fn move_center<T: TensorScalar, const PHYS_DIM: usize>(
    sites: &mut [ChainSite<T>],
    center: &mut Option<usize>,
    scratch: &mut CanonicalScratch<'_, T>,
    to: usize,
) {
    assert!(
        to < sites.len(),
        "orthogonality center {to} is outside a chain of {} sites",
        sites.len()
    );
    let mut at = center.expect("the walk starts from a recorded center");
    #[cfg(test)]
    if let Some(steps) = scratch.center_steps.as_deref_mut() {
        *steps += at.abs_diff(to);
    }
    while at < to {
        shift_center_right::<T, PHYS_DIM>(sites, scratch, at);
        at += 1;
    }
    while at > to {
        shift_center_left::<T, PHYS_DIM>(sites, scratch, at);
        at -= 1;
    }
    *center = Some(to);
}

/// Record a center at `to` on a chain whose gauge is unknown.
pub(crate) fn establish_center<T: TensorScalar, const PHYS_DIM: usize>(
    sites: &mut [ChainSite<T>],
    center: &mut Option<usize>,
    scratch: &mut CanonicalScratch<'_, T>,
    to: usize,
) {
    if sites.is_empty() {
        return;
    }
    let last = sites.len() - 1;
    let (from, via) = if 2 * to <= last { (last, 0) } else { (0, last) };
    *center = Some(from);
    move_center::<T, PHYS_DIM>(sites, center, scratch, via);
    move_center::<T, PHYS_DIM>(sites, center, scratch, to);
}

/// Put the center on the pair starting at `left_site` and return which side
/// of the pair should carry the singular weight after the two-site update.
pub(crate) fn prepare_center<T: TensorScalar, const PHYS_DIM: usize>(
    sites: &mut [ChainSite<T>],
    center: &mut Option<usize>,
    scratch: &mut CanonicalScratch<'_, T>,
    left_site: usize,
) -> WeightSide {
    match *center {
        Some(at) if at <= left_site => {
            move_center::<T, PHYS_DIM>(sites, center, scratch, left_site);
            WeightSide::Right
        }
        Some(_) => {
            move_center::<T, PHYS_DIM>(sites, center, scratch, left_site + 1);
            WeightSide::Left
        }
        None => {
            establish_center::<T, PHYS_DIM>(sites, center, scratch, left_site);
            WeightSide::Right
        }
    }
}

/// One rightward gauge step: `site` keeps `Q` across its right bond and `R`
/// multiplies into `site + 1`.
pub(crate) fn shift_center_right<T: TensorScalar, const PHYS_DIM: usize>(
    sites: &mut [ChainSite<T>],
    scratch: &mut CanonicalScratch<'_, T>,
    site: usize,
) {
    let bl = sites[site].bond_left;
    let bond = sites[site].bond_right;
    let rows = bl * PHYS_DIM;

    #[cfg(feature = "parallel")]
    if scratch
        .qr
        .try_cholesky_qr_right(&sites[site].data, rows, bond)
    {
        #[cfg(test)]
        if let Some(d) = scratch.qr_discarded.as_deref_mut() {
            *d += scratch.qr.discarded;
        }
        let br = sites[site + 1].bond_right;
        let width = PHYS_DIM * br;
        debug_assert_eq!(sites[site + 1].bond_left, bond);
        scratch.absorb.resize(bond * width, T::ZERO);
        absorb_upper_right(
            scratch.absorb,
            &scratch.qr.r[..bond * bond],
            &sites[site + 1].data,
            bond,
            width,
        );
        let right = &mut sites[site + 1];
        right.bond_left = bond;
        std::mem::swap(&mut right.data, scratch.absorb);

        let left = &mut sites[site];
        left.bond_right = bond;
        left.data.resize(rows * bond, T::ZERO);
        left.data.copy_from_slice(&scratch.qr.q[..rows * bond]);
        return;
    }

    let data = &sites[site].data;
    let mat = scratch_slice(scratch.mat, rows * bond);
    for row in 0..rows {
        let src = &data[row * bond..(row + 1) * bond];
        for (gamma, &val) in src.iter().enumerate() {
            mat[gamma * rows + row] = val;
        }
    }

    scratch.qr.factorize(mat, rows, bond);
    let chi = scratch.qr.rank;
    #[cfg(test)]
    if let Some(d) = scratch.qr_discarded.as_deref_mut() {
        *d += scratch.qr.discarded;
    }

    let br = sites[site + 1].bond_right;
    let width = PHYS_DIM * br;
    debug_assert_eq!(sites[site + 1].bond_left, bond);
    scratch.absorb.resize(chi * width, T::ZERO);
    T::gemm_nn(
        scratch.absorb,
        &scratch.qr.r[..chi * bond],
        &sites[site + 1].data,
        chi,
        bond,
        width,
    );
    let right = &mut sites[site + 1];
    right.bond_left = chi;
    std::mem::swap(&mut right.data, scratch.absorb);

    fill_isometry_left(&mut sites[site].data, &scratch.qr.q, rows, rows, chi);
    sites[site].bond_right = chi;
}

/// One leftward gauge step: `site` keeps the rows of `Q^H` across its left bond
/// and `R^H` multiplies into `site - 1`.
pub(crate) fn shift_center_left<T: TensorScalar, const PHYS_DIM: usize>(
    sites: &mut [ChainSite<T>],
    scratch: &mut CanonicalScratch<'_, T>,
    site: usize,
) {
    let bond = sites[site].bond_left;
    let br = sites[site].bond_right;
    let rows = PHYS_DIM * br;

    #[cfg(feature = "parallel")]
    if scratch
        .qr
        .try_cholesky_qr_left(&sites[site].data, bond, rows)
    {
        #[cfg(test)]
        if let Some(d) = scratch.qr_discarded.as_deref_mut() {
            *d += scratch.qr.discarded;
        }
        let bl = sites[site - 1].bond_left;
        debug_assert_eq!(sites[site - 1].bond_right, bond);
        scratch.absorb.resize(bl * PHYS_DIM * bond, T::ZERO);
        absorb_lower_left(
            scratch.absorb,
            &sites[site - 1].data,
            &scratch.qr.r[..bond * bond],
            bl * PHYS_DIM,
            bond,
        );
        let left = &mut sites[site - 1];
        left.bond_right = bond;
        std::mem::swap(&mut left.data, scratch.absorb);

        let t = &mut sites[site];
        t.bond_left = bond;
        t.data.resize(bond * rows, T::ZERO);
        t.data.copy_from_slice(&scratch.qr.q[..bond * rows]);
        return;
    }

    let data = &sites[site].data;
    let mat = scratch_slice(scratch.mat, rows * bond);
    if T::IS_COMPLEX {
        for (out, &x) in mat.iter_mut().zip(data.iter()) {
            *out = x.conj();
        }
    } else {
        mat.copy_from_slice(&data[..rows * bond]);
    }

    scratch.qr.factorize(mat, rows, bond);
    let chi = scratch.qr.rank;
    #[cfg(test)]
    if let Some(d) = scratch.qr_discarded.as_deref_mut() {
        *d += scratch.qr.discarded;
    }

    let bl = sites[site - 1].bond_left;
    debug_assert_eq!(sites[site - 1].bond_right, bond);
    scratch.absorb.resize(bl * PHYS_DIM * chi, T::ZERO);
    T::gemm_nh(
        scratch.absorb,
        &sites[site - 1].data,
        &scratch.qr.r[..chi * bond],
        bl * PHYS_DIM,
        bond,
        chi,
    );
    let left = &mut sites[site - 1];
    left.bond_right = chi;
    std::mem::swap(&mut left.data, scratch.absorb);

    let t = &mut sites[site];
    t.bond_left = chi;
    t.data.clear();
    if T::IS_COMPLEX {
        t.data
            .extend(scratch.qr.q[..rows * chi].iter().map(|x| x.conj()));
    } else {
        t.data.extend_from_slice(&scratch.qr.q[..rows * chi]);
    }
}
