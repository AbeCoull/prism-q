//! Orthogonality center management and gauge moves across the MPS chain.

use num_complex::Complex64;

use super::svd::WeightSide;
use super::{GAUGE_RANK, MpsBackend};
#[cfg(test)]
use super::{GAUGE_TOLERANCE, ONE, ZERO};
use crate::backend::tensor_linalg::{self, CanonicalScratch};

impl MpsBackend {
    /// Current recorded orthogonality center, if any.
    #[inline(always)]
    pub(crate) fn center_site(&self) -> Option<usize> {
        self.center
    }

    /// Walk the orthogonality center to `to`, one site at a time.
    ///
    /// # Panics
    /// Panics unless `to` indexes a site and a center is recorded.
    pub(super) fn move_center(&mut self, to: usize) {
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: Some(&mut self.qr_discarded),
            #[cfg(test)]
            center_steps: Some(&mut self.center_steps),
        };
        tensor_linalg::move_center::<Complex64, 2>(
            &mut self.sites,
            &mut self.center,
            &mut scratch,
            to,
        );
    }

    /// Record a center at `to` on a chain whose gauge is unknown.
    pub(super) fn establish_center(&mut self, to: usize) {
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: Some(&mut self.qr_discarded),
            #[cfg(test)]
            center_steps: Some(&mut self.center_steps),
        };
        tensor_linalg::establish_center::<Complex64, 2>(
            &mut self.sites,
            &mut self.center,
            &mut scratch,
            to,
        );
    }

    /// Single right-to-left QR sweep (`n - 1` down to `1`) putting the chain into
    /// exact right-canonical form with center at site 0 via adaptive `sCholQR3`.
    #[cfg(any(feature = "parallel", test))]
    pub(super) fn right_canonicalize_to_zero(&mut self) {
        if self.sites.len() <= 1 {
            self.center = (!self.sites.is_empty()).then_some(0);
            return;
        }
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: Some(&mut self.qr_discarded),
            #[cfg(test)]
            center_steps: None,
        };
        for site in (1..self.sites.len()).rev() {
            tensor_linalg::shift_center_left::<Complex64, 2>(&mut self.sites, &mut scratch, site);
        }
        self.center = Some(0);
    }

    /// Put the center on the pair starting at `left_site` and name the side
    /// the two-site update should leave it on.
    pub(super) fn prepare_center(&mut self, left_site: usize) -> WeightSide {
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: Some(&mut self.qr_discarded),
            #[cfg(test)]
            center_steps: Some(&mut self.center_steps),
        };
        tensor_linalg::prepare_center::<Complex64, 2>(
            &mut self.sites,
            &mut self.center,
            &mut scratch,
            left_site,
        )
    }

    /// Whether a cut of `rank` singular values takes the center before it is made.
    pub(super) fn cut_can_lose(&self, rank: u128) -> bool {
        rank > self.max_bond_dim as u128
            || (self.svd_epsilon > 0.0
                && (rank >= GAUGE_RANK as u128 || self.bond_high_water >= GAUGE_RANK))
    }

    /// Whether any cut of this chain can lose weight, and so whether a gauge
    /// is worth recording at all.
    pub(super) fn cuts_can_lose_weight(&self) -> bool {
        self.svd_epsilon > 0.0 || self.max_bond_dim < usize::MAX
    }

    /// Drop the recorded center unless the write lands on it.
    pub(super) fn invalidate_center_unless(&mut self, site: usize) {
        tensor_linalg::invalidate_center_unless(&mut self.center, site);
    }

    /// One rightward step of [`Self::move_center`]: `site` keeps `Q` across
    /// its right bond and `R` multiplies into the site to its right.
    #[cfg(test)]
    pub(super) fn shift_center_right(&mut self, site: usize) {
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            qr_discarded: Some(&mut self.qr_discarded),
            center_steps: None,
        };
        tensor_linalg::shift_center_right::<Complex64, 2>(&mut self.sites, &mut scratch, site);
    }

    /// One leftward step of [`Self::move_center`]: `site` keeps the rows of `Q^H`
    /// across its left bond and `R^H` multiplies into the site to its left.
    pub(super) fn shift_center_left(&mut self, site: usize) {
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: Some(&mut self.qr_discarded),
            #[cfg(test)]
            center_steps: None,
        };
        tensor_linalg::shift_center_left::<Complex64, 2>(&mut self.sites, &mut scratch, site);
    }

    /// Largest deviation from the orthogonality condition over the sites away
    /// from `center`.
    #[cfg(test)]
    pub(super) fn gauge_deviation(&self, center: usize) -> f64 {
        let mut worst = 0.0f64;
        for (site, t) in self.sites.iter().enumerate() {
            if site < center {
                for g in 0..t.bond_right {
                    for h in 0..t.bond_right {
                        let mut sum = ZERO;
                        for alpha in 0..t.bond_left {
                            for i in 0..2 {
                                sum +=
                                    t.data[t.idx(alpha, i, g)].conj() * t.data[t.idx(alpha, i, h)];
                            }
                        }
                        let target = if g == h { ONE } else { ZERO };
                        worst = worst.max((sum - target).norm());
                    }
                }
            } else if site > center {
                for a in 0..t.bond_left {
                    for b in 0..t.bond_left {
                        let mut sum = ZERO;
                        for i in 0..2 {
                            for beta in 0..t.bond_right {
                                sum += t.data[t.idx(a, i, beta)] * t.data[t.idx(b, i, beta)].conj();
                            }
                        }
                        let target = if a == b { ONE } else { ZERO };
                        worst = worst.max((sum - target).norm());
                    }
                }
            }
        }
        worst
    }

    #[cfg(test)]
    pub(super) fn assert_gauge(&self, center: usize) {
        assert_eq!(self.center, Some(center));
        let dev = self.gauge_deviation(center);
        assert!(
            dev <= GAUGE_TOLERANCE,
            "gauge deviation {dev:.3e} about center {center} exceeds {GAUGE_TOLERANCE:.1e}"
        );
    }
}
