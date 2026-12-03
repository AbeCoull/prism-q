//! Orthogonality center management and gauge moves across the MPS chain.

use super::svd::{WeightSide, fill_isometry_site_data, scratch_slice};
#[cfg(feature = "parallel")]
use super::svd::{absorb_lower_left, absorb_upper_right};
use super::{GAUGE_RANK, MpsBackend, ZERO};
#[cfg(test)]
use super::{GAUGE_TOLERANCE, ONE};
use crate::backend::gemm::{gemm_nh, gemm_nn};

impl MpsBackend {
    /// Current recorded orthogonality center, if any.
    #[inline(always)]
    pub(crate) fn center_site(&self) -> Option<usize> {
        self.center
    }

    /// Walk the orthogonality center to `to`, one site at a time.
    ///
    /// Each step refactorizes the site being left and absorbs the triangular
    /// factor into the neighbour it moves toward, so the walk is exact: it
    /// consults neither `svd_epsilon` nor the bond cap and books nothing
    /// through [`Self::truncation_discarded`]. Every site it crosses comes out
    /// an isometry whether or not it was one, and sites beyond `to` keep the
    /// gauge they had, so a chain canonical about [`Self::center`] comes out
    /// canonical about `to`. A chain that was not is repaired only over the
    /// span walked, which is why an unrecorded gauge goes through
    /// [`Self::establish_center`] instead. Bonds never grow: a step caps the
    /// bond it rewrites at the rank of the site it factorizes.
    ///
    /// # Panics
    /// Panics unless `to` indexes a site and a center is recorded.
    pub(super) fn move_center(&mut self, to: usize) {
        assert!(
            to < self.sites.len(),
            "orthogonality center {to} is outside a chain of {} sites",
            self.sites.len()
        );
        let mut at = self.center.expect("the walk starts from a recorded center");
        #[cfg(test)]
        {
            self.center_steps += at.abs_diff(to);
        }
        while at < to {
            self.shift_center_right(at);
            at += 1;
        }
        while at > to {
            self.shift_center_left(at);
            at -= 1;
        }
        self.center = Some(to);
    }

    /// Record a center at `to` on a chain whose gauge is unknown.
    ///
    /// The first leg runs to the end away from `to`, so it crosses every site
    /// and the center it lands on is real whatever the sites held before. The
    /// second leg is then an ordinary move. Costs `n - 1` steps plus the
    /// distance from that end.
    pub(super) fn establish_center(&mut self, to: usize) {
        let last = self.sites.len() - 1;
        let (from, via) = if 2 * to <= last { (last, 0) } else { (0, last) };
        self.center = Some(from);
        self.move_center(via);
        self.move_center(to);
    }

    /// Put the center on the pair starting at `left_site` and name the side
    /// the two-site update should leave it on.
    ///
    /// The update writes an isometry into one site of the pair and the
    /// singular weight into the other, and which is which is a write
    /// convention rather than extra work. Leaving the center on the far side
    /// in the direction of travel carries it through a monotone run of
    /// adjacent gates at no extra factorization.
    pub(super) fn prepare_center(&mut self, left_site: usize) -> WeightSide {
        match self.center {
            Some(at) if at <= left_site => {
                self.move_center(left_site);
                WeightSide::Right
            }
            Some(_) => {
                self.move_center(left_site + 1);
                WeightSide::Left
            }
            None => {
                self.establish_center(left_site);
                WeightSide::Right
            }
        }
    }

    /// Whether a cut of `rank` singular values takes the center before it is
    /// made: it can reach the bond cap, or a threshold is set and the chain's
    /// bonds have reached [`GAUGE_RANK`]. Under that a threshold cut is judged
    /// from its spectrum by [`super::svd::discards_resolvable_weight`].
    pub(super) fn cut_can_lose(&self, rank: u128) -> bool {
        rank > self.max_bond_dim as u128
            || (self.svd_epsilon > 0.0
                && (rank >= GAUGE_RANK as u128 || self.bond_high_water >= GAUGE_RANK))
    }

    /// Whether any cut of this chain can lose weight, and so whether a gauge
    /// is worth recording at all. An unbounded cap with a threshold of zero
    /// keeps every singular value of every cut, which is what the exact
    /// constructor asks for, and a center there would put a walk on every
    /// later two-qubit gate for an error no cut makes.
    pub(super) fn cuts_can_lose_weight(&self) -> bool {
        self.svd_epsilon > 0.0 || self.max_bond_dim < usize::MAX
    }

    /// Drop the recorded center unless the write lands on it.
    ///
    /// A write that is not an isometry on `site` breaks the gauge the record
    /// claims for every site but the center, and the next consumer then
    /// truncates against a non-orthogonal environment with nothing looking
    /// wrong. Rebuilding on demand is cheaper than repairing blind.
    pub(super) fn invalidate_center_unless(&mut self, site: usize) {
        if self.center != Some(site) {
            self.center = None;
        }
    }

    /// One rightward step of [`Self::move_center`]: `site` keeps `Q` across
    /// its right bond and `R` multiplies into the site to its right.
    pub(super) fn shift_center_right(&mut self, site: usize) {
        let bl = self.sites[site].bond_left;
        let bond = self.sites[site].bond_right;
        let rows = bl * 2;

        #[cfg(feature = "parallel")]
        if self
            .qr
            .try_cholesky_qr_right(&self.sites[site].data, rows, bond)
        {
            #[cfg(test)]
            {
                self.qr_discarded += self.qr.discarded;
            }
            let br = self.sites[site + 1].bond_right;
            let width = 2 * br;
            debug_assert_eq!(self.sites[site + 1].bond_left, bond);
            self.scratch_absorb.resize(bond * width, ZERO);
            absorb_upper_right(
                &mut self.scratch_absorb,
                &self.qr.r[..bond * bond],
                &self.sites[site + 1].data,
                bond,
                width,
            );
            let right = &mut self.sites[site + 1];
            right.bond_left = bond;
            std::mem::swap(&mut right.data, &mut self.scratch_absorb);

            self.sites[site]
                .data
                .copy_from_slice(&self.qr.q[..rows * bond]);
            return;
        }

        let data = &self.sites[site].data;
        let mat = scratch_slice(&mut self.scratch_mat, rows * bond);
        for alpha in 0..bl {
            for i in 0..2 {
                for gamma in 0..bond {
                    mat[gamma * rows + alpha * 2 + i] = data[alpha * (2 * bond) + i * bond + gamma];
                }
            }
        }

        self.qr.factorize(mat, rows, bond);
        let chi = self.qr.rank;
        #[cfg(test)]
        {
            self.qr_discarded += self.qr.discarded;
        }

        let br = self.sites[site + 1].bond_right;
        let width = 2 * br;
        let needed = chi * width;
        debug_assert_eq!(self.sites[site + 1].bond_left, bond);
        self.scratch_absorb.resize(needed, ZERO);
        gemm_nn(
            &mut self.scratch_absorb,
            &self.qr.r[..chi * bond],
            &self.sites[site + 1].data,
            chi,
            bond,
            width,
        );
        let right = &mut self.sites[site + 1];
        right.bond_left = chi;
        std::mem::swap(&mut right.data, &mut self.scratch_absorb);

        fill_isometry_site_data(&mut self.sites[site].data, &self.qr.q, rows, bl, chi);
        self.sites[site].bond_right = chi;
    }

    /// One leftward step of [`Self::move_center`], the same factorization on
    /// the conjugate transpose: `site` keeps the rows of `Q†` across its left
    /// bond and `R†` multiplies into the site to its left.
    pub(super) fn shift_center_left(&mut self, site: usize) {
        let bond = self.sites[site].bond_left;
        let br = self.sites[site].bond_right;
        let rows = 2 * br;

        #[cfg(feature = "parallel")]
        if self
            .qr
            .try_cholesky_qr_left(&self.sites[site].data, bond, rows)
        {
            #[cfg(test)]
            {
                self.qr_discarded += self.qr.discarded;
            }
            let bl = self.sites[site - 1].bond_left;
            debug_assert_eq!(self.sites[site - 1].bond_right, bond);
            self.scratch_absorb.resize(bl * 2 * bond, ZERO);
            absorb_lower_left(
                &mut self.scratch_absorb,
                &self.sites[site - 1].data,
                &self.qr.r[..bond * bond],
                bl * 2,
                bond,
            );
            let left = &mut self.sites[site - 1];
            left.bond_right = bond;
            std::mem::swap(&mut left.data, &mut self.scratch_absorb);

            self.sites[site]
                .data
                .copy_from_slice(&self.qr.q[..bond * rows]);
            return;
        }

        let data = &self.sites[site].data;
        let mat = scratch_slice(&mut self.scratch_mat, rows * bond);
        for (out, x) in mat.iter_mut().zip(data.iter()) {
            *out = x.conj();
        }

        self.qr.factorize(mat, rows, bond);
        let chi = self.qr.rank;
        #[cfg(test)]
        {
            self.qr_discarded += self.qr.discarded;
        }

        let bl = self.sites[site - 1].bond_left;
        let needed = bl * 2 * chi;
        debug_assert_eq!(self.sites[site - 1].bond_right, bond);
        self.scratch_absorb.resize(needed, ZERO);
        gemm_nh(
            &mut self.scratch_absorb,
            &self.sites[site - 1].data,
            &self.qr.r[..chi * bond],
            bl * 2,
            bond,
            chi,
        );
        let left = &mut self.sites[site - 1];
        left.bond_right = chi;
        std::mem::swap(&mut left.data, &mut self.scratch_absorb);

        let t = &mut self.sites[site];
        t.bond_left = chi;
        t.data.clear();
        t.data
            .extend(self.qr.q[..rows * chi].iter().map(|x| x.conj()));
    }

    /// Largest deviation from the orthogonality condition over the sites away
    /// from `center`: a site left of it owes `A† A = I` summed over its left
    /// bond and physical index, a site right of it owes `A A† = I` summed over
    /// its physical index and right bond.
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
        let worst = self.gauge_deviation(center);
        assert!(
            worst <= GAUGE_TOLERANCE,
            "gauge deviation {worst:.3e} about center {center} exceeds {GAUGE_TOLERANCE:.0e}"
        );
    }
}
