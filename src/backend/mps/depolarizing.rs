//! Center-local Bloch-eigenbasis projective depolarizing kernels for noisy MPS trajectories.

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use super::measure::require_weight;
use super::svd::scratch_slice;
use super::{MpsBackend, ONE, ZERO};
use crate::backend::NORM_CLAMP_MIN;
use crate::backend::gemm::gemm_nn;
use crate::error::Result;
use crate::gates::Gate;

/// Minimum recorded peak bond dimension before noisy trajectories switch
/// depolarizing jumps from unitary Paulis to Bloch-eigenbasis projections.
const MIN_BOND_FOR_PROJECTIVE: usize = 3;
/// Maximum site distance from the recorded orthogonality center for an
/// unbatched projective depolarizing jump to walk the center instead of
/// falling back to unitary Paulis.
const LOCAL_PROJECTIVE_RADIUS: usize = 2;
/// Maximum extra center steps beyond the baseline walk to the next gate for a
/// single isolated jump in a batched single-qubit layer at bond >= 16.
const MAX_ISOLATED_DETOUR_STEPS: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbsorbHint {
    ShrinkOnly,
    Right,
    Left,
}

impl MpsBackend {
    /// True once the chain's peak bond has grown past 2, where projective
    /// depolarizing jumps reduce entanglement and truncation discard.
    #[inline(always)]
    pub(crate) fn uses_projective_depolarizing(&self) -> bool {
        self.bond_high_water >= MIN_BOND_FOR_PROJECTIVE
    }

    /// Apply a uniformly random Pauli `{I, X, Y, Z}` to `site`, realizing the
    /// exact completely depolarizing channel without moving the center.
    fn apply_uniform_pauli_site(&mut self, site: usize, rng: &mut impl rand::Rng) {
        let gate = match rng.random::<u64>() >> 62 {
            0 => return,
            1 => Gate::X,
            2 => Gate::Y,
            _ => Gate::Z,
        };
        let mat = gate.matrix_2x2();
        self.apply_single_qubit_gate(site, &mat);
    }

    /// Apply the exact single-qubit completely depolarizing channel
    /// `rho -> (I/2) (x) Tr_q(rho)` via Bloch-eigenbasis projection at `site`.
    ///
    /// Moves or establishes the orthogonality center on `site`, analytically
    /// diagonalizes the center's `2x2` reduced density matrix in `O(chi_L * chi_R)`,
    /// projects onto the sampled eigenstate, and replaces the qubit with `|0>`
    /// or `|1>` uniformly. Absorbs the projected bond tensor into a neighbor
    /// with zero QR steps whenever that shrinks a bond or matches `hint` at
    /// equal left and right bonds.
    fn project_depolarizing_site(
        &mut self,
        site: usize,
        hint: AbsorbHint,
        rng: &mut impl rand::Rng,
    ) -> Result<()> {
        match self.center {
            Some(at) if at == site => {}
            Some(_) => self.move_center(site),
            None => self.establish_center(site),
        }

        let (r00, r11, r01, bl, br) = {
            let t = &self.sites[site];
            let bl = t.bond_left;
            let br = t.bond_right;
            let mut r00 = 0.0_f64;
            let mut r11 = 0.0_f64;
            let mut r01 = ZERO;
            for alpha in 0..bl {
                let base = alpha * (2 * br);
                let s0 = &t.data[base..base + br];
                let s1 = &t.data[base + br..base + 2 * br];
                for beta in 0..br {
                    let a0 = s0[beta];
                    let a1 = s1[beta];
                    r00 += a0.norm_sqr();
                    r11 += a1.norm_sqr();
                    r01 += a0 * a1.conj();
                }
            }
            (r00, r11, r01, bl, br)
        };
        require_weight([r00, r11])?;

        let total = r00 + r11;
        let inv_total = 1.0 / total;
        let rho00 = r00 * inv_total;
        let rho11 = r11 * inv_total;
        let rho01 = r01 * inv_total;

        let delta = 0.5 * (rho00 - rho11);
        let off_norm = rho01.norm();
        let radius = delta.hypot(off_norm);
        let lambda0 = (0.5 + radius).clamp(0.0, 1.0);
        let lambda1 = (0.5 - radius).clamp(0.0, 1.0);

        let (v0, v1): ([Complex64; 2], [Complex64; 2]) = if off_norm <= 1e-15 * radius.max(1e-30) {
            if delta >= 0.0 {
                ([ONE, ZERO], [ZERO, ONE])
            } else {
                ([ZERO, ONE], [ONE, ZERO])
            }
        } else if delta >= 0.0 {
            let d_plus_r = delta + radius;
            let inv_n = 1.0 / (2.0 * radius * d_plus_r).sqrt();
            let v00 = Complex64::new(d_plus_r * inv_n, 0.0);
            let v01 = rho01.conj() * inv_n;
            ([v00, v01], [-v01.conj(), v00])
        } else {
            let r_minus_d = radius - delta;
            let inv_n = 1.0 / (2.0 * radius * r_minus_d).sqrt();
            let v00 = rho01 * inv_n;
            let v01 = Complex64::new(r_minus_d * inv_n, 0.0);
            ([v00, v01], [v01, -v00.conj()])
        };

        let u: f64 = rng.random();
        let target_bit = usize::from(rng.random::<bool>());
        let (c0, c1) = if u < lambda0 || lambda1 <= NORM_CLAMP_MIN {
            (v0[0].conj(), v0[1].conj())
        } else {
            (v1[0].conj(), v1[1].conj())
        };

        let proj = scratch_slice(&mut self.scratch_mat, bl * br);
        let mut proj_norm_sq = 0.0_f64;
        {
            let data = &self.sites[site].data;
            for alpha in 0..bl {
                let base = alpha * (2 * br);
                let s0 = &data[base..base + br];
                let s1 = &data[base + br..base + 2 * br];
                let dst = &mut proj[alpha * br..(alpha + 1) * br];
                for beta in 0..br {
                    let val = c0 * s0[beta] + c1 * s1[beta];
                    proj_norm_sq += val.norm_sqr();
                    dst[beta] = val;
                }
            }
        }
        if proj_norm_sq <= NORM_CLAMP_MIN * total {
            let (f0, f1) = (v0[0].conj(), v0[1].conj());
            proj_norm_sq = 0.0;
            let data = &self.sites[site].data;
            for alpha in 0..bl {
                let base = alpha * (2 * br);
                let s0 = &data[base..base + br];
                let s1 = &data[base + br..base + 2 * br];
                let dst = &mut proj[alpha * br..(alpha + 1) * br];
                for beta in 0..br {
                    let val = f0 * s0[beta] + f1 * s1[beta];
                    proj_norm_sq += val.norm_sqr();
                    dst[beta] = val;
                }
            }
        }
        let inv_norm = 1.0 / proj_norm_sq.sqrt();
        for x in proj.iter_mut() {
            *x *= inv_norm;
        }

        let n = self.sites.len();
        let absorb_right = site + 1 < n && (bl < br || (bl == br && hint == AbsorbHint::Right));
        let absorb_left =
            !absorb_right && site > 0 && (br < bl || (bl == br && hint == AbsorbHint::Left));

        if absorb_right {
            let br_next = self.sites[site + 1].bond_right;
            let width = 2 * br_next;
            self.scratch_absorb.resize(bl * width, ZERO);
            gemm_nn(
                &mut self.scratch_absorb,
                &self.scratch_mat[..bl * br],
                &self.sites[site + 1].data,
                bl,
                br,
                width,
            );
            let right = &mut self.sites[site + 1];
            right.bond_left = bl;
            std::mem::swap(&mut right.data, &mut self.scratch_absorb);

            let t = &mut self.sites[site];
            t.bond_right = bl;
            t.data.resize(bl * 2 * bl, ZERO);
            t.data.fill(ZERO);
            for alpha in 0..bl {
                t.data[alpha * (2 * bl) + target_bit * bl + alpha] = ONE;
            }
            self.center = Some(site + 1);
        } else if absorb_left {
            let bl_prev = self.sites[site - 1].bond_left;
            let rows_prev = bl_prev * 2;
            self.scratch_absorb.resize(rows_prev * br, ZERO);
            gemm_nn(
                &mut self.scratch_absorb,
                &self.sites[site - 1].data,
                &self.scratch_mat[..bl * br],
                rows_prev,
                bl,
                br,
            );
            let left = &mut self.sites[site - 1];
            left.bond_right = br;
            std::mem::swap(&mut left.data, &mut self.scratch_absorb);

            let t = &mut self.sites[site];
            t.bond_left = br;
            t.data.resize(br * 2 * br, ZERO);
            t.data.fill(ZERO);
            for beta in 0..br {
                t.data[beta * (2 * br) + target_bit * br + beta] = ONE;
            }
            self.center = Some(site - 1);
        } else {
            let t = &mut self.sites[site];
            let proj = &self.scratch_mat[..bl * br];
            let zero_bit = 1 - target_bit;
            for alpha in 0..bl {
                let base = alpha * (2 * br);
                t.data[base + target_bit * br..base + (target_bit + 1) * br]
                    .copy_from_slice(&proj[alpha * br..(alpha + 1) * br]);
                t.data[base + zero_bit * br..base + (zero_bit + 1) * br].fill(ZERO);
            }
        }

        if !self.cuts_can_lose_weight() {
            self.center = None;
        }
        Ok(())
    }

    /// Apply the exact single-qubit completely depolarizing channel to `qubit`
    /// via Bloch-eigenbasis projection.
    pub(crate) fn apply_depolarizing_projective_1q(
        &mut self,
        qubit: usize,
        rng: &mut impl rand::Rng,
    ) -> Result<()> {
        self.fresh_zero = false;
        let site = self.site_for_logical(qubit);
        self.project_depolarizing_site(site, AbsorbHint::ShrinkOnly, rng)
    }

    /// Apply the exact two-qubit completely depolarizing channel to `(q0, q1)`
    /// via sequential Bloch-eigenbasis projections, steering the center toward
    /// `next_site` when provided.
    pub(crate) fn apply_depolarizing_projective_2q_toward(
        &mut self,
        q0: usize,
        q1: usize,
        next_site: Option<usize>,
        rng: &mut impl rand::Rng,
    ) -> Result<()> {
        self.fresh_zero = false;
        let s0 = self.site_for_logical(q0);
        let s1 = self.site_for_logical(q1);
        let swap_order = match self.center {
            Some(c) => s1.abs_diff(c) < s0.abs_diff(c),
            None => next_site.is_some_and(|ns| s0.abs_diff(ns) < s1.abs_diff(ns)),
        };
        let (first, second) = if swap_order { (s1, s0) } else { (s0, s1) };

        let hint_first = if first + 1 == second {
            AbsorbHint::Right
        } else if second + 1 == first {
            AbsorbHint::Left
        } else {
            AbsorbHint::ShrinkOnly
        };
        let hint_second = match next_site {
            Some(ns) if ns > second => AbsorbHint::Right,
            Some(ns) if ns < second => AbsorbHint::Left,
            _ => AbsorbHint::ShrinkOnly,
        };

        self.project_depolarizing_site(first, hint_first, rng)?;
        self.project_depolarizing_site(second, hint_second, rng)
    }

    /// Apply the exact two-qubit completely depolarizing channel to `(q0, q1)`
    /// via sequential Bloch-eigenbasis projections.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn apply_depolarizing_projective_2q(
        &mut self,
        q0: usize,
        q1: usize,
        rng: &mut impl rand::Rng,
    ) -> Result<()> {
        self.apply_depolarizing_projective_2q_toward(q0, q1, None, rng)
    }

    /// Center-local projective single-qubit Pauli-channel trajectory step.
    /// Returns `None` when standard unitary Pauli sampling should run instead.
    pub(super) fn try_depolarizing_1q(
        &mut self,
        qubit: usize,
        px: f64,
        py: f64,
        pz: f64,
        rng: &mut ChaCha8Rng,
    ) -> Option<Result<()>> {
        if !self.uses_projective_depolarizing() {
            return None;
        }
        let p0 = (1.0 - (px + py + pz)).max(0.0);
        let c = p0.min(px).min(py).min(pz);
        if c <= 0.0 {
            return None;
        }
        let site = self.site_for_logical(qubit);
        let t = &self.sites[site];
        if t.bond_left == 1 && t.bond_right == 1 {
            return None;
        }
        if self
            .center
            .is_some_and(|center| site.abs_diff(center) > LOCAL_PROJECTIVE_RADIUS)
        {
            return None;
        }

        let q_reset = 4.0 * c;
        let rx = (px - c).max(0.0);
        let ry = (py - c).max(0.0);
        let rz = (pz - c).max(0.0);
        let r: f64 = rng.random();
        if r < q_reset {
            Some(self.apply_depolarizing_projective_1q(qubit, rng))
        } else if r < q_reset + rx {
            let mat = Gate::X.matrix_2x2();
            self.apply_single_qubit_gate(site, &mat);
            Some(Ok(()))
        } else if r < q_reset + rx + ry {
            let mat = Gate::Y.matrix_2x2();
            self.apply_single_qubit_gate(site, &mat);
            Some(Ok(()))
        } else if r < q_reset + rx + ry + rz {
            let mat = Gate::Z.matrix_2x2();
            self.apply_single_qubit_gate(site, &mat);
            Some(Ok(()))
        } else {
            Some(Ok(()))
        }
    }

    /// Center-local projective two-qubit depolarizing trajectory step, steering
    /// the orthogonality center toward `next_site` when provided. Returns `None`
    /// when standard unitary 15-Pauli sampling should run instead.
    pub(crate) fn try_depolarizing_2q_toward(
        &mut self,
        q0: usize,
        q1: usize,
        p: f64,
        next_site: Option<usize>,
        rng: &mut ChaCha8Rng,
    ) -> Option<Result<()>> {
        if !self.uses_projective_depolarizing() || p <= 0.0 || p > 15.0 / 16.0 {
            return None;
        }
        let s0 = self.site_for_logical(q0);
        let s1 = self.site_for_logical(q1);
        let t0 = &self.sites[s0];
        let t1 = &self.sites[s1];
        if t0.bond_left == 1 && t0.bond_right == 1 && t1.bond_left == 1 && t1.bond_right == 1 {
            return None;
        }
        if self
            .center
            .is_some_and(|c| s0.abs_diff(c).min(s1.abs_diff(c)) > LOCAL_PROJECTIVE_RADIUS)
        {
            return None;
        }

        let q_reset = p * (16.0 / 15.0);
        let r: f64 = rng.random();
        if r < q_reset {
            Some(self.apply_depolarizing_projective_2q_toward(q0, q1, next_site, rng))
        } else {
            Some(Ok(()))
        }
    }

    /// Realize a batch of completely depolarizing jumps on `pending` site
    /// indices in monotone sweep order toward `next_site`.
    ///
    /// Deduplicates sites (since the completely depolarizing channel is
    /// idempotent), handles product-state sites in `O(1)` via uniform Paulis,
    /// and skips a costly single-site detour at high bond by falling back to
    /// uniform `{I, X, Y, Z}` (which realizes the identical channel).
    pub(crate) fn flush_pending_depolarizing_1q(
        &mut self,
        pending: &mut Vec<usize>,
        next_site: Option<usize>,
        rng: &mut impl rand::Rng,
    ) -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        self.fresh_zero = false;
        pending.sort_unstable();
        pending.dedup();

        let mut write = 0usize;
        for read in 0..pending.len() {
            let site = pending[read];
            let t = &self.sites[site];
            if t.bond_left == 1 && t.bond_right == 1 {
                self.apply_uniform_pauli_site(site, rng);
            } else {
                pending[write] = site;
                write += 1;
            }
        }
        pending.truncate(write);
        if pending.is_empty() {
            return Ok(());
        }

        let lo = pending[0];
        let hi = *pending.last().expect("non-empty pending sites");
        let sweep_desc = match self.center {
            Some(c) => {
                let target = next_site.unwrap_or(c);
                let base = c.abs_diff(target);
                let asc = c.abs_diff(lo) + (hi - lo) + hi.abs_diff(target);
                let desc = c.abs_diff(hi) + (hi - lo) + lo.abs_diff(target);
                let (desc_wins, best) = if desc < asc {
                    (true, desc)
                } else {
                    (false, asc)
                };
                let extra = best.saturating_sub(base);
                if pending.len() == 1
                    && extra > MAX_ISOLATED_DETOUR_STEPS
                    && self.current_max_bond_dim() >= 16
                {
                    self.apply_uniform_pauli_site(lo, rng);
                    pending.clear();
                    return Ok(());
                }
                desc_wins
            }
            None => next_site.is_some_and(|target| lo.abs_diff(target) < hi.abs_diff(target)),
        };

        if sweep_desc {
            for i in (0..pending.len()).rev() {
                let site = pending[i];
                let dest = if i > 0 {
                    Some(pending[i - 1])
                } else {
                    next_site
                };
                let hint = match dest {
                    Some(d) if d < site => AbsorbHint::Left,
                    Some(d) if d > site => AbsorbHint::Right,
                    _ => AbsorbHint::ShrinkOnly,
                };
                self.project_depolarizing_site(site, hint, rng)?;
            }
        } else {
            for i in 0..pending.len() {
                let site = pending[i];
                let dest = if i + 1 < pending.len() {
                    Some(pending[i + 1])
                } else {
                    next_site
                };
                let hint = match dest {
                    Some(d) if d > site => AbsorbHint::Right,
                    Some(d) if d < site => AbsorbHint::Left,
                    _ => AbsorbHint::ShrinkOnly,
                };
                self.project_depolarizing_site(site, hint, rng)?;
            }
        }
        pending.clear();
        Ok(())
    }
}
