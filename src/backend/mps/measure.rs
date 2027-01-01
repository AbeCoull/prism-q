//! Measurement, reset, single-site projection, reduced density matrices, and Schmidt values on the MPS chain.

use num_complex::Complex64;
use rand::RngExt;

use super::svd::svd_singular_values_with_workspace;
use super::{MpsBackend, ONE, ZERO, check_contraction_workspace};
use crate::backend::{Backend, NORM_CLAMP_MIN, schmidt};
use crate::error::Result;

impl MpsBackend {
    pub(super) fn apply_reset(&mut self, qubit: usize) -> Result<()> {
        let weights = self.born_weights(qubit)?;
        let outcome = self.draw_outcome(weights);
        self.collapse_site_to_zero(qubit, outcome, weights);
        Ok(())
    }

    pub(super) fn apply_measure(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        let weights = self.born_weights(qubit)?;
        let measured = self.draw_outcome(weights);
        self.classical_bits[classical_bit] = measured == 1;
        self.project_site_outcome(qubit, measured, weights);
        Ok(())
    }

    /// Draw an outcome from Born weights, which sum to the squared norm the
    /// truncations so far have left rather than to one.
    fn draw_outcome(&mut self, weights: [f64; 2]) -> usize {
        let total = weights[0] + weights[1];
        usize::from(self.rng.random::<f64>() * total < weights[1])
    }

    /// Unnormalized weight of each outcome at `site`, taken with the
    /// orthogonality center walked onto it.
    ///
    /// Every other site is then an isometry and both environments contract to
    /// identities, which leaves the weights as the site's own row sums: `O(χ²)`
    /// against the `O(n·χ⁴)` of the two environment sweeps a site off the
    /// center needs. The projection that follows writes `site` alone, the one
    /// site under no isometry claim, so the center survives it and the next
    /// measurement pays the distance between the two sites rather than a
    /// rebuild from the end of the chain. A chain
    /// [`Self::cuts_can_lose_weight`] rules out keeps no record past the
    /// projection: the walk is still the cheaper way to the weights, and the
    /// gauge would only tax the gates that follow.
    ///
    /// Errors when the weights sum to zero or to a value that is not finite:
    /// the chain then holds no state a projection could rescale.
    pub(super) fn born_weights(&mut self, site: usize) -> Result<[f64; 2]> {
        match self.center {
            Some(_) => self.move_center(site),
            None => self.establish_center(site),
        }

        let t = &self.sites[site];
        let br = t.bond_right;
        let mut prob = [0.0f64; 2];
        for alpha in 0..t.bond_left {
            let row = &t.data[alpha * (2 * br)..(alpha + 1) * (2 * br)];
            for (outcome, weight) in prob.iter_mut().enumerate() {
                *weight += row[outcome * br..(outcome + 1) * br]
                    .iter()
                    .map(|x| x.norm_sqr())
                    .sum::<f64>();
            }
        }
        require_weight(prob)?;
        Ok(prob)
    }

    /// Project onto `outcome`, rescale the chain to unit norm and return the
    /// outcome's share of the chain's weight, zero when that share is at or
    /// under [`NORM_CLAMP_MIN`].
    ///
    /// Takes both Born weights from the caller, which read them off the center
    /// in [`Self::born_weights`]. The share rather than the weight decides,
    /// since truncation leaves the chain's own weight anywhere under one. The
    /// write lands on the center, so the gauge comes through it intact.
    fn project_site_outcome(&mut self, site: usize, outcome: usize, weights: [f64; 2]) -> f64 {
        self.mark_mutated();
        debug_assert_eq!(self.center, Some(site), "a projection off the center");
        if !self.cuts_can_lose_weight() {
            self.center = None;
        }
        let prob = weights[outcome];
        let share = prob / (weights[0] + weights[1]);
        if share <= NORM_CLAMP_MIN {
            return 0.0;
        }
        let inv_sqrt_prob = 1.0 / prob.sqrt();
        let scale = Complex64::new(inv_sqrt_prob, 0.0);
        let other = 1 - outcome;

        let t = &mut self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        for alpha in 0..bl {
            for beta in 0..br {
                let idx_m = alpha * (2 * br) + outcome * br + beta;
                let idx_o = alpha * (2 * br) + other * br + beta;
                t.data[idx_m] *= scale;
                t.data[idx_o] = ZERO;
            }
        }
        share
    }

    /// Collapse a site onto `outcome` and return it to the zero state.
    ///
    /// Writing the surviving component straight into the zero slot folds in the
    /// X that a trajectory reset would otherwise apply after projecting onto
    /// outcome 1. Takes both Born weights and judges the outcome by its share,
    /// as [`Self::project_site_outcome`] does.
    fn collapse_site_to_zero(&mut self, site: usize, outcome: usize, weights: [f64; 2]) {
        self.mark_mutated();
        debug_assert_eq!(self.center, Some(site), "a reset off the center");
        if !self.cuts_can_lose_weight() {
            self.center = None;
        }
        let prob = weights[outcome];
        if prob / (weights[0] + weights[1]) <= NORM_CLAMP_MIN {
            return;
        }
        let scale = Complex64::new(1.0 / prob.sqrt(), 0.0);
        let t = &mut self.sites[site];
        let br = t.bond_right;
        for alpha in 0..t.bond_left {
            let base = alpha * (2 * br);
            for beta in 0..br {
                let zero_idx = base + beta;
                t.data[zero_idx] = t.data[base + outcome * br + beta] * scale;
                t.data[zero_idx + br] = ZERO;
            }
        }
    }

    /// Project a logical qubit onto a requested computational-basis outcome.
    ///
    /// Returns the branch-local Born probability. A zero return means the
    /// requested branch should be discarded by the caller. Errors as
    /// [`Self::born_weights`] does.
    pub(crate) fn project_z_outcome(&mut self, qubit: usize, outcome: bool) -> Result<f64> {
        let site = self.site_for_logical(qubit);
        let outcome = usize::from(outcome);
        let weights = self.born_weights(site)?;
        Ok(self.project_site_outcome(site, outcome, weights))
    }

    /// Project a logical qubit onto `outcome`, rejecting impossible branches
    /// without mutating the MPS state.
    pub(crate) fn project_qubit(
        &mut self,
        qubit: usize,
        outcome: bool,
        normalize: bool,
    ) -> Result<f64> {
        if qubit >= self.num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        let site = self.site_for_logical(qubit);
        let out_idx = usize::from(outcome);
        let weights = self.born_weights(site)?;
        let total = weights[0] + weights[1];
        let prob = if total > 0.0 {
            weights[out_idx] / total
        } else {
            0.0
        };
        if !prob.is_finite() || prob <= crate::backend::validate::PROJECT_ZERO_EPS {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "impossible postselection: qubit {qubit} has probability {prob:.3e} for outcome {out_idx}"
                ),
            });
        }
        if normalize {
            self.project_site_outcome(site, out_idx, weights);
        } else {
            self.mark_mutated();
            let t = &mut self.sites[site];
            let br = t.bond_right;
            let zeroed = 1 - out_idx;
            for alpha in 0..t.bond_left {
                let base = alpha * (2 * br) + zeroed * br;
                for beta in 0..br {
                    t.data[base + beta] = ZERO;
                }
            }
        }
        Ok(prob)
    }

    /// Measure `qubit` in the computational basis and collapse in place.
    pub(crate) fn measure_qubit_native(&mut self, qubit: usize) -> Result<bool> {
        if qubit >= self.num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        let site = self.site_for_logical(qubit);
        let weights = self.born_weights(site)?;
        let outcome = self.draw_outcome(weights);
        self.project_site_outcome(site, outcome, weights);
        Ok(outcome == 1)
    }

    /// Renormalize the MPS state at its orthogonality center, returning the
    /// squared norm before scaling.
    pub(crate) fn normalize_state(&mut self) -> Result<f64> {
        let site = 0;
        let weights = self.born_weights(site)?;
        let norm_sq = weights[0] + weights[1];
        if !norm_sq.is_finite() || norm_sq <= crate::backend::validate::PROJECT_ZERO_EPS {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("cannot normalize MPS with squared norm {norm_sq:.3e}"),
            });
        }
        self.mark_mutated();
        let scale = Complex64::new(1.0 / norm_sq.sqrt(), 0.0);
        for v in &mut self.sites[site].data {
            *v *= scale;
        }
        Ok(norm_sq)
    }

    pub(crate) fn memory_usage_bytes(&self) -> usize {
        let site_bytes: usize = self
            .sites
            .iter()
            .map(|s| s.data.capacity() * std::mem::size_of::<Complex64>())
            .sum();
        site_bytes + self.classical_bits.capacity() * std::mem::size_of::<bool>()
    }

    pub(crate) fn rng(&self) -> &rand_chacha::ChaCha8Rng {
        &self.rng
    }

    pub(crate) fn rng_mut(&mut self) -> &mut rand_chacha::ChaCha8Rng {
        &mut self.rng
    }

    pub(crate) fn set_rng(&mut self, rng: rand_chacha::ChaCha8Rng) {
        self.rng = rng;
    }

    /// Sample `Z` (or `-Z` when `invert_sign`) on `qubit` using `rng`, collapse the site
    /// onto the surviving branch, and rotate `|1>` back to `|0>` on that site.
    ///
    /// Returns `(logical_outcome, mps_was_one)` so a Clifford-frame caller can fold `X`
    /// into its prefix when `mps_was_one` is true.
    pub(crate) fn sample_and_collapse_to_zero(
        &mut self,
        qubit: usize,
        rng: &mut rand_chacha::ChaCha8Rng,
        invert_sign: bool,
    ) -> Result<(bool, bool)> {
        let site = self.site_for_logical(qubit);
        let weights = self.born_weights(site)?;
        let total = weights[0] + weights[1];
        let logical_w1 = if invert_sign { weights[0] } else { weights[1] };
        let logical_outcome = rng.random::<f64>() * total < logical_w1;
        let mps_was_one = logical_outcome ^ invert_sign;
        self.collapse_site_to_zero(site, usize::from(mps_was_one), weights);
        Ok((logical_outcome, mps_was_one))
    }

    /// Sites left of a recorded center are left isometries and sites right of
    /// it right isometries, so each environment starts at the center or at the
    /// site itself instead of at the chain end, and the center's own site needs
    /// neither.
    pub(super) fn reduced_density_site(&self, site: usize) -> [[Complex64; 2]; 2] {
        let t = &self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        let mut rho = [[ZERO; 2]; 2];

        if self.center == Some(site) {
            for alpha in 0..bl {
                for beta in 0..br {
                    let a = [t.data[t.idx(alpha, 0, beta)], t.data[t.idx(alpha, 1, beta)]];
                    for (row, rho_row) in rho.iter_mut().enumerate() {
                        for (col, rho_cell) in rho_row.iter_mut().enumerate() {
                            *rho_cell += a[row] * a[col].conj();
                        }
                    }
                }
            }
            crate::backend::reduced_density::normalize_trace(rho.as_flattened_mut(), 2);
            return rho;
        }

        let (from, to) = match self.center {
            Some(c) if c < site => (c, site),
            Some(c) => (site, c),
            None => (0, self.num_qubits - 1),
        };

        // Two-step O(chi^3) BLAS-3 contraction:
        //   T[a', (row, b)] = sum_a L[a, a'] A[a, (row, b)]
        //   W[(a', row), b'] = sum_b T[(a', row), b] R[b, b']
        //   rho[row, col]    = sum_{a', b'} W[a', row, b'] conj(A[a', col, b'])
        let width = 2 * br;
        let temp_owned;
        let temp: &[Complex64] = if from < site {
            let l_env = self.compute_left_env(from, site);
            let mut buf = vec![ZERO; bl * width];
            crate::backend::gemm::gemm_tn::<false>(&mut buf, &l_env, &t.data, bl, bl, width);
            temp_owned = buf;
            &temp_owned
        } else {
            &t.data
        };

        let w_owned;
        let w: &[Complex64] = if site < to {
            let r_env = self.compute_right_env(site, to);
            let mut buf = vec![ZERO; 2 * bl * br];
            crate::backend::gemm::gemm_nn(&mut buf, temp, &r_env, 2 * bl, br, br);
            w_owned = buf;
            &w_owned
        } else {
            temp
        };

        for alpha_p in 0..bl {
            let off = alpha_p * width;
            let w0 = &w[off..off + br];
            let w1 = &w[off + br..off + width];
            let a0 = &t.data[off..off + br];
            let a1 = &t.data[off + br..off + width];
            for beta_p in 0..br {
                let a0c = a0[beta_p].conj();
                let a1c = a1[beta_p].conj();
                rho[0][0] += w0[beta_p] * a0c;
                rho[0][1] += w0[beta_p] * a1c;
                rho[1][0] += w1[beta_p] * a0c;
                rho[1][1] += w1[beta_p] * a1c;
            }
        }

        crate::backend::reduced_density::normalize_trace(rho.as_flattened_mut(), 2);
        rho
    }

    /// Schmidt values across the bond between sites `bond` and `bond + 1`.
    ///
    /// With the center on either site of the bond, every other site is an
    /// isometry, so the singular values of the center site read as a matrix
    /// across that bond are the spectrum of the whole state. The site's data
    /// is already that matrix transposed in column-major order, and the
    /// transpose has the same singular values, so nothing is reshaped. The
    /// center walks to whichever site of the bond is nearer, or is
    /// established at the one nearer its end of the chain when none is
    /// recorded; the walk is exact and books nothing.
    pub(super) fn schmidt_values_at_bond(&mut self, bond: usize) -> Vec<f64> {
        let last = self.sites.len() - 1;
        let site = match self.center {
            Some(at) if at > bond => bond + 1,
            Some(_) => bond,
            None if 2 * bond < last => bond,
            None => bond + 1,
        };
        match self.center {
            Some(_) => self.move_center(site),
            None => self.establish_center(site),
        }
        let t = &self.sites[site];
        let (rows, cols) = if site == bond {
            (t.bond_right, 2 * t.bond_left)
        } else {
            (2 * t.bond_right, t.bond_left)
        };
        let s =
            svd_singular_values_with_workspace(&mut self.svd, &self.sites[site].data, rows, cols)
                .to_vec();
        schmidt::finish_schmidt_values(s)
    }

    /// Schmidt values from the eigenvalues of the reduced density matrix over
    /// the chain sites `sites`, ascending and at most half the chain. The
    /// center moves to the nearest site of the span so both environments are
    /// identities.
    pub(super) fn schmidt_values_by_reduced_density(
        &mut self,
        sites: &[usize],
    ) -> Result<Vec<f64>> {
        let what = "Schmidt values across a cut that is not contiguous in chain order";
        let k = sites.len();
        schmidt::check_schmidt_side(self.name(), what, k, &self.limits)?;
        let (first, last) = (sites[0], sites[k - 1]);
        let chi = self.sites[first..=last]
            .iter()
            .fold(1usize, |chi, t| chi.max(t.bond_left).max(t.bond_right));
        check_contraction_workspace(k, chi, &self.limits, what)?;
        let end = self.sites.len() - 1;
        match self.center {
            Some(at) => self.move_center(at.clamp(first, last)),
            None if first <= end - last => self.establish_center(first),
            None => self.establish_center(last),
        }
        let rho = self.reduced_density_sites(sites);
        Ok(schmidt::schmidt_values_from_density(&rho, 1 << k))
    }

    /// Reduced density matrix over the chain sites `sites` (ascending), row
    /// major `2^k x 2^k` with the leftmost site in the high bit of both
    /// indices. Requires the center inside `sites[0]..=sites[k - 1]`: the
    /// sites on either side of that span then contract to identities, and the
    /// sweep over the span carries a `(ket, bra, bond, bond)` transfer object
    /// that grows fourfold at each site it keeps open.
    pub(super) fn reduced_density_sites(&self, sites: &[usize]) -> Vec<Complex64> {
        let (first, last) = (sites[0], sites[sites.len() - 1]);
        let bl = self.sites[first].bond_left;
        let mut env: Vec<Complex64> = (0..bl * bl)
            .map(|x| if x / bl == x % bl { ONE } else { ZERO })
            .collect();
        let mut dim = 1usize;
        let mut kept = sites.iter().peekable();
        for (site, t) in self.sites.iter().enumerate().take(last + 1).skip(first) {
            let keep = kept.next_if_eq(&&site).is_some();
            let (bl, br) = (t.bond_left, t.bond_right);
            let width = 2 * br;
            let o_count = dim * dim;

            // Step 1: transpose each bl x bl block of env so env_t[o, a', a] = env[o, a, a'],
            // then compute half[o, a', i, b] = sum_a env_t[o, a', a] A[a, i, b] in one BLAS-3 GEMM.
            let mut env_t = vec![ZERO; o_count * bl * bl];
            for o in 0..o_count {
                let src = &env[o * bl * bl..(o + 1) * bl * bl];
                let dst = &mut env_t[o * bl * bl..(o + 1) * bl * bl];
                for a in 0..bl {
                    let row = &src[a * bl..(a + 1) * bl];
                    for ap in 0..bl {
                        dst[ap * bl + a] = row[ap];
                    }
                }
            }
            let mut half = vec![ZERO; o_count * bl * width];
            crate::backend::gemm::gemm_nn(&mut half, &env_t, &t.data, o_count * bl, bl, width);

            // Step 2: next[o', b, b'] = sum_{a', i, i'} half[o, a', i, b] conj(A[a', i', b'])
            // via BLAS-3 gemm_tn::<true>.
            let next_dim = if keep { 2 * dim } else { dim };
            let mut next = vec![ZERO; next_dim * next_dim * br * br];
            if !keep {
                let mut half_p = vec![ZERO; (2 * bl) * (o_count * br)];
                for o in 0..o_count {
                    let src_o = &half[o * bl * width..(o + 1) * bl * width];
                    for ap in 0..bl {
                        let row = &src_o[ap * width..(ap + 1) * width];
                        let p0 = ap * 2;
                        let p1 = p0 + 1;
                        half_p[p0 * (o_count * br) + o * br..p0 * (o_count * br) + (o + 1) * br]
                            .copy_from_slice(&row[..br]);
                        half_p[p1 * (o_count * br) + o * br..p1 * (o_count * br) + (o + 1) * br]
                            .copy_from_slice(&row[br..width]);
                    }
                }
                crate::backend::gemm::gemm_tn::<true>(
                    &mut next,
                    &half_p,
                    &t.data,
                    2 * bl,
                    o_count * br,
                    br,
                );
            } else {
                let mut half_by_i = [vec![ZERO; bl * o_count * br], vec![ZERO; bl * o_count * br]];
                for o in 0..o_count {
                    let src_o = &half[o * bl * width..(o + 1) * bl * width];
                    for ap in 0..bl {
                        let row = &src_o[ap * width..(ap + 1) * width];
                        let dst_off = ap * (o_count * br) + o * br;
                        half_by_i[0][dst_off..dst_off + br].copy_from_slice(&row[..br]);
                        half_by_i[1][dst_off..dst_off + br].copy_from_slice(&row[br..width]);
                    }
                }
                let mut a_by_ip = [vec![ZERO; bl * br], vec![ZERO; bl * br]];
                for ap in 0..bl {
                    let row = &t.data[ap * width..(ap + 1) * width];
                    a_by_ip[0][ap * br..(ap + 1) * br].copy_from_slice(&row[..br]);
                    a_by_ip[1][ap * br..(ap + 1) * br].copy_from_slice(&row[br..width]);
                }
                let mut block = vec![ZERO; o_count * br * br];
                for (i, half_i) in half_by_i.iter().enumerate() {
                    for (ip, a_ip) in a_by_ip.iter().enumerate() {
                        crate::backend::gemm::gemm_tn::<true>(
                            &mut block,
                            half_i,
                            a_ip,
                            bl,
                            o_count * br,
                            br,
                        );
                        for o in 0..o_count {
                            let (ket, bra) = (o / dim, o % dim);
                            let o_next = (2 * ket + i) * next_dim + 2 * bra + ip;
                            next[o_next * br * br..(o_next + 1) * br * br]
                                .copy_from_slice(&block[o * br * br..(o + 1) * br * br]);
                        }
                    }
                }
            }
            env = next;
            dim = next_dim;
        }
        let br = self.sites[last].bond_right;
        env.chunks_exact(br * br)
            .map(|block| (0..br).map(|b| block[b * br + b]).sum())
            .collect()
    }
}

/// Refuse a chain whose Born weights at one site sum to zero or to a value
/// that is not finite: no projection or sample can rescale it back to a state.
pub(super) fn require_weight(weights: [f64; 2]) -> Result<()> {
    let total = weights[0] + weights[1];
    if total.is_finite() && total > 0.0 {
        return Ok(());
    }
    let message = if total.is_finite() {
        "MPS truncation discarded the whole state; raise max_bond_dim or lower svd_epsilon"
            .to_string()
    } else {
        format!(
            "MPS state is not finite (squared norm {total}); check the gate parameters, and \
             max_bond_dim and svd_epsilon if truncation ran"
        )
    };
    Err(crate::error::PrismError::InvalidParameter { message })
}
