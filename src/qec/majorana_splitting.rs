//! Exact `2n x 2n` Kasteleyn-Pfaffian Majorana logical Kraus oracle and continuous weight
//! Bravyi-Vargo multilevel splitting for rotated planar surface codes under coherent
//! `Rz(theta)` data qubit noise.

use std::collections::VecDeque;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::decoder::ShotDecoder;
use super::{DetectorErrorModel, MatchingDecoder};
use crate::error::{PrismError, Result};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const I_UNIT: Complex64 = Complex64::new(0.0, 1.0);
const NODAL_TAU_GUARD: f64 = 2e-2;

/// Largest rotated surface code distance admitted by [`MajoranaSurfaceOracle::new`].
pub const MAX_MAJORANA_SURFACE_DISTANCE: usize = 25;

/// Configuration for coherent Bravyi-Vargo multilevel splitting over
/// [`MajoranaSurfaceOracle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MajoranaSplittingOptions {
    pub seed: u64,
    /// Starting coherent angle in radians at the top of the splitting ladder.
    pub theta_top: f64,
    /// Independent parallel Markov chains per level (at least 2 for jackknife error bars).
    pub num_walkers: usize,
    /// Top-level direct Metropolis steps per chain.
    pub top_level_steps: usize,
    /// Unrecorded equilibration steps per walker at each level.
    pub burn_steps: usize,
    /// Recorded Metropolis steps per walker at each level.
    pub sample_steps: usize,
    /// Stride in steps between recorded Bennett ratio samples.
    pub thin: usize,
    /// Maximum Woodbury updates between exact `O(n^3)` refactorizations.
    pub refactor_period: usize,
}

impl Default for MajoranaSplittingOptions {
    fn default() -> Self {
        Self {
            seed: 42,
            theta_top: 0.35,
            num_walkers: 16,
            top_level_steps: 20_000,
            burn_steps: 800,
            sample_steps: 4_000,
            thin: 10,
            refactor_period: 50,
        }
    }
}

impl MajoranaSplittingOptions {
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_theta_top(mut self, theta_top: f64) -> Self {
        self.theta_top = theta_top;
        self
    }

    pub fn with_num_walkers(mut self, num_walkers: usize) -> Self {
        self.num_walkers = num_walkers;
        self
    }

    pub fn with_top_level_steps(mut self, top_level_steps: usize) -> Self {
        self.top_level_steps = top_level_steps;
        self
    }

    pub fn with_burn_steps(mut self, burn_steps: usize) -> Self {
        self.burn_steps = burn_steps;
        self
    }

    pub fn with_sample_steps(mut self, sample_steps: usize) -> Self {
        self.sample_steps = sample_steps;
        self
    }

    pub fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.theta_top.is_finite()
            || self.theta_top <= 0.0
            || self.theta_top >= std::f64::consts::PI
        {
            return Err(PrismError::InvalidParameter {
                message: format!("theta_top must lie in (0, pi), got {}", self.theta_top),
            });
        }
        if self.num_walkers < 2 {
            return Err(PrismError::InvalidParameter {
                message: format!("num_walkers must be at least 2, got {}", self.num_walkers),
            });
        }
        if self.top_level_steps == 0 || self.sample_steps == 0 || self.thin == 0 {
            return Err(PrismError::InvalidParameter {
                message: "top_level_steps, sample_steps, and thin must be positive".into(),
            });
        }
        Ok(())
    }
}

/// Coherent logical error rate and residual logical rotation estimate from
/// [`MajoranaSurfaceOracle::estimate_logical_error_rate_splitting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MajoranaSplittingEstimate {
    /// Logical `X`-basis failure probability `p_L = (1 - E_XX) / 2`.
    pub logical_error_rate: f64,
    /// Base-10 logarithm of `logical_error_rate`, accurate below `f64` subnormals.
    pub log10_error_rate: f64,
    pub standard_error: f64,
    pub relative_error: f64,
    /// Residual coherent logical `Z` rotation angle `atan2(E_YX, E_XX)` in radians.
    pub residual_logical_angle: f64,
    pub num_levels: usize,
    pub mean_acceptance: f64,
}

/// Exact Majorana Pfaffian logical-Kraus oracle for an odd-distance rotated planar
/// surface code under uniform coherent `Rz(theta)` data-qubit rotations.
#[derive(Debug, Clone)]
pub struct MajoranaSurfaceOracle {
    d: usize,
    n: usize,
    m_x: usize,
    q_to_x_stabs: Vec<Vec<usize>>,
    x_logical: Vec<bool>,
    m0: Vec<f64>,
    kasteleyn_eps: Vec<f64>,
    base_sign: f64,
    adj_pairs: Vec<(usize, usize)>,
}

impl MajoranaSurfaceOracle {
    /// Construct the Kasteleyn-oriented Majorana oracle for odd distance `3 <= distance <= 25`.
    pub fn new(distance: usize) -> Result<Self> {
        if !(3..=MAX_MAJORANA_SURFACE_DISTANCE).contains(&distance) || distance.is_multiple_of(2) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "Majorana surface code distance must be odd in 3..={MAX_MAJORANA_SURFACE_DISTANCE}, got {distance}"
                ),
            });
        }
        let d = distance;
        let n = d * d;
        let mut x_stabs = Vec::new();
        let mut x_centers = Vec::new();

        for pr_idx in 0..=d {
            let pr = pr_idx as isize - 1;
            for pc_idx in 0..=d {
                let pc = pc_idx as isize - 1;
                let is_x = if pr >= 0 && pr < d as isize - 1 && pc >= 0 && pc < d as isize - 1 {
                    ((pr + pc) & 1) == 0
                } else {
                    (pr == -1 && pc >= 0 && pc < d as isize - 1 && (pc & 1) == 1)
                        || (pr == d as isize - 1 && pc >= 0 && pc < d as isize - 1 && (pc & 1) == 0)
                };
                if !is_x {
                    continue;
                }
                let mut qubits = Vec::with_capacity(4);
                for dr in 0..=1isize {
                    for dc in 0..=1isize {
                        let (r, c) = (pr + dr, pc + dc);
                        if r >= 0 && r < d as isize && c >= 0 && c < d as isize {
                            qubits.push((r as usize) * d + (c as usize));
                        }
                    }
                }
                x_stabs.push(qubits);
                x_centers.push((pc as f64 + 0.5, -(pr as f64 + 0.5)));
            }
        }

        let m_x = x_stabs.len();
        debug_assert_eq!(m_x, (n - 1) / 2);

        let mut q_to_x_stabs = vec![Vec::new(); n];
        for (si, qs) in x_stabs.iter().enumerate() {
            for &q in qs {
                q_to_x_stabs[q].push(si);
            }
        }
        let mut x_logical = vec![false; n];
        for r in 0..d {
            x_logical[r * d] = true;
        }

        // Planar graph G_X U {bdry}: each data qubit j is an edge (2j, 2j+1).
        let bdry = m_x;
        let mut edge_u = vec![0usize; n];
        for j in 0..n {
            edge_u[j] = q_to_x_stabs[j][0];
        }

        let mut vert_modes = vec![Vec::new(); m_x + 1];
        for p in 0..m_x {
            let (cx, cy) = x_centers[p];
            let mut inc: Vec<(f64, usize)> = x_stabs[p]
                .iter()
                .map(|&j| {
                    let angle = (-((j / d) as f64) - cy).atan2((j % d) as f64 - cx);
                    let mode = if edge_u[j] == p { 2 * j } else { 2 * j + 1 };
                    (angle, mode)
                })
                .collect();
            inc.sort_by(|a, b| a.0.total_cmp(&b.0));
            vert_modes[p] = inc.into_iter().map(|(_, m)| m).collect();
        }
        // CCW around infinity = left boundary going up then right boundary going down.
        let mut bdry_modes = Vec::with_capacity(2 * d);
        for r in (0..d).rev() {
            bdry_modes.push(2 * (r * d) + 1);
        }
        for r in 0..d {
            bdry_modes.push(2 * (r * d + (d - 1)) + 1);
        }
        vert_modes[bdry] = bdry_modes;

        let dim = 2 * n;
        let mut m0 = vec![0.0f64; dim * dim];
        let mut ccw_next = vec![0usize; dim];
        for modes in &vert_modes {
            let deg = modes.len();
            for a in 0..deg {
                ccw_next[modes[a]] = modes[(a + 1) % deg];
                for b in (a + 1)..deg {
                    m0[modes[a] * dim + modes[b]] = 1.0;
                    m0[modes[b] * dim + modes[a]] = -1.0;
                }
            }
        }

        // Extract planar faces and solve Kasteleyn signs via dual BFS spanning tree.
        let mut visited_he = vec![false; dim];
        let mut faces = Vec::new();
        for start in 0..dim {
            if visited_he[start] {
                continue;
            }
            let mut face = Vec::new();
            let mut cur = start;
            while !visited_he[cur] {
                visited_he[cur] = true;
                face.push(cur);
                cur = ccw_next[cur ^ 1];
            }
            faces.push(face);
        }

        let num_faces = faces.len();
        let mut he_face = vec![0usize; dim];
        for (fi, face) in faces.iter().enumerate() {
            for &h in face {
                he_face[h] = fi;
            }
        }
        let mut dual_adj = vec![Vec::new(); num_faces];
        for j in 0..n {
            let (f0, f1) = (he_face[2 * j], he_face[2 * j + 1]);
            if f0 != f1 {
                dual_adj[f0].push((f1, j));
                dual_adj[f1].push((f0, j));
            }
        }

        let mut parent_face = vec![usize::MAX; num_faces];
        let mut parent_edge = vec![usize::MAX; num_faces];
        let mut bfs = Vec::with_capacity(num_faces);
        let mut q = VecDeque::new();
        parent_face[0] = 0;
        q.push_back(0);
        while let Some(f) = q.pop_front() {
            bfs.push(f);
            for &(nf, ej) in &dual_adj[f] {
                if parent_face[nf] == usize::MAX {
                    parent_face[nf] = f;
                    parent_edge[nf] = ej;
                    q.push_back(nf);
                }
            }
        }

        let mut kasteleyn_eps = vec![1.0f64; n];
        for &fi in bfs.iter().rev() {
            if fi == 0 {
                continue;
            }
            let face = &faces[fi];
            let l = face.len();
            let mut prod = -1.0f64;
            for t in 0..l {
                let h = face[t];
                let v_sign = m0[(h ^ 1) * dim + face[(t + 1) % l]];
                let dir = if (h & 1) == 0 { 1.0 } else { -1.0 };
                prod *= v_sign * dir * kasteleyn_eps[h / 2];
            }
            if prod < 0.0 {
                kasteleyn_eps[parent_edge[fi]] = -kasteleyn_eps[parent_edge[fi]];
            }
        }

        let mut adj_pairs = Vec::new();
        for qs in &x_stabs {
            for i in 0..qs.len() {
                for k in (i + 1)..qs.len() {
                    adj_pairs.push((qs[i].min(qs[k]), qs[i].max(qs[k])));
                }
            }
        }
        adj_pairs.sort_unstable();
        adj_pairs.dedup();

        let mut oracle = Self {
            d,
            n,
            m_x,
            q_to_x_stabs,
            x_logical,
            m0,
            kasteleyn_eps,
            base_sign: 1.0,
            adj_pairs,
        };
        let (_, ph) = oracle.exact_log_alpha(&vec![false; n], 0.05);
        if ph.re < 0.0 {
            oracle.base_sign = -1.0;
        }
        Ok(oracle)
    }

    pub fn distance(&self) -> usize {
        self.d
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    pub fn num_x_stabilizers(&self) -> usize {
        self.m_x
    }

    /// Exact logical `|0_L>` Kraus diagonal entry `alpha_s = <0_L | C_s U(theta) | 0_L>` for
    /// a pure-`Z` operator `error_z` matching the syndrome `s` (and `beta_s = (-1)^|error_z| alpha_s^*`).
    pub fn syndrome_amplitude(&self, error_z: &[bool], theta: f64) -> Result<Complex64> {
        self.validate_error_and_theta(error_z, theta)?;
        let (ln_mag, phase) = self.exact_log_alpha(error_z, theta);
        Ok(if ln_mag.is_finite() {
            phase * ln_mag.exp()
        } else {
            ZERO
        })
    }

    /// Exact coherent Born probability `P_coh(s) = |alpha_s|^2` of the syndrome of `error_z`.
    pub fn syndrome_probability(&self, error_z: &[bool], theta: f64) -> Result<f64> {
        self.validate_error_and_theta(error_z, theta)?;
        let (ln_mag, _) = self.exact_log_alpha(error_z, theta);
        Ok(if ln_mag.is_finite() {
            (2.0 * ln_mag).exp()
        } else {
            0.0
        })
    }

    /// Estimate the MWPM-decoded coherent logical error rate and residual logical angle
    /// via continuous-weight Bravyi-Vargo multilevel splitting.
    pub fn estimate_logical_error_rate_splitting(
        &self,
        theta: f64,
        options: &MajoranaSplittingOptions,
    ) -> Result<MajoranaSplittingEstimate> {
        validate_theta(theta)?;
        options.validate()?;

        let theta_top = options.theta_top.max(theta);
        let mut ladder = vec![theta_top];
        let step_ratio = (-1.8 / (self.d as f64 + 1.0)).exp().clamp(0.55, 0.90);
        while *ladder.last().expect("non-empty") > theta * 1.001 {
            ladder.push((*ladder.last().expect("non-empty") * step_ratio).max(theta));
        }
        if ladder.len() == 1 {
            ladder[0] = theta;
        }

        let p_eff = (0.5 * theta).sin().powi(2).clamp(1e-6, 0.49);
        let decoder = self.build_matching_decoder(p_eff)?;

        let top_chains = options.num_walkers.max(16);
        let (p0, se0, top_thl) = self.direct_mc(
            &decoder,
            ladder[0],
            top_chains,
            options.top_level_steps,
            options.burn_steps.min(1_000),
            options.seed,
        );
        let top_var_ln = if p0 > 0.0 { (se0 / p0).powi(2) } else { 0.0 };

        if ladder.len() == 1 {
            let rel = top_var_ln.sqrt();
            return Ok(MajoranaSplittingEstimate {
                logical_error_rate: p0,
                log10_error_rate: if p0 > 0.0 {
                    p0.log10()
                } else {
                    f64::NEG_INFINITY
                },
                standard_error: p0 * rel,
                relative_error: rel,
                residual_logical_angle: top_thl,
                num_levels: 1,
                mean_acceptance: 1.0,
            });
        }

        let mut walker_errors: Vec<Vec<bool>> = (0..options.num_walkers)
            .map(|w| {
                let mut rng =
                    ChaCha8Rng::seed_from_u64(options.seed.wrapping_add(1_000 + w as u64));
                self.random_minimal_failing_error(&mut rng)
            })
            .collect();

        let num_levels = ladder.len();
        let mut fwd_per_level: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_levels - 1];
        let mut bwd_per_level: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_levels - 1];
        let mut total_acc = 0.0;
        let mut bottom_im_over_z = Vec::new();

        for lvl in 0..num_levels {
            let th = ladder[lvl];
            let th_next = (lvl + 1 < num_levels).then(|| ladder[lvl + 1]);
            let th_prev = (lvl > 0).then(|| ladder[lvl - 1]);

            let run_walker = |(w_idx, e_start): (usize, &Vec<bool>)| {
                let mut rng = ChaCha8Rng::seed_from_u64(
                    options.seed
                        ^ ((lvl as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ ((w_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut st = WoodburyState::new(self, e_start, th, options.refactor_period);
                let mut st_next = th_next
                    .map(|tn| WoodburyState::new(self, e_start, tn, options.refactor_period));
                let mut st_prev = th_prev
                    .map(|tp| WoodburyState::new(self, e_start, tp, options.refactor_period));

                let mut scratch = decoder.scratch();
                let mut out_row = [0u64; 1];
                let mut cur_eff = self.eval_eff_parity(&decoder, &st, &mut out_row, &mut scratch);
                let (_, mut cur_ln_wz, mut cur_fz, mut cur_fim) =
                    logical_weights_from_alpha(st.ln_mag, st.phase, cur_eff);

                let mut accepted = 0usize;
                let cap = options.sample_steps / options.thin + 1;
                let mut fwd_vals = Vec::with_capacity(cap);
                let mut bwd_vals = Vec::with_capacity(cap);
                let mut im_ratios = Vec::new();

                for step in 0..(options.burn_steps + options.sample_steps) {
                    let did_accept = if rng.random::<f64>() < 0.50 {
                        let j = rng.random_range(0..self.n);
                        let (new_lm, new_ph) = st.propose_flip_1q(j);
                        st.toggle_det_row(j);
                        let mwpm = decode_one(&decoder, &st.det_row, &mut out_row, &mut scratch);
                        st.toggle_det_row(j);
                        let new_wt = if st.e[j] {
                            st.weight - 1
                        } else {
                            st.weight + 1
                        };
                        let new_wobs = st.walker_obs ^ u8::from(self.x_logical[j]);
                        let eff = ((new_wt & 1) as u8) ^ mwpm ^ new_wobs;
                        let (_, prop_ln_wz, prop_fz, prop_fim) =
                            logical_weights_from_alpha(new_lm, new_ph, eff);
                        let d_ln = prop_ln_wz - cur_ln_wz;
                        if d_ln >= 0.0 || rng.random::<f64>().ln() < d_ln {
                            st.apply_flip_1q(j);
                            if let Some(sn) = st_next.as_mut() {
                                sn.apply_flip_1q(j);
                            }
                            if let Some(sp) = st_prev.as_mut() {
                                sp.apply_flip_1q(j);
                            }
                            cur_eff = eff;
                            cur_ln_wz = prop_ln_wz;
                            cur_fz = prop_fz;
                            cur_fim = prop_fim;
                            true
                        } else {
                            false
                        }
                    } else {
                        let (j1, j2) = self.adj_pairs[rng.random_range(0..self.adj_pairs.len())];
                        let (new_lm, new_ph) = st.propose_flip_2q(j1, j2);
                        st.toggle_det_row(j1);
                        st.toggle_det_row(j2);
                        let mwpm = decode_one(&decoder, &st.det_row, &mut out_row, &mut scratch);
                        st.toggle_det_row(j2);
                        st.toggle_det_row(j1);
                        let dw = (if st.e[j1] { -1isize } else { 1 })
                            + (if st.e[j2] { -1isize } else { 1 });
                        let new_wt = (st.weight as isize + dw) as usize;
                        let new_wobs = st.walker_obs
                            ^ u8::from(self.x_logical[j1])
                            ^ u8::from(self.x_logical[j2]);
                        let eff = ((new_wt & 1) as u8) ^ mwpm ^ new_wobs;
                        let (_, prop_ln_wz, prop_fz, prop_fim) =
                            logical_weights_from_alpha(new_lm, new_ph, eff);
                        let d_ln = prop_ln_wz - cur_ln_wz;
                        if d_ln >= 0.0 || rng.random::<f64>().ln() < d_ln {
                            st.apply_flip_1q(j1);
                            st.apply_flip_1q(j2);
                            if let Some(sn) = st_next.as_mut() {
                                sn.apply_flip_1q(j1);
                                sn.apply_flip_1q(j2);
                            }
                            if let Some(sp) = st_prev.as_mut() {
                                sp.apply_flip_1q(j1);
                                sp.apply_flip_1q(j2);
                            }
                            cur_eff = eff;
                            cur_ln_wz = prop_ln_wz;
                            cur_fz = prop_fz;
                            cur_fim = prop_fim;
                            true
                        } else {
                            false
                        }
                    };

                    if step >= options.burn_steps {
                        if did_accept {
                            accepted += 1;
                        }
                        if (step - options.burn_steps).is_multiple_of(options.thin) {
                            if let Some(sn) = st_next.as_ref() {
                                let (_, ln_n, _, _) =
                                    logical_weights_from_alpha(sn.ln_mag, sn.phase, cur_eff);
                                fwd_vals.push(ln_n - cur_ln_wz);
                            }
                            if let Some(sp) = st_prev.as_ref() {
                                let (_, ln_p, _, _) =
                                    logical_weights_from_alpha(sp.ln_mag, sp.phase, cur_eff);
                                bwd_vals.push(cur_ln_wz - ln_p);
                            }
                            if lvl + 1 == num_levels && cur_fz > 1e-30 {
                                im_ratios.push(cur_fim / cur_fz);
                            }
                        }
                    }
                }
                (
                    st.e,
                    fwd_vals,
                    bwd_vals,
                    accepted as f64 / options.sample_steps as f64,
                    im_ratios,
                )
            };

            #[cfg(feature = "parallel")]
            let outputs: Vec<_> = walker_errors
                .par_iter()
                .enumerate()
                .map(run_walker)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let outputs: Vec<_> = walker_errors.iter().enumerate().map(run_walker).collect();

            for (w_idx, (e_end, fv, bv, acc, imr)) in outputs.into_iter().enumerate() {
                walker_errors[w_idx] = e_end;
                total_acc += acc;
                if lvl + 1 < num_levels {
                    fwd_per_level[lvl].push(fv);
                }
                if lvl > 0 {
                    bwd_per_level[lvl - 1].push(bv);
                }
                if lvl + 1 == num_levels {
                    bottom_im_over_z.extend(imr);
                }
            }
        }

        let mut ln_cum = p0.ln();
        for k in 0..(num_levels - 1) {
            let all_f: Vec<f64> = fwd_per_level[k].iter().flatten().copied().collect();
            let all_b: Vec<f64> = bwd_per_level[k].iter().flatten().copied().collect();
            ln_cum += bennett_log_ratio_continuous(&all_f, &all_b);
        }

        let nw = options.num_walkers;
        let jack: Vec<f64> = (0..nw)
            .map(|omit| {
                let mut ln_j = 0.0;
                for k in 0..(num_levels - 1) {
                    let f_j: Vec<f64> = fwd_per_level[k]
                        .iter()
                        .enumerate()
                        .filter(|&(w, _)| w != omit)
                        .flat_map(|(_, v)| v.iter().copied())
                        .collect();
                    let b_j: Vec<f64> = bwd_per_level[k]
                        .iter()
                        .enumerate()
                        .filter(|&(w, _)| w != omit)
                        .flat_map(|(_, v)| v.iter().copied())
                        .collect();
                    ln_j += bennett_log_ratio_continuous(&f_j, &b_j);
                }
                ln_j
            })
            .collect();
        let j_mean = jack.iter().sum::<f64>() / nw as f64;
        let mcmc_var_ln =
            ((nw - 1) as f64 / nw as f64) * jack.iter().map(|&x| (x - j_mean).powi(2)).sum::<f64>();

        let p_l = ln_cum.exp();
        let rel_err = (top_var_ln + mcmc_var_ln).sqrt();
        let mean_im = if bottom_im_over_z.is_empty() {
            0.0
        } else {
            bottom_im_over_z.iter().sum::<f64>() / bottom_im_over_z.len() as f64
        };
        let residual_logical_angle = (p_l * mean_im).atan2(1.0 - 2.0 * p_l);

        Ok(MajoranaSplittingEstimate {
            logical_error_rate: p_l,
            log10_error_rate: ln_cum / std::f64::consts::LN_10,
            standard_error: p_l * rel_err,
            relative_error: rel_err,
            residual_logical_angle,
            num_levels,
            mean_acceptance: total_acc / (num_levels * nw) as f64,
        })
    }

    fn validate_error_and_theta(&self, error_z: &[bool], theta: f64) -> Result<()> {
        if error_z.len() != self.n {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "error_z length {} does not match {} data qubits",
                    error_z.len(),
                    self.n
                ),
            });
        }
        validate_theta(theta)
    }

    fn build_matching_decoder(&self, p_phys: f64) -> Result<MatchingDecoder> {
        let mut dem_text = String::new();
        for q in 0..self.n {
            dem_text.push_str(&format!("error({p_phys:.8})"));
            for &si in &self.q_to_x_stabs[q] {
                dem_text.push_str(&format!(" D{si}"));
            }
            if self.x_logical[q] {
                dem_text.push_str(" L0");
            }
            dem_text.push('\n');
        }
        let dem = DetectorErrorModel::from_text(&dem_text)?;
        MatchingDecoder::from_model(&dem)
    }

    fn random_minimal_failing_error(&self, rng: &mut ChaCha8Rng) -> Vec<bool> {
        let r = rng.random_range(0..self.d);
        let mut cols: Vec<usize> = (0..self.d).collect();
        for i in (1..self.d).rev() {
            let j = rng.random_range(0..=i);
            cols.swap(i, j);
        }
        let mut e = vec![false; self.n];
        for &c in &cols[..self.d.div_ceil(2)] {
            e[r * self.d + c] = true;
        }
        e
    }

    fn eval_eff_parity(
        &self,
        decoder: &MatchingDecoder,
        st: &WoodburyState<'_>,
        out_row: &mut [u64; 1],
        scratch: &mut <MatchingDecoder as ShotDecoder>::Scratch,
    ) -> u8 {
        let mwpm = decode_one(decoder, &st.det_row, out_row, scratch);
        ((st.weight & 1) as u8) ^ mwpm ^ st.walker_obs
    }

    fn direct_mc(
        &self,
        decoder: &MatchingDecoder,
        theta: f64,
        num_chains: usize,
        steps_per_chain: usize,
        burn: usize,
        seed: u64,
    ) -> (f64, f64, f64) {
        let run_chain = |c: usize| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                seed ^ ((c as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut st = WoodburyState::new(self, &vec![false; self.n], theta, 50);
            let mut scratch = decoder.scratch();
            let mut out_row = [0u64; 1];
            let mut cur_ln_p = 2.0 * st.ln_mag;
            let eff0 = self.eval_eff_parity(decoder, &st, &mut out_row, &mut scratch);
            let (_, _, mut cur_fz, mut cur_fim) =
                logical_weights_from_alpha(st.ln_mag, st.phase, eff0);

            let mut sum_fz = 0.0;
            let mut sum_fim = 0.0;
            for step in 0..(burn + steps_per_chain) {
                let j = rng.random_range(0..self.n);
                let (new_lm, new_ph) = st.propose_flip_1q(j);
                let prop_ln_p = 2.0 * new_lm;
                let d_ln = prop_ln_p - cur_ln_p;
                if d_ln >= 0.0 || rng.random::<f64>().ln() < d_ln {
                    st.apply_flip_1q(j);
                    cur_ln_p = prop_ln_p;
                    let eff = self.eval_eff_parity(decoder, &st, &mut out_row, &mut scratch);
                    let (_, _, fz, fim) = logical_weights_from_alpha(new_lm, new_ph, eff);
                    cur_fz = fz;
                    cur_fim = fim;
                }
                if step >= burn {
                    sum_fz += cur_fz;
                    sum_fim += cur_fim;
                }
            }
            (
                sum_fz / steps_per_chain as f64,
                sum_fim / steps_per_chain as f64,
            )
        };

        #[cfg(feature = "parallel")]
        let res: Vec<(f64, f64)> = (0..num_chains).into_par_iter().map(run_chain).collect();
        #[cfg(not(feature = "parallel"))]
        let res: Vec<(f64, f64)> = (0..num_chains).map(run_chain).collect();

        let mean_pl = res.iter().map(|r| r.0).sum::<f64>() / num_chains as f64;
        let var_pl = res.iter().map(|r| (r.0 - mean_pl).powi(2)).sum::<f64>()
            / (num_chains * (num_chains - 1)) as f64;
        let mean_im = res.iter().map(|r| r.1).sum::<f64>() / num_chains as f64;
        (mean_pl, var_pl.sqrt(), mean_im.atan2(1.0 - 2.0 * mean_pl))
    }

    fn build_matrix_and_log_pref(
        &self,
        e: &[bool],
        theta: f64,
    ) -> (Vec<Complex64>, f64, Complex64) {
        let dim = 2 * self.n;
        let half = 0.5 * theta;
        let (c_val, s_val) = (half.cos(), half.sin());
        let (cot, tan) = (c_val / s_val, s_val / c_val);
        let (ln_c, ln_s) = (c_val.ln(), s_val.ln());

        let mut a: Vec<Complex64> = self.m0.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let mut log_pref = 0.0;
        let mut neg_i_pow = 0usize;

        for (j, (&ej, &eps)) in e.iter().zip(&self.kasteleyn_eps).enumerate() {
            let lam = if !ej {
                log_pref += ln_s;
                neg_i_pow = (neg_i_pow + 1) & 3;
                Complex64::new(0.0, eps * cot)
            } else {
                log_pref += ln_c;
                Complex64::new(0.0, -eps * tan)
            };
            let (p, q) = (2 * j, 2 * j + 1);
            a[p * dim + q] += lam;
            a[q * dim + p] -= lam;
        }
        let phase_pow = match neg_i_pow {
            0 => ONE,
            1 => -I_UNIT,
            2 => -ONE,
            _ => I_UNIT,
        };
        (a, log_pref, phase_pow * self.base_sign)
    }

    fn exact_log_alpha(&self, e: &[bool], theta: f64) -> (f64, Complex64) {
        let dim = 2 * self.n;
        let (mut a, log_pref, pref_phase) = self.build_matrix_and_log_pref(e, theta);
        let (log_pf, pf_phase) = pfaffian_parlett_reid_log(&mut a, dim);
        if !log_pf.is_finite() {
            return (f64::NEG_INFINITY, ZERO);
        }
        let phase = pref_phase * pf_phase;
        let nrm = phase.norm();
        (
            log_pref + log_pf,
            if nrm > 0.0 { phase / nrm } else { ZERO },
        )
    }

    fn exact_pfaffian_and_inverse(
        &self,
        e: &[bool],
        theta: f64,
    ) -> (f64, Complex64, Vec<Complex64>) {
        let dim = 2 * self.n;
        let (a_orig, log_pref, pref_phase) = self.build_matrix_and_log_pref(e, theta);
        let mut a_pf = a_orig.clone();
        let (log_pf, pf_phase) = pfaffian_parlett_reid_log(&mut a_pf, dim);
        let w_rm = invert_skew_matrix(&a_orig, dim);
        let phase = pref_phase * pf_phase;
        let nrm = phase.norm();
        (
            log_pref + log_pf,
            if nrm > 0.0 { phase / nrm } else { ZERO },
            w_rm,
        )
    }
}

fn validate_theta(theta: f64) -> Result<()> {
    if !theta.is_finite() || theta <= 0.0 || theta >= std::f64::consts::PI {
        return Err(PrismError::InvalidParameter {
            message: format!("coherent rotation angle theta must lie in (0, pi), got {theta}"),
        });
    }
    Ok(())
}

#[inline]
fn decode_one(
    decoder: &MatchingDecoder,
    det_row: &[u64],
    out_row: &mut [u64; 1],
    scratch: &mut <MatchingDecoder as ShotDecoder>::Scratch,
) -> u8 {
    out_row[0] = 0;
    let _ = decoder.decode_shot(det_row, out_row, scratch);
    (out_row[0] & 1) as u8
}

#[cfg(feature = "parallel")]
fn invert_skew_matrix(a_rm: &[Complex64], dim: usize) -> Vec<Complex64> {
    use faer::linalg::solvers::Solve;
    use faer::{MatMut, MatRef};
    let a_cm: Vec<Complex64> = a_rm.iter().map(|&z| -z).collect();
    let lu = MatRef::from_column_major_slice(&a_cm, dim, dim).partial_piv_lu();
    let mut w_cm = vec![ZERO; dim * dim];
    for i in 0..dim {
        w_cm[i * dim + i] = ONE;
    }
    lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut w_cm, dim, dim));
    let mut w_rm = vec![ZERO; dim * dim];
    for i in 0..dim {
        for j in (i + 1)..dim {
            let val = 0.5 * (w_cm[j * dim + i] - w_cm[i * dim + j]);
            w_rm[i * dim + j] = val;
            w_rm[j * dim + i] = -val;
        }
    }
    w_rm
}

#[cfg(not(feature = "parallel"))]
fn invert_skew_matrix(a_rm: &[Complex64], dim: usize) -> Vec<Complex64> {
    let mut a = a_rm.to_vec();
    let mut inv = vec![ZERO; dim * dim];
    for i in 0..dim {
        inv[i * dim + i] = ONE;
    }
    for col in 0..dim {
        let mut piv = col;
        let mut best = a[col * dim + col].norm();
        for r in (col + 1)..dim {
            let v = a[r * dim + col].norm();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            for c in 0..dim {
                a.swap(col * dim + c, piv * dim + c);
                inv.swap(col * dim + c, piv * dim + c);
            }
        }
        let inv_diag = ONE / a[col * dim + col];
        for c in col..dim {
            a[col * dim + c] *= inv_diag;
        }
        for c in 0..dim {
            inv[col * dim + c] *= inv_diag;
        }
        for r in 0..dim {
            if r == col {
                continue;
            }
            let f = a[r * dim + col];
            if f == ZERO {
                continue;
            }
            for c in col..dim {
                let v = a[col * dim + c];
                a[r * dim + c] -= f * v;
            }
            for c in 0..dim {
                let v = inv[col * dim + c];
                inv[r * dim + c] -= f * v;
            }
        }
    }
    let mut w_rm = vec![ZERO; dim * dim];
    for i in 0..dim {
        for j in (i + 1)..dim {
            let val = 0.5 * (inv[i * dim + j] - inv[j * dim + i]);
            w_rm[i * dim + j] = val;
            w_rm[j * dim + i] = -val;
        }
    }
    w_rm
}

/// Exact `O(n^3)` pivoted Parlett-Reid Pfaffian in `(ln |Pf|, Pf / |Pf|)` form.
fn pfaffian_parlett_reid_log(a: &mut [Complex64], dim: usize) -> (f64, Complex64) {
    let mut log_abs = 0.0;
    let mut phase = ONE;
    let mut u = vec![ZERO; dim];
    let mut b = vec![ZERO; dim];

    let mut k = 0;
    while k < dim {
        let mut piv = k + 1;
        let mut best = a[k * dim + piv].norm();
        for j in (k + 2)..dim {
            let v = a[k * dim + j].norm();
            if v > best {
                best = v;
                piv = j;
            }
        }
        if best < 1e-300 {
            return (f64::NEG_INFINITY, ZERO);
        }
        if piv != k + 1 {
            let r1 = k + 1;
            for j in k..dim {
                a.swap(r1 * dim + j, piv * dim + j);
            }
            for i in k..dim {
                a.swap(i * dim + r1, i * dim + piv);
            }
            phase = -phase;
        }

        let pval = a[k * dim + (k + 1)];
        let mag = pval.norm();
        log_abs += mag.ln();
        phase *= pval / mag;

        if k + 2 < dim {
            let inv_piv = ONE / pval;
            let m = dim - (k + 2);
            let rk = k * dim + (k + 2);
            let rk1 = (k + 1) * dim + (k + 2);
            for i in 0..m {
                u[i] = a[rk + i] * inv_piv;
                b[i] = a[rk1 + i];
            }
            for i in 0..m {
                let (bi, ui) = (b[i], u[i]);
                let ro = (k + 2 + i) * dim + (k + 2);
                for j in (i + 1)..m {
                    a[ro + j] += bi * u[j] - ui * b[j];
                }
            }
            for i in 0..m {
                let ri = k + 2 + i;
                for j in (i + 1)..m {
                    let rj = k + 2 + j;
                    a[rj * dim + ri] = -a[ri * dim + rj];
                }
            }
        }
        k += 2;
    }
    (log_abs, phase)
}

#[inline]
fn logical_weights_from_alpha(
    ln_mag: f64,
    phase: Complex64,
    effective_parity: u8,
) -> (f64, f64, f64, f64) {
    let ln_p = 2.0 * ln_mag;
    let (re, im) = (phase.re, phase.im);
    let (frac_z, frac_im) = if effective_parity == 0 {
        (im * im, -2.0 * re * im)
    } else {
        (re * re, 2.0 * re * im)
    };
    let ln_wz = if frac_z > 0.0 {
        ln_p + frac_z.ln()
    } else {
        f64::NEG_INFINITY
    };
    (ln_p, ln_wz, frac_z, frac_im)
}

struct WoodburyState<'a> {
    oracle: &'a MajoranaSurfaceOracle,
    theta: f64,
    cot: f64,
    tan: f64,
    ln_cot: f64,
    e: Vec<bool>,
    weight: usize,
    walker_obs: u8,
    det_row: Vec<u64>,
    ln_mag: f64,
    phase: Complex64,
    w: Vec<Complex64>,
    up_buf: Vec<Complex64>,
    uq_buf: Vec<Complex64>,
    updates_since_refactor: usize,
    refactor_period: usize,
}

impl<'a> WoodburyState<'a> {
    fn new(
        oracle: &'a MajoranaSurfaceOracle,
        e_init: &[bool],
        theta: f64,
        refactor_period: usize,
    ) -> Self {
        let half = 0.5 * theta;
        let (cot, tan) = (half.cos() / half.sin(), half.sin() / half.cos());
        let (ln_mag, phase, w) = oracle.exact_pfaffian_and_inverse(e_init, theta);
        let weight = e_init.iter().filter(|&&b| b).count();
        let walker_obs = e_init
            .iter()
            .enumerate()
            .fold(0u8, |acc, (j, &b)| acc ^ u8::from(b && oracle.x_logical[j]));
        let mut det_row = vec![0u64; oracle.m_x.div_ceil(64).max(1)];
        for (j, &b) in e_init.iter().enumerate() {
            if b {
                for &si in &oracle.q_to_x_stabs[j] {
                    det_row[si / 64] ^= 1u64 << (si % 64);
                }
            }
        }
        let dim = 2 * oracle.n;
        Self {
            oracle,
            theta,
            cot,
            tan,
            ln_cot: cot.ln(),
            e: e_init.to_vec(),
            weight,
            walker_obs,
            det_row,
            ln_mag,
            phase,
            w,
            up_buf: vec![ZERO; dim],
            uq_buf: vec![ZERO; dim],
            updates_since_refactor: 0,
            refactor_period,
        }
    }

    #[inline]
    fn toggle_det_row(&mut self, j: usize) {
        for &si in &self.oracle.q_to_x_stabs[j] {
            self.det_row[si / 64] ^= 1u64 << (si % 64);
        }
    }

    #[inline]
    fn flip_params(&self, j: usize) -> (Complex64, f64, Complex64) {
        let eps = self.oracle.kasteleyn_eps[j];
        if !self.e[j] {
            (
                Complex64::new(0.0, -eps * (self.cot + self.tan)),
                self.ln_cot,
                I_UNIT,
            )
        } else {
            (
                Complex64::new(0.0, eps * (self.cot + self.tan)),
                -self.ln_cot,
                -I_UNIT,
            )
        }
    }

    #[inline]
    fn propose_flip_1q(&self, j: usize) -> (f64, Complex64) {
        let dim = 2 * self.oracle.n;
        let (delta, d_ln, mult_ph) = self.flip_params(j);
        let tau = ONE + delta * self.w[(2 * j + 1) * dim + 2 * j];
        let tau_mag = tau.norm();
        if tau_mag < 1e-13 {
            let mut e_tmp = self.e.clone();
            e_tmp[j] = !e_tmp[j];
            return self.oracle.exact_log_alpha(&e_tmp, self.theta);
        }
        let ph = self.phase * mult_ph * (tau / tau_mag);
        let nrm = ph.norm();
        (
            self.ln_mag + d_ln + tau_mag.ln(),
            if nrm > 0.0 { ph / nrm } else { ZERO },
        )
    }

    #[inline]
    fn propose_flip_2q(&self, j1: usize, j2: usize) -> (f64, Complex64) {
        let dim = 2 * self.oracle.n;
        let (d1, d_ln1, ph1) = self.flip_params(j1);
        let (d2, d_ln2, ph2) = self.flip_params(j2);
        let (p1, q1, p2, q2) = (2 * j1, 2 * j1 + 1, 2 * j2, 2 * j2 + 1);
        let tau1 = ONE + d1 * self.w[q1 * dim + p1];
        if tau1.norm() < 1e-6 {
            let mut e_tmp = self.e.clone();
            e_tmp[j1] = !e_tmp[j1];
            e_tmp[j2] = !e_tmp[j2];
            return self.oracle.exact_log_alpha(&e_tmp, self.theta);
        }
        let w1_q2_p2 = self.w[q2 * dim + p2]
            + (d1 / tau1)
                * (self.w[q2 * dim + p1] * self.w[p2 * dim + q1]
                    - self.w[q2 * dim + q1] * self.w[p2 * dim + p1]);
        let tau2 = ONE + d2 * w1_q2_p2;
        if tau2.norm() < 1e-6 {
            let mut e_tmp = self.e.clone();
            e_tmp[j1] = !e_tmp[j1];
            e_tmp[j2] = !e_tmp[j2];
            return self.oracle.exact_log_alpha(&e_tmp, self.theta);
        }
        let prod = tau1 * tau2;
        let mag = prod.norm();
        let ph = self.phase * ph1 * ph2 * (prod / mag);
        let nrm = ph.norm();
        (
            self.ln_mag + d_ln1 + d_ln2 + mag.ln(),
            if nrm > 0.0 { ph / nrm } else { ZERO },
        )
    }

    fn apply_flip_1q(&mut self, j: usize) {
        let dim = 2 * self.oracle.n;
        let (delta, d_ln, mult_ph) = self.flip_params(j);
        let (p, q) = (2 * j, 2 * j + 1);
        let tau = ONE + delta * self.w[q * dim + p];

        if self.e[j] {
            self.e[j] = false;
            self.weight -= 1;
        } else {
            self.e[j] = true;
            self.weight += 1;
        }
        if self.oracle.x_logical[j] {
            self.walker_obs ^= 1;
        }
        self.toggle_det_row(j);

        self.updates_since_refactor += 1;
        if tau.norm() < NODAL_TAU_GUARD
            || (self.refactor_period > 0 && self.updates_since_refactor >= self.refactor_period)
        {
            let (ln_mag, phase, w) = self.oracle.exact_pfaffian_and_inverse(&self.e, self.theta);
            self.ln_mag = ln_mag;
            self.phase = phase;
            self.w = w;
            self.updates_since_refactor = 0;
            return;
        }

        let coeff = delta / tau;
        let tau_mag = tau.norm();
        self.ln_mag += d_ln + tau_mag.ln();
        self.phase *= mult_ph * (tau / tau_mag);
        let nrm = self.phase.norm();
        if nrm > 0.0 {
            self.phase /= nrm;
        }

        for i in 0..dim {
            self.up_buf[i] = self.w[i * dim + p];
            self.uq_buf[i] = self.w[i * dim + q];
        }
        for i in 0..dim {
            let up_i = coeff * self.up_buf[i];
            let uq_i = coeff * self.uq_buf[i];
            let row = i * dim;
            for k in (i + 1)..dim {
                self.w[row + k] += up_i * self.uq_buf[k] - uq_i * self.up_buf[k];
            }
        }
        for i in 0..dim {
            for k in (i + 1)..dim {
                self.w[k * dim + i] = -self.w[i * dim + k];
            }
        }
    }
}

fn bennett_log_ratio_continuous(fwd: &[f64], bwd: &[f64]) -> f64 {
    let (n1, n2) = (fwd.len() as f64, bwd.len() as f64);
    let offset = (n1 / n2).ln();
    let mut c = 0.5 * (fwd.iter().sum::<f64>() / n1 + bwd.iter().sum::<f64>() / n2);
    for _ in 0..80 {
        let num: f64 = fwd
            .iter()
            .map(|&d| 1.0 / (1.0 + (c - d + offset).clamp(-500.0, 500.0).exp()))
            .sum();
        let den: f64 = bwd
            .iter()
            .map(|&d| 1.0 / (1.0 + (d - c - offset).clamp(-500.0, 500.0).exp()))
            .sum();
        if num <= 0.0 || den <= 0.0 {
            break;
        }
        let next = c + (num / n1).ln() - (den / n2).ln();
        if (next - c).abs() < 1e-12 {
            return next;
        }
        c = next;
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qec::{
        CoherentBmpsOptions, CoherentSurfaceCode, CoherentSurfaceNoise, CoherentSurfaceSimulator,
    };

    #[test]
    fn d3_and_d5_match_coherent_bmps_to_machine_precision() {
        let rho_plus = [
            [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
            [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
        ];
        for &(d, theta) in &[(3usize, 0.05), (3, 0.30), (5, 0.15)] {
            let oracle = MajoranaSurfaceOracle::new(d).unwrap();
            let csc = CoherentSurfaceCode::new(d).unwrap();
            let sim = CoherentSurfaceSimulator::new(
                csc.clone(),
                CoherentSurfaceNoise::Unitary {
                    rx: 0.0,
                    ry: 0.0,
                    rz: theta,
                },
                CoherentBmpsOptions {
                    max_bond_dim: 32,
                    svd_cutoff: 1e-30,
                    seed: 42,
                    mh_burn_in: 0,
                },
            )
            .unwrap();
            let s_z = vec![false; csc.num_z_stabilizers()];
            let mut rng = ChaCha8Rng::seed_from_u64(42);
            for idx in 0..16 {
                let mut e = vec![false; oracle.n];
                if idx > 0 {
                    for bit in &mut e {
                        if rng.random::<f64>() < 0.2 {
                            *bit = true;
                        }
                    }
                }
                let mut s_x = vec![false; oracle.m_x];
                for (q, &bit) in e.iter().enumerate() {
                    if bit {
                        for &si in &oracle.q_to_x_stabs[q] {
                            s_x[si] = !s_x[si];
                        }
                    }
                }
                let p_maj = oracle.syndrome_probability(&e, theta).unwrap();
                let p_bmps = sim
                    .logical_channel(&s_x, &s_z, &rho_plus)
                    .unwrap()
                    .syndrome_probability;
                assert!(
                    (p_maj - p_bmps).abs() < 1e-12,
                    "d={d} theta={theta} idx={idx}: maj={p_maj} bmps={p_bmps}"
                );
            }
        }
    }

    #[test]
    fn woodbury_rank2_stays_within_1e10_over_500_flips() {
        let oracle = MajoranaSurfaceOracle::new(7).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let e0 = oracle.random_minimal_failing_error(&mut rng);
        let mut st = WoodburyState::new(&oracle, &e0, 0.05, 50);
        for _ in 0..500 {
            let j = rng.random_range(0..oracle.n);
            st.apply_flip_1q(j);
        }
        let (ex_ln, ex_ph) = oracle.exact_log_alpha(&st.e, 0.05);
        let rel = (st.phase * (st.ln_mag - ex_ln).exp() - ex_ph).norm();
        assert!(rel < 1e-10, "Woodbury drift {rel:.3e} exceeded 1e-10");
    }

    #[test]
    fn d3_splitting_matches_exact_rate() {
        let oracle = MajoranaSurfaceOracle::new(3).unwrap();
        let opts = MajoranaSplittingOptions::default()
            .with_seed(42)
            .with_num_walkers(8)
            .with_top_level_steps(8_000)
            .with_burn_steps(400)
            .with_sample_steps(2_000);
        let est = oracle
            .estimate_logical_error_rate_splitting(0.05, &opts)
            .unwrap();
        let exact_pl = 1.945729e-5;
        let z = (est.logical_error_rate - exact_pl).abs() / est.standard_error.max(1e-12);
        assert!(
            z < 4.0,
            "d=3 splitting {:.4e} ± {:.4e} deviated from exact {:.4e} (z={z:.2})",
            est.logical_error_rate,
            est.standard_error,
            exact_pl
        );
    }

    #[test]
    fn validation_rejects_bad_distances_and_angles() {
        assert!(MajoranaSurfaceOracle::new(2).is_err());
        assert!(MajoranaSurfaceOracle::new(4).is_err());
        assert!(MajoranaSurfaceOracle::new(27).is_err());
        let oracle = MajoranaSurfaceOracle::new(3).unwrap();
        assert!(oracle.syndrome_probability(&[false; 8], 0.1).is_err());
        assert!(oracle.syndrome_probability(&[false; 9], 0.0).is_err());
        assert!(
            oracle
                .estimate_logical_error_rate_splitting(
                    0.05,
                    &MajoranaSplittingOptions::default().with_num_walkers(1)
                )
                .is_err()
        );
    }
}
