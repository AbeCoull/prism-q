//! Exact single-round and multi-round coherent qutrit leakage transition matrices
//! and dense `2^k x 2^k` logical Kraus evaluation over all `4^k` cosets.

use std::collections::HashMap;

use num_complex::Complex64;
use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::core_elim::ScaledComplex;
use super::leakage_basis::{LeakageSectorBasis, QutritRoundNoise, pauli_2x2};
use super::leakage_union::eval_distinct_leak_jump_via_union_sector;
use super::noise::{CoherentRoundNoise, CrosstalkBond, UrsellConfig, mat2_mul};
use super::pauli::{LogicalPauli, PAULI_I, PauliOp};
use super::topology::PolymerTopology;
use super::ursell::{CosetEvalOutput, UrsellScratch, eval_coset_amplitude};
use crate::error::{PrismError, Result};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Log-scaled fiber-to-fiber transition matrix `(2^k * fiber_out) x (2^k * fiber_in)`.
///
/// Row index is `(log_out * fiber_out) + f_out`, column index is `(log_in * fiber_in) + f_in`.
#[derive(Debug, Clone)]
pub struct LeakageTransitionMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Complex64>,
    pub log_scale: f64,
    pub max_tw_core: usize,
    pub max_kappa_kp: f64,
    pub max_delta_pade: f64,
}

impl LeakageTransitionMatrix {
    /// Materialize the unscaled dense row-major matrix `data * exp(log_scale)`.
    pub fn to_dense_unscaled(&self) -> Vec<Complex64> {
        if !self.log_scale.is_finite() {
            return vec![ZERO; self.rows * self.cols];
        }
        let s = self.log_scale.exp();
        self.data.iter().map(|&z| z * s).collect()
    }

    /// Multiply `self * rhs`, tracking log-scale normalization.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.cols, rhs.rows);
        let rows = self.rows;
        let cols = rhs.cols;
        let inner = self.cols;
        let mut out = vec![ZERO; rows * cols];
        if !self.log_scale.is_finite() || !rhs.log_scale.is_finite() {
            return Self {
                rows,
                cols,
                data: out,
                log_scale: f64::NEG_INFINITY,
                max_tw_core: self.max_tw_core.max(rhs.max_tw_core),
                max_kappa_kp: self.max_kappa_kp.max(rhs.max_kappa_kp),
                max_delta_pade: self.max_delta_pade.max(rhs.max_delta_pade),
            };
        }
        let mut max_abs = 0.0f64;
        for r in 0..rows {
            for k in 0..inner {
                let a = self.data[r * inner + k];
                if a == ZERO {
                    continue;
                }
                for c in 0..cols {
                    out[r * cols + c] += a * rhs.data[k * cols + c];
                }
            }
            for c in 0..cols {
                let a = out[r * cols + c].norm();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        let log_scale = if max_abs > 0.0 && max_abs.is_finite() {
            let inv = 1.0 / max_abs;
            for z in &mut out {
                *z *= inv;
            }
            self.log_scale + rhs.log_scale + max_abs.ln()
        } else {
            f64::NEG_INFINITY
        };
        Self {
            rows,
            cols,
            data: out,
            log_scale,
            max_tw_core: self.max_tw_core.max(rhs.max_tw_core),
            max_kappa_kp: self.max_kappa_kp.max(rhs.max_kappa_kp),
            max_delta_pade: self.max_delta_pade.max(rhs.max_delta_pade),
        }
    }

    /// Add `other` into `self` with log-scale stabilization.
    pub fn add_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.rows, other.rows);
        debug_assert_eq!(self.cols, other.cols);
        self.max_tw_core = self.max_tw_core.max(other.max_tw_core);
        self.max_kappa_kp = self.max_kappa_kp.max(other.max_kappa_kp);
        self.max_delta_pade = self.max_delta_pade.max(other.max_delta_pade);
        if !other.log_scale.is_finite() {
            return;
        }
        if !self.log_scale.is_finite() {
            self.data.copy_from_slice(&other.data);
            self.log_scale = other.log_scale;
            return;
        }
        let m_log = self.log_scale.max(other.log_scale);
        let sa = (self.log_scale - m_log).exp();
        let sb = (other.log_scale - m_log).exp();
        let mut max_abs = 0.0f64;
        for (a, &b) in self.data.iter_mut().zip(&other.data) {
            *a = *a * sa + b * sb;
            let n = a.norm();
            if n > max_abs {
                max_abs = n;
            }
        }
        if max_abs > 0.0 && max_abs.is_finite() {
            let inv = 1.0 / max_abs;
            for a in &mut self.data {
                *a *= inv;
            }
            self.log_scale = m_log + max_abs.ln();
        } else {
            self.log_scale = f64::NEG_INFINITY;
        }
    }
}

/// Evaluate one round's coherent qutrit leakage transition matrix
/// `K(s_out, lambda_out <- s_in, lambda_in)` via the Rank-1 Symplectic Defect Theorem.
#[allow(clippy::too_many_arguments)]
pub fn eval_leakage_round_transition(
    code: &StabilizerCode,
    noise: &QutritRoundNoise,
    base_topo: &PolymerTopology,
    sector_cache: &mut HashMap<Vec<usize>, LeakageSectorBasis>,
    s_in: &[u8],
    lambda_in: &[usize],
    s_out: &[u8],
    lambda_out: &[usize],
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> Result<LeakageTransitionMatrix> {
    let mut lam_in = lambda_in.to_vec();
    lam_in.sort_unstable();
    let mut lam_out = lambda_out.to_vec();
    lam_out.sort_unstable();

    let log_dim = 1usize << code.k;

    if lam_in.is_empty() && lam_out.is_empty() {
        let comp_noise = noise.computational_noise();
        let (k_mat, log_scale, tw, kp, dp) =
            eval_dense_logical_kraus(code, &comp_noise, base_topo, s_in, s_out, config, scratch);
        return Ok(LeakageTransitionMatrix {
            rows: log_dim,
            cols: log_dim,
            data: k_mat,
            log_scale,
            max_tw_core: tw,
            max_kappa_kp: kp,
            max_delta_pade: dp,
        });
    }

    if !lam_in.is_empty() && !sector_cache.contains_key(&lam_in) {
        let basis = LeakageSectorBasis::build(code, &lam_in, &noise.bonds, config)?;
        sector_cache.insert(lam_in.clone(), basis);
    }
    if !lam_out.is_empty() && !sector_cache.contains_key(&lam_out) {
        let basis = LeakageSectorBasis::build(code, &lam_out, &noise.bonds, config)?;
        sector_cache.insert(lam_out.clone(), basis);
    }

    if lam_in == lam_out {
        let sector = sector_cache.get(&lam_in).unwrap().clone();
        let mut stay_pref = ScaledComplex::ONE;
        for &q in &sector.lambda {
            stay_pref = stay_pref.mul_complex(noise.qutrit_unitaries[q].stay_scalar());
        }
        let red_noise = build_reduced_noise(noise, &sector, None, None, None);
        let f_dim = sector.fiber_dim;
        let g_dim = 1usize << sector.r_g;
        let sup_dim = 1usize << sector.r_c;
        let total_dim = log_dim * f_dim;

        let mut red_s_in = vec![0u8; sector.reduced_code.m_full];
        let mut red_s_out = vec![0u8; sector.reduced_code.m_full];
        for (pos, &a) in sector.untouched_checks.iter().enumerate() {
            red_s_in[pos] = s_in[a] & 1;
            red_s_out[pos] = s_out[a] & 1;
        }
        let u_cnt = sector.untouched_checks.len();

        let mut u_tilde = vec![ZERO; total_dim * total_dim];
        let mut max_tw = 0usize;
        let mut max_kp = 0.0f64;
        let mut max_dp = 0.0f64;
        let mut best_log = f64::NEG_INFINITY;

        let mut blocks: Vec<(usize, usize, Vec<Complex64>, f64)> =
            Vec::with_capacity(sup_dim * sup_dim);
        for z_in in 0..sup_dim {
            for nu in 0..sector.r_c {
                red_s_in[u_cnt + nu] = ((z_in >> nu) & 1) as u8;
            }
            for z_out in 0..sup_dim {
                for nu in 0..sector.r_c {
                    red_s_out[u_cnt + nu] = ((z_out >> nu) & 1) as u8;
                }
                let (k_blk, l_sc, tw, kp, dp) = eval_dense_logical_kraus(
                    &sector.reduced_code,
                    &red_noise,
                    &sector.reduced_topo,
                    &red_s_in,
                    &red_s_out,
                    config,
                    scratch,
                );
                max_tw = max_tw.max(tw);
                max_kp = max_kp.max(kp);
                max_dp = max_dp.max(dp);
                let total_l = l_sc + stay_pref.log_scale;
                if total_l.is_finite() && total_l > best_log {
                    best_log = total_l;
                }
                blocks.push((z_out, z_in, k_blk, total_l));
            }
        }

        if best_log.is_finite() {
            let lg_dim = log_dim * g_dim;
            for (z_out, z_in, k_blk, l_sc) in blocks {
                if !l_sc.is_finite() {
                    continue;
                }
                let scale = stay_pref.val * (l_sc - best_log).exp();
                for l_out in 0..log_dim {
                    for g_out in 0..g_dim {
                        let red_row = l_out | (g_out << code.k);
                        let f_out = (z_out << sector.r_g) | g_out;
                        let dst_row = l_out * f_dim + f_out;
                        for l_in in 0..log_dim {
                            for g_in in 0..g_dim {
                                let red_col = l_in | (g_in << code.k);
                                let f_in = (z_in << sector.r_g) | g_in;
                                let dst_col = l_in * f_dim + f_in;
                                u_tilde[dst_row * total_dim + dst_col] +=
                                    k_blk[red_row * lg_dim + red_col] * scale;
                            }
                        }
                    }
                }
            }
        }

        let m_loc = sector.build_local_measurement_matrix(code, noise, s_out);
        let (final_data, final_log) =
            apply_left_local_measurement(log_dim, f_dim, total_dim, &m_loc, &u_tilde, best_log);
        return Ok(LeakageTransitionMatrix {
            rows: total_dim,
            cols: total_dim,
            data: final_data,
            log_scale: final_log,
            max_tw_core: max_tw,
            max_kappa_kp: max_kp,
            max_delta_pade: max_dp,
        });
    }

    if lam_in.is_empty() && !lam_out.is_empty() {
        let sector = sector_cache.get(&lam_out).unwrap().clone();
        let d_in = code.canonical_destabilizer(s_in);
        let phi_gauge =
            project_bell_with_leak_rows(&sector.lambda, &sector.bell_state, noise, &d_in);
        let red_noise = build_reduced_noise(noise, &sector, None, Some(&d_in), None);
        let d_phase = d_in.phase_complex();

        let f_dim = sector.fiber_dim;
        let g_dim = 1usize << sector.r_g;
        let sup_dim = 1usize << sector.r_c;
        let rows = log_dim * f_dim;
        let cols = log_dim;

        let red_s_in = vec![0u8; sector.reduced_code.m_full];
        let mut red_s_out = vec![0u8; sector.reduced_code.m_full];
        for (pos, &a) in sector.untouched_checks.iter().enumerate() {
            red_s_out[pos] = s_out[a] & 1;
        }
        let u_cnt = sector.untouched_checks.len();

        let mut blocks = Vec::with_capacity(sup_dim);
        let mut max_tw = 0usize;
        let mut max_kp = 0.0f64;
        let mut max_dp = 0.0f64;
        let mut best_log = f64::NEG_INFINITY;

        for z_out in 0..sup_dim {
            for nu in 0..sector.r_c {
                red_s_out[u_cnt + nu] = ((z_out >> nu) & 1) as u8;
            }
            let (k_blk, l_sc, tw, kp, dp) = eval_dense_logical_kraus(
                &sector.reduced_code,
                &red_noise,
                &sector.reduced_topo,
                &red_s_in,
                &red_s_out,
                config,
                scratch,
            );
            max_tw = max_tw.max(tw);
            max_kp = max_kp.max(kp);
            max_dp = max_dp.max(dp);
            if l_sc.is_finite() && l_sc > best_log {
                best_log = l_sc;
            }
            blocks.push((z_out, k_blk, l_sc));
        }

        let mut u_tilde = vec![ZERO; rows * cols];
        if best_log.is_finite() {
            let lg_dim = log_dim * g_dim;
            for (z_out, k_blk, l_sc) in blocks {
                if !l_sc.is_finite() {
                    continue;
                }
                let scale = d_phase * (l_sc - best_log).exp();
                for l_out in 0..log_dim {
                    for g_out in 0..g_dim {
                        let red_row = l_out | (g_out << code.k);
                        let f_out = (z_out << sector.r_g) | g_out;
                        let dst_row = l_out * f_dim + f_out;
                        for l_in in 0..log_dim {
                            let mut acc = ZERO;
                            for (g_in, &pg) in phi_gauge.iter().enumerate() {
                                if pg == ZERO {
                                    continue;
                                }
                                let red_col = l_in | (g_in << code.k);
                                acc += k_blk[red_row * lg_dim + red_col] * pg;
                            }
                            u_tilde[dst_row * cols + l_in] += acc * scale;
                        }
                    }
                }
            }
        }

        let m_loc = sector.build_local_measurement_matrix(code, noise, s_out);
        let (final_data, final_log) =
            apply_left_local_measurement(log_dim, f_dim, cols, &m_loc, &u_tilde, best_log);
        return Ok(LeakageTransitionMatrix {
            rows,
            cols,
            data: final_data,
            log_scale: final_log,
            max_tw_core: max_tw,
            max_kappa_kp: max_kp,
            max_delta_pade: max_dp,
        });
    }

    if !lam_in.is_empty() && lam_out.is_empty() {
        let sector = sector_cache.get(&lam_in).unwrap().clone();
        let d_out = code.canonical_destabilizer(s_out);
        let d_phase = d_out.phase_complex().conj();
        let d_out_nop = d_out.without_phase();

        let mut boundary_bonds: SmallVec<[(usize, &CrosstalkBond); 8]> = SmallVec::new();
        for (idx, b) in noise.bonds.iter().enumerate() {
            let u_in = sector.full_to_reduced[b.u].is_none();
            let v_in = sector.full_to_reduced[b.v].is_none();
            if u_in || v_in {
                boundary_bonds.push((idx, b));
            }
        }

        let f_dim = sector.fiber_dim;
        let g_dim = 1usize << sector.r_g;
        let sup_dim = 1usize << sector.r_c;
        let rows = log_dim;
        let cols = log_dim * f_dim;
        let lg_dim = log_dim * g_dim;

        let mut red_s_in = vec![0u8; sector.reduced_code.m_full];
        let red_s_out = vec![0u8; sector.reduced_code.m_full];
        for (pos, &a) in sector.untouched_checks.iter().enumerate() {
            red_s_in[pos] = s_in[a] & 1;
        }
        let u_cnt = sector.untouched_checks.len();

        let num_b_masks = 1usize << boundary_bonds.len();
        type LeakageContrib = (usize, Vec<Complex64>, Vec<Complex64>, Complex64, f64);
        let mut all_contribs: Vec<LeakageContrib> = Vec::new();
        let mut max_tw = 0usize;
        let mut max_kp = 0.0f64;
        let mut max_dp = 0.0f64;
        let mut best_log = f64::NEG_INFINITY;

        for b_mask in 0..num_b_masks {
            let mut w_bdry = d_phase;
            let mut p_bdry = PauliOp::identity(code.n);
            let mut active_bdry: SmallVec<[(usize, &CrosstalkBond); 8]> = SmallVec::new();
            for (bi, &(orig_idx, b)) in boundary_bonds.iter().enumerate().rev() {
                if ((b_mask >> bi) & 1) != 0 {
                    w_bdry *= Complex64::new(0.0, -(0.5 * b.phi).sin());
                    let mut bp = PauliOp::identity(code.n);
                    bp.set(b.u, b.pauli_u);
                    bp.set(b.v, b.pauli_v);
                    p_bdry.mul_assign(&bp);
                    active_bdry.push((orig_idx, b));
                } else {
                    w_bdry *= Complex64::new((0.5 * b.phi).cos(), 0.0);
                }
            }
            if w_bdry == ZERO {
                continue;
            }
            let left_full = d_out_nop.mul(&p_bdry);
            let total_scalar = w_bdry * left_full.phase_complex();
            let left_nop = left_full.without_phase();

            let phi_gauge_bra =
                project_bell_with_seep_cols(&sector.lambda, &sector.bell_state, noise, &left_nop);
            let red_noise = build_reduced_noise(
                noise,
                &sector,
                Some(&left_nop),
                None,
                Some((&d_out_nop, &active_bdry)),
            );

            for z_in in 0..sup_dim {
                for nu in 0..sector.r_c {
                    red_s_in[u_cnt + nu] = ((z_in >> nu) & 1) as u8;
                }
                let (k_blk, l_sc, tw, kp, dp) = eval_dense_logical_kraus(
                    &sector.reduced_code,
                    &red_noise,
                    &sector.reduced_topo,
                    &red_s_in,
                    &red_s_out,
                    config,
                    scratch,
                );
                max_tw = max_tw.max(tw);
                max_kp = max_kp.max(kp);
                max_dp = max_dp.max(dp);
                let eff_log = if l_sc.is_finite() && total_scalar.norm() > 0.0 {
                    l_sc + total_scalar.norm().ln()
                } else {
                    f64::NEG_INFINITY
                };
                if eff_log.is_finite() && eff_log > best_log {
                    best_log = eff_log;
                }
                all_contribs.push((z_in, phi_gauge_bra.clone(), k_blk, total_scalar, l_sc));
            }
        }

        let mut out = vec![ZERO; rows * cols];
        let mut max_abs = 0.0f64;
        if best_log.is_finite() {
            for (z_in, phi_gauge_bra, k_blk, total_scalar, l_sc) in all_contribs {
                if !l_sc.is_finite() || total_scalar == ZERO {
                    continue;
                }
                let scale = total_scalar * (l_sc - best_log).exp();
                for l_out in 0..log_dim {
                    for l_in in 0..log_dim {
                        for g_in in 0..g_dim {
                            let red_col = l_in | (g_in << code.k);
                            let f_in = (z_in << sector.r_g) | g_in;
                            let dst_col = l_in * f_dim + f_in;
                            let mut acc = ZERO;
                            for (g_out, &bra) in phi_gauge_bra.iter().enumerate() {
                                if bra == ZERO {
                                    continue;
                                }
                                let red_row = l_out | (g_out << code.k);
                                acc += bra * k_blk[red_row * lg_dim + red_col];
                            }
                            out[l_out * cols + dst_col] += acc * scale;
                        }
                    }
                }
            }
            for z in &out {
                max_abs = max_abs.max(z.norm());
            }
        }

        let final_log = if max_abs > 0.0 && max_abs.is_finite() {
            let inv = 1.0 / max_abs;
            for z in &mut out {
                *z *= inv;
            }
            best_log + max_abs.ln()
        } else {
            f64::NEG_INFINITY
        };

        return Ok(LeakageTransitionMatrix {
            rows,
            cols,
            data: out,
            log_scale: final_log,
            max_tw_core: max_tw,
            max_kappa_kp: max_kp,
            max_delta_pade: max_dp,
        });
    }

    eval_distinct_leak_jump_via_union_sector(
        code,
        noise,
        sector_cache,
        s_in,
        &lam_in,
        s_out,
        &lam_out,
        config,
        scratch,
    )
}

/// Evaluate the exact `2^k x 2^k` logical Kraus matrix `K(s_out <- s_in)` over all `4^k`
/// logical cosets, returning `(normalized_matrix, log_scale, max_tw, max_kappa_kp, max_delta_pade)`.
pub fn eval_dense_logical_kraus(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    topo: &PolymerTopology,
    s_in: &[u8],
    s_out: &[u8],
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> (Vec<Complex64>, f64, usize, f64, f64) {
    let k = code.k;
    let dim = 1usize << k;
    let mut delta_s = vec![0u8; code.m_full];
    for a in 0..code.m_full {
        delta_s[a] = (s_out[a] ^ s_in[a]) & 1;
    }
    let mut e_star = code.canonical_destabilizer(&delta_s);
    greedy_reduce_pauli_weight(code, &mut e_star);
    let decomp = code.decompose_witness(&e_star);

    let mut sin_dot_astar = 0u8;
    for (pos, &bit) in decomp.alpha_indep.iter().enumerate() {
        if bit != 0 {
            sin_dot_astar ^= s_in[code.indep_indices[pos]] & 1;
        }
    }
    let sin_phase = if sin_dot_astar != 0 { 2u8 } else { 0u8 };

    let all_l = LogicalPauli::all_for_k(k);
    let mut coeffs: Vec<(LogicalPauli, ScaledComplex)> = Vec::with_capacity(all_l.len());
    let mut max_log = f64::NEG_INFINITY;
    let mut max_tw = 0usize;
    let mut max_kp = 0.0f64;
    let mut max_dp = 0.0f64;
    let mut tau = vec![PAULI_I; code.n];

    for bar_l in all_l {
        let (bar_lp, eta_phase) = bar_l.mul_with_phase(decomp.logical);
        let lp_op = code.logical_pauli_op(bar_lp);
        let prod = lp_op.mul(&e_star);
        let total_phase = (decomp.omega_phase + eta_phase + sin_phase + prod.phase) & 3;
        for (q, slot) in tau.iter_mut().enumerate() {
            *slot = prod.get(q);
        }

        let res: CosetEvalOutput =
            eval_coset_amplitude(code, noise, topo, s_in, &tau, total_phase, config, scratch);
        max_tw = max_tw.max(res.tw_core);
        max_kp = max_kp.max(res.kappa_kp);
        max_dp = max_dp.max(res.delta_pade);
        if !res.amplitude.is_zero() && res.amplitude.log_scale > max_log {
            max_log = res.amplitude.log_scale;
        }
        coeffs.push((bar_l, res.amplitude));
    }

    let mut mat = vec![ZERO; dim * dim];
    if !max_log.is_finite() {
        return (mat, f64::NEG_INFINITY, max_tw, max_kp, max_dp);
    }

    let mut col_in = vec![ZERO; dim];
    let mut col_out = vec![ZERO; dim];
    for c in 0..dim {
        col_in.fill(ZERO);
        col_in[c] = ONE;
        col_out.fill(ZERO);
        for &(bar_l, sc) in &coeffs {
            if sc.is_zero() {
                continue;
            }
            let val = sc.val * (sc.log_scale - max_log).exp();
            bar_l.apply_add_to_state(k, val, &col_in, &mut col_out);
        }
        for r in 0..dim {
            mat[r * dim + c] = col_out[r];
        }
    }

    let mut max_abs = 0.0f64;
    for &z in &mat {
        max_abs = max_abs.max(z.norm());
    }
    let final_log = if max_abs > 0.0 && max_abs.is_finite() {
        let inv = 1.0 / max_abs;
        for z in &mut mat {
            *z *= inv;
        }
        max_log + max_abs.ln()
    } else {
        f64::NEG_INFINITY
    };

    (mat, final_log, max_tw, max_kp, max_dp)
}

/// Evaluate the multi-round coherent qutrit Kraus operator summing over spacetime leakage
/// worldlines with `|Lambda^{(t)}| <= max_leaked`.
#[allow(clippy::too_many_arguments)]
pub fn eval_multi_round_leakage_kraus(
    code: &StabilizerCode,
    noise: &QutritRoundNoise,
    base_topo: &PolymerTopology,
    syndromes: &[Vec<u8>],
    final_lambda: &[usize],
    max_leaked: usize,
    config: &UrsellConfig,
) -> Result<LeakageTransitionMatrix> {
    let mut sector_cache: HashMap<Vec<usize>, LeakageSectorBasis> = HashMap::new();
    let mut scratch = UrsellScratch::default();
    eval_multi_round_leakage_kraus_cached(
        code,
        noise,
        base_topo,
        &mut sector_cache,
        syndromes,
        final_lambda,
        max_leaked,
        config,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_multi_round_leakage_kraus_cached(
    code: &StabilizerCode,
    noise: &QutritRoundNoise,
    base_topo: &PolymerTopology,
    sector_cache: &mut HashMap<Vec<usize>, LeakageSectorBasis>,
    syndromes: &[Vec<u8>],
    final_lambda: &[usize],
    max_leaked: usize,
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> Result<LeakageTransitionMatrix> {
    let t_rounds = syndromes.len();
    if t_rounds == 0 {
        return Err(PrismError::InvalidParameter {
            message: "syndromes must have at least one round".into(),
        });
    }

    let mut subsets: Vec<Vec<usize>> = vec![Vec::new()];
    if max_leaked >= 1 {
        for q in 0..code.n {
            subsets.push(vec![q]);
        }
    }
    if max_leaked >= 2 && code.d > 2 {
        for q1 in 0..code.n {
            for q2 in (q1 + 1)..code.n {
                subsets.push(vec![q1, q2]);
            }
        }
    }
    let mut target_final = final_lambda.to_vec();
    target_final.sort_unstable();

    let s0 = vec![0u8; code.m_full];
    let log_dim = 1usize << code.k;

    let mut cur_map: HashMap<Vec<usize>, LeakageTransitionMatrix> = HashMap::new();
    let mut id_data = vec![ZERO; log_dim * log_dim];
    for i in 0..log_dim {
        id_data[i * log_dim + i] = ONE;
    }
    cur_map.insert(
        Vec::new(),
        LeakageTransitionMatrix {
            rows: log_dim,
            cols: log_dim,
            data: id_data,
            log_scale: 0.0,
            max_tw_core: 0,
            max_kappa_kp: 0.0,
            max_delta_pade: 0.0,
        },
    );

    for t in 0..t_rounds {
        let s_in = if t == 0 { &s0 } else { &syndromes[t - 1] };
        let s_out = &syndromes[t];
        let next_candidates: Vec<Vec<usize>> = if t + 1 == t_rounds {
            vec![target_final.clone()]
        } else {
            subsets.clone()
        };

        let mut next_map: HashMap<Vec<usize>, LeakageTransitionMatrix> = HashMap::new();
        for lam_out in &next_candidates {
            for (lam_in, acc_in) in &cur_map {
                let mut u_cnt = lam_in.len();
                for &q in lam_out {
                    if lam_in.binary_search(&q).is_err() {
                        u_cnt += 1;
                    }
                }
                if u_cnt >= code.d {
                    continue;
                }
                let step = eval_leakage_round_transition(
                    code,
                    noise,
                    base_topo,
                    sector_cache,
                    s_in,
                    lam_in,
                    s_out,
                    lam_out,
                    config,
                    scratch,
                )?;
                let prod = step.mul(acc_in);
                next_map
                    .entry(lam_out.clone())
                    .and_modify(|e| e.add_assign(&prod))
                    .or_insert(prod);
            }
        }
        cur_map = next_map;
    }

    Ok(cur_map
        .remove(&target_final)
        .unwrap_or(LeakageTransitionMatrix {
            rows: log_dim,
            cols: log_dim,
            data: vec![ZERO; log_dim * log_dim],
            log_scale: f64::NEG_INFINITY,
            max_tw_core: 0,
            max_kappa_kp: 0.0,
            max_delta_pade: 0.0,
        }))
}

fn project_bell_with_leak_rows(
    lambda: &[usize],
    bell: &[Complex64],
    noise: &QutritRoundNoise,
    d_in: &PauliOp,
) -> Vec<Complex64> {
    let r_g = lambda.len();
    let g_dim = 1usize << r_g;
    let p_dim = 1usize << r_g;
    let mut eff_rows: Vec<[Complex64; 2]> = Vec::with_capacity(r_g);
    for &q in lambda {
        let crow = noise.qutrit_unitaries[q].leak_row();
        let dp = d_in.get(q);
        let pmat = pauli_2x2(dp);
        let r0 = crow[0] * pmat[0][0] + crow[1] * pmat[1][0];
        let r1 = crow[0] * pmat[0][1] + crow[1] * pmat[1][1];
        eff_rows.push([r0, r1]);
    }
    let mut out = vec![ZERO; g_dim];
    for p in 0..p_dim {
        let mut prod = ONE;
        for (li, row) in eff_rows.iter().enumerate() {
            prod *= row[(p >> li) & 1];
        }
        if prod == ZERO {
            continue;
        }
        for g in 0..g_dim {
            out[g] += prod * bell[(p << r_g) | g];
        }
    }
    out
}

fn project_bell_with_seep_cols(
    lambda: &[usize],
    bell: &[Complex64],
    noise: &QutritRoundNoise,
    d_out: &PauliOp,
) -> Vec<Complex64> {
    let r_g = lambda.len();
    let g_dim = 1usize << r_g;
    let p_dim = 1usize << r_g;
    let mut eff_cols: Vec<[Complex64; 2]> = Vec::with_capacity(r_g);
    for &q in lambda {
        let bcol = noise.qutrit_unitaries[q].seep_col();
        let dp = d_out.get(q);
        let pmat = pauli_2x2(dp);
        let c0 = pmat[0][0] * bcol[0] + pmat[0][1] * bcol[1];
        let c1 = pmat[1][0] * bcol[0] + pmat[1][1] * bcol[1];
        eff_cols.push([c0, c1]);
    }
    let mut bra = vec![ZERO; g_dim];
    for p in 0..p_dim {
        let mut prod = ONE;
        for (li, col) in eff_cols.iter().enumerate() {
            prod *= col[(p >> li) & 1];
        }
        if prod == ZERO {
            continue;
        }
        for g in 0..g_dim {
            bra[g] += bell[(p << r_g) | g].conj() * prod;
        }
    }
    bra
}

fn build_reduced_noise(
    noise: &QutritRoundNoise,
    sector: &LeakageSectorBasis,
    left_pauli: Option<&PauliOp>,
    right_pauli: Option<&PauliOp>,
    seep_bond_conj: Option<(&PauliOp, &[(usize, &CrosstalkBond)])>,
) -> CoherentRoundNoise {
    let mut mats = Vec::with_capacity(sector.un_lambda.len());
    for &q in &sector.un_lambda {
        let mut m = noise.qutrit_unitaries[q].comp_block();
        if let Some(lp) = left_pauli {
            let p = lp.get(q);
            if p != PAULI_I {
                m = mat2_mul(&pauli_2x2(p), &m);
            }
        }
        if let Some(rp) = right_pauli {
            let p = rp.get(q);
            if p != PAULI_I {
                m = mat2_mul(&m, &pauli_2x2(p));
            }
        }
        mats.push(m);
    }
    let mut red_bonds = Vec::new();
    for (orig_j, b) in noise.bonds.iter().enumerate() {
        if let (Some(ru), Some(rv)) = (sector.full_to_reduced[b.u], sector.full_to_reduced[b.v]) {
            let mut rb = CrosstalkBond::new(ru, rv, b.pauli_u, b.pauli_v, b.phi);
            if let Some((d_out_nop, active_bdry)) = seep_bond_conj {
                // Pushing D_out and active boundary Paulis right to the single-qubit layer
                // conjugates interior bond orig_j by D_out and by every active boundary bond
                // applied after it (orig_b > orig_j).
                rb = rb.conjugated(d_out_nop.get(b.u), d_out_nop.get(b.v));
                for &(orig_b, bb) in active_bdry {
                    if orig_b > orig_j {
                        let pu = if bb.u == b.u {
                            bb.pauli_u
                        } else if bb.v == b.u {
                            bb.pauli_v
                        } else {
                            PAULI_I
                        };
                        let pv = if bb.u == b.v {
                            bb.pauli_u
                        } else if bb.v == b.v {
                            bb.pauli_v
                        } else {
                            PAULI_I
                        };
                        rb = rb.conjugated(pu, pv);
                    }
                }
            }
            red_bonds.push(rb);
        }
    }
    CoherentRoundNoise::from_matrices(&mats, red_bonds)
}

pub(crate) fn apply_left_local_measurement(
    log_dim: usize,
    f_dim: usize,
    cols: usize,
    m_loc: &[Complex64],
    u_tilde: &[Complex64],
    u_log: f64,
) -> (Vec<Complex64>, f64) {
    let rows = log_dim * f_dim;
    let mut out = vec![ZERO; rows * cols];
    if !u_log.is_finite() {
        return (out, f64::NEG_INFINITY);
    }
    let mut max_abs = 0.0f64;
    for l in 0..log_dim {
        let base_r = l * f_dim;
        for f_out in 0..f_dim {
            for f_mid in 0..f_dim {
                let mv = m_loc[f_out * f_dim + f_mid];
                if mv == ZERO {
                    continue;
                }
                let dst_row = (base_r + f_out) * cols;
                let src_row = (base_r + f_mid) * cols;
                for c in 0..cols {
                    out[dst_row + c] += mv * u_tilde[src_row + c];
                }
            }
            let dst_row = (base_r + f_out) * cols;
            for c in 0..cols {
                max_abs = max_abs.max(out[dst_row + c].norm());
            }
        }
    }
    let final_log = if max_abs > 0.0 && max_abs.is_finite() {
        let inv = 1.0 / max_abs;
        for z in &mut out {
            *z *= inv;
        }
        u_log + max_abs.ln()
    } else {
        f64::NEG_INFINITY
    };
    (out, final_log)
}

fn greedy_reduce_pauli_weight(code: &StabilizerCode, op: &mut PauliOp) {
    let mut improved = true;
    while improved {
        improved = false;
        let mut cur_w = op.weight();
        for g in &code.checks {
            let cand = op.mul(g).without_phase();
            let w = cand.weight();
            if w < cur_w {
                *op = cand;
                cur_w = w;
                improved = true;
            }
        }
    }
}
