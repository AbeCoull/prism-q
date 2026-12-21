//! Exact union-sector evaluation for distinct non-empty leakage jumps
//! `Lambda_in -> Lambda_out` with `|Lambda_in U Lambda_out| < d`.

use std::collections::HashMap;

use num_complex::Complex64;
use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::leakage::{
    LeakageTransitionMatrix, apply_left_local_measurement, eval_dense_logical_kraus,
};
use super::leakage_basis::{LeakageSectorBasis, QutritRoundNoise, pauli_2x2};
use super::noise::{CoherentRoundNoise, CrosstalkBond, UrsellConfig, mat2_mul};
use super::pauli::{I_POW, LogicalPauli, PAULI_I, PauliOp};
#[cfg(test)]
use super::qutrit_oracle::{
    apply_pauli_op_to_sv, apply_two_qubit_pauli_rot, build_code_zero_state,
};
use super::ursell::UrsellScratch;
use crate::error::{PrismError, Result};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Evaluate a distinct non-empty leakage transition via the common union sector
/// `Lambda_U = lam_in U lam_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_distinct_leak_jump_via_union_sector(
    code: &StabilizerCode,
    noise: &QutritRoundNoise,
    sector_cache: &mut HashMap<Vec<usize>, LeakageSectorBasis>,
    s_in: &[u8],
    lam_in: &[usize],
    s_out: &[u8],
    lam_out: &[usize],
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> Result<LeakageTransitionMatrix> {
    let mut lam_union = lam_in.to_vec();
    lam_union.extend_from_slice(lam_out);
    lam_union.sort_unstable();
    lam_union.dedup();
    if lam_union.len() >= code.d {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "leakage jump union size {} >= code distance {}",
                lam_union.len(),
                code.d
            ),
        });
    }
    if code.k + lam_union.len() > 8 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "dense leakage transition requires k + |Lambda_in U Lambda_out| <= 8, got {}",
                code.k + lam_union.len()
            ),
        });
    }

    if !sector_cache.contains_key(lam_in) {
        let b = LeakageSectorBasis::build(code, lam_in, &noise.bonds, config)?;
        sector_cache.insert(lam_in.to_vec(), b);
    }
    if !sector_cache.contains_key(lam_out) {
        let b = LeakageSectorBasis::build(code, lam_out, &noise.bonds, config)?;
        sector_cache.insert(lam_out.to_vec(), b);
    }
    if !sector_cache.contains_key(&lam_union) {
        let b = LeakageSectorBasis::build(code, &lam_union, &noise.bonds, config)?;
        sector_cache.insert(lam_union.clone(), b);
    }
    let sec_in = sector_cache.get(lam_in).unwrap().clone();
    let sec_out = sector_cache.get(lam_out).unwrap().clone();
    let sec_u = sector_cache.get(&lam_union).unwrap().clone();

    let log_dim = 1usize << code.k;
    let f_in_dim = sec_in.fiber_dim;
    let f_out_dim = sec_out.fiber_dim;
    let rows = log_dim * f_out_dim;
    let cols = log_dim * f_in_dim;

    let mut stay_pref = ONE;
    let mut s_leak: SmallVec<[usize; 8]> = SmallVec::new();
    let mut s_seep: SmallVec<[usize; 8]> = SmallVec::new();
    for &q in &lam_union {
        let in_l = lam_in.binary_search(&q).is_ok();
        let out_l = lam_out.binary_search(&q).is_ok();
        match (in_l, out_l) {
            (true, true) => stay_pref *= noise.qutrit_unitaries[q].stay_scalar(),
            (false, true) => s_leak.push(q),
            (true, false) => s_seep.push(q),
            (false, false) => unreachable!(),
        }
    }
    if stay_pref == ZERO {
        return Ok(LeakageTransitionMatrix {
            rows,
            cols,
            data: vec![ZERO; rows * cols],
            log_scale: f64::NEG_INFINITY,
            max_tw_core: 0,
            max_kappa_kp: 0.0,
            max_delta_pade: 0.0,
        });
    }

    let r_g_in = sec_in.r_g;
    let r_g_out = sec_out.r_g;
    let r_g_u = sec_u.r_g;
    let g_in_dim = 1usize << r_g_in;
    let g_out_dim = 1usize << r_g_out;
    let g_u_dim = 1usize << r_g_u;
    let sup_in_dim = 1usize << sec_in.r_c;
    let sup_out_dim = 1usize << sec_out.r_c;
    let p_in_dim = 1usize << r_g_in;
    let p_out_dim = 1usize << r_g_out;
    let p_leak_dim = 1usize << s_leak.len();
    let p_seep_dim = 1usize << s_seep.len();
    let lg_u_dim = log_dim * g_u_dim;

    let u_pos_in: SmallVec<[usize; 8]> = lam_in
        .iter()
        .map(|q| lam_union.binary_search(q).unwrap())
        .collect();
    let u_pos_leak: SmallVec<[usize; 8]> = s_leak
        .iter()
        .map(|q| lam_union.binary_search(q).unwrap())
        .collect();
    let mut c_in = vec![ZERO; g_in_dim * p_leak_dim * g_u_dim];
    let scale_in = p_in_dim as f64;
    for g_in in 0..g_in_dim {
        for p_leak in 0..p_leak_dim {
            let mut p_u_leak = 0usize;
            for (j, &upos) in u_pos_leak.iter().enumerate() {
                if ((p_leak >> j) & 1) != 0 {
                    p_u_leak |= 1usize << upos;
                }
            }
            for g_u in 0..g_u_dim {
                let mut acc = ZERO;
                for p_in in 0..p_in_dim {
                    let b_in = sec_in.bell_state[(p_in << r_g_in) | g_in];
                    if b_in == ZERO {
                        continue;
                    }
                    let mut p_u = p_u_leak;
                    for (i, &upos) in u_pos_in.iter().enumerate() {
                        if ((p_in >> i) & 1) != 0 {
                            p_u |= 1usize << upos;
                        }
                    }
                    acc += b_in.conj() * sec_u.bell_state[(p_u << r_g_u) | g_u];
                }
                c_in[(g_in * p_leak_dim + p_leak) * g_u_dim + g_u] = acc * scale_in;
            }
        }
    }

    let u_pos_out: SmallVec<[usize; 8]> = lam_out
        .iter()
        .map(|q| lam_union.binary_search(q).unwrap())
        .collect();
    let u_pos_seep: SmallVec<[usize; 8]> = s_seep
        .iter()
        .map(|q| lam_union.binary_search(q).unwrap())
        .collect();
    let mut c_out_conj = vec![ZERO; g_out_dim * p_seep_dim * g_u_dim];
    let scale_out = p_out_dim as f64;
    for g_out in 0..g_out_dim {
        for p_seep in 0..p_seep_dim {
            let mut p_u_seep = 0usize;
            for (j, &upos) in u_pos_seep.iter().enumerate() {
                if ((p_seep >> j) & 1) != 0 {
                    p_u_seep |= 1usize << upos;
                }
            }
            for g_u in 0..g_u_dim {
                let mut acc = ZERO;
                for p_out in 0..p_out_dim {
                    let b_out = sec_out.bell_state[(p_out << r_g_out) | g_out];
                    if b_out == ZERO {
                        continue;
                    }
                    let mut p_u = p_u_seep;
                    for (i, &upos) in u_pos_out.iter().enumerate() {
                        if ((p_out >> i) & 1) != 0 {
                            p_u |= 1usize << upos;
                        }
                    }
                    acc += b_out.conj() * sec_u.bell_state[(p_u << r_g_u) | g_u];
                }
                c_out_conj[(g_out * p_seep_dim + p_seep) * g_u_dim + g_u] =
                    (acc * scale_out).conj();
            }
        }
    }

    let mut red_s_u_in = vec![0u8; sec_in.reduced_code.m_full];
    for (pos, &a) in sec_in.untouched_checks.iter().enumerate() {
        red_s_u_in[pos] = s_in[a] & 1;
    }
    let d_u_in = sec_in.reduced_code.canonical_destabilizer(&red_s_u_in);
    let u_in_cnt = sec_in.untouched_checks.len();

    struct InBranch {
        d_in_phase: Complex64,
        sigma_r: Vec<u8>,
        bar_l_r: LogicalPauli,
        phi_r: u8,
        phi_in: Vec<Complex64>,
    }
    let mut in_branches: Vec<InBranch> = Vec::with_capacity(sup_in_dim);
    for z_in in 0..sup_in_dim {
        let mut op_z = PauliOp::identity(sec_in.un_lambda.len());
        for nu in 0..sec_in.r_c {
            if ((z_in >> nu) & 1) != 0 {
                op_z.mul_assign(&sec_in.reduced_code.destabs[u_in_cnt + nu]);
            }
        }
        let d_in_full = op_z.mul(&d_u_in);
        let d_in_phase = d_in_full.phase_complex();

        let mut r_u = PauliOp::identity(sec_u.un_lambda.len());
        for (ru, &q) in sec_u.un_lambda.iter().enumerate() {
            let r_in = sec_in.full_to_reduced[q].unwrap();
            let p = d_in_full.get(r_in);
            if p != PAULI_I {
                r_u.set(ru, p);
            }
        }
        let dec_r = sec_u.reduced_code.decompose_witness(&r_u);
        let mut dot_r = 0u8;
        for (pos, &bit) in dec_r.alpha_indep.iter().enumerate() {
            if bit != 0 {
                dot_r ^= dec_r.syndrome_full[sec_u.reduced_code.indep_indices[pos]] & 1;
            }
        }
        let phi_r = (4 - dec_r.omega_phase + if dot_r != 0 { 2 } else { 0 }) & 3;

        let mut leak_eff: SmallVec<[[Complex64; 2]; 8]> = SmallVec::new();
        for &q in &s_leak {
            let crow = noise.qutrit_unitaries[q].leak_row();
            let dp = d_in_full.get(sec_in.full_to_reduced[q].unwrap());
            let pm = pauli_2x2(dp);
            leak_eff.push([
                crow[0] * pm[0][0] + crow[1] * pm[1][0],
                crow[0] * pm[0][1] + crow[1] * pm[1][1],
            ]);
        }
        let mut phi_in = vec![ZERO; g_in_dim * g_u_dim];
        for p_leak in 0..p_leak_dim {
            let mut prod = ONE;
            for (j, row) in leak_eff.iter().enumerate() {
                prod *= row[(p_leak >> j) & 1];
            }
            if prod == ZERO {
                continue;
            }
            for g_in in 0..g_in_dim {
                let c_base = (g_in * p_leak_dim + p_leak) * g_u_dim;
                let dst_base = g_in * g_u_dim;
                for g_u in 0..g_u_dim {
                    phi_in[dst_base + g_u] += prod * c_in[c_base + g_u];
                }
            }
        }

        in_branches.push(InBranch {
            d_in_phase,
            sigma_r: dec_r.syndrome_full,
            bar_l_r: dec_r.logical,
            phi_r,
            phi_in,
        });
    }

    let mut red_s_u_out = vec![0u8; sec_out.reduced_code.m_full];
    for (pos, &a) in sec_out.untouched_checks.iter().enumerate() {
        red_s_u_out[pos] = s_out[a] & 1;
    }
    let d_u_out = sec_out.reduced_code.canonical_destabilizer(&red_s_u_out);
    let u_out_cnt = sec_out.untouched_checks.len();
    let mut d_out_by_z: Vec<PauliOp> = Vec::with_capacity(sup_out_dim);
    for z_out in 0..sup_out_dim {
        let mut op_z = PauliOp::identity(sec_out.un_lambda.len());
        for nu in 0..sec_out.r_c {
            if ((z_out >> nu) & 1) != 0 {
                op_z.mul_assign(&sec_out.reduced_code.destabs[u_out_cnt + nu]);
            }
        }
        d_out_by_z.push(op_z.mul(&d_u_out));
    }

    let mut boundary_bonds: SmallVec<[(usize, &CrosstalkBond); 8]> = SmallVec::new();
    let mut interior_bonds: Vec<(usize, usize, usize, &CrosstalkBond)> = Vec::new();
    for (idx, b) in noise.bonds.iter().enumerate() {
        if sec_out.full_to_reduced[b.u].is_none() || sec_out.full_to_reduced[b.v].is_none() {
            continue;
        }
        match (sec_u.full_to_reduced[b.u], sec_u.full_to_reduced[b.v]) {
            (Some(ru), Some(rv)) => interior_bonds.push((idx, ru, rv, b)),
            _ => boundary_bonds.push((idx, b)),
        }
    }

    let base_u_mats: Vec<[[Complex64; 2]; 2]> = sec_u
        .un_lambda
        .iter()
        .map(|&q| noise.qutrit_unitaries[q].comp_block())
        .collect();

    struct UnionContrib {
        z_out: usize,
        z_in: usize,
        phi_out: Vec<Complex64>,
        bar_l_l: LogicalPauli,
        bar_l_r: LogicalPauli,
        k_blk: Vec<Complex64>,
        scalar: Complex64,
        l_sc: f64,
    }
    let mut contribs: Vec<UnionContrib> = Vec::new();
    let mut max_tw = 0usize;
    let mut max_kp = 0.0f64;
    let mut max_dp = 0.0f64;
    let mut best_log = f64::NEG_INFINITY;

    let num_b_masks = 1usize << boundary_bonds.len();
    for b_mask in 0..num_b_masks {
        let mut w_bdry = stay_pref;
        let mut p_bdry_full = PauliOp::identity(code.n);
        let mut active_bdry: SmallVec<[(usize, &CrosstalkBond); 8]> = SmallVec::new();
        for (bi, &(orig_idx, b)) in boundary_bonds.iter().enumerate().rev() {
            if ((b_mask >> bi) & 1) != 0 {
                w_bdry *= Complex64::new(0.0, -(0.5 * b.phi).sin());
                let mut bp = PauliOp::identity(code.n);
                bp.set(b.u, b.pauli_u);
                bp.set(b.v, b.pauli_v);
                p_bdry_full.mul_assign(&bp);
                active_bdry.push((orig_idx, b));
            } else {
                w_bdry *= Complex64::new((0.5 * b.phi).cos(), 0.0);
            }
        }
        if w_bdry == ZERO {
            continue;
        }
        let bdry_total_w = w_bdry * p_bdry_full.phase_complex();

        let mut red_bonds = Vec::with_capacity(interior_bonds.len());
        for &(orig_j, ru, rv, b) in &interior_bonds {
            let mut rb = CrosstalkBond::new(ru, rv, b.pauli_u, b.pauli_v, b.phi);
            for &(orig_b, bb) in &active_bdry {
                if orig_b < orig_j {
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
            red_bonds.push(rb);
        }
        let red_noise_u = CoherentRoundNoise::from_matrices(&base_u_mats, red_bonds);

        let mut p_bdry_u = PauliOp::identity(sec_u.un_lambda.len());
        for (ru, &q) in sec_u.un_lambda.iter().enumerate() {
            let p = p_bdry_full.get(q);
            if p != PAULI_I {
                p_bdry_u.set(ru, p);
            }
        }

        type UnionKrausCache = HashMap<(Vec<u8>, Vec<u8>), (Vec<Complex64>, f64)>;
        let mut kraus_cache: UnionKrausCache = HashMap::new();

        for (z_out, d_out_full) in d_out_by_z.iter().enumerate() {
            let d_out_bra_phase = d_out_full.phase_complex().conj();

            let mut seep_eff: SmallVec<[[Complex64; 2]; 8]> = SmallVec::new();
            for &q in &s_seep {
                let bcol = noise.qutrit_unitaries[q].seep_col();
                let pb = pauli_2x2(p_bdry_full.get(q));
                let pd = pauli_2x2(d_out_full.get(sec_out.full_to_reduced[q].unwrap()));
                let m = mat2_mul(&pd, &pb);
                seep_eff.push([
                    m[0][0] * bcol[0] + m[0][1] * bcol[1],
                    m[1][0] * bcol[0] + m[1][1] * bcol[1],
                ]);
            }
            let mut phi_out = vec![ZERO; g_out_dim * g_u_dim];
            for p_seep in 0..p_seep_dim {
                let mut prod = ONE;
                for (j, col) in seep_eff.iter().enumerate() {
                    prod *= col[(p_seep >> j) & 1];
                }
                if prod == ZERO {
                    continue;
                }
                for g_out in 0..g_out_dim {
                    let c_base = (g_out * p_seep_dim + p_seep) * g_u_dim;
                    let dst_base = g_out * g_u_dim;
                    for g_u in 0..g_u_dim {
                        phi_out[dst_base + g_u] += c_out_conj[c_base + g_u] * prod;
                    }
                }
            }
            if phi_out.iter().all(|&z| z == ZERO) {
                continue;
            }

            let mut d_out_u = PauliOp::identity(sec_u.un_lambda.len());
            for (ru, &q) in sec_u.un_lambda.iter().enumerate() {
                let p = d_out_full.get(sec_out.full_to_reduced[q].unwrap());
                if p != PAULI_I {
                    d_out_u.set(ru, p);
                }
            }
            let l_u_full = d_out_u.mul(&p_bdry_u);
            let l_mul_phase = l_u_full.phase_complex();
            let l_u_nop = l_u_full.without_phase();
            let dec_l = sec_u.reduced_code.decompose_witness(&l_u_nop);
            let mut dot_l = 0u8;
            for (pos, &bit) in dec_l.alpha_indep.iter().enumerate() {
                if bit != 0 {
                    dot_l ^= dec_l.syndrome_full[sec_u.reduced_code.indep_indices[pos]] & 1;
                }
            }
            let phi_l = (4 - dec_l.omega_phase + if dot_l != 0 { 2 } else { 0 }) & 3;

            for (z_in, in_br) in in_branches.iter().enumerate() {
                if in_br.phi_in.iter().all(|&z| z == ZERO) {
                    continue;
                }
                let phase_lr = I_POW[((4 - phi_l + in_br.phi_r) & 3) as usize];
                let scalar =
                    bdry_total_w * d_out_bra_phase * in_br.d_in_phase * l_mul_phase * phase_lr;
                if scalar == ZERO {
                    continue;
                }

                let key = (in_br.sigma_r.clone(), dec_l.syndrome_full.clone());
                let (k_blk, l_sc) = if let Some(cached) = kraus_cache.get(&key) {
                    cached.clone()
                } else {
                    let (kb, ls, tw, kp, dp) = eval_dense_logical_kraus(
                        &sec_u.reduced_code,
                        &red_noise_u,
                        &sec_u.reduced_topo,
                        &in_br.sigma_r,
                        &dec_l.syndrome_full,
                        config,
                        scratch,
                    );
                    max_tw = max_tw.max(tw);
                    max_kp = max_kp.max(kp);
                    max_dp = max_dp.max(dp);
                    kraus_cache.insert(key, (kb.clone(), ls));
                    (kb, ls)
                };
                if !l_sc.is_finite() {
                    continue;
                }
                let eff_log = l_sc + scalar.norm().ln();
                if eff_log > best_log {
                    best_log = eff_log;
                }
                contribs.push(UnionContrib {
                    z_out,
                    z_in,
                    phi_out: phi_out.clone(),
                    bar_l_l: dec_l.logical,
                    bar_l_r: in_br.bar_l_r,
                    k_blk,
                    scalar,
                    l_sc,
                });
            }
        }
    }

    let mut u_tilde = vec![ZERO; rows * cols];
    if best_log.is_finite() {
        for c in contribs {
            let in_br = &in_branches[c.z_in];
            let scale = c.scalar * (c.l_sc - best_log).exp();
            let xl = c.bar_l_l.x_bits as usize;
            let zl = c.bar_l_l.z_bits as usize;
            let yl_phase = I_POW[(((xl & zl).count_ones()) & 3) as usize];
            let xr = c.bar_l_r.x_bits as usize;
            let zr = c.bar_l_r.z_bits as usize;
            let yr_phase = I_POW[(((xr & zr).count_ones()) & 3) as usize];

            for l_out in 0..log_dim {
                for g_out in 0..g_out_dim {
                    let f_out = (c.z_out << r_g_out) | g_out;
                    let dst_row = l_out * f_out_dim + f_out;
                    for l_in in 0..log_dim {
                        for g_in in 0..g_in_dim {
                            let f_in = (c.z_in << r_g_in) | g_in;
                            let dst_col = l_in * f_in_dim + f_in;
                            let mut acc = ZERO;
                            for g_up in 0..g_u_dim {
                                let po = c.phi_out[g_out * g_u_dim + g_up];
                                if po == ZERO {
                                    continue;
                                }
                                let red_row = l_out | (g_up << code.k);
                                let bra_l_c = {
                                    let sgn = if (red_row & zl).count_ones() & 1 != 0 {
                                        -yl_phase
                                    } else {
                                        yl_phase
                                    };
                                    sgn.conj()
                                };
                                let eff_row = red_row ^ xl;
                                let row_off = eff_row * lg_u_dim;
                                let po_bra = po * bra_l_c;
                                for g_u in 0..g_u_dim {
                                    let pi = in_br.phi_in[g_in * g_u_dim + g_u];
                                    if pi == ZERO {
                                        continue;
                                    }
                                    let red_col = l_in | (g_u << code.k);
                                    let ket_r_c = if (red_col & zr).count_ones() & 1 != 0 {
                                        -yr_phase
                                    } else {
                                        yr_phase
                                    };
                                    let eff_col = red_col ^ xr;
                                    acc += po_bra * c.k_blk[row_off + eff_col] * ket_r_c * pi;
                                }
                            }
                            u_tilde[dst_row * cols + dst_col] += acc * scale;
                        }
                    }
                }
            }
        }
    }

    let m_loc = sec_out.build_local_measurement_matrix(code, noise, s_out);
    let (final_data, final_log) =
        apply_left_local_measurement(log_dim, f_out_dim, cols, &m_loc, &u_tilde, best_log);
    Ok(LeakageTransitionMatrix {
        rows,
        cols,
        data: final_data,
        log_scale: final_log,
        max_tw_core: max_tw,
        max_kappa_kp: max_kp,
        max_delta_pade: max_dp,
    })
}

#[cfg(test)]
pub(crate) fn eval_distinct_jump_small_n_exact(
    code: &StabilizerCode,
    noise: &QutritRoundNoise,
    sec_in: &LeakageSectorBasis,
    sec_out: &LeakageSectorBasis,
    s_in: &[u8],
    s_out: &[u8],
) -> Result<LeakageTransitionMatrix> {
    let n = code.n;
    let log_dim = 1usize << code.k;
    let f_in_dim = sec_in.fiber_dim;
    let f_out_dim = sec_out.fiber_dim;
    let rows = log_dim * f_out_dim;
    let cols = log_dim * f_in_dim;

    let basis_in = build_phase_locked_sector_basis_states(code, sec_in, s_in);
    let basis_out = build_phase_locked_sector_basis_states(code, sec_out, s_out);

    let dim_in = 1usize << sec_in.un_lambda.len();
    let dim_out = 1usize << sec_out.un_lambda.len();

    let mut u_tilde = vec![ZERO; rows * cols];
    let mut tmp_out = vec![ZERO; dim_out];

    for c_idx in 0..cols {
        let vec_in = &basis_in[c_idx];
        tmp_out.fill(ZERO);

        for (b_in, &amp_in) in vec_in.iter().enumerate().take(dim_in) {
            if amp_in == ZERO {
                continue;
            }
            let mut cur: Vec<(usize, Complex64)> = vec![(0usize, amp_in)];
            for q in 0..n {
                let in_leaked = sec_in.full_to_reduced[q].is_none();
                let out_leaked = sec_out.full_to_reduced[q].is_none();
                let uq = &noise.qutrit_unitaries[q];
                let in_level = if in_leaked {
                    2usize
                } else {
                    (b_in >> sec_in.full_to_reduced[q].unwrap()) & 1
                };
                if out_leaked {
                    let c = uq.mat[2][in_level];
                    if c == ZERO {
                        cur.clear();
                        break;
                    }
                    for (_, a) in &mut cur {
                        *a *= c;
                    }
                } else {
                    let out_bit = sec_out.full_to_reduced[q].unwrap();
                    let c0 = uq.mat[0][in_level];
                    let c1 = uq.mat[1][in_level];
                    let mut next = Vec::with_capacity(cur.len() * 2);
                    for (mask, a) in cur {
                        if c0 != ZERO {
                            next.push((mask, a * c0));
                        }
                        if c1 != ZERO {
                            next.push((mask | (1usize << out_bit), a * c1));
                        }
                    }
                    cur = next;
                }
            }
            for (b_out, a) in cur {
                tmp_out[b_out] += a;
            }
        }

        for bond in &noise.bonds {
            if let (Some(ru), Some(rv)) = (
                sec_out.full_to_reduced[bond.u],
                sec_out.full_to_reduced[bond.v],
            ) {
                apply_two_qubit_pauli_rot(
                    &mut tmp_out,
                    ru,
                    rv,
                    bond.pauli_u,
                    bond.pauli_v,
                    bond.phi,
                );
            }
        }

        for r_idx in 0..rows {
            let mut dot = ZERO;
            for (o_amp, &t_amp) in basis_out[r_idx].iter().zip(&tmp_out) {
                dot += o_amp.conj() * t_amp;
            }
            u_tilde[r_idx * cols + c_idx] = dot;
        }
    }

    let m_loc = sec_out.build_local_measurement_matrix(code, noise, s_out);
    let mut max_abs = 0.0f64;
    for &z in &u_tilde {
        max_abs = max_abs.max(z.norm());
    }
    let u_log = if max_abs > 0.0 {
        let inv = 1.0 / max_abs;
        for z in &mut u_tilde {
            *z *= inv;
        }
        max_abs.ln()
    } else {
        f64::NEG_INFINITY
    };

    let (final_data, final_log) =
        apply_left_local_measurement(log_dim, f_out_dim, cols, &m_loc, &u_tilde, u_log);

    Ok(LeakageTransitionMatrix {
        rows,
        cols,
        data: final_data,
        log_scale: final_log,
        max_tw_core: 0,
        max_kappa_kp: 0.0,
        max_delta_pade: 0.0,
    })
}

#[cfg(test)]
fn build_phase_locked_sector_basis_states(
    code: &StabilizerCode,
    sec: &LeakageSectorBasis,
    s_full: &[u8],
) -> Vec<Vec<Complex64>> {
    let dim_red = 1usize << sec.un_lambda.len();
    let log_dim = 1usize << code.k;
    let g_dim = 1usize << sec.r_g;
    let sup_dim = 1usize << sec.r_c;

    let psi0_full = build_code_zero_state(code);
    let mut omega_red = vec![ZERO; dim_red];
    let p_dim = 1usize << sec.r_g;
    let mut norm_sq = 0.0f64;
    for p in 0..p_dim {
        let b_amp = sec.bell_state[p * g_dim];
        norm_sq += b_amp.norm_sqr();
    }
    for (red_mask, omega_slot) in omega_red.iter_mut().enumerate().take(dim_red) {
        let mut full_base = 0usize;
        for (rb, &q) in sec.un_lambda.iter().enumerate() {
            if ((red_mask >> rb) & 1) != 0 {
                full_base |= 1usize << q;
            }
        }
        let mut acc = ZERO;
        for p in 0..p_dim {
            let b_amp = sec.bell_state[p * g_dim];
            if b_amp == ZERO {
                continue;
            }
            let mut full_idx = full_base;
            for (lb, &q) in sec.lambda.iter().enumerate() {
                if ((p >> lb) & 1) != 0 {
                    full_idx |= 1usize << q;
                }
            }
            acc += b_amp.conj() * psi0_full[full_idx];
        }
        *omega_slot = acc / norm_sq;
    }

    let mut red_s_u = vec![0u8; sec.reduced_code.m_full];
    for (pos, &a) in sec.untouched_checks.iter().enumerate() {
        red_s_u[pos] = s_full[a] & 1;
    }
    let d_u = sec.reduced_code.canonical_destabilizer(&red_s_u);
    let base_su = apply_pauli_op_to_sv(&d_u, &omega_red);

    let mut states = Vec::with_capacity(log_dim * sec.fiber_dim);
    let u_cnt = sec.untouched_checks.len();
    for l in 0..log_dim {
        let mut op_l = PauliOp::identity(sec.un_lambda.len());
        for bit in 0..code.k {
            if ((l >> bit) & 1) != 0 {
                op_l.mul_assign(&sec.reduced_code.logical_x[bit]);
            }
        }
        let v_l = apply_pauli_op_to_sv(&op_l, &base_su);
        for z in 0..sup_dim {
            let mut op_z = PauliOp::identity(sec.un_lambda.len());
            for nu in 0..sec.r_c {
                if ((z >> nu) & 1) != 0 {
                    op_z.mul_assign(&sec.reduced_code.destabs[u_cnt + nu]);
                }
            }
            let v_lz = apply_pauli_op_to_sv(&op_z, &v_l);
            for g in 0..g_dim {
                let mut op_g = PauliOp::identity(sec.un_lambda.len());
                for mu in 0..sec.r_g {
                    if ((g >> mu) & 1) != 0 {
                        op_g.mul_assign(&sec.reduced_code.logical_x[code.k + mu]);
                    }
                }
                states.push(apply_pauli_op_to_sv(&op_g, &v_lz));
            }
        }
    }
    states
}
