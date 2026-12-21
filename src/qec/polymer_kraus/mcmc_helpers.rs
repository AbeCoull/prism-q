//! Move proposals, witness updates, delayed-acceptance evaluators, and exact small-code
//! leakage shot observables supporting [`super::mcmc::run_born_mcmc`].

use std::collections::HashMap;

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use super::code::{CodeBpOsdDecoder, StabilizerCode};
use super::leakage::{LeakageTransitionMatrix, eval_multi_round_leakage_kraus_cached};
use super::leakage_basis::{LeakageSectorBasis, QutritRoundNoise};
use super::logical_kraus::{
    KrausSegmentTree, SparseLogicalKraus, eval_round_sparse_kraus, filter_significant_cosets,
};
use super::mcmc::{BornMcmcConfig, WalkerState};
use super::noise::{CoherentRoundNoise, UrsellConfig};
use super::pauli::{
    GaugeDecomposition, I_POW, LogicalPauli, PAULI_I, PAULI_MUL_OP, PAULI_X, PAULI_Y, PAULI_Z,
    PauliOp, pauli_anticommutes,
};
use super::topology::PolymerTopology;
use super::ursell::UrsellScratch;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McmcMove {
    Single(usize, u8),
    Bond(usize),
    LeakToggle(usize),
}

#[inline]
pub(crate) fn mh_accept(cur_lp: f64, new_lp: f64, log_acc: f64, rng: &mut ChaCha8Rng) -> bool {
    if !cur_lp.is_finite() {
        new_lp.is_finite()
    } else if !new_lp.is_finite() {
        false
    } else if log_acc >= 0.0 {
        true
    } else {
        rng.random::<f64>().ln() < log_acc
    }
}

pub(crate) fn pre_t_witness_frame(
    decomps: &[GaugeDecomposition],
    ti: usize,
    override_round: Option<(usize, &GaugeDecomposition)>,
) -> LogicalPauli {
    let mut x_bits = 0u64;
    let mut z_bits = 0u64;
    for (r, dec) in decomps.iter().enumerate().take(ti) {
        let d = match override_round {
            Some((ov_r, ov_d)) if ov_r == r => ov_d,
            _ => dec,
        };
        x_bits ^= d.logical.x_bits;
        z_bits ^= d.logical.z_bits;
    }
    LogicalPauli::new(x_bits, z_bits)
}

pub(crate) fn decode_frame_logical(
    code: &StabilizerCode,
    pre_s: &[u8],
    bposd: Option<&CodeBpOsdDecoder>,
) -> LogicalPauli {
    if pre_s.iter().all(|&b| b == 0) {
        return LogicalPauli::IDENTITY;
    }
    let rec = if let Some(dec) = bposd {
        dec.decode_syndrome(pre_s)
            .unwrap_or_else(|_| code.canonical_destabilizer(pre_s))
    } else {
        let mut w = code.canonical_destabilizer(pre_s);
        greedy_reduce_op(code, &mut w);
        w
    };
    let d_pre = code.canonical_destabilizer(pre_s);
    let prod = rec.mul(&d_pre).without_phase();
    code.normalizer_logical_class(&prod)
}

pub(crate) fn eval_software_t_exact_log_prob(
    code: &StabilizerCode,
    ws: &WalkerState,
    ti: usize,
    initial_ket: &[(usize, Complex64)],
    bposd: Option<&CodeBpOsdDecoder>,
) -> f64 {
    let witness_pre = pre_t_witness_frame(&ws.decomps, ti, None);
    let corr_pre = decode_frame_logical(code, &ws.s_cum[ti - 1], bposd);
    if ((corr_pre.x_bits ^ witness_pre.x_bits) & 1) == 0 {
        return ws.cur_log_prob;
    }
    let mut tmp_tree = ws.seg_tree.clone();
    tmp_tree.update(
        ti,
        SparseLogicalKraus::logical_t_in_pauli_frame(code.k, 0, corr_pre),
    );
    tmp_tree.total().log_born_prob_sparse(initial_ket)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_small_n_exact_leak_log_prob(
    code: &StabilizerCode,
    qutrit_noise: &QutritRoundNoise,
    topo: &PolymerTopology,
    sector_cache: &mut HashMap<Vec<usize>, LeakageSectorBasis>,
    s_cum: &[Vec<u8>],
    final_lambda: &[usize],
    initial_ket: &[(usize, Complex64)],
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> Option<f64> {
    if final_lambda.len() >= code.d {
        return None;
    }
    let mat = eval_multi_round_leakage_kraus_cached(
        code,
        qutrit_noise,
        topo,
        sector_cache,
        s_cum,
        final_lambda,
        1,
        config,
        scratch,
    )
    .ok()?;
    if !mat.log_scale.is_finite() {
        return None;
    }
    let log_dim = 1usize << code.k;
    let mut init_dense = vec![ZERO; log_dim];
    for &(idx, amp) in initial_ket {
        if idx < log_dim {
            init_dense[idx] += amp;
        }
    }
    let mut norm_sq = 0.0f64;
    for r in 0..mat.rows {
        let mut acc = ZERO;
        let row_off = r * mat.cols;
        for (c, &ic) in init_dense.iter().enumerate() {
            if ic != ZERO {
                acc += mat.data[row_off + c] * ic;
            }
        }
        norm_sq += acc.norm_sqr();
    }
    if norm_sq <= 1e-300 || !norm_sq.is_finite() {
        None
    } else {
        Some(2.0 * mat.log_scale + norm_sq.ln())
    }
}

pub(crate) fn eval_leakage_matrix_shot_obs(
    k: usize,
    mat: &LeakageTransitionMatrix,
    initial_ket: &[(usize, Complex64)],
    target_ket: &[(usize, Complex64)],
    corr_l: LogicalPauli,
) -> (f64, [[Complex64; 2]; 2]) {
    let log_dim = 1usize << k;
    let f_dim = (mat.rows / log_dim).max(1);
    let mut init_dense = vec![ZERO; log_dim];
    for &(idx, amp) in initial_ket {
        if idx < log_dim {
            init_dense[idx] += amp;
        }
    }
    let mut psi_lf = vec![ZERO; mat.rows];
    for (r, slot) in psi_lf.iter_mut().enumerate() {
        let mut acc = ZERO;
        let row_off = r * mat.cols;
        for (c, &ic) in init_dense.iter().enumerate() {
            if ic != ZERO {
                acc += mat.data[row_off + c] * ic;
            }
        }
        *slot = acc;
    }

    let mut psi_corr = vec![ZERO; mat.rows];
    let x_mask = corr_l.x_bits as usize;
    let z_mask = corr_l.z_bits as usize;
    let y_phase = I_POW[((x_mask & z_mask).count_ones() & 3) as usize];
    for l in 0..log_dim {
        let sign_odd = (l & z_mask).count_ones() & 1 != 0;
        let out_l = l ^ x_mask;
        let ph = if sign_odd { -y_phase } else { y_phase };
        for f in 0..f_dim {
            psi_corr[out_l * f_dim + f] += ph * psi_lf[l * f_dim + f];
        }
    }

    let norm_sq: f64 = psi_corr.iter().map(|z| z.norm_sqr()).sum();
    if norm_sq <= 1e-300 || !norm_sq.is_finite() {
        return (1.0, [[ZERO; 2]; 2]);
    }
    let inv = 1.0 / norm_sq;
    let mut rho_log = vec![ZERO; log_dim * log_dim];
    for l1 in 0..log_dim {
        for l2 in 0..log_dim {
            let mut acc = ZERO;
            for f in 0..f_dim {
                acc += psi_corr[l1 * f_dim + f] * psi_corr[l2 * f_dim + f].conj();
            }
            rho_log[l1 * log_dim + l2] = acc * inv;
        }
    }

    let mut fid_c = ZERO;
    for &(l1, a1) in target_ket {
        for &(l2, a2) in target_ket {
            fid_c += a1.conj() * rho_log[l1 * log_dim + l2] * a2;
        }
    }
    let fidelity = fid_c.re.clamp(0.0, 1.0);

    let mut rho0 = [[ZERO; 2]; 2];
    for l1 in 0..log_dim {
        for l2 in 0..log_dim {
            if (l1 >> 1) == (l2 >> 1) {
                rho0[l1 & 1][l2 & 1] += rho_log[l1 * log_dim + l2];
            }
        }
    }
    ((1.0 - fidelity).max(0.0), rho0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_exact_active_ff_log_prob(
    code: &StabilizerCode,
    base_noise: &CoherentRoundNoise,
    topo: &PolymerTopology,
    delta_s: &[Vec<u8>],
    e_star: &[Vec<u8>],
    seg_tree: &KrausSegmentTree,
    initial_ket: &[(usize, Complex64)],
    t_leaf_idx: Option<usize>,
    bposd: Option<&CodeBpOsdDecoder>,
    all_cosets: &[LogicalPauli],
    config: &BornMcmcConfig,
    scratch: &mut UrsellScratch,
) -> f64 {
    let t_rounds = delta_s.len();
    let zero_s = vec![0u8; code.m_full];
    let mut cur_noise = base_noise.clone();
    let mut cur_c_paulis = vec![PAULI_I; code.n];
    let mut is_base_noise = true;
    let mut total_k = SparseLogicalKraus::identity(code.k);

    for t in 0..t_rounds {
        let l_idx = match t_leaf_idx {
            Some(ti) if t >= ti => t + 1,
            _ => t,
        };
        if is_base_noise {
            total_k = seg_tree.leaf(l_idx).mul(&total_k);
        } else {
            let (cosets, _) = filter_significant_cosets(code, &cur_noise, &e_star[t], all_cosets);
            let (kr, _) = eval_round_sparse_kraus(
                code,
                &cur_noise,
                topo,
                &zero_s,
                &e_star[t],
                &cosets,
                &config.ursell,
                scratch,
            );
            total_k = kr.mul(&total_k);
        }
        if delta_s[t].iter().any(|&b| b != 0)
            && let Some(dec) = bposd
            && let Ok(c_ff) = dec.decode_syndrome(&delta_s[t])
        {
            let d_s = code.canonical_destabilizer(&delta_s[t]);
            let prod = c_ff.mul(&d_s).without_phase();
            let res_l = code.normalizer_logical_class(&prod);
            total_k = SparseLogicalKraus::logical_pauli(code.k, res_l).mul(&total_k);
            if t + 1 < t_rounds {
                cur_c_paulis.fill(PAULI_I);
                for (q, p) in c_ff.support() {
                    cur_c_paulis[q] = p;
                }
                cur_noise = base_noise.conjugated_by_pauli(&cur_c_paulis);
                is_base_noise = false;
            }
        } else if t + 1 < t_rounds {
            cur_c_paulis.fill(PAULI_I);
            is_base_noise = true;
        }
        if t_leaf_idx == Some(t + 1) {
            total_k = SparseLogicalKraus::logical_t_gate(code.k, 0).mul(&total_k);
        }
    }
    total_k.log_born_prob_sparse(initial_ket)
}

#[inline]
pub(crate) fn mcmc_move_rate(
    mv: McmcMove,
    tau2_table: &[[f64; 4]],
    bond_rates: &[f64],
    leak_birth_rate: f64,
) -> f64 {
    match mv {
        McmcMove::Single(q, p) => tau2_table[q][p as usize],
        McmcMove::Bond(e) => bond_rates[e],
        McmcMove::LeakToggle(_) => leak_birth_rate,
    }
}

#[inline]
fn apply_local_pauli_toggle(
    code: &StabilizerCode,
    e_star: &mut [u8],
    delta_s: &mut [u8],
    synd_weight: &mut usize,
    q: usize,
    p: u8,
) {
    e_star[q] = PAULI_MUL_OP[e_star[q] as usize][p as usize];
    for &(a, cp) in &code.qubit_checks[q] {
        if pauli_anticommutes(p, cp) != 0 {
            if delta_s[a] != 0 {
                delta_s[a] = 0;
                *synd_weight -= 1;
            } else {
                delta_s[a] = 1;
                *synd_weight += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_mcmc_move(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    e_star: &mut [u8],
    delta_s: &mut [u8],
    synd_weight: &mut usize,
    mv: McmcMove,
    changed_qubits: &mut SmallVec<[usize; 16]>,
    changed_checks: &mut SmallVec<[usize; 16]>,
) {
    match mv {
        McmcMove::Single(q, p) => {
            apply_local_pauli_toggle(code, e_star, delta_s, synd_weight, q, p);
            changed_qubits.push(q);
            for &(a, cp) in &code.qubit_checks[q] {
                if pauli_anticommutes(p, cp) != 0 {
                    changed_checks.push(a);
                }
            }
        }
        McmcMove::Bond(e) => {
            let b = &noise.bonds[e];
            apply_local_pauli_toggle(code, e_star, delta_s, synd_weight, b.u, b.pauli_u);
            apply_local_pauli_toggle(code, e_star, delta_s, synd_weight, b.v, b.pauli_v);
            changed_qubits.push(b.u);
            if b.v != b.u {
                changed_qubits.push(b.v);
            }
            for &(a, cp) in &code.qubit_checks[b.u] {
                if pauli_anticommutes(b.pauli_u, cp) != 0 {
                    changed_checks.push(a);
                }
            }
            for &(a, cp) in &code.qubit_checks[b.v] {
                if pauli_anticommutes(b.pauli_v, cp) != 0 {
                    if let Some(pos) = changed_checks.iter().position(|&x| x == a) {
                        changed_checks.swap_remove(pos);
                    } else {
                        changed_checks.push(a);
                    }
                }
            }
        }
        McmcMove::LeakToggle(_) => {}
    }
}

pub(crate) fn greedy_1hop_witness_reduce(
    code: &StabilizerCode,
    e_star: &mut [u8],
    q: usize,
    changed_qubits: &mut SmallVec<[usize; 16]>,
) {
    for &(a, _) in &code.qubit_checks[q] {
        let mut delta_w = 0isize;
        for &(qq, cp) in &code.check_qubits[a] {
            let cur = e_star[qq];
            let next = PAULI_MUL_OP[cur as usize][cp as usize];
            delta_w += isize::from(next != PAULI_I) - isize::from(cur != PAULI_I);
        }
        if delta_w < 0 {
            for &(qq, cp) in &code.check_qubits[a] {
                e_star[qq] = PAULI_MUL_OP[e_star[qq] as usize][cp as usize];
                if !changed_qubits.contains(&qq) {
                    changed_qubits.push(qq);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_death_moves(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    delta_s: &[u8],
    leaked_t: &[usize],
    tau2_table: &[[f64; 4]],
    bond_rates: &[f64],
    leak_birth_rate: f64,
    out: &mut Vec<McmcMove>,
) -> f64 {
    out.clear();
    let mut delta_z = 0.0f64;
    if leak_birth_rate > 1e-18 {
        for &q in leaked_t {
            out.push(McmcMove::LeakToggle(q));
            delta_z += 1.0 - leak_birth_rate;
            for p in [PAULI_X, PAULI_Z] {
                let r = tau2_table[q][p as usize];
                if r > 1e-18 {
                    out.push(McmcMove::Single(q, p));
                    delta_z += 1.0 - r;
                }
            }
        }
    }
    let mut candidate_qs: SmallVec<[usize; 32]> = SmallVec::new();
    for (a, &bit) in delta_s.iter().enumerate() {
        if bit != 0 {
            for &(q, _) in &code.check_qubits[a] {
                if !candidate_qs.contains(&q) {
                    candidate_qs.push(q);
                }
            }
        }
    }
    if candidate_qs.is_empty() {
        return delta_z;
    }

    let mut candidate_bonds: SmallVec<[usize; 64]> = SmallVec::new();
    for &q in &candidate_qs {
        let already_leaked = leak_birth_rate > 1e-18 && leaked_t.binary_search(&q).is_ok();
        for p in [PAULI_X, PAULI_Y, PAULI_Z] {
            if already_leaked && (p == PAULI_X || p == PAULI_Z) {
                continue;
            }
            let r = tau2_table[q][p as usize];
            if r <= 1e-18 {
                continue;
            }
            let mut delta_sw = 0isize;
            for &(a, cp) in &code.qubit_checks[q] {
                if pauli_anticommutes(p, cp) != 0 {
                    delta_sw += if delta_s[a] != 0 { -1 } else { 1 };
                }
            }
            if delta_sw < 0 {
                out.push(McmcMove::Single(q, p));
                delta_z += 1.0 - r;
            }
        }
        for &(e, _) in &noise.qubit_bonds_desc[q] {
            if bond_rates[e] > 1e-18 && !candidate_bonds.contains(&e) {
                candidate_bonds.push(e);
            }
        }
    }

    let mut flipped: SmallVec<[usize; 16]> = SmallVec::new();
    for &e in &candidate_bonds {
        let b = &noise.bonds[e];
        flipped.clear();
        for &(a, cp) in &code.qubit_checks[b.u] {
            if pauli_anticommutes(b.pauli_u, cp) != 0 {
                flipped.push(a);
            }
        }
        for &(a, cp) in &code.qubit_checks[b.v] {
            if pauli_anticommutes(b.pauli_v, cp) != 0 {
                if let Some(pos) = flipped.iter().position(|&x| x == a) {
                    flipped.swap_remove(pos);
                } else {
                    flipped.push(a);
                }
            }
        }
        let mut delta_sw = 0isize;
        for &a in &flipped {
            delta_sw += if delta_s[a] != 0 { -1 } else { 1 };
        }
        if delta_sw < 0 {
            out.push(McmcMove::Bond(e));
            delta_z += 1.0 - bond_rates[e];
        }
    }
    delta_z
}

pub(crate) fn recompute_cum_syndromes(delta_s: &[Vec<u8>], s_cum: &mut [Vec<u8>]) {
    let t_rounds = delta_s.len();
    let m = delta_s[0].len();
    s_cum[0].copy_from_slice(&delta_s[0]);
    for t in 1..t_rounds {
        for a in 0..m {
            s_cum[t][a] = s_cum[t - 1][a] ^ delta_s[t][a];
        }
    }
}

fn greedy_reduce_op(code: &StabilizerCode, op: &mut PauliOp) {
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
