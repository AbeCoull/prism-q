//! Single-coset Kraus amplitude evaluation via defect-core partitioning, exact min-fill
//! core contraction, bulk Ursell cumulants, and SVD Dlog-Pade resurgence.

use std::collections::{HashMap, HashSet, VecDeque};

use num_complex::Complex64;
use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::core_elim::{
    BinaryFactor, CoreElimResult, CoreElimScratch, ScaledComplex, contract_exact_min_fill,
};
use super::dlog_pade::{DlogPadeResult, DlogPadeScratch, URSELL_FALLBACK_TOL, eval_dlog_pade};
use super::noise::{CoherentRoundNoise, UrsellConfig};
use super::pauli::{I_POW, PAULI_I, PAULI_MUL_OP, PAULI_MUL_PHASE};
use super::topology::PolymerTopology;
use super::ursell_series::{accumulate_ursell_series, compute_kotecky_preiss_ratio};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Evaluation output and diagnostics for a single logical coset amplitude.
#[derive(Debug, Clone, Copy)]
pub struct CosetEvalOutput {
    pub amplitude: ScaledComplex,
    pub kappa_kp: f64,
    pub tw_core: usize,
    pub active_core_frac: f64,
    pub treewidth_exceeded: bool,
    pub delta_pade: f64,
    pub d_ly: f64,
    pub pole_on_contour: bool,
}

/// Reusable workspace for coset amplitude evaluation.
#[derive(Default)]
pub struct UrsellScratch {
    pub(crate) core_scratch: CoreElimScratch,
    pub(crate) pade_scratch: DlogPadeScratch,
    tau_reduced: Vec<u8>,
    in_core: Vec<bool>,
    qubit_core_comp: Vec<i32>,
    var_comp: Vec<i32>,
    w0: Vec<Complex64>,
    w0_inv: Vec<Complex64>,
    zero_base: Vec<bool>,
    active_weights: Vec<Complex64>,
    active_degs: Vec<u8>,
    active_ids: Vec<u32>,
    is_active: Vec<bool>,
    coeffs: Vec<Complex64>,
    excl_flag: Vec<bool>,
    mark1: Vec<u32>,
    mark2: Vec<u32>,
    stamp1: u32,
    stamp2: u32,
    excluded_buf: Vec<u32>,
}

/// Evaluate a single coset Kraus amplitude using defect-core min-fill contraction plus
/// bulk Ursell cluster expansion and SVD Dlog-Pade resurgence.
#[allow(clippy::too_many_arguments)]
pub fn eval_coset_amplitude(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    topo: &PolymerTopology,
    s_in: &[u8],
    tau: &[u8],
    global_phase: u8,
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> CosetEvalOutput {
    let n = code.n;
    let m_full = code.m_full;
    let num_bonds = noise.bonds.len();
    let num_vars = m_full + num_bonds;

    if config.force_exact_core {
        return eval_coset_exact_core_only(
            code,
            noise,
            s_in,
            tau,
            global_phase,
            config.tw_max,
            &mut scratch.core_scratch,
        );
    }

    // Stabilizer saddle-point gauge reduction of `tau` into `scratch.tau_reduced`.
    scratch.tau_reduced.clear();
    scratch.tau_reduced.extend_from_slice(tau);
    let mut eff_phase = global_phase & 3;
    let non_id_count = scratch
        .tau_reduced
        .iter()
        .filter(|&&p| p != PAULI_I)
        .count();
    if non_id_count > 0 {
        let apply_check_flip = |a: usize, tau_buf: &mut [u8], eff_ph: &mut u8| {
            let mut ph = 0u8;
            for &(q, cp) in &code.check_qubits[a] {
                let cur_p = tau_buf[q];
                ph = (ph + PAULI_MUL_PHASE[cp as usize][cur_p as usize]) & 3;
                tau_buf[q] = PAULI_MUL_OP[cp as usize][cur_p as usize];
            }
            let neg_sign = ((s_in[a] & 1) == 0) != (code.check_signs[a] > 0);
            if neg_sign {
                ph = (ph + 2) & 3;
            }
            *eff_ph = (*eff_ph + ph) & 3;
        };

        let mut used_exact_css = false;
        if code.is_css && code.m <= 16 {
            let mut x_chks: SmallVec<[usize; 8]> = SmallVec::new();
            let mut z_chks: SmallVec<[usize; 8]> = SmallVec::new();
            for &a in &code.indep_indices {
                if code.check_qubits[a].iter().all(|&(_, p)| p == 1) {
                    x_chks.push(a);
                } else if code.check_qubits[a].iter().all(|&(_, p)| p == 3) {
                    z_chks.push(a);
                }
            }
            if x_chks.len() <= 7 && z_chks.len() <= 7 && x_chks.len() + z_chks.len() == code.m {
                used_exact_css = true;
                for group in [&x_chks, &z_chks] {
                    let g_len = group.len();
                    if g_len == 0 {
                        continue;
                    }
                    let mut best_mask = 0usize;
                    let mut best_log = (0..n)
                        .map(|q| {
                            noise.u_pauli[q][scratch.tau_reduced[q] as usize]
                                .norm()
                                .max(1e-300)
                                .ln()
                        })
                        .sum::<f64>();
                    let mut cand = [0u8; 32];
                    for mask in 1usize..(1usize << g_len) {
                        cand[..n].copy_from_slice(&scratch.tau_reduced);
                        for (bit, &a) in group.iter().enumerate() {
                            if ((mask >> bit) & 1) != 0 {
                                for &(q, cp) in &code.check_qubits[a] {
                                    cand[q] = PAULI_MUL_OP[cp as usize][cand[q] as usize];
                                }
                            }
                        }
                        let mut score = 0.0f64;
                        for (q, &cq) in cand.iter().enumerate().take(n) {
                            score += noise.u_pauli[q][cq as usize].norm().max(1e-300).ln();
                        }
                        if score > best_log + 1e-9 {
                            best_log = score;
                            best_mask = mask;
                        }
                    }
                    if best_mask != 0 {
                        for (bit, &a) in group.iter().enumerate() {
                            if ((best_mask >> bit) & 1) != 0 {
                                apply_check_flip(a, &mut scratch.tau_reduced, &mut eff_phase);
                            }
                        }
                    }
                }
            }
        }

        if !used_exact_css {
            let already_optimal = (0..n).all(|q| {
                noise.u_pauli[q][scratch.tau_reduced[q] as usize].norm_sqr()
                    >= 0.999 * noise.u_max_abs[q] * noise.u_max_abs[q]
            });
            if !already_optimal {
                let mut active_chks: SmallVec<[usize; 32]> = SmallVec::new();
                for _sweep in 0..16 {
                    let mut improved = false;
                    active_chks.clear();
                    for q in 0..n {
                        if noise.u_pauli[q][scratch.tau_reduced[q] as usize].norm_sqr()
                            < 0.999 * noise.u_max_abs[q] * noise.u_max_abs[q]
                        {
                            for &(a, _) in &code.qubit_checks[q] {
                                if !active_chks.contains(&a) {
                                    active_chks.push(a);
                                }
                            }
                        }
                    }
                    for &a in &active_chks {
                        let mut cur_p_sq = 1.0f64;
                        let mut new_p_sq = 1.0f64;
                        for &(q, cp) in &code.check_qubits[a] {
                            let cur_p = scratch.tau_reduced[q];
                            let new_p = PAULI_MUL_OP[cp as usize][cur_p as usize];
                            cur_p_sq *= noise.u_pauli[q][cur_p as usize].norm_sqr().max(1e-300);
                            new_p_sq *= noise.u_pauli[q][new_p as usize].norm_sqr().max(1e-300);
                        }
                        if new_p_sq > cur_p_sq * (1.0 + 2e-6) {
                            apply_check_flip(a, &mut scratch.tau_reduced, &mut eff_phase);
                            improved = true;
                        }
                    }
                    if !improved {
                        let cur_wt = scratch
                            .tau_reduced
                            .iter()
                            .filter(|&&p| p != PAULI_I)
                            .count();
                        if cur_wt >= 2 {
                            'pair_search: for &a in &active_chks {
                                for &b in &code.check_adj[a] {
                                    if b <= a {
                                        continue;
                                    }
                                    let mut cur_p_sq = 1.0f64;
                                    let mut new_p_sq = 1.0f64;
                                    let mut visited_q: SmallVec<[usize; 12]> = SmallVec::new();
                                    for &(q, _) in
                                        code.check_qubits[a].iter().chain(&code.check_qubits[b])
                                    {
                                        if visited_q.contains(&q) {
                                            continue;
                                        }
                                        visited_q.push(q);
                                        let cur_p = scratch.tau_reduced[q];
                                        let mut p_comb = PAULI_I;
                                        if let Ok(pos) =
                                            code.check_qubits[a].binary_search_by_key(&q, |x| x.0)
                                        {
                                            p_comb = PAULI_MUL_OP[p_comb as usize]
                                                [code.check_qubits[a][pos].1 as usize];
                                        }
                                        if let Ok(pos) =
                                            code.check_qubits[b].binary_search_by_key(&q, |x| x.0)
                                        {
                                            p_comb = PAULI_MUL_OP[p_comb as usize]
                                                [code.check_qubits[b][pos].1 as usize];
                                        }
                                        let new_p = PAULI_MUL_OP[p_comb as usize][cur_p as usize];
                                        cur_p_sq *=
                                            noise.u_pauli[q][cur_p as usize].norm_sqr().max(1e-300);
                                        new_p_sq *=
                                            noise.u_pauli[q][new_p as usize].norm_sqr().max(1e-300);
                                    }
                                    if new_p_sq > cur_p_sq * (1.0 + 2e-6) {
                                        apply_check_flip(
                                            a,
                                            &mut scratch.tau_reduced,
                                            &mut eff_phase,
                                        );
                                        apply_check_flip(
                                            b,
                                            &mut scratch.tau_reduced,
                                            &mut eff_phase,
                                        );
                                        improved = true;
                                        break 'pair_search;
                                    }
                                }
                            }
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }
        }
    }
    let tau_work: &[u8] = &scratch.tau_reduced;

    scratch.w0.clear();
    scratch.w0_inv.clear();
    scratch.zero_base.clear();
    for (j, &tj) in tau_work.iter().enumerate().take(n) {
        let w = noise.u_pauli[j][tj as usize];
        let a = w.norm();
        let is_z = a <= 1e-12 * noise.u_max_abs[j].max(1e-30);
        scratch.w0.push(w);
        scratch.w0_inv.push(if is_z { ZERO } else { ONE / w });
        scratch.zero_base.push(is_z);
    }

    scratch.in_core.clear();
    scratch.in_core.resize(num_vars, false);
    let mut core_checks = 0usize;

    for a in 0..m_full {
        let mut rho = 1.0f64;
        let mut deg = 0isize;
        let mut pull = false;
        for &(q, cp) in &code.check_qubits[a] {
            if scratch.zero_base[q] {
                pull = true;
                break;
            }
            let new_p = PAULI_MUL_OP[cp as usize][tau_work[q] as usize];
            let new_abs = noise.u_pauli[q][new_p as usize].norm();
            rho *= new_abs * scratch.w0_inv[q].norm();
            deg += isize::from(new_p != PAULI_I) - isize::from(tau_work[q] != PAULI_I);
        }
        if pull || rho > config.rho_thresh || deg <= 0 {
            scratch.in_core[a] = true;
            core_checks += 1;
        }
    }

    for (e, b) in noise.bonds.iter().enumerate() {
        let mut pull = b.cos_half.abs() < 1e-3 || scratch.zero_base[b.u] || scratch.zero_base[b.v];
        if !pull {
            let nu = PAULI_MUL_OP[tau_work[b.u] as usize][b.pauli_u as usize];
            let nv = PAULI_MUL_OP[tau_work[b.v] as usize][b.pauli_v as usize];
            let rho = b.kappa.norm()
                * noise.u_pauli[b.u][nu as usize].norm()
                * scratch.w0_inv[b.u].norm()
                * noise.u_pauli[b.v][nv as usize].norm()
                * scratch.w0_inv[b.v].norm();
            let deg = 1isize
                + (isize::from(nu != PAULI_I) - isize::from(tau_work[b.u] != PAULI_I))
                + (isize::from(nv != PAULI_I) - isize::from(tau_work[b.v] != PAULI_I));
            if rho > config.rho_thresh || deg <= 0 {
                pull = true;
            }
        }
        if pull {
            scratch.in_core[m_full + e] = true;
        }
    }

    if core_checks == m_full {
        return eval_coset_exact_core_only(
            code,
            noise,
            s_in,
            tau_work,
            eff_phase,
            config.tw_max,
            &mut scratch.core_scratch,
        );
    }

    type Gf2Words = SmallVec<[u64; 4]>;
    let gf2_words = code.m.div_ceil(64);
    let xor_check_gf2_vec = |a: usize, v: &mut Gf2Words| {
        if let Some(pos) = code.full_to_indep[a] {
            v[pos >> 6] ^= 1u64 << (pos & 63);
        } else if let Some((_, deps)) = code.redundant_deps.iter().find(|(r, _)| *r == a) {
            for &pos in deps {
                v[pos >> 6] ^= 1u64 << (pos & 63);
            }
        }
    };
    let check_gf2_vec = |a: usize| -> Gf2Words {
        let mut v: Gf2Words = smallvec::smallvec![0u64; gf2_words];
        xor_check_gf2_vec(a, &mut v);
        v
    };
    let gf2_reduce = |v: &mut Gf2Words, basis: &[(usize, Gf2Words)]| -> bool {
        for (piv, row) in basis {
            if ((v[*piv >> 6] >> (*piv & 63)) & 1) != 0 {
                for (vw, &rw) in v.iter_mut().zip(row.iter()) {
                    *vw ^= rw;
                }
            }
        }
        v.iter().all(|&w| w == 0)
    };
    let gf2_build_rref = |in_core_buf: &mut [bool]| -> Vec<(usize, Gf2Words)> {
        let mut basis: Vec<(usize, Gf2Words)> = Vec::new();
        for (a, slot) in in_core_buf.iter_mut().enumerate().take(m_full) {
            if !*slot {
                continue;
            }
            let mut v = check_gf2_vec(a);
            if gf2_reduce(&mut v, &basis) {
                *slot = false;
                continue;
            }
            let piv = v
                .iter()
                .enumerate()
                .find_map(|(wi, &w)| (w != 0).then(|| (wi << 6) + w.trailing_zeros() as usize))
                .expect("non-zero GF(2) vector has a pivot bit");
            for &mut (_, ref mut brow) in &mut basis {
                if ((brow[piv >> 6] >> (piv & 63)) & 1) != 0 {
                    for (bw, &vw) in brow.iter_mut().zip(v.iter()) {
                        *bw ^= vw;
                    }
                }
            }
            basis.push((piv, v));
        }
        basis
    };

    let mut mv_pull_iter = 0usize;
    let (comps, mut peak_tw, tw_exceeded, active_core_frac, z0, mut core_ratio_cache) = loop {
        let mut core_rref: Vec<(usize, Gf2Words)> = Vec::new();
        let (comps, mut peak_tw, tw_exceeded, core_prod_z0) = {
            let mut iter = 0usize;
            loop {
                if code.r_over > 0 {
                    core_rref = gf2_build_rref(&mut scratch.in_core);
                    core_checks = core_rref.len();
                    if core_checks >= code.m {
                        return eval_coset_exact_core_only(
                            code,
                            noise,
                            s_in,
                            tau_work,
                            eff_phase,
                            config.tw_max,
                            &mut scratch.core_scratch,
                        );
                    }
                }
                let core_info = build_and_contract_core_components(
                    code,
                    noise,
                    s_in,
                    tau_work,
                    &scratch.in_core,
                    config.tw_max,
                    &mut scratch.qubit_core_comp,
                    &mut scratch.var_comp,
                    &mut scratch.core_scratch,
                );
                let (comps, mut c_peak_tw, prod_z0) = match core_info {
                    CorePartitionResult::Ok {
                        comps,
                        peak_tw,
                        prod_z0,
                    } => (comps, peak_tw, prod_z0),
                    CorePartitionResult::TreewidthExceeded { peak_tw } => {
                        let active_core_frac = if m_full > 0 {
                            core_checks as f64 / m_full as f64
                        } else {
                            0.0
                        };
                        return CosetEvalOutput {
                            amplitude: ScaledComplex::ZERO,
                            kappa_kp: f64::INFINITY,
                            tw_core: peak_tw,
                            active_core_frac,
                            treewidth_exceeded: true,
                            delta_pade: f64::INFINITY,
                            d_ly: 0.0,
                            pole_on_contour: true,
                        };
                    }
                };

                if prod_z0.is_zero() {
                    if n <= 18 {
                        return eval_coset_exact_core_only(
                            code,
                            noise,
                            s_in,
                            tau_work,
                            eff_phase,
                            config.tw_max,
                            &mut scratch.core_scratch,
                        );
                    }
                    let mut grew = false;
                    if iter < 6 {
                        for comp in &comps {
                            if !comp.z0.is_zero() {
                                continue;
                            }
                            for &q in &comp.qubits {
                                for &(a, _) in &code.qubit_checks[q] {
                                    if !scratch.in_core[a] {
                                        scratch.in_core[a] = true;
                                        core_checks += 1;
                                        grew = true;
                                    }
                                }
                                for &(e, _) in &noise.qubit_bonds_desc[q] {
                                    if !scratch.in_core[m_full + e] {
                                        scratch.in_core[m_full + e] = true;
                                        grew = true;
                                    }
                                }
                            }
                        }
                    }
                    if grew && core_checks < m_full {
                        iter += 1;
                        continue;
                    }
                    let active_core_frac = if m_full > 0 {
                        core_checks as f64 / m_full as f64
                    } else {
                        0.0
                    };
                    return CosetEvalOutput {
                        amplitude: ScaledComplex::ZERO,
                        kappa_kp: 0.0,
                        tw_core: c_peak_tw,
                        active_core_frac,
                        treewidth_exceeded: false,
                        delta_pade: 0.0,
                        d_ly: f64::INFINITY,
                        pole_on_contour: false,
                    };
                }

                if comps.is_empty() || iter >= 8 || config.rho_thresh >= 5.0 {
                    break (comps, c_peak_tw, false, prod_z0);
                }

                let mut pulled_any = false;
                for a in 0..m_full {
                    if scratch.in_core[a] {
                        continue;
                    }
                    let mut touched_c: SmallVec<[usize; 4]> = SmallVec::new();
                    let mut w_bulk = 1.0f64;
                    let mut zero_b = false;
                    for &(q, cp) in &code.check_qubits[a] {
                        let ci = scratch.qubit_core_comp[q];
                        if ci >= 0 {
                            let cu = ci as usize;
                            if !touched_c.contains(&cu) {
                                touched_c.push(cu);
                            }
                        } else {
                            let np = PAULI_MUL_OP[cp as usize][tau_work[q] as usize];
                            let wa = noise.u_pauli[q][np as usize].norm();
                            if wa == 0.0 {
                                zero_b = true;
                                break;
                            }
                            w_bulk *= wa * scratch.w0_inv[q].norm();
                        }
                    }
                    if touched_c.is_empty() || zero_b {
                        continue;
                    }
                    let mut w_tot = w_bulk;
                    let chk_key = [a as u16];
                    for &cu in &touched_c {
                        let (val_new, c_tw) = contract_single_core_component(
                            code,
                            noise,
                            s_in,
                            tau_work,
                            &comps[cu],
                            Some((&chk_key, &[])),
                            config.tw_max,
                            &mut scratch.core_scratch,
                        );
                        c_peak_tw = c_peak_tw.max(c_tw);
                        w_tot *= val_new.div(comps[cu].z0).to_complex().norm();
                    }
                    if w_tot > config.rho_thresh {
                        scratch.in_core[a] = true;
                        core_checks += 1;
                        pulled_any = true;
                    }
                }

                for (e, b) in noise.bonds.iter().enumerate() {
                    if scratch.in_core[m_full + e] {
                        continue;
                    }
                    let mut touched_c: SmallVec<[usize; 2]> = SmallVec::new();
                    let mut w_bulk = b.kappa.norm();
                    let mut zero_b = false;
                    for (q, bp) in [(b.u, b.pauli_u), (b.v, b.pauli_v)] {
                        let ci = scratch.qubit_core_comp[q];
                        if ci >= 0 {
                            let cu = ci as usize;
                            if !touched_c.contains(&cu) {
                                touched_c.push(cu);
                            }
                        } else {
                            let np = PAULI_MUL_OP[tau_work[q] as usize][bp as usize];
                            let wa = noise.u_pauli[q][np as usize].norm();
                            if wa == 0.0 {
                                zero_b = true;
                                break;
                            }
                            w_bulk *= wa * scratch.w0_inv[q].norm();
                        }
                    }
                    if touched_c.is_empty() || zero_b {
                        continue;
                    }
                    let mut w_tot = w_bulk;
                    let bond_key = [e as u16];
                    for &cu in &touched_c {
                        let (val_new, c_tw) = contract_single_core_component(
                            code,
                            noise,
                            s_in,
                            tau_work,
                            &comps[cu],
                            Some((&[], &bond_key)),
                            config.tw_max,
                            &mut scratch.core_scratch,
                        );
                        c_peak_tw = c_peak_tw.max(c_tw);
                        w_tot *= val_new.div(comps[cu].z0).to_complex().norm();
                    }
                    if w_tot > config.rho_thresh {
                        scratch.in_core[m_full + e] = true;
                        pulled_any = true;
                    }
                }

                if !pulled_any {
                    break (comps, c_peak_tw, false, prod_z0);
                }
                if core_checks == m_full {
                    return eval_coset_exact_core_only(
                        code,
                        noise,
                        s_in,
                        tau_work,
                        eff_phase,
                        config.tw_max,
                        &mut scratch.core_scratch,
                    );
                }
                iter += 1;
            }
        };

        let active_core_frac = if m_full > 0 {
            core_checks as f64 / m_full as f64
        } else {
            0.0
        };

        let mut z0 = noise
            .bond_cos_prefactor
            .mul_complex(I_POW[(eff_phase & 3) as usize]);
        for j in 0..n {
            if scratch.qubit_core_comp[j] < 0 {
                if scratch.zero_base[j] {
                    return CosetEvalOutput {
                        amplitude: ScaledComplex::ZERO,
                        kappa_kp: 0.0,
                        tw_core: peak_tw,
                        active_core_frac,
                        treewidth_exceeded: tw_exceeded,
                        delta_pade: 0.0,
                        d_ly: f64::INFINITY,
                        pole_on_contour: false,
                    };
                }
                z0 = z0.mul_complex(scratch.w0[j]);
            }
        }
        z0 = z0.mul(core_prod_z0);

        let num_cl = topo.clusters.len();
        scratch.active_weights.clear();
        scratch.active_weights.resize(num_cl, ZERO);
        scratch.active_degs.clear();
        scratch.active_degs.resize(num_cl, 0);
        scratch.is_active.clear();
        scratch.is_active.resize(num_cl, false);
        scratch.active_ids.clear();

        type CoreRatioKey = (usize, SmallVec<[u16; 4]>, SmallVec<[u16; 4]>);
        let mut core_ratio_cache: HashMap<CoreRatioKey, Complex64> = HashMap::new();
        let dedup_mod_core = code.r_over > 0 && !core_rref.is_empty();
        let mut seen_mod_core: HashSet<(Gf2Words, SmallVec<[u16; 4]>)> = HashSet::new();
        let mut v_cl: Gf2Words = smallvec::smallvec![0u64; gf2_words];
        let mut best_heavy_cid: Option<usize> = None;
        let mut best_heavy_w = config.rho_thresh;

        for (cid, cl) in topo.clusters.iter().enumerate() {
            let mut touches_core_var = false;
            for &a in &cl.checks {
                if scratch.in_core[a as usize] {
                    touches_core_var = true;
                    break;
                }
            }
            if touches_core_var {
                continue;
            }
            for &e in &cl.bonds {
                if scratch.in_core[m_full + e as usize] {
                    touches_core_var = true;
                    break;
                }
            }
            if touches_core_var {
                continue;
            }
            if dedup_mod_core && !cl.checks.is_empty() {
                v_cl.fill(0);
                for &a in &cl.checks {
                    xor_check_gf2_vec(a as usize, &mut v_cl);
                }
                if gf2_reduce(&mut v_cl, &core_rref) {
                    continue;
                }
                if !seen_mod_core.insert((v_cl.clone(), cl.bonds.clone())) {
                    continue;
                }
            }

            let mut s_parity = 0u8;
            for &a in &cl.checks {
                s_parity ^= s_in[a as usize] & 1;
            }
            let sign = if (s_parity == 0) == (cl.check_sign_prod > 0) {
                1.0
            } else {
                -1.0
            };
            let mut weight = Complex64::new(sign, 0.0);
            for &e in &cl.bonds {
                weight *= noise.bonds[e as usize].kappa;
            }

            let mut deg = cl.bonds.len() as isize;
            let mut touched_comps: SmallVec<[usize; 4]> = SmallVec::new();
            let mut zero_hit = false;

            for act in &cl.actions {
                let q = act.qubit as usize;
                let c_idx = scratch.qubit_core_comp[q];
                if c_idx < 0 {
                    let tq = tau_work[q];
                    let p1 = PAULI_MUL_OP[act.p_chk as usize][tq as usize];
                    let ph1 = PAULI_MUL_PHASE[act.p_chk as usize][tq as usize];
                    let p_net = PAULI_MUL_OP[p1 as usize][act.p_bond as usize];
                    let ph2 = PAULI_MUL_PHASE[p1 as usize][act.p_bond as usize];
                    let total_ph = (act.phase_chk_bond + ph1 + ph2) & 3;
                    let w_new = noise.u_pauli[q][p_net as usize] * I_POW[total_ph as usize];
                    if w_new == ZERO {
                        zero_hit = true;
                        break;
                    }
                    weight *= w_new * scratch.w0_inv[q];
                    deg += isize::from(p_net != PAULI_I) - isize::from(tq != PAULI_I);
                } else {
                    let cu = c_idx as usize;
                    if !touched_comps.contains(&cu) {
                        touched_comps.push(cu);
                    }
                }
            }
            if zero_hit {
                continue;
            }

            for &cu in &touched_comps {
                let mut key_c: SmallVec<[u16; 4]> = SmallVec::new();
                for &a in &cl.checks {
                    if code.check_qubits[a as usize]
                        .iter()
                        .any(|&(q, _)| scratch.qubit_core_comp[q] == cu as i32)
                    {
                        key_c.push(a);
                    }
                }
                let mut key_b: SmallVec<[u16; 4]> = SmallVec::new();
                for &e in &cl.bonds {
                    let b = &noise.bonds[e as usize];
                    if scratch.qubit_core_comp[b.u] == cu as i32
                        || scratch.qubit_core_comp[b.v] == cu as i32
                    {
                        key_b.push(e);
                    }
                }
                let ratio = if let Some(&cached) =
                    core_ratio_cache.get(&(cu, key_c.clone(), key_b.clone()))
                {
                    cached
                } else {
                    let (val_new, c_tw) = contract_single_core_component(
                        code,
                        noise,
                        s_in,
                        tau_work,
                        &comps[cu],
                        Some((&key_c, &key_b)),
                        config.tw_max,
                        &mut scratch.core_scratch,
                    );
                    peak_tw = peak_tw.max(c_tw);
                    let r = val_new.div(comps[cu].z0).to_complex();
                    core_ratio_cache.insert((cu, key_c, key_b), r);
                    r
                };
                weight *= ratio;
                if weight == ZERO {
                    zero_hit = true;
                    break;
                }
            }
            if zero_hit {
                continue;
            }

            let w_abs = weight.norm();
            if config.rho_thresh < 5.0 && w_abs > best_heavy_w {
                best_heavy_w = w_abs;
                best_heavy_cid = Some(cid);
                if w_abs > 1.0 && mv_pull_iter < 4 {
                    break;
                }
            }

            let eff_deg = deg.max(1) as usize;
            if eff_deg <= config.r_max && w_abs > 1e-15 {
                scratch.active_weights[cid] = weight;
                scratch.active_degs[cid] = eff_deg as u8;
                scratch.is_active[cid] = true;
                scratch.active_ids.push(cid as u32);
            }
        }

        if let Some(hcid) = best_heavy_cid
            && mv_pull_iter < 4
        {
            let hcl = &topo.clusters[hcid];
            let mut added = false;
            for &a in &hcl.checks {
                if !scratch.in_core[a as usize] {
                    scratch.in_core[a as usize] = true;
                    core_checks += 1;
                    added = true;
                }
            }
            for &e in &hcl.bonds {
                if !scratch.in_core[m_full + e as usize] {
                    scratch.in_core[m_full + e as usize] = true;
                    added = true;
                }
            }
            if added {
                if core_checks == m_full {
                    return eval_coset_exact_core_only(
                        code,
                        noise,
                        s_in,
                        tau_work,
                        eff_phase,
                        config.tw_max,
                        &mut scratch.core_scratch,
                    );
                }
                mv_pull_iter += 1;
                continue;
            }
        }

        break (
            comps,
            peak_tw,
            tw_exceeded,
            active_core_frac,
            z0,
            core_ratio_cache,
        );
    };

    let kappa_kp = compute_kotecky_preiss_ratio(
        topo,
        &scratch.active_ids,
        &scratch.active_weights,
        &scratch.is_active,
    );

    if config.rho_thresh < 5.0 && kappa_kp >= 0.5 && n <= 18 && !scratch.active_ids.is_empty() {
        let ex = eval_coset_exact_core_only(
            code,
            noise,
            s_in,
            tau_work,
            eff_phase,
            config.tw_max,
            &mut scratch.core_scratch,
        );
        if !ex.treewidth_exceeded {
            return ex;
        }
    }

    let max_len = if kappa_kp >= 1.0 && scratch.active_ids.len() > 200 {
        3
    } else {
        4
    };
    let node_budget = if kappa_kp >= 1.0 && scratch.active_ids.len() > 200 {
        4_000
    } else if kappa_kp >= 1.0 {
        30_000
    } else {
        usize::MAX
    };

    scratch.coeffs.clear();
    scratch.coeffs.resize(config.r_max + 1, ZERO);
    let num_cl_all = topo.clusters.len();
    if scratch.excl_flag.len() < num_cl_all {
        scratch.excl_flag.resize(num_cl_all, false);
        scratch.mark1.resize(num_cl_all, 0);
        scratch.mark2.resize(num_cl_all, 0);
    }
    accumulate_ursell_series(
        topo,
        &scratch.active_ids,
        &scratch.active_weights,
        &scratch.active_degs,
        &scratch.is_active,
        config.r_max,
        max_len,
        node_budget,
        &mut scratch.excl_flag,
        &mut scratch.mark1,
        &mut scratch.mark2,
        &mut scratch.stamp1,
        &mut scratch.stamp2,
        &mut scratch.excluded_buf,
        &mut scratch.coeffs,
    );

    let bridge_cap = if n <= 18 { 24 } else { 6 };
    if !comps.is_empty() && !scratch.active_ids.is_empty() {
        type BridgeEntry = (
            u32,
            SmallVec<[u16; 4]>,
            SmallVec<[u16; 4]>,
            Complex64,
            Complex64,
        );
        for (cu, comp) in comps.iter().enumerate() {
            let mut touch_list: Vec<BridgeEntry> = Vec::new();
            for &cid in &scratch.active_ids {
                let cl = &topo.clusters[cid as usize];
                if cl.checks.len() + cl.bonds.len() > 2 {
                    continue;
                }
                let wn = scratch.active_weights[cid as usize].norm();
                if wn < 1e-8 {
                    continue;
                }
                let mut kc: SmallVec<[u16; 4]> = SmallVec::new();
                for &a in &cl.checks {
                    if code.check_qubits[a as usize]
                        .iter()
                        .any(|&(q, _)| scratch.qubit_core_comp[q] == cu as i32)
                    {
                        kc.push(a);
                    }
                }
                let mut kb: SmallVec<[u16; 4]> = SmallVec::new();
                for &e in &cl.bonds {
                    let b = &noise.bonds[e as usize];
                    if scratch.qubit_core_comp[b.u] == cu as i32
                        || scratch.qubit_core_comp[b.v] == cu as i32
                    {
                        kb.push(e);
                    }
                }
                if kc.is_empty() && kb.is_empty() {
                    continue;
                }
                if let Some(&r_i) = core_ratio_cache.get(&(cu, kc.clone(), kb.clone()))
                    && r_i.norm() > 1e-15
                {
                    let w_wo = scratch.active_weights[cid as usize] / r_i;
                    touch_list.push((cid, kc, kb, w_wo, r_i));
                }
            }
            if touch_list.len() > bridge_cap {
                touch_list.sort_by(|a, b| {
                    scratch.active_weights[b.0 as usize]
                        .norm_sqr()
                        .total_cmp(&scratch.active_weights[a.0 as usize].norm_sqr())
                });
                touch_list.truncate(bridge_cap);
            }
            for i in 0..touch_list.len() {
                let (ci, ref kci, ref kbi, w_wo_i, r_i) = touch_list[i];
                let wi = scratch.active_weights[ci as usize];
                let di = scratch.active_degs[ci as usize] as usize;
                for &(cj, ref kcj, ref kbj, w_wo_j, r_j) in touch_list.iter().skip(i + 1) {
                    if n > 18 && wi.norm() * scratch.active_weights[cj as usize].norm() < 1e-8 {
                        continue;
                    }
                    if topo.incompat[ci as usize].binary_search(&cj).is_ok() {
                        continue;
                    }
                    let dj = scratch.active_degs[cj as usize] as usize;
                    let d_ij = di + dj;
                    if d_ij > config.r_max {
                        continue;
                    }
                    let mut comb_c: SmallVec<[u16; 4]> = SmallVec::new();
                    comb_c.extend_from_slice(kci);
                    for &a in kcj {
                        if !comb_c.contains(&a) {
                            comb_c.push(a);
                        }
                    }
                    comb_c.sort_unstable();
                    let mut comb_b: SmallVec<[u16; 4]> = SmallVec::new();
                    comb_b.extend_from_slice(kbi);
                    for &e in kbj {
                        if !comb_b.contains(&e) {
                            comb_b.push(e);
                        }
                    }
                    comb_b.sort_unstable();
                    let r_ij = if let Some(&cached) =
                        core_ratio_cache.get(&(cu, comb_c.clone(), comb_b.clone()))
                    {
                        cached
                    } else {
                        let (val_new, c_tw) = contract_single_core_component(
                            code,
                            noise,
                            s_in,
                            tau_work,
                            comp,
                            Some((&comb_c, &comb_b)),
                            config.tw_max,
                            &mut scratch.core_scratch,
                        );
                        peak_tw = peak_tw.max(c_tw);
                        let r = val_new.div(comp.z0).to_complex();
                        core_ratio_cache.insert((cu, comb_c, comb_b), r);
                        r
                    };
                    let delta_w = w_wo_i * w_wo_j * (r_ij - r_i * r_j);
                    if delta_w.norm() > 1e-15 {
                        let wj = scratch.active_weights[cj as usize];
                        scratch.coeffs[d_ij] += delta_w;
                        if d_ij + di <= config.r_max {
                            scratch.coeffs[d_ij + di] -= delta_w * wi;
                        }
                        if d_ij + dj <= config.r_max {
                            scratch.coeffs[d_ij + dj] -= delta_w * wj;
                        }
                        if 2 * d_ij <= config.r_max {
                            scratch.coeffs[2 * d_ij] -= delta_w * delta_w * 0.5;
                        }
                    }
                }
            }
        }
    }

    let pade: DlogPadeResult = eval_dlog_pade(
        &scratch.coeffs,
        kappa_kp,
        config.force_pade,
        &mut scratch.pade_scratch,
    );

    // If Pade and certified Ursell fallback still exceed tolerance on a sub-threshold round,
    // attempt exact core contraction whenever treewidth fits within `config.tw_max`.
    if config.rho_thresh < 5.0
        && kappa_kp < 1.0
        && (!pade.delta_pade.is_finite()
            || pade.pole_on_contour
            || pade.delta_pade > URSELL_FALLBACK_TOL)
    {
        let ex = eval_coset_exact_core_only(
            code,
            noise,
            s_in,
            tau_work,
            eff_phase,
            config.tw_max,
            &mut scratch.core_scratch,
        );
        if !ex.treewidth_exceeded {
            return ex;
        }
    }

    let amplitude = z0.mul_exp(pade.value);

    CosetEvalOutput {
        amplitude,
        kappa_kp,
        tw_core: peak_tw,
        active_core_frac,
        treewidth_exceeded: tw_exceeded,
        delta_pade: pade.delta_pade,
        d_ly: pade.d_ly,
        pole_on_contour: pade.pole_on_contour,
    }
}

/// Evaluate a single coset amplitude via exact min-fill variable elimination over all
/// independent checks and crosstalk bonds.
pub(crate) fn eval_coset_exact_core_only(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    s_in: &[u8],
    tau: &[u8],
    global_phase: u8,
    tw_max: usize,
    core_scratch: &mut CoreElimScratch,
) -> CosetEvalOutput {
    let n = code.n;
    let m = code.m;
    let num_bonds = noise.bonds.len();
    let num_vars = m + num_bonds;

    let mut factors: Vec<BinaryFactor> = Vec::with_capacity(n + num_vars);

    for (pos, &a) in code.indep_indices.iter().enumerate() {
        let sign = if ((s_in[a] & 1) == 0) == (code.check_signs[a] > 0) {
            ONE
        } else {
            -ONE
        };
        factors.push(BinaryFactor::unary(pos, ONE, sign));
    }

    for (e, b) in noise.bonds.iter().enumerate() {
        let w0 = Complex64::new((0.5 * b.phi).cos(), 0.0);
        let w1 = Complex64::new(0.0, -(0.5 * b.phi).sin());
        factors.push(BinaryFactor::unary(m + e, w0, w1));
    }

    for (q, &tq) in tau.iter().enumerate().take(n) {
        let mut inc_checks: SmallVec<[(usize, u8); 8]> = SmallVec::new();
        for &(a, cp) in &code.qubit_checks[q] {
            if let Some(pos) = code.full_to_indep[a] {
                inc_checks.push((pos, cp));
            }
        }
        let inc_bonds = &noise.qubit_bonds_desc[q];

        let mut vars: SmallVec<[usize; 16]> = SmallVec::new();
        for &(pos, _) in &inc_checks {
            vars.push(pos);
        }
        for &(e, _) in inc_bonds {
            vars.push(m + e);
        }
        vars.sort_unstable();
        let arity = vars.len();
        if arity > tw_max + 1 {
            return CosetEvalOutput {
                amplitude: ScaledComplex::ZERO,
                kappa_kp: 0.0,
                tw_core: arity - 1,
                active_core_frac: 1.0,
                treewidth_exceeded: true,
                delta_pade: 0.0,
                d_ly: f64::INFINITY,
                pole_on_contour: false,
            };
        }

        let mut chk_bits: SmallVec<[(usize, u8); 8]> = SmallVec::new();
        for &(pos, cp) in &inc_checks {
            let bit = vars.binary_search(&pos).unwrap();
            chk_bits.push((bit, cp));
        }
        let mut bond_bits: SmallVec<[(usize, u8); 8]> = SmallVec::new();
        for &(e, bp) in inc_bonds {
            let bit = vars.binary_search(&(m + e)).unwrap();
            bond_bits.push((bit, bp));
        }

        let size = 1usize << arity;
        let mut data = vec![ZERO; size];
        for (mask, slot) in data.iter_mut().enumerate() {
            let mut p = PAULI_I;
            let mut ph = 0u8;
            for &(bit, cp) in &chk_bits {
                if ((mask >> bit) & 1) != 0 {
                    ph = (ph + PAULI_MUL_PHASE[p as usize][cp as usize]) & 3;
                    p = PAULI_MUL_OP[p as usize][cp as usize];
                }
            }
            ph = (ph + PAULI_MUL_PHASE[p as usize][tq as usize]) & 3;
            p = PAULI_MUL_OP[p as usize][tq as usize];
            for &(bit, bp) in &bond_bits {
                if ((mask >> bit) & 1) != 0 {
                    ph = (ph + PAULI_MUL_PHASE[p as usize][bp as usize]) & 3;
                    p = PAULI_MUL_OP[p as usize][bp as usize];
                }
            }
            *slot = noise.u_pauli[q][p as usize] * I_POW[ph as usize];
        }
        factors.push(BinaryFactor::new(vars, data));
    }

    match contract_exact_min_fill(num_vars, factors, tw_max, core_scratch) {
        CoreElimResult::Exact { value, peak_tw } => CosetEvalOutput {
            amplitude: value.mul_complex(I_POW[(global_phase & 3) as usize]),
            kappa_kp: 0.0,
            tw_core: peak_tw,
            active_core_frac: 1.0,
            treewidth_exceeded: false,
            delta_pade: 0.0,
            d_ly: f64::INFINITY,
            pole_on_contour: false,
        },
        CoreElimResult::TreewidthExceeded { peak_tw } => CosetEvalOutput {
            amplitude: ScaledComplex::ZERO,
            kappa_kp: f64::INFINITY,
            tw_core: peak_tw,
            active_core_frac: 1.0,
            treewidth_exceeded: true,
            delta_pade: f64::INFINITY,
            d_ly: 0.0,
            pole_on_contour: true,
        },
    }
}

struct CoreComponent {
    vars: Vec<usize>,
    qubits: Vec<usize>,
    z0: ScaledComplex,
}

enum CorePartitionResult {
    Ok {
        comps: Vec<CoreComponent>,
        peak_tw: usize,
        prod_z0: ScaledComplex,
    },
    TreewidthExceeded {
        peak_tw: usize,
    },
}

#[allow(clippy::too_many_arguments)]
fn build_and_contract_core_components(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    s_in: &[u8],
    tau: &[u8],
    in_core: &[bool],
    tw_max: usize,
    qubit_core_comp: &mut Vec<i32>,
    var_comp: &mut Vec<i32>,
    core_scratch: &mut CoreElimScratch,
) -> CorePartitionResult {
    let n = code.n;
    let m_full = code.m_full;
    let num_vars = in_core.len();

    qubit_core_comp.clear();
    qubit_core_comp.resize(n, -1);
    var_comp.clear();
    var_comp.resize(num_vars, -1);

    let mut comps: Vec<CoreComponent> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for start_v in 0..num_vars {
        if !in_core[start_v] || var_comp[start_v] >= 0 {
            continue;
        }
        let cid = comps.len() as i32;
        let mut comp_vars = Vec::new();
        let mut comp_qubits = Vec::new();
        var_comp[start_v] = cid;
        queue.push_back(start_v);

        while let Some(v) = queue.pop_front() {
            comp_vars.push(v);
            let mut qs: SmallVec<[usize; 8]> = SmallVec::new();
            if v < m_full {
                for &(q, _) in &code.check_qubits[v] {
                    qs.push(q);
                }
            } else {
                let b = &noise.bonds[v - m_full];
                qs.push(b.u);
                qs.push(b.v);
            }
            for q in qs {
                if qubit_core_comp[q] < 0 {
                    qubit_core_comp[q] = cid;
                    comp_qubits.push(q);
                    for &(a, _) in &code.qubit_checks[q] {
                        if in_core[a] && var_comp[a] < 0 {
                            var_comp[a] = cid;
                            queue.push_back(a);
                        }
                    }
                    for &(e, _) in &noise.qubit_bonds_desc[q] {
                        let bv = m_full + e;
                        if in_core[bv] && var_comp[bv] < 0 {
                            var_comp[bv] = cid;
                            queue.push_back(bv);
                        }
                    }
                }
            }
        }
        comp_vars.sort_unstable();
        comp_qubits.sort_unstable();
        comps.push(CoreComponent {
            vars: comp_vars,
            qubits: comp_qubits,
            z0: ScaledComplex::ONE,
        });
    }

    let mut peak_tw = 0usize;
    let mut prod_z0 = ScaledComplex::ONE;
    for comp in &mut comps {
        let (val, tw) = contract_single_core_component(
            code,
            noise,
            s_in,
            tau,
            comp,
            None,
            tw_max,
            core_scratch,
        );
        if tw > tw_max {
            return CorePartitionResult::TreewidthExceeded { peak_tw: tw };
        }
        peak_tw = peak_tw.max(tw);
        comp.z0 = val;
        prod_z0 = prod_z0.mul(val);
    }

    CorePartitionResult::Ok {
        comps,
        peak_tw,
        prod_z0,
    }
}

#[allow(clippy::too_many_arguments)]
fn contract_single_core_component(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    s_in: &[u8],
    tau: &[u8],
    comp: &CoreComponent,
    bulk_overlay: Option<(&[u16], &[u16])>,
    tw_max: usize,
    core_scratch: &mut CoreElimScratch,
) -> (ScaledComplex, usize) {
    let m_full = code.m_full;
    let num_local = comp.vars.len();
    let mut factors = Vec::with_capacity(num_local + comp.qubits.len());

    for (local_v, &global_v) in comp.vars.iter().enumerate() {
        if global_v < m_full {
            let sign = if ((s_in[global_v] & 1) == 0) == (code.check_signs[global_v] > 0) {
                ONE
            } else {
                -ONE
            };
            factors.push(BinaryFactor::unary(local_v, ONE, sign));
        } else {
            let b = &noise.bonds[global_v - m_full];
            factors.push(BinaryFactor::unary(local_v, ONE, b.kappa));
        }
    }

    for &q in &comp.qubits {
        let mut ordered_checks: SmallVec<[(Option<usize>, u8); 8]> = SmallVec::new();
        for &(a, cp) in &code.qubit_checks[q] {
            if let Ok(lv) = comp.vars.binary_search(&a) {
                ordered_checks.push((Some(lv), cp));
            } else if let Some((b_chks, _)) = bulk_overlay
                && b_chks.contains(&(a as u16))
            {
                ordered_checks.push((None, cp));
            }
        }
        let mut ordered_bonds: SmallVec<[(Option<usize>, u8); 8]> = SmallVec::new();
        for &(e, bp) in &noise.qubit_bonds_desc[q] {
            if let Ok(lv) = comp.vars.binary_search(&(m_full + e)) {
                ordered_bonds.push((Some(lv), bp));
            } else if let Some((_, b_bonds)) = bulk_overlay
                && b_bonds.contains(&(e as u16))
            {
                ordered_bonds.push((None, bp));
            }
        }
        let mut vars: SmallVec<[usize; 16]> = SmallVec::new();
        for &(lv_opt, _) in &ordered_checks {
            if let Some(lv) = lv_opt {
                vars.push(lv);
            }
        }
        for &(lv_opt, _) in &ordered_bonds {
            if let Some(lv) = lv_opt {
                vars.push(lv);
            }
        }
        vars.sort_unstable();
        let arity = vars.len();
        if arity > tw_max + 1 {
            return (ScaledComplex::ZERO, arity - 1);
        }

        let mut chk_ops: SmallVec<[(Option<usize>, u8); 8]> = SmallVec::new();
        for &(lv_opt, cp) in &ordered_checks {
            chk_ops.push((lv_opt.map(|lv| vars.binary_search(&lv).unwrap()), cp));
        }
        let mut bond_ops: SmallVec<[(Option<usize>, u8); 8]> = SmallVec::new();
        for &(lv_opt, bp) in &ordered_bonds {
            bond_ops.push((lv_opt.map(|lv| vars.binary_search(&lv).unwrap()), bp));
        }

        let size = 1usize << arity;
        let mut data = vec![ZERO; size];
        let tq = tau[q];
        for (mask, slot) in data.iter_mut().enumerate() {
            let mut p = PAULI_I;
            let mut ph = 0u8;
            for &(bit_opt, cp) in &chk_ops {
                let on = match bit_opt {
                    None => true,
                    Some(bit) => ((mask >> bit) & 1) != 0,
                };
                if on {
                    ph = (ph + PAULI_MUL_PHASE[p as usize][cp as usize]) & 3;
                    p = PAULI_MUL_OP[p as usize][cp as usize];
                }
            }
            ph = (ph + PAULI_MUL_PHASE[p as usize][tq as usize]) & 3;
            p = PAULI_MUL_OP[p as usize][tq as usize];
            for &(bit_opt, bp) in &bond_ops {
                let on = match bit_opt {
                    None => true,
                    Some(bit) => ((mask >> bit) & 1) != 0,
                };
                if on {
                    ph = (ph + PAULI_MUL_PHASE[p as usize][bp as usize]) & 3;
                    p = PAULI_MUL_OP[p as usize][bp as usize];
                }
            }
            *slot = noise.u_pauli[q][p as usize] * I_POW[ph as usize];
        }
        factors.push(BinaryFactor::new(vars, data));
    }

    match contract_exact_min_fill(num_local, factors, tw_max, core_scratch) {
        CoreElimResult::Exact { value, peak_tw } => (value, peak_tw),
        CoreElimResult::TreewidthExceeded { peak_tw } => (ScaledComplex::ZERO, peak_tw),
    }
}
