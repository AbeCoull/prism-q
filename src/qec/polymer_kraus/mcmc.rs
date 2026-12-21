//! Parallel multi-walker local-diff Born MCMC for stabilizer codes (`k <= 4`) and exact
//! small-code coherent qutrit leakage (`n <= 9`), with software Pauli-frame decoding,
//! mid-circuit logical `T` injection, and delayed-acceptance active `BpOsd` feedforward.

use std::collections::HashMap;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use super::code::{CodeBpOsdDecoder, StabilizerCode};
use super::core_elim::ScaledComplex;
use super::diagnostics::{
    BornMcmcReport, DlogHpkDiagnostics, compute_gelman_rubin_rhat, compute_rho2_positivity_defect,
    compute_sokal_tau_int, trivial_noiseless_report,
};
use super::dlog_pade::eval_dlog_pade;
use super::leakage::eval_multi_round_leakage_kraus_cached;
use super::leakage_basis::{LeakageSectorBasis, QutritRoundNoise, compute_max_leak_cluster};
use super::logical_kraus::{
    KrausSegmentTree, RoundEvalStats, SparseLogicalKraus, eval_round_sparse_kraus,
    filter_significant_cosets, pauli_from_slice, reduced_density_qubit0,
};
use super::mcmc_helpers::{
    McmcMove, apply_mcmc_move, collect_death_moves, decode_frame_logical,
    eval_exact_active_ff_log_prob, eval_leakage_matrix_shot_obs, eval_small_n_exact_leak_log_prob,
    eval_software_t_exact_log_prob, greedy_1hop_witness_reduce, mcmc_move_rate, mh_accept,
    pre_t_witness_frame, recompute_cum_syndromes,
};
use super::noise::{CoherentRoundNoise, UrsellConfig};
use super::pauli::{GaugeDecomposition, I_POW, LogicalPauli, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z};
use super::topology::PolymerTopology;
use super::ursell::UrsellScratch;
use super::ursell_series::{BulkLocalDiffState, LocalDiffProposal};
use crate::error::{PrismError, Result};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Maximum number of logical qubits certified for exhaustive `4^k` coset evaluation.
pub const MAX_CERTIFIED_LOGICAL_QUBITS: usize = 4;

/// Maximum physical qubit count certified for exact multi-round qutrit leakage MCMC.
pub const MAX_CERTIFIED_LEAKAGE_QUBITS: usize = 9;

/// Feedforward architecture simulated by the Born MCMC sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedforwardMode {
    /// Software Pauli-frame tracking; decodes once per recorded shot.
    SoftwareFrame,
    /// Physical active `BpOsd` feedforward conjugating next-round coherent angles,
    /// sampled via exact delayed-acceptance block Metropolis-Hastings.
    ActiveBpOsd { block_size: usize },
}

/// Configuration for parallel multi-walker Born MCMC simulation.
#[derive(Debug, Clone)]
pub struct BornMcmcConfig {
    pub num_rounds: usize,
    pub num_walkers: usize,
    pub burn_sweeps: usize,
    pub sample_sweeps: usize,
    /// Thinning stride in sweeps between recorded shots.
    pub thin: usize,
    /// Local spacetime birth-death proposals per sweep.
    pub moves_per_sweep: usize,
    /// Optional round boundary `t_inject in 1..=num_rounds` for logical `T` injection on qubit 0.
    pub logical_t_inject_round: Option<usize>,
    /// Feedforward architecture (`SoftwareFrame` or `ActiveBpOsd`).
    pub feedforward: FeedforwardMode,
    /// Coherent qutrit DRAG leakage angle `eta` (`0.0` disables leakage; certified for `n <= 9`).
    pub leak_eta: f64,
    /// Dispersive phase shift `varphi` applied to `|2>` during check measurements.
    pub leak_varphi: f64,
    /// Connected leaked-cluster size cap above which percolation breakdown is certified.
    pub max_leak_cluster_cap: usize,
    /// Base RNG seed (`42` for tests, `0xDEAD_BEEF` for benchmarks).
    pub seed: u64,
    pub ursell: UrsellConfig,
}

impl Default for BornMcmcConfig {
    fn default() -> Self {
        Self {
            num_rounds: 8,
            num_walkers: 16,
            burn_sweeps: 30,
            sample_sweeps: 120,
            thin: 2,
            moves_per_sweep: 24,
            logical_t_inject_round: None,
            feedforward: FeedforwardMode::SoftwareFrame,
            leak_eta: 0.0,
            leak_varphi: 0.7,
            max_leak_cluster_cap: 2,
            seed: 42,
            ursell: UrsellConfig::default(),
        }
    }
}

pub(crate) struct WalkerState {
    pub(crate) e_star: Vec<Vec<u8>>,
    pub(crate) delta_s: Vec<Vec<u8>>,
    pub(crate) s_cum: Vec<Vec<u8>>,
    pub(crate) synd_weight: Vec<usize>,
    pub(crate) leaked: Vec<SmallVec<[usize; 8]>>,
    pub(crate) diff_cache: Vec<BulkLocalDiffState>,
    pub(crate) decomps: Vec<GaugeDecomposition>,
    pub(crate) seg_tree: KrausSegmentTree,
    pub(crate) cur_log_prob: f64,
    pub(crate) scratch: UrsellScratch,
}

/// Run parallel multi-walker Born MCMC over `T` rounds on a certified stabilizer code.
///
/// Refuses codes with `k > MAX_CERTIFIED_LOGICAL_QUBITS` (uncertified high-`k` coset
/// truncation) and leakage runs outside the exact small-code regime
/// (`n <= MAX_CERTIFIED_LEAKAGE_QUBITS`, `k <= 2`, `SoftwareFrame`, no mid-circuit `T`).
pub fn run_born_mcmc(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    topo: &PolymerTopology,
    initial_ket: &[(usize, Complex64)],
    bposd: Option<&CodeBpOsdDecoder>,
    config: &BornMcmcConfig,
) -> Result<BornMcmcReport> {
    if config.num_rounds == 0 {
        return Err(PrismError::InvalidParameter {
            message: "num_rounds must be >= 1".into(),
        });
    }
    if config.num_walkers == 0 || config.sample_sweeps == 0 || config.thin == 0 {
        return Err(PrismError::InvalidParameter {
            message: "num_walkers, sample_sweeps, and thin must be positive".into(),
        });
    }
    if code.k > MAX_CERTIFIED_LOGICAL_QUBITS {
        return Err(PrismError::IncompatibleBackend {
            backend: "polymer_kraus".into(),
            reason: format!(
                "logical qubit count k={} exceeds certified full-coset limit {}",
                code.k, MAX_CERTIFIED_LOGICAL_QUBITS
            ),
        });
    }

    let is_software = matches!(config.feedforward, FeedforwardMode::SoftwareFrame);
    let t_rounds = config.num_rounds;
    let t_leaf_idx = config
        .logical_t_inject_round
        .filter(|&ti| ti > 0 && ti <= t_rounds);
    let leak_enabled = config.leak_eta.abs() > 1e-12;
    if leak_enabled {
        if code.n > MAX_CERTIFIED_LEAKAGE_QUBITS {
            return Err(PrismError::IncompatibleBackend {
                backend: "polymer_kraus".into(),
                reason: format!(
                    "coherent qutrit leakage MCMC requires exact sector contraction (n <= {}), got n={}",
                    MAX_CERTIFIED_LEAKAGE_QUBITS, code.n
                ),
            });
        }
        if !is_software || t_leaf_idx.is_some() || code.k > 2 {
            return Err(PrismError::IncompatibleBackend {
                backend: "polymer_kraus".into(),
                reason: "coherent qutrit leakage MCMC requires SoftwareFrame without mid-circuit logical T and k <= 2".into(),
            });
        }
    }

    let t_start = std::time::Instant::now();
    let n = code.n;
    let m_full = code.m_full;
    let round_to_leaf = |t: usize| -> usize {
        if let Some(ti) = t_leaf_idx {
            if t < ti { t } else { t + 1 }
        } else {
            t
        }
    };
    let num_leaves = t_rounds + usize::from(t_leaf_idx.is_some());

    let leak_birth_rate = if leak_enabled {
        0.5 * (0.5 * config.leak_eta).sin().powi(2)
    } else {
        0.0
    };
    let leak_rounds_start = if leak_enabled { t_rounds - 1 } else { 0 };
    let num_leak_rounds = usize::from(leak_enabled);

    let qutrit_noise_base: Option<QutritRoundNoise> = if leak_enabled {
        Some(QutritRoundNoise::from_coherent_drag(
            code,
            noise,
            config.leak_eta,
            config.leak_varphi,
        ))
    } else {
        None
    };

    let mut tau2_table = vec![[0.0f64; 4]; n];
    let mut bond_rates = vec![0.0f64; noise.bonds.len()];
    let mut active_pauli_moves: Vec<(McmcMove, f64)> =
        Vec::with_capacity(3 * n + noise.bonds.len());
    let mut lambda0_pauli = 0.0f64;
    let mut max_1q_flip = 0.0f64;
    for (q, tau2_q) in tau2_table.iter_mut().enumerate().take(n) {
        let p0 = noise.u_pauli[q][PAULI_I as usize].norm_sqr().max(1e-30);
        for p in [PAULI_X, PAULI_Y, PAULI_Z] {
            let r = noise.u_pauli[q][p as usize].norm_sqr() / p0;
            tau2_q[p as usize] = r;
            if r.sqrt() > max_1q_flip {
                max_1q_flip = r.sqrt();
            }
            if r > 1e-18 {
                active_pauli_moves.push((McmcMove::Single(q, p), r));
                lambda0_pauli += r;
            }
        }
    }
    for (e, b) in noise.bonds.iter().enumerate() {
        let r_e = b.kappa.norm_sqr();
        bond_rates[e] = r_e;
        if r_e > 1e-18 {
            active_pauli_moves.push((McmcMove::Bond(e), r_e));
            lambda0_pauli += r_e;
        }
    }
    let pauli_global_rate = (t_rounds as f64) * lambda0_pauli;
    let leak_global_rate = ((num_leak_rounds * n) as f64) * leak_birth_rate;
    let global_lambda0 = pauli_global_rate + leak_global_rate;
    if global_lambda0 <= 0.0 {
        return Ok(trivial_noiseless_report(initial_ket, config));
    }

    let use_bulk_diff = !leak_enabled && code.k == 1 && code.d >= 5 && max_1q_flip < 0.1;
    let inner_coset_boundary = (code.d / 2).max(2);
    let all_cosets = LogicalPauli::all_for_k(code.k);

    let mut birth_cdf = Vec::with_capacity(active_pauli_moves.len());
    let mut run_sum = 0.0f64;
    for &(_, r) in &active_pauli_moves {
        run_sum += r;
        birth_cdf.push(run_sum);
    }

    let target_ket: SmallVec<[(usize, Complex64); 128]> = if t_leaf_idx.is_some() {
        let t_op = SparseLogicalKraus::logical_t_gate(code.k, 0);
        t_op.apply_to_sparse_ket(initial_ket).0
    } else {
        SmallVec::from_slice(initial_ket)
    };

    struct WalkerOutput {
        chain_obs: Vec<f64>,
        shot_infids: Vec<f64>,
        shot_rho0: Vec<[[Complex64; 2]; 2]>,
        accepted: usize,
        proposed: usize,
        max_kappa_kp: f64,
        max_tw_core: usize,
        max_core_frac: f64,
        max_leak_cluster: usize,
        max_delta_pade: f64,
        min_d_ly: f64,
        sum_eps_log2: f64,
        eps_count: usize,
        any_tw_exceeded: bool,
        any_pole_hit: bool,
    }

    let run_one_walker = |walker_id: usize| -> WalkerOutput {
        let mut rng = ChaCha8Rng::seed_from_u64(
            config
                .seed
                .wrapping_add((walker_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );

        let mut e_star = vec![vec![PAULI_I; n]; t_rounds];
        let mut delta_s = vec![vec![0u8; m_full]; t_rounds];
        let mut s_cum = vec![vec![0u8; m_full]; t_rounds];
        let mut synd_weight = vec![0usize; t_rounds];
        let leaked: Vec<SmallVec<[usize; 8]>> = vec![SmallVec::new(); t_rounds];
        let mut scratch = UrsellScratch::default();
        let mut sector_cache: HashMap<Vec<usize>, LeakageSectorBasis> = HashMap::new();

        if walker_id > 0 && !active_pauli_moves.is_empty() {
            let n_seed = walker_id % 3;
            let mut tmp_q: SmallVec<[usize; 16]> = SmallVec::new();
            let mut tmp_c: SmallVec<[usize; 16]> = SmallVec::new();
            for _ in 0..n_seed {
                let t = rng.random_range(0..t_rounds);
                let u = rng.random::<f64>() * lambda0_pauli;
                let idx = birth_cdf
                    .partition_point(|&v| v < u)
                    .min(active_pauli_moves.len() - 1);
                let (mv, _) = active_pauli_moves[idx];
                apply_mcmc_move(
                    code,
                    noise,
                    &mut e_star[t],
                    &mut delta_s[t],
                    &mut synd_weight[t],
                    mv,
                    &mut tmp_q,
                    &mut tmp_c,
                );
            }
            recompute_cum_syndromes(&delta_s, &mut s_cum);
        }

        let decomps: Vec<GaugeDecomposition> = (0..t_rounds)
            .map(|t| code.decompose_witness(&pauli_from_slice(code.n, &e_star[t])))
            .collect();

        let mut leaves = vec![SparseLogicalKraus::identity(code.k); num_leaves];
        if let Some(ti) = t_leaf_idx {
            let init_pre_frame = if is_software {
                pre_t_witness_frame(&decomps, ti, None)
            } else {
                LogicalPauli::IDENTITY
            };
            leaves[ti] = SparseLogicalKraus::logical_t_in_pauli_frame(code.k, 0, init_pre_frame);
        }
        let mut diff_cache = Vec::with_capacity(t_rounds);
        let zero_s = vec![0u8; m_full];
        let mut max_kappa_kp = 0.0f64;
        let mut max_tw_core = 0usize;
        let mut max_core_frac = 0.0f64;
        let mut max_leak_cluster = 0usize;
        let mut max_delta_pade = 0.0f64;
        let mut min_d_ly = f64::INFINITY;
        let mut any_tw_exceeded = false;
        let mut any_pole_hit = false;

        if !leak_enabled {
            for t in 0..t_rounds {
                let s_in = if t == 0 || !is_software {
                    &zero_s
                } else {
                    &s_cum[t - 1]
                };
                if use_bulk_diff {
                    let cache = BulkLocalDiffState::init(
                        code,
                        noise,
                        topo,
                        s_in,
                        &e_star[t],
                        &config.ursell,
                    );
                    diff_cache.push(cache);
                }
                let (cosets, _) = filter_significant_cosets(code, noise, &e_star[t], &all_cosets);
                let (kr, _) = eval_round_sparse_kraus(
                    code,
                    noise,
                    topo,
                    s_in,
                    &e_star[t],
                    &cosets,
                    &config.ursell,
                    &mut scratch,
                );
                leaves[round_to_leaf(t)] = kr;
            }
        }

        let seg_tree = KrausSegmentTree::build(code.k, &leaves);
        let cur_log_prob = if leak_enabled {
            eval_small_n_exact_leak_log_prob(
                code,
                qutrit_noise_base.as_ref().unwrap(),
                topo,
                &mut sector_cache,
                &s_cum,
                &leaked[t_rounds - 1],
                initial_ket,
                &config.ursell,
                &mut scratch,
            )
            .unwrap_or(f64::NEG_INFINITY)
        } else {
            seg_tree.total().log_born_prob_sparse(initial_ket)
        };

        let mut ws = WalkerState {
            e_star,
            delta_s,
            s_cum,
            synd_weight,
            leaked,
            diff_cache,
            decomps,
            seg_tree,
            cur_log_prob,
            scratch,
        };

        let use_da = !is_software || t_leaf_idx.is_some();
        let mut exact_da_log_prob = if !is_software {
            eval_exact_active_ff_log_prob(
                code,
                noise,
                topo,
                &ws.delta_s,
                &ws.e_star,
                &ws.seg_tree,
                initial_ket,
                t_leaf_idx,
                bposd,
                &all_cosets,
                config,
                &mut ws.scratch,
            )
        } else if let Some(ti) = t_leaf_idx {
            eval_software_t_exact_log_prob(code, &ws, ti, initial_ket, bposd)
        } else {
            ws.cur_log_prob
        };

        let total_sweeps = config.burn_sweeps + config.sample_sweeps;
        let num_recorded = config.sample_sweeps.div_ceil(config.thin);
        let mut chain_obs = Vec::with_capacity(num_recorded);
        let mut shot_infids = Vec::with_capacity(num_recorded);
        let mut shot_rho0 = Vec::with_capacity(num_recorded);
        let mut accepted = 0usize;
        let mut proposed = 0usize;
        let mut sum_eps_log2 = 0.0f64;
        let mut eps_count = 0usize;

        let mut death_by_round: Vec<Vec<McmcMove>> = vec![Vec::with_capacity(32); t_rounds];
        let mut delta_z_by_round: Vec<f64> = vec![0.0; t_rounds];
        let mut total_deaths = 0usize;
        let mut z_prop_global = global_lambda0;
        for t in 0..t_rounds {
            let round_leak_rate = if leak_enabled && t >= leak_rounds_start {
                leak_birth_rate
            } else {
                0.0
            };
            let dz = collect_death_moves(
                code,
                noise,
                &ws.delta_s[t],
                &ws.leaked[t],
                &tau2_table,
                &bond_rates,
                round_leak_rate,
                &mut death_by_round[t],
            );
            delta_z_by_round[t] = dz;
            total_deaths += death_by_round[t].len();
            z_prop_global += dz;
        }
        let mut death_moves_new: Vec<McmcMove> = Vec::with_capacity(64);
        let mut changed_qubits: SmallVec<[usize; 16]> = SmallVec::new();
        let mut changed_checks: SmallVec<[usize; 16]> = SmallVec::new();
        let mut old_e_t: Vec<u8> = vec![PAULI_I; n];
        let mut old_ds_t: Vec<u8> = vec![0u8; m_full];

        for sweep in 0..total_sweeps {
            let da_snapshot = if use_da {
                Some((
                    ws.e_star.clone(),
                    ws.delta_s.clone(),
                    ws.s_cum.clone(),
                    ws.synd_weight.clone(),
                    ws.diff_cache.clone(),
                    ws.decomps.clone(),
                    ws.seg_tree.clone(),
                    ws.cur_log_prob,
                ))
            } else {
                None
            };

            let moves_in_sweep = match config.feedforward {
                FeedforwardMode::SoftwareFrame => config.moves_per_sweep,
                FeedforwardMode::ActiveBpOsd { block_size } => block_size.max(1),
            };

            for _ in 0..moves_in_sweep {
                let death_weight = total_deaths as f64;
                let u_pick = rng.random::<f64>() * z_prop_global;
                let (t, mv, w_fwd) = if u_pick < death_weight && total_deaths > 0 {
                    let mut rem = (u_pick.floor() as usize).min(total_deaths - 1);
                    let mut chosen_t = 0usize;
                    let mut chosen_mv = McmcMove::LeakToggle(0);
                    for (rt, dlist) in death_by_round.iter().enumerate() {
                        if rem < dlist.len() {
                            chosen_t = rt;
                            chosen_mv = dlist[rem];
                            break;
                        }
                        rem -= dlist.len();
                    }
                    (chosen_t, chosen_mv, 1.0)
                } else {
                    let mut chosen = None;
                    for _ in 0..128 {
                        let u_pool = rng.random::<f64>() * global_lambda0;
                        let (rt, cand_mv, cand_r) =
                            if u_pool < pauli_global_rate && !active_pauli_moves.is_empty() {
                                let rt = rng.random_range(0..t_rounds);
                                let u = rng.random::<f64>() * lambda0_pauli;
                                let idx = birth_cdf
                                    .partition_point(|&v| v < u)
                                    .min(active_pauli_moves.len() - 1);
                                let (m, r) = active_pauli_moves[idx];
                                (rt, m, r)
                            } else {
                                let rt = rng.random_range(leak_rounds_start..t_rounds);
                                let q = rng.random_range(0..n);
                                (rt, McmcMove::LeakToggle(q), leak_birth_rate)
                            };
                        if !death_by_round[rt].contains(&cand_mv) {
                            chosen = Some((rt, cand_mv, cand_r));
                            break;
                        }
                    }
                    if let Some(c) = chosen {
                        c
                    } else if !active_pauli_moves.is_empty() {
                        let rt = rng.random_range(0..t_rounds);
                        let (m, r) = active_pauli_moves[0];
                        let wf = if death_by_round[rt].contains(&m) {
                            1.0
                        } else {
                            r
                        };
                        (rt, m, wf)
                    } else {
                        let rt = leak_rounds_start;
                        let m = McmcMove::LeakToggle(0);
                        let wf = if death_by_round[rt].contains(&m) {
                            1.0
                        } else {
                            leak_birth_rate
                        };
                        (rt, m, wf)
                    }
                };

                let round_leak_rate = if leak_enabled && t >= leak_rounds_start {
                    leak_birth_rate
                } else {
                    0.0
                };

                if let McmcMove::LeakToggle(q_toggle) = mv {
                    let old_leaked_t = ws.leaked[t].clone();
                    let was_leaked = match ws.leaked[t].binary_search(&q_toggle) {
                        Ok(pos) => {
                            ws.leaked[t].remove(pos);
                            true
                        }
                        Err(pos) => {
                            ws.leaked[t].insert(pos, q_toggle);
                            false
                        }
                    };
                    let delta_z_new = collect_death_moves(
                        code,
                        noise,
                        &ws.delta_s[t],
                        &ws.leaked[t],
                        &tau2_table,
                        &bond_rates,
                        round_leak_rate,
                        &mut death_moves_new,
                    );
                    let z_prop_new = (z_prop_global - delta_z_by_round[t] + delta_z_new).max(1e-30);
                    let w_rev = if was_leaked { leak_birth_rate } else { 1.0 };

                    let new_log_prob = eval_small_n_exact_leak_log_prob(
                        code,
                        qutrit_noise_base.as_ref().unwrap(),
                        topo,
                        &mut sector_cache,
                        &ws.s_cum,
                        &ws.leaked[t_rounds - 1],
                        initial_ket,
                        &config.ursell,
                        &mut ws.scratch,
                    )
                    .unwrap_or(f64::NEG_INFINITY);

                    let log_hastings = (w_rev / z_prop_new).ln() - (w_fwd / z_prop_global).ln();
                    let log_acc = (new_log_prob - ws.cur_log_prob) + log_hastings;
                    let accept = mh_accept(ws.cur_log_prob, new_log_prob, log_acc, &mut rng);

                    if sweep >= config.burn_sweeps {
                        proposed += 1;
                    }
                    if accept {
                        if sweep >= config.burn_sweeps {
                            accepted += 1;
                        }
                        ws.cur_log_prob = new_log_prob;
                        total_deaths =
                            total_deaths - death_by_round[t].len() + death_moves_new.len();
                        std::mem::swap(&mut death_by_round[t], &mut death_moves_new);
                        delta_z_by_round[t] = delta_z_new;
                        z_prop_global = z_prop_new;
                    } else {
                        ws.leaked[t] = old_leaked_t;
                    }
                    continue;
                }

                let old_synd_w = ws.synd_weight[t];
                old_e_t.copy_from_slice(&ws.e_star[t]);
                old_ds_t.copy_from_slice(&ws.delta_s[t]);

                changed_qubits.clear();
                changed_checks.clear();
                apply_mcmc_move(
                    code,
                    noise,
                    &mut ws.e_star[t],
                    &mut ws.delta_s[t],
                    &mut ws.synd_weight[t],
                    mv,
                    &mut changed_qubits,
                    &mut changed_checks,
                );
                let base_q_len = changed_qubits.len();
                for qi in 0..base_q_len {
                    let q_hit = changed_qubits[qi];
                    greedy_1hop_witness_reduce(code, &mut ws.e_star[t], q_hit, &mut changed_qubits);
                }

                let delta_z_new = collect_death_moves(
                    code,
                    noise,
                    &ws.delta_s[t],
                    &ws.leaked[t],
                    &tau2_table,
                    &bond_rates,
                    round_leak_rate,
                    &mut death_moves_new,
                );
                let z_prop_new = (z_prop_global - delta_z_by_round[t] + delta_z_new).max(1e-30);
                let w_rev = if death_moves_new.contains(&mv) {
                    1.0
                } else {
                    mcmc_move_rate(mv, &tau2_table, &bond_rates, round_leak_rate)
                };

                let affected_rounds_end = if is_software { t_rounds } else { t + 1 };
                if is_software {
                    for tau_r in t..t_rounds {
                        for &a in &changed_checks {
                            ws.s_cum[tau_r][a] ^= 1;
                        }
                    }
                }

                let mut old_leaves_saved: SmallVec<[(usize, SparseLogicalKraus); 16]> =
                    SmallVec::new();
                let mut diff_proposals: SmallVec<[(usize, LocalDiffProposal); 16]> =
                    SmallVec::new();
                let mut fallback_rounds: SmallVec<[usize; 16]> = SmallVec::new();
                let new_decomp_t = code.decompose_witness(&pauli_from_slice(code.n, &ws.e_star[t]));

                let new_log_prob = if leak_enabled {
                    eval_small_n_exact_leak_log_prob(
                        code,
                        qutrit_noise_base.as_ref().unwrap(),
                        topo,
                        &mut sector_cache,
                        &ws.s_cum,
                        &ws.leaked[t_rounds - 1],
                        initial_ket,
                        &config.ursell,
                        &mut ws.scratch,
                    )
                    .unwrap_or(f64::NEG_INFINITY)
                } else {
                    if is_software
                        && let Some(ti) = t_leaf_idx
                        && t < ti
                    {
                        old_leaves_saved.push((ti, ws.seg_tree.leaf(ti).clone()));
                        let pre_frame =
                            pre_t_witness_frame(&ws.decomps, ti, Some((t, &new_decomp_t)));
                        ws.seg_tree.update(
                            ti,
                            SparseLogicalKraus::logical_t_in_pauli_frame(code.k, 0, pre_frame),
                        );
                    }

                    for tau_r in t..affected_rounds_end {
                        let s_in = if tau_r == 0 || !is_software {
                            &zero_s
                        } else {
                            &ws.s_cum[tau_r - 1]
                        };
                        let l_idx = round_to_leaf(tau_r);
                        old_leaves_saved.push((l_idx, ws.seg_tree.leaf(l_idx).clone()));

                        let decomp = if tau_r == t {
                            &new_decomp_t
                        } else {
                            &ws.decomps[tau_r]
                        };
                        let e_wt = ws.e_star[tau_r].iter().filter(|&&p| p != PAULI_I).count();
                        let q_changes: &[usize] = if tau_r == t { &changed_qubits } else { &[] };
                        let c_changes: &[usize] = if tau_r > t { &changed_checks } else { &[] };
                        let allow_fast_diff = use_bulk_diff && e_wt < inner_coset_boundary;

                        if allow_fast_diff
                            && let Some(prop) = ws.diff_cache[tau_r].propose_local_diff(
                                code,
                                noise,
                                topo,
                                s_in,
                                &ws.e_star[tau_r],
                                q_changes,
                                c_changes,
                                &config.ursell,
                            )
                        {
                            let kp_fast = prop.new_max_w * (topo.max_incompat_deg as f64) * 60.0;
                            let pade = eval_dlog_pade(
                                &prop.new_coeffs,
                                kp_fast,
                                config.ursell.force_pade,
                                &mut ws.scratch.pade_scratch,
                            );
                            let amp = prop.new_w0_prod.mul_exp(pade.value);
                            let mut sin_dot = 0u8;
                            for (pos, &bit) in decomp.alpha_indep.iter().enumerate() {
                                if bit != 0 {
                                    sin_dot ^= s_in[code.indep_indices[pos]] & 1;
                                }
                            }
                            let ph = (decomp.omega_phase + if sin_dot != 0 { 2 } else { 0 }) & 3;
                            let amp_ph = amp.mul_complex(I_POW[ph as usize]);
                            let kr = SparseLogicalKraus::from_scaled_terms(
                                code.k,
                                &[(decomp.logical, amp_ph)],
                            );
                            ws.seg_tree.update(l_idx, kr);
                            diff_proposals.push((tau_r, prop));
                        } else {
                            fallback_rounds.push(tau_r);
                            let cosets = if allow_fast_diff {
                                vec![LogicalPauli::IDENTITY]
                            } else {
                                filter_significant_cosets(
                                    code,
                                    noise,
                                    &ws.e_star[tau_r],
                                    &all_cosets,
                                )
                                .0
                            };
                            let (kr, _) = eval_round_sparse_kraus(
                                code,
                                noise,
                                topo,
                                s_in,
                                &ws.e_star[tau_r],
                                &cosets,
                                &config.ursell,
                                &mut ws.scratch,
                            );
                            ws.seg_tree.update(l_idx, kr);
                        }
                    }

                    ws.seg_tree.total().log_born_prob_sparse(initial_ket)
                };

                let log_hastings = (w_rev / z_prop_new).ln() - (w_fwd / z_prop_global).ln();
                let log_acc = (new_log_prob - ws.cur_log_prob) + log_hastings;
                let accept = mh_accept(ws.cur_log_prob, new_log_prob, log_acc, &mut rng);

                if sweep >= config.burn_sweeps {
                    proposed += 1;
                }
                if accept {
                    if sweep >= config.burn_sweeps {
                        accepted += 1;
                    }
                    ws.cur_log_prob = new_log_prob;
                    ws.decomps[t] = new_decomp_t;
                    total_deaths = total_deaths - death_by_round[t].len() + death_moves_new.len();
                    std::mem::swap(&mut death_by_round[t], &mut death_moves_new);
                    delta_z_by_round[t] = delta_z_new;
                    z_prop_global = z_prop_new;
                    for (tau_r, prop) in &diff_proposals {
                        let s_in = if *tau_r == 0 || !is_software {
                            &zero_s
                        } else {
                            &ws.s_cum[*tau_r - 1]
                        };
                        ws.diff_cache[*tau_r].commit_diff(prop, s_in, &ws.e_star[*tau_r]);
                    }
                    if use_bulk_diff {
                        for &tau_r in &fallback_rounds {
                            let s_in = if tau_r == 0 || !is_software {
                                &zero_s
                            } else {
                                &ws.s_cum[tau_r - 1]
                            };
                            ws.diff_cache[tau_r].rebuild(
                                code,
                                noise,
                                topo,
                                s_in,
                                &ws.e_star[tau_r],
                                &config.ursell,
                            );
                        }
                    }
                } else {
                    ws.e_star[t].copy_from_slice(&old_e_t);
                    ws.delta_s[t].copy_from_slice(&old_ds_t);
                    ws.synd_weight[t] = old_synd_w;
                    if is_software {
                        for tau_r in t..t_rounds {
                            for &a in &changed_checks {
                                ws.s_cum[tau_r][a] ^= 1;
                            }
                        }
                    }
                    for (l_idx, old_leaf) in old_leaves_saved {
                        ws.seg_tree.update(l_idx, old_leaf);
                    }
                }
            }

            if let Some((snap_e, snap_ds, snap_sc, snap_sw, snap_dc, snap_dec, snap_st, snap_lp)) =
                da_snapshot
            {
                let cand_exact_lp = if !is_software {
                    eval_exact_active_ff_log_prob(
                        code,
                        noise,
                        topo,
                        &ws.delta_s,
                        &ws.e_star,
                        &ws.seg_tree,
                        initial_ket,
                        t_leaf_idx,
                        bposd,
                        &all_cosets,
                        config,
                        &mut ws.scratch,
                    )
                } else {
                    let ti = t_leaf_idx.unwrap();
                    eval_software_t_exact_log_prob(code, &ws, ti, initial_ket, bposd)
                };
                let log_da = (cand_exact_lp - ws.cur_log_prob) - (exact_da_log_prob - snap_lp);
                let da_accept = mh_accept(exact_da_log_prob, cand_exact_lp, log_da, &mut rng);
                if da_accept {
                    exact_da_log_prob = cand_exact_lp;
                } else {
                    ws.e_star = snap_e;
                    ws.delta_s = snap_ds;
                    ws.s_cum = snap_sc;
                    ws.synd_weight = snap_sw;
                    ws.diff_cache = snap_dc;
                    ws.decomps = snap_dec;
                    ws.seg_tree = snap_st;
                    ws.cur_log_prob = snap_lp;
                    total_deaths = 0;
                    z_prop_global = global_lambda0;
                    for rt in 0..t_rounds {
                        let dz = collect_death_moves(
                            code,
                            noise,
                            &ws.delta_s[rt],
                            &ws.leaked[rt],
                            &tau2_table,
                            &bond_rates,
                            0.0,
                            &mut death_by_round[rt],
                        );
                        delta_z_by_round[rt] = dz;
                        total_deaths += death_by_round[rt].len();
                        z_prop_global += dz;
                    }
                }
            }

            if sweep >= config.burn_sweeps
                && (sweep - config.burn_sweeps).is_multiple_of(config.thin)
            {
                if leak_enabled {
                    for lam_t in &ws.leaked {
                        if !lam_t.is_empty() {
                            let cl_sz = compute_max_leak_cluster(code, lam_t);
                            if cl_sz > max_leak_cluster {
                                max_leak_cluster = cl_sz;
                            }
                        }
                    }
                    let final_s = &ws.s_cum[t_rounds - 1];
                    let corr_l = decode_frame_logical(code, final_s, bposd);
                    let mut shot_cfg = config.ursell;
                    shot_cfg.force_pade = true;
                    let mat = eval_multi_round_leakage_kraus_cached(
                        code,
                        qutrit_noise_base.as_ref().unwrap(),
                        topo,
                        &mut sector_cache,
                        &ws.s_cum,
                        &ws.leaked[t_rounds - 1],
                        1,
                        &shot_cfg,
                        &mut ws.scratch,
                    )
                    .unwrap();
                    max_kappa_kp = max_kappa_kp.max(mat.max_kappa_kp);
                    max_tw_core = max_tw_core.max(mat.max_tw_core);
                    max_delta_pade = max_delta_pade.max(mat.max_delta_pade);
                    let (infidelity, rho0) = eval_leakage_matrix_shot_obs(
                        code.k,
                        &mat,
                        initial_ket,
                        &target_ket,
                        corr_l,
                    );
                    let total_synd_w: usize = ws.synd_weight.iter().sum();
                    let total_leak_w: usize = ws.leaked.iter().map(|v| v.len()).sum();
                    chain_obs.push((total_synd_w + total_leak_w) as f64);
                    shot_infids.push(infidelity);
                    shot_rho0.push(rho0);
                    continue;
                }

                let mut shot_cfg = config.ursell;
                shot_cfg.force_pade = true;
                let mut total_k = SparseLogicalKraus::identity(code.k);
                let mut cur_noise = noise.clone();
                let mut cur_c_paulis = vec![PAULI_I; n];
                let mut is_base_noise = true;

                for t in 0..t_rounds {
                    let s_in = if t == 0 || !is_software {
                        &zero_s
                    } else {
                        &ws.s_cum[t - 1]
                    };
                    let round_noise: &CoherentRoundNoise =
                        if is_base_noise { noise } else { &cur_noise };
                    let (active_cosets, tail_err) =
                        filter_significant_cosets(code, round_noise, &ws.e_star[t], &all_cosets);
                    let (kr, st) = if is_base_noise && use_bulk_diff && ws.diff_cache[t].valid {
                        let kp_id = ws.diff_cache[t].kappa_kp(topo);
                        let pade = eval_dlog_pade(
                            &ws.diff_cache[t].coeffs,
                            kp_id,
                            true,
                            &mut ws.scratch.pade_scratch,
                        );
                        let amp = ws.diff_cache[t].log_w0_prod.mul_exp(pade.value);
                        let decomp = &ws.decomps[t];
                        let mut sin_dot = 0u8;
                        for (pos, &bit) in decomp.alpha_indep.iter().enumerate() {
                            if bit != 0 {
                                sin_dot ^= s_in[code.indep_indices[pos]] & 1;
                            }
                        }
                        let ph = (decomp.omega_phase + if sin_dot != 0 { 2 } else { 0 }) & 3;
                        let amp_id = amp.mul_complex(I_POW[ph as usize]);
                        let mut st = RoundEvalStats {
                            leading_amp: amp_id,
                            kappa_kp: kp_id,
                            tw_core: 0,
                            active_core_frac: 0.0,
                            treewidth_exceeded: false,
                            delta_pade: pade.delta_pade,
                            d_ly: pade.d_ly,
                            pole_on_contour: pade.pole_on_contour,
                        };
                        let sec_cosets: SmallVec<[LogicalPauli; 32]> = active_cosets
                            .iter()
                            .copied()
                            .filter(|&lp| lp != LogicalPauli::IDENTITY)
                            .collect();
                        if sec_cosets.is_empty() {
                            (
                                SparseLogicalKraus::from_scaled_terms(
                                    code.k,
                                    &[(decomp.logical, amp_id)],
                                ),
                                st,
                            )
                        } else {
                            let mut sec_cfg = shot_cfg;
                            sec_cfg.force_pade = false;
                            let (kr_sec, st_sec) = eval_round_sparse_kraus(
                                code,
                                round_noise,
                                topo,
                                s_in,
                                &ws.e_star[t],
                                &sec_cosets,
                                &sec_cfg,
                                &mut ws.scratch,
                            );
                            let mut merged: SmallVec<[(LogicalPauli, ScaledComplex); 64]> =
                                SmallVec::new();
                            merged.push((decomp.logical, amp_id));
                            for &(lp, c) in &kr_sec.terms {
                                let sc = ScaledComplex::from_complex(c)
                                    .mul_exp(Complex64::new(kr_sec.log_scale, 0.0));
                                if sc.log_scale >= amp_id.log_scale - 9.21 {
                                    st.kappa_kp = st.kappa_kp.max(st_sec.kappa_kp);
                                    st.delta_pade = st.delta_pade.max(st_sec.delta_pade);
                                    st.d_ly = st.d_ly.min(st_sec.d_ly);
                                    st.pole_on_contour |= st_sec.pole_on_contour;
                                    st.tw_core = st.tw_core.max(st_sec.tw_core);
                                    st.active_core_frac =
                                        st.active_core_frac.max(st_sec.active_core_frac);
                                    st.treewidth_exceeded |= st_sec.treewidth_exceeded;
                                }
                                merged.push((lp, sc));
                            }
                            (SparseLogicalKraus::from_scaled_terms(code.k, &merged), st)
                        }
                    } else {
                        eval_round_sparse_kraus(
                            code,
                            round_noise,
                            topo,
                            s_in,
                            &ws.e_star[t],
                            &active_cosets,
                            &shot_cfg,
                            &mut ws.scratch,
                        )
                    };
                    max_kappa_kp = max_kappa_kp.max(st.kappa_kp);
                    max_tw_core = max_tw_core.max(st.tw_core);
                    max_core_frac = max_core_frac.max(st.active_core_frac);
                    max_delta_pade = max_delta_pade.max(st.delta_pade);
                    min_d_ly = min_d_ly.min(st.d_ly);
                    any_tw_exceeded |= st.treewidth_exceeded;
                    any_pole_hit |= st.pole_on_contour;

                    if tail_err.is_finite() {
                        sum_eps_log2 += tail_err;
                        eps_count += 1;
                    }

                    total_k = kr.mul(&total_k);

                    if !is_software {
                        if ws.delta_s[t].iter().any(|&b| b != 0)
                            && let Some(dec) = bposd
                            && let Ok(c_ff) = dec.decode_syndrome(&ws.delta_s[t])
                        {
                            let d_s = code.canonical_destabilizer(&ws.delta_s[t]);
                            let prod = c_ff.mul(&d_s).without_phase();
                            let res_l = code.normalizer_logical_class(&prod);
                            total_k =
                                SparseLogicalKraus::logical_pauli(code.k, res_l).mul(&total_k);
                            if t + 1 < t_rounds {
                                cur_c_paulis.fill(PAULI_I);
                                for (q, p) in c_ff.support() {
                                    cur_c_paulis[q] = p;
                                }
                                cur_noise = noise.conjugated_by_pauli(&cur_c_paulis);
                                is_base_noise = false;
                            }
                        } else if t + 1 < t_rounds {
                            cur_c_paulis.fill(PAULI_I);
                            is_base_noise = true;
                        }
                    }

                    if t_leaf_idx == Some(t + 1) {
                        let pre_frame = if is_software {
                            decode_frame_logical(code, &ws.s_cum[t], bposd)
                        } else {
                            LogicalPauli::IDENTITY
                        };
                        total_k =
                            SparseLogicalKraus::logical_t_in_pauli_frame(code.k, 0, pre_frame)
                                .mul(&total_k);
                    }
                }

                if is_software {
                    let final_s = &ws.s_cum[t_rounds - 1];
                    let corr_l = decode_frame_logical(code, final_s, bposd);
                    total_k = SparseLogicalKraus::logical_pauli(code.k, corr_l).mul(&total_k);
                }

                let (psi_out, _) = total_k.apply_to_sparse_ket(initial_ket);
                let rho0 = reduced_density_qubit0(&psi_out);
                let mut overlap = ZERO;
                for &(idx, amp) in &target_ket {
                    if let Some(&(_, out_a)) = psi_out.iter().find(|(i, _)| *i == idx) {
                        overlap += amp.conj() * out_a;
                    }
                }
                let fidelity = overlap.norm_sqr().clamp(0.0, 1.0);
                let infidelity = (1.0 - fidelity).max(0.0);

                let total_synd_w: usize = ws.synd_weight.iter().sum();
                chain_obs.push(total_synd_w as f64);
                shot_infids.push(infidelity);
                shot_rho0.push(rho0);
            }
        }

        WalkerOutput {
            chain_obs,
            shot_infids,
            shot_rho0,
            accepted,
            proposed,
            max_kappa_kp,
            max_tw_core,
            max_core_frac,
            max_leak_cluster,
            max_delta_pade,
            min_d_ly,
            sum_eps_log2,
            eps_count,
            any_tw_exceeded,
            any_pole_hit,
        }
    };

    #[cfg(feature = "parallel")]
    let walker_outputs: Vec<WalkerOutput> = (0..config.num_walkers)
        .into_par_iter()
        .map(run_one_walker)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let walker_outputs: Vec<WalkerOutput> = (0..config.num_walkers).map(run_one_walker).collect();

    let wall_ms = t_start.elapsed().as_secs_f64() * 1e3;
    let total_sweeps = config.num_walkers * (config.burn_sweeps + config.sample_sweeps);
    let ms_per_walker_sweep = wall_ms / (total_sweeps.max(1) as f64);

    let mut all_infids = Vec::new();
    let mut chains: Vec<&[f64]> = Vec::with_capacity(walker_outputs.len());
    let mut mean_rho0 = [[ZERO; 2]; 2];
    let mut total_acc = 0usize;
    let mut total_prop = 0usize;
    let mut kappa_kp = 0.0f64;
    let mut tw_core_peak = 0usize;
    let mut active_core_frac = 0.0f64;
    let mut max_leak_cluster = 0usize;
    let mut delta_pade = 0.0f64;
    let mut d_ly = f64::INFINITY;
    let mut total_eps_sum = 0.0f64;
    let mut total_eps_cnt = 0usize;
    let mut any_tw_exceeded = false;
    let mut any_pole_hit = false;

    for wo in &walker_outputs {
        chains.push(&wo.chain_obs);
        all_infids.extend_from_slice(&wo.shot_infids);
        for r in &wo.shot_rho0 {
            for i in 0..2 {
                for j in 0..2 {
                    mean_rho0[i][j] += r[i][j];
                }
            }
        }
        total_acc += wo.accepted;
        total_prop += wo.proposed;
        kappa_kp = kappa_kp.max(wo.max_kappa_kp);
        tw_core_peak = tw_core_peak.max(wo.max_tw_core);
        active_core_frac = active_core_frac.max(wo.max_core_frac);
        max_leak_cluster = max_leak_cluster.max(wo.max_leak_cluster);
        delta_pade = delta_pade.max(wo.max_delta_pade);
        d_ly = d_ly.min(wo.min_d_ly);
        total_eps_sum += wo.sum_eps_log2;
        total_eps_cnt += wo.eps_count;
        any_tw_exceeded |= wo.any_tw_exceeded;
        any_pole_hit |= wo.any_pole_hit;
    }
    let eps_log2_rel = if total_eps_cnt > 0 {
        total_eps_sum / (total_eps_cnt as f64)
    } else {
        0.0
    };

    let num_shots = all_infids.len().max(1);
    for row in &mut mean_rho0 {
        for z in row {
            *z /= num_shots as f64;
        }
    }

    let mean_infid = all_infids.iter().sum::<f64>() / (num_shots as f64);
    let var_infid = if num_shots > 1 {
        all_infids
            .iter()
            .map(|&x| (x - mean_infid).powi(2))
            .sum::<f64>()
            / ((num_shots - 1) as f64)
    } else {
        0.0
    };

    let accept_rate = if total_prop > 0 {
        total_acc as f64 / total_prop as f64
    } else {
        1.0
    };
    let tau_int = compute_sokal_tau_int(&chains);
    let kish_ess = (num_shots as f64) / tau_int.max(1.0);
    let standard_error = (var_infid / kish_ess.max(1.0)).sqrt();
    let gelman_rubin_rhat = compute_gelman_rubin_rhat(&chains);
    let delta_pos = compute_rho2_positivity_defect(&mean_rho0);
    let mean_logical_obs = (mean_rho0[0][0] - mean_rho0[1][1]).re;

    let mut breakdown_reasons = Vec::new();
    if !kappa_kp.is_finite()
        || (kappa_kp >= 1.0 && (delta_pade > 0.05 || d_ly < 0.15 || !delta_pade.is_finite()))
    {
        breakdown_reasons.push(format!(
            "Kotecky-Preiss + resurgence failure kappa_KP={kappa_kp:.3}, Delta_Pade={delta_pade:.3e}"
        ));
    }
    if any_tw_exceeded || tw_core_peak >= config.ursell.tw_max {
        breakdown_reasons.push(format!(
            "core treewidth tw_core={tw_core_peak} reached cap tw_max={}",
            config.ursell.tw_max
        ));
    }
    if max_leak_cluster > config.max_leak_cluster_cap || max_leak_cluster >= code.d {
        breakdown_reasons.push(format!(
            "leakage cluster percolation max_leak_cluster={max_leak_cluster} > cap {}",
            config.max_leak_cluster_cap
        ));
    }
    if delta_pade > 0.05 || !delta_pade.is_finite() {
        breakdown_reasons.push(format!(
            "Dlog-Pade family spread Delta_Pade={delta_pade:.3e} > 0.05"
        ));
    }
    if any_pole_hit || d_ly < 0.15 {
        breakdown_reasons.push(format!("Lee-Yang pole proximity d_LY={d_ly:.3e} < 0.15"));
    }
    if eps_log2_rel > 1e-2 {
        breakdown_reasons.push(format!(
            "logical coset tail eps_log2_rel={eps_log2_rel:.3e} > 1e-2"
        ));
    }
    let certified_breakdown = !breakdown_reasons.is_empty();

    let diagnostics = DlogHpkDiagnostics {
        kappa_kp,
        tw_core_peak,
        active_core_frac,
        max_leak_cluster,
        delta_pade,
        d_ly,
        eps_log2_rel,
        delta_pos,
        accept_rate,
        tau_int,
        kish_ess,
        gelman_rubin_rhat,
        certified_breakdown,
        breakdown_reasons,
    };

    Ok(BornMcmcReport {
        num_shots,
        total_sweeps,
        wall_ms,
        ms_per_walker_sweep,
        logical_error_rate: mean_infid,
        standard_error,
        mean_logical_obs,
        mean_rho_q0: mean_rho0,
        diagnostics,
    })
}
