//! Deterministic streaming defect calculus and Dual Guided Martingale Compression (DGMC).

use std::time::Instant;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::forward::{CircuitLayer, ForwardCursor, ForwardGuide, build_forward_guide};
use super::{
    ADAPTIVE_PILOT_TRAJECTORIES, DifferentialResult, MAX_SPECTRAL_CLIQUES, PrimalDualMode,
    PrimalDualOptions, PrimalDualResult,
};
use crate::engines::unified_pauli::pauli_path::PathOp;
use crate::engines::unified_pauli::spp::Welford;
use crate::engines::unified_pauli::sum::{SpdKey, WeightedPauliSum, cmp_term_magnitude, mix64};
use crate::engines::unified_pauli::{
    PauliTerm, check_spd_term_ceiling, pauli_vec_hermitian_from_terms,
};
use crate::error::Result;

#[derive(Clone, Copy)]
enum SamplingStrategy {
    Systematic,
    HashBernoulli,
}

fn paulis_anticommute<K: SpdKey>(a: &K, b: &K) -> bool {
    let mut parity = 0u32;
    for ((&ax, &az), (&bx, &bz)) in a.x().iter().zip(a.z()).zip(b.x().iter().zip(b.z())) {
        parity ^= ((ax & bz) ^ (az & bx)).count_ones();
    }
    (parity & 1) == 1
}

/// Sound upper bound on the spectral norm `||sum_k c_k P_k||_inf` via greedy
/// anticommuting Clifford clique grouping.
///
/// For any set `C` of mutually anticommuting Hermitian Pauli strings,
/// `(sum_{P in C} c_P P)^2 = (sum_{P in C} c_P^2) I`, so `||sum_{P in C} c_P P||_inf`
/// equals the exact Euclidean norm `||c_C||_2`. Summing across cliques yields a strict
/// improvement over the Pauli L1 norm `sum |c_k|`.
pub(super) fn anticommuting_clique_spectral_bound<K: SpdKey>(terms: &[(K, f64)]) -> (f64, f64) {
    if terms.is_empty() {
        return (0.0, 0.0);
    }
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_unstable_by(|&i, &j| cmp_term_magnitude(&terms[j], &terms[i]));

    let mut cliques: Vec<(Vec<usize>, f64)> = Vec::new();
    let mut l1_total = 0.0;
    let mut l1_spill = 0.0;

    for idx in order {
        let (ref key, coeff) = terms[idx];
        let abs_c = coeff.abs();
        if abs_c == 0.0 {
            continue;
        }
        l1_total += abs_c;

        let mut placed = false;
        for (members, sq_sum) in &mut cliques {
            if members
                .iter()
                .all(|&m| paulis_anticommute(key, &terms[m].0))
            {
                members.push(idx);
                *sq_sum += coeff * coeff;
                placed = true;
                break;
            }
        }
        if !placed {
            if cliques.len() < MAX_SPECTRAL_CLIQUES {
                cliques.push((vec![idx], coeff * coeff));
            } else {
                l1_spill += abs_c;
            }
        }
    }

    let clique_bound = cliques.iter().map(|(_, sq)| sq.sqrt()).sum::<f64>() + l1_spill;
    (clique_bound.min(l1_total), l1_total)
}

#[inline]
fn support_mask<K: SpdKey>(sum: &WeightedPauliSum<K>, num_words: usize) -> Vec<u64> {
    let mut mask = vec![0u64; num_words];
    for (key, _) in &sum.terms {
        for ((m, &xw), &zw) in mask.iter_mut().zip(key.x()).zip(key.z()) {
            *m |= xw | zw;
        }
    }
    mask
}

#[inline(always)]
fn mask_touches_any(mask: &[u64], targets: &[usize]) -> bool {
    targets.iter().any(|&q| (mask[q >> 6] >> (q & 63)) & 1 != 0)
}

#[inline(always)]
fn apply_layer_backward<K: SpdKey>(
    sum: &mut WeightedPauliSum<K>,
    layer: &CircuitLayer,
    support: &mut [u64],
    peak_terms: &mut usize,
) -> Result<()> {
    let mut touched_multi = false;
    for step in layer.steps.iter().rev() {
        for op in step.backward_ops.iter().rev() {
            match op {
                PathOp::Gate(gate, targets) => {
                    if !mask_touches_any(support, targets) {
                        continue;
                    }
                    sum.apply_backward(gate, targets);
                    if targets.len() > 1 {
                        for &q in targets {
                            support[q >> 6] |= 1u64 << (q & 63);
                        }
                        touched_multi = true;
                    }
                }
                PathOp::Channel(action, qubits) => {
                    if !mask_touches_any(support, qubits) {
                        continue;
                    }
                    sum.apply_backward_channel(action, qubits);
                    if qubits.len() > 1 {
                        for &q in qubits {
                            support[q >> 6] |= 1u64 << (q & 63);
                        }
                        touched_multi = true;
                    }
                }
            }
            *peak_terms = (*peak_terms).max(sum.terms.len());
            check_spd_term_ceiling(sum.terms.len(), "primal_dual")?;
        }
    }
    if touched_multi {
        support.fill(0);
        for (key, _) in &sum.terms {
            for ((m, &xw), &zw) in support.iter_mut().zip(key.x()).zip(key.z()) {
                *m |= xw | zw;
            }
        }
    }
    Ok(())
}

struct DeterministicPassOutput {
    deterministic_value: f64,
    standalone_backward_value: f64,
    defect_correction: f64,
    certified_error_bound: Option<f64>,
    naive_l1_error_bound: Option<f64>,
    peak_backward_terms: usize,
    backward_secs: f64,
    contraction_secs: f64,
}

fn run_deterministic_backward<K: SpdKey>(
    num_qubits: usize,
    layers: &[CircuitLayer],
    obs_key: &K,
    guide: &ForwardGuide,
    max_terms: usize,
) -> Result<DeterministicPassOutput> {
    let total_start = Instant::now();
    let num_words = num_qubits.div_ceil(64).max(1);
    let mut sum = WeightedPauliSum::<K>::new();
    sum.insert(obs_key.clone(), 1.0);
    let mut support = support_mask(&sum, num_words);

    let t_floor = guide.exact_prefix_layer;
    let mut defect_correction = 0.0;
    let mut certified_bound = 0.0;
    let mut naive_l1_bound = 0.0;
    let mut peak_terms = 1usize;
    let mut contraction_secs = 0.0;

    for layer_idx in (t_floor..layers.len()).rev() {
        apply_layer_backward(&mut sum, &layers[layer_idx], &mut support, &mut peak_terms)?;

        if layer_idx > t_floor
            && let Some(snap) = &guide.snapshots[layer_idx]
            && sum.terms.len() > max_terms
        {
            sum.terms
                .select_nth_unstable_by(max_terms, |a, b| cmp_term_magnitude(b, a));
            let tail: Vec<(K, f64)> = sum.terms.drain(max_terms..).collect();
            // Delta_t = E_hat_t - v_t = -tail, so -<Delta_t, rho_tilde_t> = +<tail, rho_tilde_t>.
            let t_c = Instant::now();
            defect_correction += snap.contract_pauli_terms(&tail, num_qubits);
            contraction_secs += t_c.elapsed().as_secs_f64();

            if let Some(td_bound) = snap.trace_distance_bound() {
                let (clique_norm, l1_norm) = anticommuting_clique_spectral_bound(&tail);
                certified_bound += clique_norm * td_bound;
                naive_l1_bound += l1_norm * td_bound;
            }
            support = support_mask(&sum, num_words);
        }
    }

    let standalone_backward_value = if t_floor > 0 {
        let t_c = Instant::now();
        let val = guide.snapshots[t_floor]
            .as_ref()
            .expect("exact prefix snapshot populated")
            .contract_pauli_terms(&sum.terms, num_qubits);
        contraction_secs += t_c.elapsed().as_secs_f64();
        val
    } else {
        sum.diagonal_expectation()
    };
    let deterministic_value = standalone_backward_value + defect_correction;
    let total_secs = total_start.elapsed().as_secs_f64();

    Ok(DeterministicPassOutput {
        deterministic_value,
        standalone_backward_value,
        defect_correction,
        certified_error_bound: guide.is_pure_mps.then_some(certified_bound),
        naive_l1_error_bound: guide.is_pure_mps.then_some(naive_l1_bound),
        peak_backward_terms: peak_terms,
        backward_secs: (total_secs - contraction_secs).max(0.0),
        contraction_secs,
    })
}

/// Map a 64-bit hash to a uniform `f64` in `[0, 1)` using the top 53 bits.
#[inline(always)]
fn u64_to_unit_f64(bits: u64) -> f64 {
    ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Unbiasedly compress `terms` by keeping the top `core_budget` terms deterministically
/// and sampling `sample_slots` from the remaining tail via water filling importance
/// probabilities `p_i = min(1, alpha * |c_i|)`.
///
/// Returns `(defect_terms, eta_t)` where `defect_terms = E_hat - v` has exact zero mean
/// and `eta_t = ||defect||_2^2 / ||v||_2^2`.
fn compress_tail_unbiased<K: SpdKey>(
    terms: &mut Vec<(K, f64)>,
    core_budget: usize,
    sample_slots: usize,
    strategy: SamplingStrategy,
    rng: &mut ChaCha8Rng,
    layer_hash_seed: u64,
) -> (Vec<(K, f64)>, f64) {
    terms.retain(|(_, c)| *c != 0.0);
    let total_budget = core_budget.saturating_add(sample_slots);
    if terms.len() <= total_budget {
        return (Vec::new(), 0.0);
    }

    let pre_l2_sq: f64 = terms.iter().map(|(_, c)| c * c).sum();

    if core_budget > 0 && core_budget < terms.len() {
        terms.select_nth_unstable_by(core_budget, |a, b| cmp_term_magnitude(b, a));
    }
    let mut tail: Vec<(K, f64)> = terms.drain(core_budget..).collect();
    tail.sort_unstable_by(|a, b| cmp_term_magnitude(b, a));

    let mut rem_slots = sample_slots;
    let mut rem_l1: f64 = tail.iter().map(|(_, c)| c.abs()).sum();
    let mut start = 0usize;

    // Water-filling promotion: any tail term whose importance weight reaches 1 is kept
    // deterministically with zero defect. Never consume the last sampling slot while
    // additional nonzero tail terms remain (preserving strict unbiasedness).
    while rem_slots > 0 && start < tail.len() && rem_l1 > 0.0 {
        if rem_slots == 1 && start + 1 < tail.len() {
            break;
        }
        let abs_c = tail[start].1.abs();
        if abs_c * (rem_slots as f64) >= rem_l1 {
            rem_slots -= 1;
            start += 1;
            rem_l1 = tail[start..].iter().map(|(_, c)| c.abs()).sum();
        } else {
            break;
        }
    }

    for (key, coeff) in tail.drain(..start) {
        terms.push((key, coeff));
    }
    rem_l1 = tail.iter().map(|(_, c)| c.abs()).sum();

    if rem_slots == 0 || rem_l1 == 0.0 || tail.is_empty() {
        let defect_l2_sq: f64 = tail.iter().map(|(_, c)| c * c).sum();
        let defects: Vec<(K, f64)> = tail.into_iter().map(|(k, c)| (k, -c)).collect();
        let eta = if pre_l2_sq > 0.0 {
            defect_l2_sq / pre_l2_sq
        } else {
            0.0
        };
        return (defects, eta);
    }

    let scale = (rem_slots as f64) / rem_l1;
    let mut defects = Vec::with_capacity(tail.len());
    let mut defect_l2_sq = 0.0;

    match strategy {
        SamplingStrategy::Systematic => {
            let mut u = rng.random::<f64>();
            let mut cdf = 0.0;
            for (key, coeff) in tail {
                let p = (coeff.abs() * scale).clamp(f64::MIN_POSITIVE, 1.0);
                cdf += p;
                if cdf >= u {
                    u += 1.0;
                    let rescaled = coeff / p;
                    let delta = rescaled - coeff;
                    defect_l2_sq += delta * delta;
                    terms.push((key.clone(), rescaled));
                    if delta != 0.0 {
                        defects.push((key, delta));
                    }
                } else {
                    defect_l2_sq += coeff * coeff;
                    defects.push((key, -coeff));
                }
            }
        }
        SamplingStrategy::HashBernoulli => {
            for (key, coeff) in tail {
                let p = (coeff.abs() * scale).clamp(f64::MIN_POSITIVE, 1.0);
                let u = u64_to_unit_f64(mix64(layer_hash_seed ^ key.fast_hash()));
                if u < p {
                    let rescaled = coeff / p;
                    let delta = rescaled - coeff;
                    defect_l2_sq += delta * delta;
                    terms.push((key.clone(), rescaled));
                    if delta != 0.0 {
                        defects.push((key, delta));
                    }
                } else {
                    defect_l2_sq += coeff * coeff;
                    defects.push((key, -coeff));
                }
            }
        }
    }

    let eta = if pre_l2_sq > 0.0 {
        defect_l2_sq / pre_l2_sq
    } else {
        0.0
    };
    (defects, eta)
}

struct TrajectoryOutcome {
    estimate: f64,
    norm_inflation: f64,
    peak_terms: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_martingale_trajectory<K: SpdKey>(
    num_qubits: usize,
    layers: &[CircuitLayer],
    obs_key: &K,
    guide: &ForwardGuide,
    core_budget: usize,
    sample_slots: usize,
    strategy: SamplingStrategy,
    seed: u64,
    traj_idx: usize,
) -> Result<TrajectoryOutcome> {
    let num_words = num_qubits.div_ceil(64).max(1);
    let mut sum = WeightedPauliSum::<K>::new();
    sum.insert(obs_key.clone(), 1.0);
    let mut support = support_mask(&sum, num_words);

    let mut rng = ChaCha8Rng::seed_from_u64(mix64(
        seed ^ (traj_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
    ));
    let mut cv_accum = 0.0;
    let mut log_norm_inflation = 0.0;
    let mut peak_terms = 1usize;
    let total_layers = layers.len();
    let t_floor = guide.exact_prefix_layer;

    for layer_idx in (t_floor..total_layers).rev() {
        apply_layer_backward(&mut sum, &layers[layer_idx], &mut support, &mut peak_terms)?;

        if layer_idx > t_floor
            && let Some(snap) = &guide.snapshots[layer_idx]
        {
            let steps_from_end = (total_layers - layer_idx) as u64;
            let layer_hash_seed = mix64(
                seed ^ (traj_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ steps_from_end.wrapping_mul(0xbf58_476d_1ce4_e5b9),
            );
            let (defects, eta) = compress_tail_unbiased(
                &mut sum.terms,
                core_budget,
                sample_slots,
                strategy,
                &mut rng,
                layer_hash_seed,
            );
            if !defects.is_empty() {
                cv_accum += snap.contract_pauli_terms(&defects, num_qubits);
                log_norm_inflation += (1.0 + eta).ln();
                support = support_mask(&sum, num_words);
            }
        }
    }

    let boundary = if t_floor > 0 {
        guide.snapshots[t_floor]
            .as_ref()
            .expect("exact prefix snapshot populated")
            .contract_pauli_terms(&sum.terms, num_qubits)
    } else {
        sum.diagonal_expectation()
    };
    let estimate = boundary - cv_accum;
    Ok(TrajectoryOutcome {
        estimate,
        norm_inflation: log_norm_inflation.exp(),
        peak_terms,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_martingale_ensemble<K: SpdKey>(
    num_qubits: usize,
    layers: &[CircuitLayer],
    obs_key: &K,
    guide: &ForwardGuide,
    max_terms: usize,
    num_trajectories: usize,
    core_fraction: f64,
    seed: u64,
) -> Result<(f64, f64, f64, usize)> {
    let core_budget = ((max_terms as f64) * core_fraction).floor() as usize;
    let sample_slots = max_terms.saturating_sub(core_budget).max(1);

    let run_one = |traj_idx: usize| -> Result<TrajectoryOutcome> {
        run_martingale_trajectory(
            num_qubits,
            layers,
            obs_key,
            guide,
            core_budget,
            sample_slots,
            SamplingStrategy::Systematic,
            seed,
            traj_idx,
        )
    };

    #[cfg(feature = "parallel")]
    let outcomes: Result<Vec<TrajectoryOutcome>> = (0..num_trajectories)
        .into_par_iter()
        .map(|traj_idx| crate::backend::with_serial_kernels(|| run_one(traj_idx)))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let outcomes: Result<Vec<TrajectoryOutcome>> = (0..num_trajectories).map(run_one).collect();
    let outcomes = outcomes?;

    let mut stats = Welford::default();
    let mut inflation_sum = 0.0;
    let mut peak = 1usize;
    for o in outcomes {
        stats.push(o.estimate);
        inflation_sum += o.norm_inflation;
        peak = peak.max(o.peak_terms);
    }

    let mean = stats.mean();
    let std_error = stats.std_error();
    let mean_norm_inflation = inflation_sum / (num_trajectories as f64);
    Ok((mean, std_error, mean_norm_inflation, peak))
}

/// Double-clipped streaming deterministic primal-dual pass.
///
/// 1. Evolves the forward cursor through its strictly exact prefix `0..t_floor` and pauses
///    at the first truncating layer `t_floor + 1` (keeping zero snapshots beyond `t_floor`).
/// 2. Runs backward Pauli propagation only on `L..t_floor`, recording tails `(t, tail_t)`
///    exclusively inside `(t_floor, t_ceil]` and contracting `<E_hat[t_floor], rho_exact[t_floor]>`.
/// 3. Resumes the single forward cursor from `t_floor + 1` to `t_ceil`, contracting each
///    recorded tail on the fly and skipping all late layers `t_ceil..L`.
fn run_streaming_deterministic<K: SpdKey>(
    num_qubits: usize,
    layers: &[CircuitLayer],
    needs_mpo: bool,
    observable: &[PauliTerm],
    obs_key: &K,
    options: PrimalDualOptions,
) -> Result<PrimalDualResult> {
    let kind = ForwardCursor::resolve_kind(options.forward_guide, needs_mpo)?;
    let total_layers = layers.len();
    let num_words = num_qubits.div_ceil(64).max(1);

    // Phase 1: evolve forward through the exact prefix `0..t_floor`, pausing on the first
    // layer that incurs non-zero SVD truncation.
    let t_fwd_p1 = Instant::now();
    let mut cursor = ForwardCursor::new(kind, num_qubits, options)?;
    let is_pure = cursor.is_pure();
    let mut t_floor = 0usize;
    let mut last_exact: Option<ForwardCursor> = None;
    let mut cursor_layer = 0usize;

    for (layer_idx, layer) in layers.iter().enumerate() {
        cursor.apply_layer(layer)?;
        cursor_layer = layer_idx + 1;
        if cursor.is_exact() {
            t_floor = cursor_layer;
            if cursor_layer < total_layers {
                last_exact = Some(cursor.clone());
            }
        } else {
            break;
        }
    }
    let fwd_p1_secs = t_fwd_p1.elapsed().as_secs_f64();

    // Entire circuit remained exact on the forward guide.
    if t_floor == total_layers {
        let val = cursor.observable_expectation(observable)?;
        return Ok(PrimalDualResult {
            value: val,
            deterministic_value: val,
            standalone_forward_value: Some(val),
            standalone_backward_value: val,
            defect_correction: 0.0,
            certified_error_bound: is_pure.then_some(0.0),
            naive_l1_error_bound: is_pure.then_some(0.0),
            std_error: None,
            ci_95: None,
            mean_norm_inflation: None,
            used_martingale: false,
            num_layers: total_layers,
            exact_prefix_layers: t_floor,
            forward_layers_run: total_layers,
            num_checkpoints: 0,
            peak_forward_bond: cursor.peak_bond_dim(),
            peak_backward_terms: 1,
            forward_secs: fwd_p1_secs,
            backward_secs: 0.0,
            contraction_secs: 0.0,
        });
    }

    // Phase 2: backward Pauli walk from `L` down to `t_floor` only.
    let t_bwd = Instant::now();
    let mut sum = WeightedPauliSum::<K>::new();
    sum.insert(obs_key.clone(), 1.0);
    let mut support = support_mask(&sum, num_words);
    let mut peak_terms = 1usize;
    let mut recorded_tails: Vec<(usize, Vec<(K, f64)>)> = Vec::new();

    for layer_idx in (t_floor..total_layers).rev() {
        apply_layer_backward(&mut sum, &layers[layer_idx], &mut support, &mut peak_terms)?;

        if layer_idx > t_floor
            && layer_idx % options.checkpoint_stride == 0
            && sum.terms.len() > options.backward_max_terms
        {
            sum.terms
                .select_nth_unstable_by(options.backward_max_terms, |a, b| {
                    cmp_term_magnitude(b, a)
                });
            let tail: Vec<(K, f64)> = sum.terms.drain(options.backward_max_terms..).collect();
            recorded_tails.push((layer_idx, tail));
            support = support_mask(&sum, num_words);
        }
    }
    let backward_secs = t_bwd.elapsed().as_secs_f64();

    let t_c0 = Instant::now();
    let standalone_backward_value = if t_floor > 0 {
        last_exact
            .as_ref()
            .expect("exact prefix cursor populated")
            .contract_pauli_terms(&sum.terms, num_qubits)
    } else {
        sum.diagonal_expectation()
    };
    let mut contraction_secs = t_c0.elapsed().as_secs_f64();
    drop(last_exact);

    // Reverse into ascending checkpoint order `t_floor < t_1 < ... <= t_ceil`.
    recorded_tails.reverse();
    let t_ceil = recorded_tails.last().map_or(t_floor, |&(t, _)| t);
    let num_checkpoints = recorded_tails.len();

    if recorded_tails.is_empty() {
        return Ok(PrimalDualResult {
            value: standalone_backward_value,
            deterministic_value: standalone_backward_value,
            standalone_forward_value: None,
            standalone_backward_value,
            defect_correction: 0.0,
            certified_error_bound: is_pure.then_some(0.0),
            naive_l1_error_bound: is_pure.then_some(0.0),
            std_error: None,
            ci_95: None,
            mean_norm_inflation: None,
            used_martingale: false,
            num_layers: total_layers,
            exact_prefix_layers: t_floor,
            forward_layers_run: cursor_layer,
            num_checkpoints: 0,
            peak_forward_bond: cursor.peak_bond_dim(),
            peak_backward_terms: peak_terms,
            forward_secs: fwd_p1_secs,
            backward_secs,
            contraction_secs,
        });
    }

    // Phase 3: resume the single forward cursor from `cursor_layer` up to `t_ceil`.
    let mut defect_correction = 0.0;
    let mut certified_bound = 0.0;
    let mut naive_l1_bound = 0.0;
    let mut tail_cursor = 0usize;
    let t_fwd_p3 = Instant::now();
    let mut p3_contraction_secs = 0.0;

    let mut contract_if_at = |cur: &ForwardCursor, t_now: usize| {
        if tail_cursor < recorded_tails.len() && recorded_tails[tail_cursor].0 == t_now {
            let tail = &recorded_tails[tail_cursor].1;
            let t_c = Instant::now();
            defect_correction += cur.contract_pauli_terms(tail, num_qubits);
            p3_contraction_secs += t_c.elapsed().as_secs_f64();

            if let Some(td_bound) = cur.trace_distance_bound() {
                let (clique_norm, l1_norm) = anticommuting_clique_spectral_bound(tail);
                certified_bound += clique_norm * td_bound;
                naive_l1_bound += l1_norm * td_bound;
            }
            tail_cursor += 1;
        }
    };

    contract_if_at(&cursor, cursor_layer);
    for (layer_idx, layer) in layers.iter().enumerate().take(t_ceil).skip(cursor_layer) {
        cursor.apply_layer(layer)?;
        cursor_layer = layer_idx + 1;
        contract_if_at(&cursor, cursor_layer);
    }

    let fwd_p3_secs = (t_fwd_p3.elapsed().as_secs_f64() - p3_contraction_secs).max(0.0);
    contraction_secs += p3_contraction_secs;
    let deterministic_value = standalone_backward_value + defect_correction;

    Ok(PrimalDualResult {
        value: deterministic_value,
        deterministic_value,
        standalone_forward_value: None,
        standalone_backward_value,
        defect_correction,
        certified_error_bound: is_pure.then_some(certified_bound),
        naive_l1_error_bound: is_pure.then_some(naive_l1_bound),
        std_error: None,
        ci_95: None,
        mean_norm_inflation: None,
        used_martingale: false,
        num_layers: total_layers,
        exact_prefix_layers: t_floor,
        forward_layers_run: cursor_layer,
        num_checkpoints,
        peak_forward_bond: cursor.peak_bond_dim(),
        peak_backward_terms: peak_terms,
        forward_secs: fwd_p1_secs + fwd_p3_secs,
        backward_secs,
        contraction_secs,
    })
}

pub(super) fn run_primal_dual_typed<K: SpdKey>(
    num_qubits: usize,
    layers: &[CircuitLayer],
    needs_mpo: bool,
    observable: &[PauliTerm],
    options: PrimalDualOptions,
) -> Result<PrimalDualResult> {
    let pv = pauli_vec_hermitian_from_terms(num_qubits, observable)?;
    let obs_key = K::from_words(&pv.x, &pv.z);

    let adaptive_det = match options.mode {
        PrimalDualMode::Deterministic => {
            return run_streaming_deterministic(
                num_qubits, layers, needs_mpo, observable, &obs_key, options,
            );
        }
        PrimalDualMode::Adaptive { target_error, .. } => {
            let det = run_streaming_deterministic(
                num_qubits, layers, needs_mpo, observable, &obs_key, options,
            )?;
            if det
                .certified_error_bound
                .is_some_and(|bound| bound <= target_error)
            {
                return Ok(det);
            }
            Some(det)
        }
        PrimalDualMode::Martingale { .. } => None,
    };

    let (num_trajectories, core_fraction, mc_seed) = match options.mode {
        PrimalDualMode::Martingale {
            num_trajectories,
            core_fraction,
            seed,
        }
        | PrimalDualMode::Adaptive {
            num_trajectories,
            core_fraction,
            seed,
            ..
        } => (num_trajectories, core_fraction, seed),
        PrimalDualMode::Deterministic => unreachable!(),
    };

    let t_fwd = Instant::now();
    let guide = build_forward_guide(num_qubits, layers, observable, needs_mpo, options)?;
    let forward_secs = t_fwd.elapsed().as_secs_f64();

    // In Adaptive mode, run a small pilot check first and refuse DGMC escalation if
    // multiplicative norm inflation exceeds `options.max_norm_inflation`. Reuse `det`
    // directly when escalating instead of rerunning deterministic backward propagation.
    let reused_det = if let Some(mut det) = adaptive_det {
        let pilot_n = num_trajectories.min(ADAPTIVE_PILOT_TRAJECTORIES);
        let (_, _, pilot_inflation, _) = run_martingale_ensemble(
            num_qubits,
            layers,
            &obs_key,
            &guide,
            options.backward_max_terms,
            pilot_n,
            core_fraction,
            mc_seed,
        )?;
        if pilot_inflation > options.max_norm_inflation {
            det.mean_norm_inflation = Some(pilot_inflation);
            return Ok(det);
        }
        Some(det)
    } else {
        None
    };

    let t_mc = Instant::now();
    let (mc_mean, mc_se, mean_inflation, mc_peak) = run_martingale_ensemble(
        num_qubits,
        layers,
        &obs_key,
        &guide,
        options.backward_max_terms,
        num_trajectories,
        core_fraction,
        mc_seed,
    )?;
    let mc_secs = t_mc.elapsed().as_secs_f64();

    let (det_val, bwd_val, def_corr, cert_bnd, naive_bnd, det_peak, det_bwd_secs, det_c_secs) =
        if let Some(d) = reused_det {
            (
                d.deterministic_value,
                d.standalone_backward_value,
                d.defect_correction,
                d.certified_error_bound,
                d.naive_l1_error_bound,
                d.peak_backward_terms,
                d.backward_secs,
                d.contraction_secs,
            )
        } else {
            let d = run_deterministic_backward(
                num_qubits,
                layers,
                &obs_key,
                &guide,
                options.backward_max_terms,
            )?;
            (
                d.deterministic_value,
                d.standalone_backward_value,
                d.defect_correction,
                d.certified_error_bound,
                d.naive_l1_error_bound,
                d.peak_backward_terms,
                d.backward_secs,
                d.contraction_secs,
            )
        };

    Ok(PrimalDualResult {
        value: mc_mean,
        deterministic_value: det_val,
        standalone_forward_value: Some(guide.standalone_forward_value),
        standalone_backward_value: bwd_val,
        defect_correction: def_corr,
        certified_error_bound: cert_bnd,
        naive_l1_error_bound: naive_bnd,
        std_error: Some(mc_se),
        ci_95: Some(1.96 * mc_se),
        mean_norm_inflation: Some(mean_inflation),
        used_martingale: true,
        num_layers: layers.len(),
        exact_prefix_layers: guide.exact_prefix_layer,
        forward_layers_run: layers.len(),
        num_checkpoints: guide.num_checkpoints,
        peak_forward_bond: guide.peak_bond,
        peak_backward_terms: det_peak.max(mc_peak),
        forward_secs,
        backward_secs: det_bwd_secs + mc_secs,
        contraction_secs: det_c_secs,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_differential_typed<K: SpdKey>(
    num_qubits: usize,
    base_layers: &[CircuitLayer],
    base_needs_mpo: bool,
    pert_layers: &[CircuitLayer],
    pert_needs_mpo: bool,
    observable: &[PauliTerm],
    options: PrimalDualOptions,
) -> Result<DifferentialResult> {
    let pv = pauli_vec_hermitian_from_terms(num_qubits, observable)?;
    let obs_key = K::from_words(&pv.x, &pv.z);

    let adaptive_det = match options.mode {
        PrimalDualMode::Deterministic => {
            let base_det = run_streaming_deterministic(
                num_qubits,
                base_layers,
                base_needs_mpo,
                observable,
                &obs_key,
                options,
            )?;
            let pert_det = run_streaming_deterministic(
                num_qubits,
                pert_layers,
                pert_needs_mpo,
                observable,
                &obs_key,
                options,
            )?;
            let certified_diff_bound = match (
                base_det.certified_error_bound,
                pert_det.certified_error_bound,
            ) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
            return Ok(DifferentialResult {
                diff: pert_det.deterministic_value - base_det.deterministic_value,
                base_value: base_det.deterministic_value,
                perturbed_value: pert_det.deterministic_value,
                diff_std_error: None,
                uncoupled_std_error: None,
                crn_variance_reduction: None,
                certified_diff_bound,
                used_martingale: false,
            });
        }
        PrimalDualMode::Adaptive { target_error, .. } => {
            let base_det = run_streaming_deterministic(
                num_qubits,
                base_layers,
                base_needs_mpo,
                observable,
                &obs_key,
                options,
            )?;
            let pert_det = run_streaming_deterministic(
                num_qubits,
                pert_layers,
                pert_needs_mpo,
                observable,
                &obs_key,
                options,
            )?;
            let certified_diff_bound = match (
                base_det.certified_error_bound,
                pert_det.certified_error_bound,
            ) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
            let det_res = DifferentialResult {
                diff: pert_det.deterministic_value - base_det.deterministic_value,
                base_value: base_det.deterministic_value,
                perturbed_value: pert_det.deterministic_value,
                diff_std_error: None,
                uncoupled_std_error: None,
                crn_variance_reduction: None,
                certified_diff_bound,
                used_martingale: false,
            };
            if certified_diff_bound.is_some_and(|b| b <= target_error) {
                return Ok(det_res);
            }
            Some(det_res)
        }
        PrimalDualMode::Martingale { .. } => None,
    };

    let (num_trajectories, core_fraction, mc_seed) = match options.mode {
        PrimalDualMode::Martingale {
            num_trajectories,
            core_fraction,
            seed,
        }
        | PrimalDualMode::Adaptive {
            num_trajectories,
            core_fraction,
            seed,
            ..
        } => (num_trajectories, core_fraction, seed),
        PrimalDualMode::Deterministic => unreachable!(),
    };

    let base_guide =
        build_forward_guide(num_qubits, base_layers, observable, base_needs_mpo, options)?;
    let pert_guide =
        build_forward_guide(num_qubits, pert_layers, observable, pert_needs_mpo, options)?;

    let core_budget = ((options.backward_max_terms as f64) * core_fraction).floor() as usize;
    let sample_slots = options
        .backward_max_terms
        .saturating_sub(core_budget)
        .max(1);

    let mut preserved_cert_bound = None;
    // Pilot norm inflation guard for Adaptive differential queries.
    if let Some(det_res) = adaptive_det {
        preserved_cert_bound = det_res.certified_diff_bound;
        let pilot_n = num_trajectories.min(ADAPTIVE_PILOT_TRAJECTORIES);
        let mut max_infl = 0.0f64;
        for traj_idx in 0..pilot_n {
            let b = run_martingale_trajectory(
                num_qubits,
                base_layers,
                &obs_key,
                &base_guide,
                core_budget,
                sample_slots,
                SamplingStrategy::HashBernoulli,
                mc_seed,
                traj_idx,
            )?;
            let p = run_martingale_trajectory(
                num_qubits,
                pert_layers,
                &obs_key,
                &pert_guide,
                core_budget,
                sample_slots,
                SamplingStrategy::HashBernoulli,
                mc_seed,
                traj_idx,
            )?;
            max_infl = max_infl.max(b.norm_inflation).max(p.norm_inflation);
        }
        if max_infl > options.max_norm_inflation {
            return Ok(det_res);
        }
    }

    let certified_diff_bound = preserved_cert_bound;

    let run_pair = |traj_idx: usize| -> Result<(f64, f64)> {
        let b = run_martingale_trajectory(
            num_qubits,
            base_layers,
            &obs_key,
            &base_guide,
            core_budget,
            sample_slots,
            SamplingStrategy::HashBernoulli,
            mc_seed,
            traj_idx,
        )?;
        let p = run_martingale_trajectory(
            num_qubits,
            pert_layers,
            &obs_key,
            &pert_guide,
            core_budget,
            sample_slots,
            SamplingStrategy::HashBernoulli,
            mc_seed,
            traj_idx,
        )?;
        Ok((b.estimate, p.estimate))
    };

    #[cfg(feature = "parallel")]
    let pairs: Result<Vec<(f64, f64)>> = (0..num_trajectories)
        .into_par_iter()
        .map(|traj_idx| crate::backend::with_serial_kernels(|| run_pair(traj_idx)))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let pairs: Result<Vec<(f64, f64)>> = (0..num_trajectories).map(run_pair).collect();
    let pairs = pairs?;

    let mut base_stats = Welford::default();
    let mut pert_stats = Welford::default();
    let mut diff_stats = Welford::default();
    for (b, p) in pairs {
        base_stats.push(b);
        pert_stats.push(p);
        diff_stats.push(p - b);
    }

    let diff_se = diff_stats.std_error();
    let base_se = base_stats.std_error();
    let pert_se = pert_stats.std_error();
    let uncoupled_se = (base_se * base_se + pert_se * pert_se).sqrt();
    let crn_variance_reduction = if diff_se > 0.0 {
        Some((uncoupled_se / diff_se).powi(2))
    } else if uncoupled_se > 0.0 {
        Some(f64::INFINITY)
    } else {
        Some(1.0)
    };

    Ok(DifferentialResult {
        diff: diff_stats.mean(),
        base_value: base_stats.mean(),
        perturbed_value: pert_stats.mean(),
        diff_std_error: Some(diff_se),
        uncoupled_std_error: Some(uncoupled_se),
        crn_variance_reduction,
        certified_diff_bound,
        used_martingale: true,
    })
}
