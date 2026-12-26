//! Recursive hypergraph bipartitioning and bounded subtree reconfiguration
//! for tensor-network contraction planning.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::plan::{ContractionPlan, TensorMeta, contract_meta};
#[cfg(debug_assertions)]
use super::reconf::debug_assert_valid_plan;
use super::reconf::{
    CoreTree, LEAF_EXACT_LIMIT, contract_subset_exact_or_greedy, emit_tree_pairs, is_better_cost,
    merge_roots_greedy, reconfigure_tree,
};
use super::treesa::{TREESA_PEAK_THRESHOLD, build_min_fill_core_tree, optimize_component_treesa};

const LOG_SCALE: f64 = 1024.0;
const COARSE_TARGET: usize = 24;
const MAX_FM_PASSES: usize = 6;
const FM_NO_IMPROVE_LIMIT: usize = 12;
const RECONF_TOP_TREES: usize = 4;
const HYPERCUT_SEED: u64 = 0x517C_C1B7_2722_0A95;

#[derive(Clone, Copy)]
struct TrialConfig {
    imbalance: f64,
    ext_mode: u8,
}

const TRIALS: [(f64, u8, u64); 16] = [
    (0.03, 0, 0),
    (0.08, 0, 1),
    (0.15, 0, 2),
    (0.25, 0, 3),
    (0.35, 0, 4),
    (0.05, 1, 5),
    (0.12, 1, 6),
    (0.22, 1, 7),
    (0.32, 1, 8),
    (0.04, 2, 9),
    (0.12, 2, 10),
    (0.24, 2, 11),
    (0.35, 2, 12),
    (0.10, 0, 13),
    (0.20, 1, 14),
    (0.30, 0, 15),
];

/// Deferred TreeSA state carried past HyperCut stage-1 so callers comparing
/// plain against fused networks run TreeSA once on the winning network only.
pub(super) struct PendingTreeSa {
    simplified: SimplifiedNetwork,
    components: Vec<ComponentStage1>,
    greedy_peak: u128,
    greedy_total: u128,
}

struct ComponentStage1 {
    refined: Vec<CoreTree>,
    best_idx: usize,
}

/// Plan a contraction tree via non-expanding simplification, multi-level
/// recursive bipartitioning, weighted Min-Fill, bounded subtree
/// reconfiguration, and TreeSA when the peak clears [`TREESA_PEAK_THRESHOLD`].
///
/// Returns `None` when the network is too small to benefit or violates the
/// degree-2 pairwise-leg invariant.
#[cfg(test)]
pub(super) fn plan_hypercut_reconf(
    metas: &[TensorMeta],
    greedy: &ContractionPlan,
) -> Option<ContractionPlan> {
    let (plan, pending) = plan_hypercut_reconf_deferred(metas, greedy)?;
    if let Some(pending) = pending
        && let Some(improved) = finish_pending_treesa(metas, pending)
    {
        return Some(improved);
    }
    Some(plan)
}

/// Stage-1 HyperCut + Min-Fill + bounded DP reconfiguration without running
/// TreeSA yet, returning deferred TreeSA state only when a component's peak
/// clears [`TREESA_PEAK_THRESHOLD`].
pub(super) fn plan_hypercut_reconf_deferred(
    metas: &[TensorMeta],
    greedy: &ContractionPlan,
) -> Option<(ContractionPlan, Option<PendingTreeSa>)> {
    if metas.len() <= 2 {
        return None;
    }

    let mut simplified = simplify_network(metas)?;
    let components = connected_components(&simplified);
    let mut stage1: Vec<ComponentStage1> = Vec::with_capacity(components.len());
    for comp in components {
        if comp.len() < 2 {
            continue;
        }
        stage1.push(plan_component_stage1(&simplified, &comp, greedy));
    }

    let needs_treesa = stage1
        .iter()
        .any(|c| c.refined[c.best_idx].peak >= TREESA_PEAK_THRESHOLD);

    let mut pairs = if needs_treesa {
        simplified.simp_pairs.clone()
    } else {
        std::mem::take(&mut simplified.simp_pairs)
    };
    let mut peak = simplified.simp_peak;
    let mut total = simplified.simp_total;
    let mut next_slot = metas.len() + pairs.len();

    for comp in &stage1 {
        let tree = &comp.refined[comp.best_idx];
        emit_tree_pairs(
            tree,
            tree.root,
            &simplified.core_slots,
            &mut pairs,
            &mut next_slot,
            &mut peak,
            &mut total,
        );
    }

    let plan = ContractionPlan {
        pairs,
        peak: peak.min(usize::MAX as u128) as usize,
        total: total.min(usize::MAX as u128) as usize,
    };
    #[cfg(debug_assertions)]
    debug_assert_valid_plan(metas, &plan);

    let pending = needs_treesa.then_some(PendingTreeSa {
        simplified,
        components: stage1,
        greedy_peak: greedy.peak as u128,
        greedy_total: greedy.total as u128,
    });
    Some((plan, pending))
}

/// Complete deferred TreeSA optimization on `pending`, returning `Some(plan)`
/// only when TreeSA strictly improves at least one component without losing
/// the greedy beat property.
pub(super) fn finish_pending_treesa(
    metas: &[TensorMeta],
    mut pending: PendingTreeSa,
) -> Option<ContractionPlan> {
    let mut any_improved = false;
    let mut trees: Vec<CoreTree> = Vec::with_capacity(pending.components.len());

    for comp in pending.components {
        let best = &comp.refined[comp.best_idx];
        let best_beats_greedy =
            (best.peak, best.total) < (pending.greedy_peak, pending.greedy_total);
        if best.peak >= TREESA_PEAK_THRESHOLD
            && let Some(improved) =
                optimize_component_treesa(&comp.refined, best, &pending.simplified.leg_dim)
            && !(best_beats_greedy
                && (improved.peak, improved.total) >= (pending.greedy_peak, pending.greedy_total))
        {
            any_improved = true;
            trees.push(improved);
        } else {
            trees.push(
                comp.refined
                    .into_iter()
                    .nth(comp.best_idx)
                    .expect("at least one tree"),
            );
        }
    }

    if !any_improved {
        return None;
    }

    let mut pairs = std::mem::take(&mut pending.simplified.simp_pairs);
    let mut peak = pending.simplified.simp_peak;
    let mut total = pending.simplified.simp_total;
    let mut next_slot = metas.len() + pairs.len();

    for tree in &trees {
        emit_tree_pairs(
            tree,
            tree.root,
            &pending.simplified.core_slots,
            &mut pairs,
            &mut next_slot,
            &mut peak,
            &mut total,
        );
    }

    let plan = ContractionPlan {
        pairs,
        peak: peak.min(usize::MAX as u128) as usize,
        total: total.min(usize::MAX as u128) as usize,
    };
    #[cfg(debug_assertions)]
    debug_assert_valid_plan(metas, &plan);
    Some(plan)
}

#[cfg(test)]
pub(super) fn plan_with_forced_treesa_for_test(metas: &[TensorMeta]) -> Option<ContractionPlan> {
    let mut simplified = simplify_network(metas)?;
    let components = connected_components(&simplified);
    let mut pairs = std::mem::take(&mut simplified.simp_pairs);
    let mut peak = simplified.simp_peak;
    let mut total = simplified.simp_total;
    let mut next_slot = metas.len() + pairs.len();

    for comp in components {
        if comp.len() < 2 {
            continue;
        }
        let mf = build_min_fill_core_tree(&simplified, &comp);
        let gr = build_greedy_core_tree(&simplified, &comp);
        let seeds = [mf.clone(), gr];
        let tree = optimize_component_treesa(&seeds, &mf, &simplified.leg_dim).unwrap_or(mf);
        emit_tree_pairs(
            &tree,
            tree.root,
            &simplified.core_slots,
            &mut pairs,
            &mut next_slot,
            &mut peak,
            &mut total,
        );
    }

    let plan = ContractionPlan {
        pairs,
        peak: peak.min(usize::MAX as u128) as usize,
        total: total.min(usize::MAX as u128) as usize,
    };
    #[cfg(debug_assertions)]
    debug_assert_valid_plan(metas, &plan);
    Some(plan)
}

/// Core network after absorbing degree-1, non-expanding degree-2, and small
/// parallel-edge contractions.
pub(super) struct SimplifiedNetwork {
    simp_pairs: Vec<(usize, usize)>,
    simp_peak: u128,
    simp_total: u128,
    core_slots: Vec<usize>,
    pub(super) core_legs: Vec<SmallVec<[usize; 8]>>,
    pub(super) core_elems: Vec<u128>,
    pub(super) leg_dim: Vec<usize>,
    pub(super) leg_weight: Vec<i64>,
    leg_holders: Vec<[usize; 2]>,
}

fn meta_elems_u128(meta: &TensorMeta) -> u128 {
    meta.shape
        .iter()
        .fold(1u128, |acc, &d| acc.saturating_mul(d as u128))
}

fn simplify_network(metas: &[TensorMeta]) -> Option<SimplifiedNetwork> {
    let max_leg = metas
        .iter()
        .flat_map(|m| m.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);

    let mut leg_holders = vec![[usize::MAX; 2]; max_leg];
    for (slot, meta) in metas.iter().enumerate() {
        for (i, &leg) in meta.legs.iter().enumerate() {
            if meta.legs[..i].contains(&leg) {
                return None;
            }
            let holders = &mut leg_holders[leg];
            if holders[0] == usize::MAX {
                holders[0] = slot;
            } else if holders[1] == usize::MAX {
                holders[1] = slot;
            } else {
                return None;
            }
        }
    }

    let mut slots: Vec<TensorMeta> = metas.to_vec();
    let mut elems: Vec<u128> = slots.iter().map(meta_elems_u128).collect();
    let mut live = vec![true; slots.len()];
    let mut heap: BinaryHeap<Reverse<(u8, u128, usize, usize)>> = BinaryHeap::new();

    let enqueue = |slot: usize,
                   slots: &[TensorMeta],
                   elems: &[u128],
                   live: &[bool],
                   leg_holders: &[[usize; 2]],
                   heap: &mut BinaryHeap<Reverse<(u8, u128, usize, usize)>>| {
        let meta = &slots[slot];
        let mut neighbors: SmallVec<[(usize, u128, usize); 8]> = SmallVec::new();
        for (&leg, &dim) in meta.legs.iter().zip(&meta.shape) {
            let holders = leg_holders[leg];
            let other = if holders[0] == slot {
                holders[1]
            } else {
                holders[0]
            };
            if other == usize::MAX || !live[other] {
                continue;
            }
            if let Some(entry) = neighbors.iter_mut().find(|e| e.0 == other) {
                entry.1 = entry.1.saturating_mul(dim as u128);
                entry.2 += 1;
            } else {
                neighbors.push((other, dim as u128, 1));
            }
        }
        let ea = elems[slot];
        let ra = meta.legs.len();
        for (other, shared, shared_count) in neighbors {
            let eb = elems[other];
            let rb = slots[other].legs.len();
            let res = (ea / shared.max(1)).saturating_mul(eb / shared.max(1));
            let prio = if shared_count == ra || shared_count == rb {
                Some(0u8)
            } else if (ra <= 2 && res <= eb) || (rb <= 2 && res <= ea) {
                Some(1u8)
            } else if shared_count >= 2 && res <= ea.max(eb) && res <= 16 {
                Some(2u8)
            } else {
                None
            };
            if let Some(p) = prio {
                let (lo, hi) = if slot < other {
                    (slot, other)
                } else {
                    (other, slot)
                };
                heap.push(Reverse((p, res, lo, hi)));
            }
        }
    };

    for slot in 0..slots.len() {
        enqueue(slot, &slots, &elems, &live, &leg_holders, &mut heap);
    }

    let mut simp_pairs = Vec::new();
    let mut simp_peak = 0u128;
    let mut simp_total = 0u128;

    while let Some(Reverse((_, _, a, b))) = heap.pop() {
        if !live[a] || !live[b] {
            continue;
        }
        live[a] = false;
        live[b] = false;
        let result = contract_meta(&slots[a], &slots[b]);
        let res_elems = meta_elems_u128(&result);
        simp_peak = simp_peak.max(res_elems);
        simp_total = simp_total.saturating_add(res_elems);
        let new_slot = slots.len();
        for &leg in &result.legs {
            let holders = &mut leg_holders[leg];
            if holders[0] == a || holders[0] == b {
                holders[0] = new_slot;
            } else if holders[1] == a || holders[1] == b {
                holders[1] = new_slot;
            }
        }
        simp_pairs.push((a, b));
        slots.push(result);
        elems.push(res_elems);
        live.push(true);
        enqueue(new_slot, &slots, &elems, &live, &leg_holders, &mut heap);
    }

    let mut core_slots = Vec::new();
    for (slot, &is_live) in live.iter().enumerate() {
        if is_live {
            core_slots.push(slot);
        }
    }

    let num_core = core_slots.len();
    let mut orig_to_compact = vec![usize::MAX; max_leg];
    let mut leg_dim = Vec::new();
    let mut leg_weight = Vec::new();
    let mut compact_holders: Vec<[usize; 2]> = Vec::new();
    let mut core_legs: Vec<SmallVec<[usize; 8]>> = vec![SmallVec::new(); num_core];
    let mut core_elems = Vec::with_capacity(num_core);

    for (core_idx, &slot) in core_slots.iter().enumerate() {
        let meta = &slots[slot];
        core_elems.push(elems[slot]);
        for (&orig_leg, &dim) in meta.legs.iter().zip(&meta.shape) {
            let cid = if orig_to_compact[orig_leg] == usize::MAX {
                let id = leg_dim.len();
                orig_to_compact[orig_leg] = id;
                leg_dim.push(dim);
                leg_weight.push(((dim.max(1) as f64).log2() * LOG_SCALE).round() as i64);
                compact_holders.push([core_idx, usize::MAX]);
                id
            } else {
                let id = orig_to_compact[orig_leg];
                compact_holders[id][1] = core_idx;
                id
            };
            core_legs[core_idx].push(cid);
        }
        core_legs[core_idx].sort_unstable();
    }

    Some(SimplifiedNetwork {
        simp_pairs,
        simp_peak,
        simp_total,
        core_slots,
        core_legs,
        core_elems,
        leg_dim,
        leg_weight,
        leg_holders: compact_holders,
    })
}

fn connected_components(net: &SimplifiedNetwork) -> Vec<Vec<usize>> {
    let m = net.core_slots.len();
    let mut visited = vec![false; m];
    let mut components = Vec::new();
    let mut stack = Vec::new();

    for start in 0..m {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &leg in &net.core_legs[u] {
                let [h0, h1] = net.leg_holders[leg];
                let other = if h0 == u { h1 } else { h0 };
                if other != usize::MAX && !visited[other] {
                    visited[other] = true;
                    stack.push(other);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

fn plan_component_stage1(
    net: &SimplifiedNetwork,
    comp: &[usize],
    greedy: &ContractionPlan,
) -> ComponentStage1 {
    if comp.len() <= LEAF_EXACT_LIMIT {
        let mut tree = CoreTree::from_leaves(comp, &net.core_elems, &net.core_legs);
        let leaves: Vec<usize> = (0..comp.len()).collect();
        tree.root = contract_subset_exact_or_greedy(&mut tree, &leaves, &net.leg_dim);
        tree.recompute_stats();
        return ComponentStage1 {
            refined: vec![tree],
            best_idx: 0,
        };
    }

    // Dispatch weighted Min-Fill (index 0) and core greedy (index 1) inside
    // the same Rayon pool as the HyperCut trials to hide Min-Fill latency.
    let total_tasks = TRIALS.len() + 2;
    let run_task = |task_idx: usize| -> CoreTree {
        match task_idx {
            0 => build_min_fill_core_tree(net, comp),
            1 => build_greedy_core_tree(net, comp),
            _ => {
                let (imbalance, ext_mode, seed_offset) = TRIALS[task_idx - 2];
                let cfg = TrialConfig {
                    imbalance,
                    ext_mode,
                };
                let seed = HYPERCUT_SEED ^ (seed_offset << 32) ^ (comp.len() as u64);
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                build_hypercut_tree(net, comp, cfg, &mut rng)
            }
        }
    };

    #[cfg(feature = "parallel")]
    let candidates: Vec<CoreTree> = if crate::backend::serial_kernels() {
        (0..total_tasks).map(run_task).collect()
    } else {
        (0..total_tasks).into_par_iter().map(run_task).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let candidates: Vec<CoreTree> = (0..total_tasks).map(run_task).collect();

    // Rank HyperCut and greedy candidates first so Min-Fill never evicts a
    // HyperCut tree whose peak drops below Min-Fill after reconfiguration.
    let mut ranked: Vec<usize> = (1..candidates.len()).collect();
    ranked.sort_by(|&a, &b| {
        let ta = &candidates[a];
        let tb = &candidates[b];
        ta.peak
            .cmp(&tb.peak)
            .then_with(|| ta.flops.total_cmp(&tb.flops))
            .then_with(|| ta.total.cmp(&tb.total))
            .then_with(|| a.cmp(&b))
    });

    let is_dup_tree = |cand: &CoreTree, kept_indices: &[usize]| -> bool {
        kept_indices.iter().any(|&kept| {
            let t = &candidates[kept];
            t.peak == cand.peak
                && t.total == cand.total
                && (t.flops - cand.flops).abs() <= t.flops.max(1.0) * 1e-12
        })
    };

    let mut selected_indices: Vec<usize> = Vec::with_capacity(RECONF_TOP_TREES + 1);
    for &idx in &ranked {
        if selected_indices.len() >= RECONF_TOP_TREES {
            break;
        }
        let cand = &candidates[idx];
        if !is_dup_tree(cand, &selected_indices) || selected_indices.is_empty() {
            selected_indices.push(idx);
        }
    }
    let best_base_peak = selected_indices
        .first()
        .map_or(u128::MAX, |&i| candidates[i].peak);
    let mf = &candidates[0];
    if mf.peak <= best_base_peak.saturating_mul(4) && !is_dup_tree(mf, &selected_indices) {
        selected_indices.push(0);
    }

    let selected: Vec<CoreTree> = selected_indices
        .into_iter()
        .map(|i| candidates[i].clone())
        .collect();

    let refine = |mut tree: CoreTree| -> CoreTree {
        reconfigure_tree(&mut tree, &net.leg_dim);
        tree
    };

    #[cfg(feature = "parallel")]
    let refined: Vec<CoreTree> = if crate::backend::serial_kernels() || selected.len() <= 1 {
        selected.into_iter().map(refine).collect()
    } else {
        selected.into_par_iter().map(refine).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let refined: Vec<CoreTree> = selected.into_iter().map(refine).collect();

    let greedy_peak = greedy.peak as u128;
    let greedy_total = greedy.total as u128;
    let mut best_idx = 0usize;
    for i in 1..refined.len() {
        let a = &refined[i];
        let b = &refined[best_idx];
        let a_beats_greedy = (a.peak, a.total) < (greedy_peak, greedy_total);
        let b_beats_greedy = (b.peak, b.total) < (greedy_peak, greedy_total);
        let better = if a.peak != b.peak {
            a.peak < b.peak
        } else if a_beats_greedy != b_beats_greedy {
            a_beats_greedy
        } else {
            is_better_cost(a.peak, a.flops, a.total, b.peak, b.flops, b.total)
        };
        if better {
            best_idx = i;
        }
    }
    ComponentStage1 { refined, best_idx }
}

fn build_greedy_core_tree(net: &SimplifiedNetwork, comp: &[usize]) -> CoreTree {
    let mut tree = CoreTree::from_leaves(comp, &net.core_elems, &net.core_legs);
    let leaves: Vec<usize> = (0..comp.len()).collect();
    tree.root = merge_roots_greedy(&mut tree, &leaves, &net.leg_dim);
    tree.recompute_stats();
    tree
}

fn build_hypercut_tree(
    net: &SimplifiedNetwork,
    comp: &[usize],
    cfg: TrialConfig,
    rng: &mut ChaCha8Rng,
) -> CoreTree {
    let mut tree = CoreTree::from_leaves(comp, &net.core_elems, &net.core_legs);
    let all_nodes: Vec<usize> = (0..comp.len()).collect();
    let mut pos = vec![usize::MAX; net.core_slots.len()];
    let roots = recurse_bipartition(net, &mut tree, &all_nodes, cfg, rng, &mut pos);
    tree.root = if roots.len() == 1 {
        roots[0]
    } else {
        contract_subset_exact_or_greedy(&mut tree, &roots, &net.leg_dim)
    };
    tree.recompute_stats();
    tree
}

fn recurse_bipartition(
    net: &SimplifiedNetwork,
    tree: &mut CoreTree,
    subset: &[usize],
    cfg: TrialConfig,
    rng: &mut ChaCha8Rng,
    pos: &mut [usize],
) -> Vec<usize> {
    if subset.len() <= 1 {
        return subset.to_vec();
    }

    let sub_comps = induced_components(net, tree, subset, pos);
    let graph = (sub_comps.len() == 1 && subset.len() > LEAF_EXACT_LIMIT)
        .then(|| build_induced_graph(net, tree, subset, pos));
    for &node_id in subset {
        pos[tree.nodes[node_id].core_leaf] = usize::MAX;
    }
    if sub_comps.len() > 1 {
        let mut roots = Vec::with_capacity(sub_comps.len());
        for sub in sub_comps {
            let sub_roots = recurse_bipartition(net, tree, &sub, cfg, rng, pos);
            debug_assert_eq!(sub_roots.len(), 1);
            roots.push(sub_roots[0]);
        }
        return roots;
    }
    let Some(graph) = graph else {
        return vec![contract_subset_exact_or_greedy(tree, subset, &net.leg_dim)];
    };
    let sides = bipartition_multilevel(&graph, cfg, rng);

    let mut left = Vec::with_capacity(subset.len());
    let mut right = Vec::with_capacity(subset.len());
    for (&node_id, &side) in subset.iter().zip(&sides) {
        if side == 0 {
            left.push(node_id);
        } else {
            right.push(node_id);
        }
    }
    if left.is_empty() || right.is_empty() {
        let mid = subset.len() / 2;
        left = subset[..mid].to_vec();
        right = subset[mid..].to_vec();
    }

    let mut roots = recurse_bipartition(net, tree, &left, cfg, rng, pos);
    let right_roots = recurse_bipartition(net, tree, &right, cfg, rng, pos);
    roots.extend(right_roots);

    if roots.len() == 2 {
        vec![tree.push_internal(roots[0], roots[1], &net.leg_dim)]
    } else {
        vec![contract_subset_exact_or_greedy(tree, &roots, &net.leg_dim)]
    }
}

/// Leaves `pos[tree.nodes[node_id].core_leaf] == idx` populated for `subset` so a
/// connected caller can pass `pos` directly into [`build_induced_graph`].
fn induced_components(
    net: &SimplifiedNetwork,
    tree: &CoreTree,
    subset: &[usize],
    pos: &mut [usize],
) -> Vec<Vec<usize>> {
    let n_sub = subset.len();
    for (idx, &node_id) in subset.iter().enumerate() {
        pos[tree.nodes[node_id].core_leaf] = idx;
    }

    let mut visited = vec![false; n_sub];
    let mut stack = Vec::new();
    let mut comps = Vec::new();
    for start in 0..n_sub {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(i) = stack.pop() {
            let node_id = subset[i];
            comp.push(node_id);
            let core_u = tree.nodes[node_id].core_leaf;
            for &leg in &net.core_legs[core_u] {
                let [h0, h1] = net.leg_holders[leg];
                let other_core = if h0 == core_u { h1 } else { h0 };
                if other_core != usize::MAX {
                    let other_idx = pos[other_core];
                    if other_idx != usize::MAX && !visited[other_idx] {
                        visited[other_idx] = true;
                        stack.push(other_idx);
                    }
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

struct WeightedGraph {
    n: usize,
    node_weight: Vec<u32>,
    ext_weight: Vec<i64>,
    adj_start: Vec<usize>,
    adj_to: Vec<usize>,
    adj_w: Vec<i64>,
}

impl WeightedGraph {
    fn from_edge_lists<E: AsRef<[(usize, i64)]>>(
        node_weight: Vec<u32>,
        ext_weight: Vec<i64>,
        edges: &[E],
    ) -> Self {
        let n = node_weight.len();
        let mut adj_start = Vec::with_capacity(n + 1);
        let mut total_edges = 0usize;
        for list in edges {
            adj_start.push(total_edges);
            total_edges += list.as_ref().len();
        }
        adj_start.push(total_edges);
        let mut adj_to = Vec::with_capacity(total_edges);
        let mut adj_w = Vec::with_capacity(total_edges);
        for list in edges {
            for &(to, w) in list.as_ref() {
                adj_to.push(to);
                adj_w.push(w);
            }
        }
        Self {
            n,
            node_weight,
            ext_weight,
            adj_start,
            adj_to,
            adj_w,
        }
    }

    #[inline]
    fn neighbors(&self, u: usize) -> impl Iterator<Item = (usize, i64)> + '_ {
        let range = self.adj_start[u]..self.adj_start[u + 1];
        self.adj_to[range.clone()]
            .iter()
            .copied()
            .zip(self.adj_w[range].iter().copied())
    }
}

fn build_induced_graph(
    net: &SimplifiedNetwork,
    tree: &CoreTree,
    subset: &[usize],
    core_pos: &[usize],
) -> WeightedGraph {
    let n = subset.len();
    let node_weight = vec![1u32; n];
    let mut ext_weight = vec![0i64; n];
    let mut adj: Vec<SmallVec<[(usize, i64); 6]>> = vec![SmallVec::new(); n];

    for (u, &node_id) in subset.iter().enumerate() {
        let core_u = tree.nodes[node_id].core_leaf;
        for &leg in &net.core_legs[core_u] {
            let w = net.leg_weight[leg];
            let [h0, h1] = net.leg_holders[leg];
            let other_core = if h0 == core_u { h1 } else { h0 };
            let other_u = if other_core != usize::MAX {
                core_pos[other_core]
            } else {
                usize::MAX
            };
            if other_u == usize::MAX {
                ext_weight[u] += w;
            } else if let Some(entry) = adj[u].iter_mut().find(|e| e.0 == other_u) {
                entry.1 += w;
            } else {
                adj[u].push((other_u, w));
            }
        }
        adj[u].sort_unstable_by_key(|&(v, _)| v);
    }

    WeightedGraph::from_edge_lists(node_weight, ext_weight, &adj)
}

#[inline(always)]
fn partition_objective(cut: i64, ext0: i64, ext1: i64, ext_mode: u8) -> i64 {
    match ext_mode {
        0 => (cut + ext0.max(ext1)) * 8 + cut,
        1 => (cut + ext0.max(ext1)) * 8 + (ext0 - ext1).abs() * 2 + cut,
        _ => cut * 8 + ext0.max(ext1),
    }
}

fn balance_bounds(total_w: u32, imbalance: f64) -> (u32, u32) {
    let half = (total_w as f64) * 0.5;
    let max_w =
        ((half * (1.0 + imbalance)).ceil() as u32).clamp(1, total_w.saturating_sub(1).max(1));
    let min_w = total_w.saturating_sub(max_w).max(1);
    (min_w.min(max_w), max_w)
}

fn bipartition_multilevel(
    root_graph: &WeightedGraph,
    cfg: TrialConfig,
    rng: &mut ChaCha8Rng,
) -> Vec<u8> {
    let total_w: u32 = root_graph.node_weight.iter().sum();
    let (min_w, max_w) = balance_bounds(total_w, cfg.imbalance);
    let max_super_w = (total_w / 6).max(2).min((max_w / 2).max(1));

    let mut levels: Vec<WeightedGraph> = Vec::new();
    let mut maps: Vec<Vec<usize>> = Vec::new();

    if root_graph.n > COARSE_TARGET {
        loop {
            let cur_ref = levels.last().unwrap_or(root_graph);
            let Some((next_g, map)) = coarsen_graph(cur_ref, max_super_w, rng) else {
                break;
            };
            let next_n = next_g.n;
            maps.push(map);
            levels.push(next_g);
            if next_n <= COARSE_TARGET {
                break;
            }
        }
    }

    let coarsest = levels.last().unwrap_or(root_graph);
    let mut sides = initial_bipartition(coarsest, min_w, max_w, cfg.ext_mode, rng);

    while levels.pop().is_some() {
        let map = maps.pop().expect("map matches level");
        let fine = levels.last().unwrap_or(root_graph);
        let mut fine_sides = vec![0u8; fine.n];
        for (u, &coarse_u) in map.iter().enumerate() {
            fine_sides[u] = sides[coarse_u];
        }
        fm_refine(fine, &mut fine_sides, min_w, max_w, cfg.ext_mode);
        sides = fine_sides;
    }

    sides
}

fn coarsen_graph(
    g: &WeightedGraph,
    max_super_w: u32,
    rng: &mut ChaCha8Rng,
) -> Option<(WeightedGraph, Vec<usize>)> {
    let mut order: Vec<usize> = (0..g.n).collect();
    for i in (1..g.n).rev() {
        let j = rng.random_range(0..=i);
        order.swap(i, j);
    }

    let mut map = vec![usize::MAX; g.n];
    let mut coarse_n = 0usize;
    for &u in &order {
        if map[u] != usize::MAX {
            continue;
        }
        let wu = g.node_weight[u];
        let mut best_v = usize::MAX;
        let mut best_score = i64::MIN;
        for (v, w) in g.neighbors(u) {
            if map[v] != usize::MAX {
                continue;
            }
            let combined = wu + g.node_weight[v];
            if combined > max_super_w {
                continue;
            }
            let score = (w.max(1) * 1024) / (combined as i64);
            if score > best_score || (score == best_score && v < best_v) {
                best_score = score;
                best_v = v;
            }
        }
        let cid = coarse_n;
        coarse_n += 1;
        map[u] = cid;
        if best_v != usize::MAX {
            map[best_v] = cid;
        }
    }

    if coarse_n * 100 > g.n * 85 {
        return None;
    }

    let mut c_weight = vec![0u32; coarse_n];
    let mut c_ext = vec![0i64; coarse_n];
    let mut c_adj: Vec<SmallVec<[(usize, i64); 8]>> = vec![SmallVec::new(); coarse_n];
    for u in 0..g.n {
        let cu = map[u];
        c_weight[cu] += g.node_weight[u];
        c_ext[cu] += g.ext_weight[u];
        for (v, w) in g.neighbors(u) {
            let cv = map[v];
            if cu != cv {
                c_adj[cu].push((cv, w));
            }
        }
    }

    for list in &mut c_adj {
        list.sort_unstable_by_key(|&(v, _)| v);
        let mut write = 0usize;
        for read in 0..list.len() {
            if write > 0 && list[write - 1].0 == list[read].0 {
                list[write - 1].1 += list[read].1;
            } else {
                list[write] = list[read];
                write += 1;
            }
        }
        list.truncate(write);
    }

    Some((WeightedGraph::from_edge_lists(c_weight, c_ext, &c_adj), map))
}

fn bfs_distances(g: &WeightedGraph, start: usize) -> Vec<u32> {
    let mut dist = vec![u32::MAX; g.n];
    let mut queue = Vec::with_capacity(g.n);
    dist[start] = 0;
    queue.push(start);
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let next_d = dist[u] + 1;
        for (v, _) in g.neighbors(u) {
            if dist[v] == u32::MAX {
                dist[v] = next_d;
                queue.push(v);
            }
        }
    }
    dist
}

fn farthest_vertex(dist: &[u32]) -> usize {
    let mut best = 0usize;
    let mut best_d = 0u32;
    for (v, &d) in dist.iter().enumerate() {
        if d != u32::MAX && d > best_d {
            best_d = d;
            best = v;
        }
    }
    best
}

fn best_prefix_partition(
    g: &WeightedGraph,
    order: &[usize],
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
) -> Vec<u8> {
    let total_w: u32 = g.node_weight.iter().sum();
    let total_ext: i64 = g.ext_weight.iter().sum();
    let mut in_left = vec![false; g.n];
    let mut w0 = 0u32;
    let mut ext0 = 0i64;
    let mut cut = 0i64;

    let mut best_k = 1usize;
    let mut best_balanced = false;
    let mut best_obj = i64::MAX;
    let mut best_imbalance = u32::MAX;

    for (idx, &u) in order.iter().enumerate() {
        if idx + 1 == g.n {
            break;
        }
        in_left[u] = true;
        w0 += g.node_weight[u];
        ext0 += g.ext_weight[u];
        for (v, w) in g.neighbors(u) {
            if in_left[v] {
                cut -= w;
            } else {
                cut += w;
            }
        }
        let ext1 = total_ext - ext0;
        let balanced = w0 >= min_w && w0 <= max_w;
        let obj = partition_objective(cut, ext0, ext1, ext_mode);
        let imb = w0.abs_diff(total_w / 2);
        let better = if balanced != best_balanced {
            balanced
        } else if balanced {
            obj < best_obj
        } else {
            imb < best_imbalance || (imb == best_imbalance && obj < best_obj)
        };
        if better {
            best_balanced = balanced;
            best_obj = obj;
            best_imbalance = imb;
            best_k = idx + 1;
        }
    }

    let mut sides = vec![1u8; g.n];
    for &u in &order[..best_k] {
        sides[u] = 0;
    }
    sides
}

fn greedy_graph_growing(
    g: &WeightedGraph,
    seed: usize,
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
) -> Vec<u8> {
    let total_w: u32 = g.node_weight.iter().sum();
    let total_ext: i64 = g.ext_weight.iter().sum();
    let mut in_left = vec![false; g.n];
    let mut deg_left = vec![0i64; g.n];
    let mut deg_right = vec![0i64; g.n];
    for (u, dr) in deg_right.iter_mut().enumerate() {
        for (_, w) in g.neighbors(u) {
            *dr += w;
        }
    }

    let mut order = Vec::with_capacity(g.n);
    let mut w0 = 0u32;
    let mut ext0 = 0i64;
    let mut cut = 0i64;

    let add_vertex = |u: usize,
                      in_left: &mut [bool],
                      deg_left: &mut [i64],
                      deg_right: &mut [i64],
                      w0: &mut u32,
                      ext0: &mut i64,
                      cut: &mut i64| {
        in_left[u] = true;
        *w0 += g.node_weight[u];
        *ext0 += g.ext_weight[u];
        *cut += deg_right[u] - deg_left[u];
        for (v, w) in g.neighbors(u) {
            deg_left[v] += w;
            deg_right[v] -= w;
        }
    };

    add_vertex(
        seed,
        &mut in_left,
        &mut deg_left,
        &mut deg_right,
        &mut w0,
        &mut ext0,
        &mut cut,
    );
    order.push(seed);

    let mut best_k = 1usize;
    let mut best_balanced = w0 >= min_w && w0 <= max_w;
    let mut best_obj = partition_objective(cut, ext0, total_ext - ext0, ext_mode);
    let mut best_imb = w0.abs_diff(total_w / 2);

    while order.len() + 1 < g.n && w0 < max_w {
        let mut best_v = usize::MAX;
        let mut best_has_edge = false;
        let mut best_v_obj = i64::MAX;
        for v in 0..g.n {
            if in_left[v] {
                continue;
            }
            let has_edge = deg_left[v] > 0;
            if best_has_edge && !has_edge {
                continue;
            }
            let ncut = cut + deg_right[v] - deg_left[v];
            let next0 = ext0 + g.ext_weight[v];
            let nobj = partition_objective(ncut, next0, total_ext - next0, ext_mode);
            if (!best_has_edge && has_edge) || nobj < best_v_obj {
                best_has_edge = has_edge;
                best_v_obj = nobj;
                best_v = v;
            }
        }
        if best_v == usize::MAX {
            break;
        }
        add_vertex(
            best_v,
            &mut in_left,
            &mut deg_left,
            &mut deg_right,
            &mut w0,
            &mut ext0,
            &mut cut,
        );
        order.push(best_v);

        let balanced = w0 >= min_w && w0 <= max_w;
        let obj = partition_objective(cut, ext0, total_ext - ext0, ext_mode);
        let imb = w0.abs_diff(total_w / 2);
        let better = if balanced != best_balanced {
            balanced
        } else if balanced {
            obj < best_obj
        } else {
            imb < best_imb || (imb == best_imb && obj < best_obj)
        };
        if better {
            best_balanced = balanced;
            best_obj = obj;
            best_imb = imb;
            best_k = order.len();
        }
    }

    let mut sides = vec![1u8; g.n];
    for &u in &order[..best_k] {
        sides[u] = 0;
    }
    sides
}

fn evaluate_partition(
    g: &WeightedGraph,
    sides: &[u8],
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
) -> (bool, i64, i64) {
    let mut w0 = 0u32;
    let mut ext0 = 0i64;
    let mut ext1 = 0i64;
    let mut cut_twice = 0i64;
    for u in 0..g.n {
        if sides[u] == 0 {
            w0 += g.node_weight[u];
            ext0 += g.ext_weight[u];
        } else {
            ext1 += g.ext_weight[u];
        }
        for (v, w) in g.neighbors(u) {
            if sides[u] != sides[v] {
                cut_twice += w;
            }
        }
    }
    let cut = cut_twice / 2;
    let balanced = w0 >= min_w && w0 <= max_w;
    let obj = partition_objective(cut, ext0, ext1, ext_mode);
    (balanced, obj, cut)
}

fn initial_bipartition(
    g: &WeightedGraph,
    min_w: u32,
    max_w: u32,
    ext_mode: u8,
    rng: &mut ChaCha8Rng,
) -> Vec<u8> {
    let d0 = bfs_distances(g, 0);
    let s = farthest_vertex(&d0);
    let ds = bfs_distances(g, s);
    let t = farthest_vertex(&ds);
    let dt = bfs_distances(g, t);

    let mut sweep1: Vec<usize> = (0..g.n).collect();
    sweep1.sort_by_key(|&v| {
        let a = if ds[v] == u32::MAX {
            i64::MAX / 4
        } else {
            ds[v] as i64
        };
        let b = if dt[v] == u32::MAX {
            i64::MAX / 4
        } else {
            dt[v] as i64
        };
        (a - b, a, v)
    });

    let mid_seed = (0..g.n)
        .max_by_key(|&v| {
            let a = if ds[v] == u32::MAX { 0 } else { ds[v] };
            let b = if dt[v] == u32::MAX { 0 } else { dt[v] };
            (a.min(b), Reverse(v))
        })
        .unwrap_or(0);
    let dm = bfs_distances(g, mid_seed);
    let s2 = farthest_vertex(&dm);
    let ds2 = bfs_distances(g, s2);
    let mut sweep2: Vec<usize> = (0..g.n).collect();
    sweep2.sort_by_key(|&v| (ds2[v], v));

    let r_seed = rng.random_range(0..g.n);
    let mut rand_order: Vec<usize> = (0..g.n).collect();
    for i in (1..g.n).rev() {
        let j = rng.random_range(0..=i);
        rand_order.swap(i, j);
    }

    let mut candidates = [
        best_prefix_partition(g, &sweep1, min_w, max_w, ext_mode),
        best_prefix_partition(g, &sweep2, min_w, max_w, ext_mode),
        greedy_graph_growing(g, s, min_w, max_w, ext_mode),
        greedy_graph_growing(g, r_seed, min_w, max_w, ext_mode),
        best_prefix_partition(g, &rand_order, min_w, max_w, ext_mode),
    ];

    let mut best_idx = 0usize;
    let mut best_eval = (false, i64::MAX, i64::MAX);
    for (idx, cand) in candidates.iter_mut().enumerate() {
        fm_refine(g, cand, min_w, max_w, ext_mode);
        let eval = evaluate_partition(g, cand, min_w, max_w, ext_mode);
        let better = if eval.0 != best_eval.0 {
            eval.0
        } else {
            (eval.1, eval.2) < (best_eval.1, best_eval.2)
        };
        if idx == 0 || better {
            best_eval = eval;
            best_idx = idx;
        }
    }
    std::mem::take(&mut candidates[best_idx])
}

struct FmState {
    w0: u32,
    ext0: i64,
    ext1: i64,
    cut: i64,
    deg_same: Vec<i64>,
    deg_other: Vec<i64>,
}

impl FmState {
    fn new(g: &WeightedGraph, sides: &[u8]) -> Self {
        let mut w0 = 0u32;
        let mut ext0 = 0i64;
        let mut ext1 = 0i64;
        let mut deg_same = vec![0i64; g.n];
        let mut deg_other = vec![0i64; g.n];
        let mut cut_twice = 0i64;

        for u in 0..g.n {
            if sides[u] == 0 {
                w0 += g.node_weight[u];
                ext0 += g.ext_weight[u];
            } else {
                ext1 += g.ext_weight[u];
            }
            for (v, w) in g.neighbors(u) {
                if sides[u] == sides[v] {
                    deg_same[u] += w;
                } else {
                    deg_other[u] += w;
                    cut_twice += w;
                }
            }
        }
        Self {
            w0,
            ext0,
            ext1,
            cut: cut_twice / 2,
            deg_same,
            deg_other,
        }
    }

    fn flip(&mut self, g: &WeightedGraph, sides: &mut [u8], u: usize) {
        let wu = g.node_weight[u];
        let eu = g.ext_weight[u];
        if sides[u] == 0 {
            sides[u] = 1;
            self.w0 -= wu;
            self.ext0 -= eu;
            self.ext1 += eu;
        } else {
            sides[u] = 0;
            self.w0 += wu;
            self.ext0 += eu;
            self.ext1 -= eu;
        }
        self.cut += self.deg_same[u] - self.deg_other[u];
        std::mem::swap(&mut self.deg_same[u], &mut self.deg_other[u]);
        let new_side = sides[u];
        for (v, w) in g.neighbors(u) {
            if sides[v] == new_side {
                self.deg_same[v] += w;
                self.deg_other[v] -= w;
            } else {
                self.deg_same[v] -= w;
                self.deg_other[v] += w;
            }
        }
    }
}

fn fm_refine(g: &WeightedGraph, sides: &mut [u8], min_w: u32, max_w: u32, ext_mode: u8) {
    if g.n <= 2 {
        return;
    }
    let total_w = g.node_weight.iter().sum::<u32>();
    let total_ext = g.ext_weight.iter().sum::<i64>();
    let mut state = FmState::new(g, sides);
    let mut locked = vec![false; g.n];
    let max_moves = if g.n > 64 { 64 } else { g.n };
    let mut moves = Vec::with_capacity(max_moves);

    for _ in 0..MAX_FM_PASSES {
        locked.fill(false);
        moves.clear();

        let mut best_balanced = state.w0 >= min_w && state.w0 <= max_w;
        let mut best_obj = partition_objective(state.cut, state.ext0, state.ext1, ext_mode);
        let mut best_cut = state.cut;
        let mut best_step = 0usize;
        let mut no_improve = 0usize;

        for _ in 0..max_moves {
            let cur_balanced = state.w0 >= min_w && state.w0 <= max_w;
            let cur_imb = min_w
                .saturating_sub(state.w0)
                .max(state.w0.saturating_sub(max_w));

            let mut pick = usize::MAX;
            let mut pick_obj = i64::MAX;
            let mut pick_cut = i64::MAX;

            for v in 0..g.n {
                if locked[v] {
                    continue;
                }
                if g.n > 64 && cur_balanced && state.deg_other[v] == 0 && g.ext_weight[v] == 0 {
                    continue;
                }
                let wv = g.node_weight[v];
                let nw0 = if sides[v] == 0 {
                    state.w0 - wv
                } else {
                    state.w0 + wv
                };
                if nw0 == 0 || nw0 == total_w {
                    continue;
                }
                if cur_balanced {
                    if nw0 < min_w || nw0 > max_w {
                        continue;
                    }
                } else {
                    let nimb = min_w.saturating_sub(nw0).max(nw0.saturating_sub(max_w));
                    if nimb >= cur_imb {
                        continue;
                    }
                }

                let ncut = state.cut + state.deg_same[v] - state.deg_other[v];
                let next0 = if sides[v] == 0 {
                    state.ext0 - g.ext_weight[v]
                } else {
                    state.ext0 + g.ext_weight[v]
                };
                let nobj = partition_objective(ncut, next0, total_ext - next0, ext_mode);
                if (nobj, ncut) < (pick_obj, pick_cut) {
                    pick = v;
                    pick_obj = nobj;
                    pick_cut = ncut;
                }
            }

            if pick == usize::MAX {
                break;
            }
            state.flip(g, sides, pick);
            locked[pick] = true;
            moves.push(pick);

            let now_balanced = state.w0 >= min_w && state.w0 <= max_w;
            let cur_obj = partition_objective(state.cut, state.ext0, state.ext1, ext_mode);
            let improved = if now_balanced != best_balanced {
                now_balanced
            } else {
                (cur_obj, state.cut) < (best_obj, best_cut)
            };
            if improved {
                best_balanced = now_balanced;
                best_obj = cur_obj;
                best_cut = state.cut;
                best_step = moves.len();
                no_improve = 0;
            } else {
                no_improve += 1;
                if no_improve >= FM_NO_IMPROVE_LIMIT && now_balanced {
                    break;
                }
            }
        }

        for &u in moves[best_step..].iter().rev() {
            state.flip(g, sides, u);
        }
        if best_step == 0 {
            break;
        }
    }
}
