//! Recursive hypergraph bipartitioning and bounded subtree reconfiguration
//! for tensor-network contraction planning.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::partition::{PartitionScratch, TrialConfig, bipartition_multilevel};
use super::plan::{ContractionPlan, TensorMeta, contract_meta};
#[cfg(debug_assertions)]
use super::reconf::debug_assert_valid_plan;
use super::reconf::{
    CoreTree, LEAF_EXACT_LIMIT, contract_subset_exact_or_greedy,
    contract_subset_exact_or_greedy_with_scratch, emit_tree_pairs, is_better_cost,
    merge_roots_greedy, reconfigure_tree,
};
use super::treesa::{TREESA_PEAK_THRESHOLD, build_min_fill_core_tree, optimize_component_treesa};

const LOG_SCALE: f64 = 1024.0;
const RECONF_TOP_TREES: usize = 4;
const HYPERCUT_SEED: u64 = 0x517C_C1B7_2722_0A95;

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

/// Deferred TreeSA state carried past the HyperCut first stage so callers
/// comparing plain against fused networks run TreeSA once on the winning network only.
pub(super) struct PendingTreeSa {
    simplified: SimplifiedNetwork,
    components: Vec<ComponentStage1>,
    greedy_peak: u128,
    greedy_total: u128,
}

#[derive(Clone)]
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
    let simplified = simplify_metas(metas)?;
    let (plan, pending) = plan_hypercut_reconf_from_simplified(metas, simplified, greedy);
    if let Some(pending) = pending
        && let Some(improved) = finish_pending_treesa(metas, pending)
    {
        return Some(improved);
    }
    Some(plan)
}

/// First stage of HyperCut starting from a precomputed [`SimplifiedNetwork`].
pub(super) fn plan_hypercut_reconf_from_simplified(
    metas: &[TensorMeta],
    simplified: SimplifiedNetwork,
    greedy: &ContractionPlan,
) -> (ContractionPlan, Option<PendingTreeSa>) {
    let components = connected_components(&simplified);
    let mut stage1: Vec<ComponentStage1> = Vec::with_capacity(components.len());
    for comp in components {
        if comp.len() < 2 {
            continue;
        }
        stage1.push(plan_component_stage1(&simplified, &comp, greedy));
    }
    emit_stage1(metas, simplified, stage1, greedy)
}

/// Run the HyperCut first stage once for two networks whose [`SimplifiedNetwork`]s are
/// structurally identical, emitting plans and deferred TreeSA states for both.
pub(super) fn plan_hypercut_reconf_shared_pair(
    metas_a: &[TensorMeta],
    simp_a: SimplifiedNetwork,
    greedy_a: &ContractionPlan,
    metas_b: &[TensorMeta],
    simp_b: SimplifiedNetwork,
    greedy_b: &ContractionPlan,
) -> (
    (ContractionPlan, Option<PendingTreeSa>),
    (ContractionPlan, Option<PendingTreeSa>),
) {
    debug_assert!(simp_a.structurally_eq(&simp_b));
    let components = connected_components(&simp_a);
    let mut stage1_a: Vec<ComponentStage1> = Vec::with_capacity(components.len());
    let mut stage1_b: Vec<ComponentStage1> = Vec::with_capacity(components.len());
    for comp in components {
        if comp.len() < 2 {
            continue;
        }
        let comp_a = plan_component_stage1(&simp_a, &comp, greedy_a);
        let best_b = select_best_refined(&comp_a.refined, greedy_b);
        stage1_b.push(ComponentStage1 {
            refined: comp_a.refined.clone(),
            best_idx: best_b,
        });
        stage1_a.push(comp_a);
    }
    let out_a = emit_stage1(metas_a, simp_a, stage1_a, greedy_a);
    let out_b = emit_stage1(metas_b, simp_b, stage1_b, greedy_b);
    (out_a, out_b)
}

fn emit_stage1(
    metas: &[TensorMeta],
    mut simplified: SimplifiedNetwork,
    stage1: Vec<ComponentStage1>,
    greedy: &ContractionPlan,
) -> (ContractionPlan, Option<PendingTreeSa>) {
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
    (plan, pending)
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
    pub(super) leg_holders: Vec<[usize; 2]>,
}

impl SimplifiedNetwork {
    /// Exact structural equality of the simplified core graph passed into HyperCut.
    pub(super) fn structurally_eq(&self, other: &Self) -> bool {
        self.core_legs == other.core_legs
            && self.core_elems == other.core_elems
            && self.leg_dim == other.leg_dim
            && self.leg_holders == other.leg_holders
    }
}

/// Simplify `metas` into a core network when it has more than two tensors and
/// obeys the degree-2 pairwise-leg invariant.
pub(super) fn simplify_metas(metas: &[TensorMeta]) -> Option<SimplifiedNetwork> {
    if metas.len() <= 2 {
        return None;
    }
    simplify_network(metas)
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

fn select_best_refined(refined: &[CoreTree], greedy: &ContractionPlan) -> usize {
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
    best_idx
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

    let best_idx = select_best_refined(&refined, greedy);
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
    let mut scratch = PartitionScratch::new(net.core_slots.len());
    let roots = recurse_bipartition(net, &mut tree, &all_nodes, cfg, rng, &mut scratch);
    tree.root = if roots.len() == 1 {
        roots[0]
    } else {
        contract_subset_exact_or_greedy_with_scratch(
            &mut tree,
            &roots,
            &net.leg_dim,
            &mut scratch.dp,
        )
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
    scratch: &mut PartitionScratch,
) -> Vec<usize> {
    if subset.len() <= 1 {
        return subset.to_vec();
    }

    let disconnected = induced_components_if_split(net, tree, subset, scratch);
    let should_partition = disconnected.is_none() && subset.len() > LEAF_EXACT_LIMIT;
    if should_partition {
        build_induced_graph(net, tree, subset, scratch);
    }
    for &node_id in subset {
        scratch.pos[tree.nodes[node_id].core_leaf] = usize::MAX;
    }

    if let Some(sub_comps) = disconnected {
        let mut roots = Vec::with_capacity(sub_comps.len());
        for sub in sub_comps {
            let sub_roots = recurse_bipartition(net, tree, &sub, cfg, rng, scratch);
            debug_assert_eq!(sub_roots.len(), 1);
            roots.push(sub_roots[0]);
        }
        return roots;
    }
    if !should_partition {
        return vec![contract_subset_exact_or_greedy_with_scratch(
            tree,
            subset,
            &net.leg_dim,
            &mut scratch.dp,
        )];
    }

    let sides = bipartition_multilevel(scratch, cfg, rng);

    let mut left = Vec::with_capacity(subset.len());
    let mut right = Vec::with_capacity(subset.len());
    for (&node_id, &side) in subset.iter().zip(sides) {
        if side == 0 {
            left.push(node_id);
        } else {
            right.push(node_id);
        }
    }
    if left.is_empty() || right.is_empty() {
        let mid = subset.len() / 2;
        left.clear();
        left.extend_from_slice(&subset[..mid]);
        right.clear();
        right.extend_from_slice(&subset[mid..]);
    }

    let mut roots = recurse_bipartition(net, tree, &left, cfg, rng, scratch);
    let right_roots = recurse_bipartition(net, tree, &right, cfg, rng, scratch);
    roots.extend(right_roots);

    if roots.len() == 2 {
        vec![tree.push_internal(roots[0], roots[1], &net.leg_dim)]
    } else {
        vec![contract_subset_exact_or_greedy_with_scratch(
            tree,
            &roots,
            &net.leg_dim,
            &mut scratch.dp,
        )]
    }
}

/// Populate `scratch.pos[tree.nodes[node_id].core_leaf] = idx` for `subset` and
/// return `None` when the induced subgraph is connected (avoiding allocations),
/// or `Some(components)` when it splits into multiple components.
fn induced_components_if_split(
    net: &SimplifiedNetwork,
    tree: &CoreTree,
    subset: &[usize],
    scratch: &mut PartitionScratch,
) -> Option<Vec<Vec<usize>>> {
    let n_sub = subset.len();
    for (idx, &node_id) in subset.iter().enumerate() {
        scratch.pos[tree.nodes[node_id].core_leaf] = idx;
    }

    scratch.ic_visited.clear();
    scratch.ic_visited.resize(n_sub, false);
    scratch.ic_stack.clear();

    scratch.ic_visited[0] = true;
    scratch.ic_stack.push(0);
    let mut reached = 0usize;
    while let Some(i) = scratch.ic_stack.pop() {
        reached += 1;
        let core_u = tree.nodes[subset[i]].core_leaf;
        for &leg in &net.core_legs[core_u] {
            let [h0, h1] = net.leg_holders[leg];
            let other_core = if h0 == core_u { h1 } else { h0 };
            if other_core != usize::MAX {
                let other_idx = scratch.pos[other_core];
                if other_idx != usize::MAX && !scratch.ic_visited[other_idx] {
                    scratch.ic_visited[other_idx] = true;
                    scratch.ic_stack.push(other_idx);
                }
            }
        }
    }
    if reached == n_sub {
        return None;
    }

    let mut first = Vec::with_capacity(reached);
    for (i, &vis) in scratch.ic_visited[..n_sub].iter().enumerate() {
        if vis {
            first.push(subset[i]);
        }
    }
    first.sort_unstable();
    let mut comps = vec![first];

    for start in 1..n_sub {
        if scratch.ic_visited[start] {
            continue;
        }
        scratch.ic_visited[start] = true;
        scratch.ic_stack.push(start);
        let mut comp = Vec::new();
        while let Some(i) = scratch.ic_stack.pop() {
            comp.push(subset[i]);
            let core_u = tree.nodes[subset[i]].core_leaf;
            for &leg in &net.core_legs[core_u] {
                let [h0, h1] = net.leg_holders[leg];
                let other_core = if h0 == core_u { h1 } else { h0 };
                if other_core != usize::MAX {
                    let other_idx = scratch.pos[other_core];
                    if other_idx != usize::MAX && !scratch.ic_visited[other_idx] {
                        scratch.ic_visited[other_idx] = true;
                        scratch.ic_stack.push(other_idx);
                    }
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    Some(comps)
}

fn build_induced_graph(
    net: &SimplifiedNetwork,
    tree: &CoreTree,
    subset: &[usize],
    scratch: &mut PartitionScratch,
) {
    let n = subset.len();
    scratch.root_graph.node_weight.clear();
    scratch.root_graph.node_weight.resize(n, 1);
    scratch.root_graph.ext_weight.clear();
    scratch.root_graph.ext_weight.resize(n, 0);
    if scratch.adj_tmp.len() < n {
        scratch.adj_tmp.resize_with(n, SmallVec::new);
    }
    for list in &mut scratch.adj_tmp[..n] {
        list.clear();
    }

    for (u, &node_id) in subset.iter().enumerate() {
        let core_u = tree.nodes[node_id].core_leaf;
        for &leg in &net.core_legs[core_u] {
            let w = net.leg_weight[leg];
            let [h0, h1] = net.leg_holders[leg];
            let other_core = if h0 == core_u { h1 } else { h0 };
            let other_u = if other_core != usize::MAX {
                scratch.pos[other_core]
            } else {
                usize::MAX
            };
            if other_u == usize::MAX {
                scratch.root_graph.ext_weight[u] += w;
            } else if let Some(entry) = scratch.adj_tmp[u].iter_mut().find(|e| e.0 == other_u) {
                entry.1 += w;
            } else {
                scratch.adj_tmp[u].push((other_u, w));
            }
        }
        if scratch.adj_tmp[u].len() > 1 {
            scratch.adj_tmp[u].sort_unstable_by_key(|&(v, _)| v);
        }
    }

    scratch.root_graph.fill_from_edge_lists(n, &scratch.adj_tmp);
}
