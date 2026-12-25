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

const LOG_SCALE: f64 = 1024.0;
const LEAF_EXACT_LIMIT: usize = 8;
const COARSE_TARGET: usize = 24;
const MAX_FM_PASSES: usize = 6;
const FM_NO_IMPROVE_LIMIT: usize = 12;
const RECONF_MAX_LEAVES: usize = 8;
const RECONF_HOT_NODES: usize = 64;
const RECONF_SWEEPS: usize = 2;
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

/// Plan a contraction tree via non-expanding simplification, multi-level
/// recursive bipartitioning, and bounded subtree reconfiguration.
///
/// Returns `None` when the network is too small to benefit or violates the
/// degree-2 pairwise-leg invariant.
pub(super) fn plan_hypercut_reconf(
    metas: &[TensorMeta],
    greedy: &ContractionPlan,
) -> Option<ContractionPlan> {
    if metas.len() <= 2 {
        return None;
    }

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
        let tree = plan_component(&simplified, &comp, greedy);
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
struct SimplifiedNetwork {
    simp_pairs: Vec<(usize, usize)>,
    simp_peak: u128,
    simp_total: u128,
    core_slots: Vec<usize>,
    core_legs: Vec<SmallVec<[usize; 8]>>,
    core_elems: Vec<u128>,
    leg_dim: Vec<usize>,
    leg_weight: Vec<i64>,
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

#[derive(Clone)]
struct TreeNode {
    children: Option<(usize, usize)>,
    parent: usize,
    leaf_count: usize,
    core_leaf: usize,
    elems: u128,
    flops: f64,
    legs: SmallVec<[usize; 8]>,
}

#[derive(Clone)]
struct CoreTree {
    nodes: Vec<TreeNode>,
    root: usize,
    peak: u128,
    flops: f64,
    total: u128,
}

impl CoreTree {
    fn from_leaves(net: &SimplifiedNetwork, comp: &[usize]) -> Self {
        let mut nodes = Vec::with_capacity(comp.len() * 2);
        for &core_idx in comp {
            nodes.push(TreeNode {
                children: None,
                parent: usize::MAX,
                leaf_count: 1,
                core_leaf: core_idx,
                elems: net.core_elems[core_idx],
                flops: 0.0,
                legs: net.core_legs[core_idx].clone(),
            });
        }
        Self {
            nodes,
            root: 0,
            peak: 0,
            flops: 0.0,
            total: 0,
        }
    }

    fn push_internal(&mut self, left: usize, right: usize, leg_dim: &[usize]) -> usize {
        let id = self.nodes.len();
        let node = make_internal_node(&self.nodes[left], &self.nodes[right], left, right, leg_dim);
        self.nodes[left].parent = id;
        self.nodes[right].parent = id;
        self.nodes.push(node);
        id
    }

    fn recompute_stats(&mut self) {
        let mut peak = 0u128;
        let mut flops = 0.0f64;
        let mut total = 0u128;
        for node in &self.nodes {
            if node.children.is_some() {
                peak = peak.max(node.elems);
                flops += node.flops;
                total = total.saturating_add(node.elems);
            }
        }
        self.peak = peak;
        self.flops = flops;
        self.total = total;
    }
}

fn make_internal_node(
    a: &TreeNode,
    b: &TreeNode,
    left: usize,
    right: usize,
    leg_dim: &[usize],
) -> TreeNode {
    let mut legs: SmallVec<[usize; 8]> = SmallVec::new();
    let mut elems = 1u128;
    let mut log_elems = 0.0f64;
    let mut shared_f64 = 1.0f64;
    let mut shared_log = 0.0f64;

    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < a.legs.len() && ib < b.legs.len() {
        let la = a.legs[ia];
        let lb = b.legs[ib];
        if la == lb {
            let dim = leg_dim[la];
            shared_f64 *= dim as f64;
            shared_log += (dim.max(1) as f64).log2();
            ia += 1;
            ib += 1;
        } else if la < lb {
            let dim = leg_dim[la];
            legs.push(la);
            elems = elems.saturating_mul(dim as u128);
            log_elems += (dim.max(1) as f64).log2();
            ia += 1;
        } else {
            let dim = leg_dim[lb];
            legs.push(lb);
            elems = elems.saturating_mul(dim as u128);
            log_elems += (dim.max(1) as f64).log2();
            ib += 1;
        }
    }
    for &la in &a.legs[ia..] {
        let dim = leg_dim[la];
        legs.push(la);
        elems = elems.saturating_mul(dim as u128);
        log_elems += (dim.max(1) as f64).log2();
    }
    for &lb in &b.legs[ib..] {
        let dim = leg_dim[lb];
        legs.push(lb);
        elems = elems.saturating_mul(dim as u128);
        log_elems += (dim.max(1) as f64).log2();
    }

    let flops = if elems < u128::MAX && shared_log < 900.0 {
        (elems as f64) * shared_f64
    } else {
        (log_elems + shared_log).exp2()
    };

    TreeNode {
        children: Some((left, right)),
        parent: usize::MAX,
        leaf_count: a.leaf_count + b.leaf_count,
        core_leaf: usize::MAX,
        elems,
        flops,
        legs,
    }
}

#[inline(always)]
fn is_better_cost(
    a_peak: u128,
    a_flops: f64,
    a_total: u128,
    b_peak: u128,
    b_flops: f64,
    b_total: u128,
) -> bool {
    if a_peak != b_peak {
        return a_peak < b_peak;
    }
    if a_flops < b_flops * (1.0 - 1e-12) {
        return true;
    }
    if b_flops < a_flops * (1.0 - 1e-12) {
        return false;
    }
    a_total < b_total
}

fn plan_component(net: &SimplifiedNetwork, comp: &[usize], greedy: &ContractionPlan) -> CoreTree {
    if comp.len() <= LEAF_EXACT_LIMIT {
        let mut tree = CoreTree::from_leaves(net, comp);
        let leaves: Vec<usize> = (0..comp.len()).collect();
        tree.root = contract_subset_exact_or_greedy(&mut tree, &leaves, &net.leg_dim);
        tree.recompute_stats();
        return tree;
    }

    let core_greedy = build_greedy_core_tree(net, comp);

    let run_trial = |idx: usize| -> CoreTree {
        let (imbalance, ext_mode, seed_offset) = TRIALS[idx];
        let cfg = TrialConfig {
            imbalance,
            ext_mode,
        };
        let seed = HYPERCUT_SEED ^ (seed_offset << 32) ^ (comp.len() as u64);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        build_hypercut_tree(net, comp, cfg, &mut rng)
    };

    #[cfg(feature = "parallel")]
    let mut candidates: Vec<CoreTree> = if crate::backend::serial_kernels() {
        (0..TRIALS.len()).map(run_trial).collect()
    } else {
        (0..TRIALS.len()).into_par_iter().map(run_trial).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let mut candidates: Vec<CoreTree> = (0..TRIALS.len()).map(run_trial).collect();

    candidates.push(core_greedy);

    let mut ranked: Vec<usize> = (0..candidates.len()).collect();
    ranked.sort_by(|&a, &b| {
        let ta = &candidates[a];
        let tb = &candidates[b];
        ta.peak
            .cmp(&tb.peak)
            .then_with(|| ta.flops.total_cmp(&tb.flops))
            .then_with(|| ta.total.cmp(&tb.total))
            .then_with(|| a.cmp(&b))
    });

    let mut selected_indices: Vec<usize> = Vec::with_capacity(RECONF_TOP_TREES);
    for &idx in &ranked {
        if selected_indices.len() >= RECONF_TOP_TREES {
            break;
        }
        let cand = &candidates[idx];
        let dup = selected_indices.iter().any(|&kept| {
            let t = &candidates[kept];
            t.peak == cand.peak
                && t.total == cand.total
                && (t.flops - cand.flops).abs() <= t.flops.max(1.0) * 1e-12
        });
        if !dup || selected_indices.is_empty() {
            selected_indices.push(idx);
        }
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
    refined
        .into_iter()
        .nth(best_idx)
        .expect("at least one tree")
}

fn build_greedy_core_tree(net: &SimplifiedNetwork, comp: &[usize]) -> CoreTree {
    let mut tree = CoreTree::from_leaves(net, comp);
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
    let mut tree = CoreTree::from_leaves(net, comp);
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

struct ExactDpResult {
    peak: u128,
    flops: f64,
    total: u128,
    split: [u8; 256],
}

fn solve_exact_dp(tree: &CoreTree, leaves: &[usize], leg_dim: &[usize]) -> Option<ExactDpResult> {
    let k = leaves.len();
    debug_assert!((2..=8).contains(&k));

    let mut tagged: SmallVec<[(usize, u8); 64]> = SmallVec::new();
    for (idx, &node_id) in leaves.iter().enumerate() {
        for &leg in &tree.nodes[node_id].legs {
            tagged.push((leg, idx as u8));
        }
    }
    tagged.sort_unstable_by_key(|&(leg, _)| leg);

    let mut ext_prod = [1u128; 8];
    let mut ext_log = [0.0f64; 8];
    let mut pair_shared = [[1u128; 8]; 8];
    let mut pair_log = [[0.0f64; 8]; 8];
    let mut adj_mask = [0u8; 8];

    let mut p = 0usize;
    while p < tagged.len() {
        let (leg, i) = tagged[p];
        let dim = leg_dim[leg];
        let lg = (dim.max(1) as f64).log2();
        if p + 1 < tagged.len() && tagged[p + 1].0 == leg {
            let j = tagged[p + 1].1 as usize;
            let iu = i as usize;
            pair_shared[iu][j] = pair_shared[iu][j].saturating_mul(dim as u128);
            pair_shared[j][iu] = pair_shared[iu][j];
            pair_log[iu][j] += lg;
            pair_log[j][iu] = pair_log[iu][j];
            adj_mask[iu] |= 1u8 << j;
            adj_mask[j] |= 1u8 << iu;
            p += 2;
        } else {
            let iu = i as usize;
            ext_prod[iu] = ext_prod[iu].saturating_mul(dim as u128);
            ext_log[iu] += lg;
            p += 1;
        }
    }

    let n_masks = 1usize << k;
    let mut adj_union = [0u8; 256];
    let mut ext_m = [1u128; 256];
    let mut ext_log_m = [0.0f64; 256];
    let mut out_elems = [1u128; 256];
    let mut out_log = [0.0f64; 256];
    let mut out_f64 = [1.0f64; 256];

    for mask in 1..n_masks {
        let lsb = mask & mask.wrapping_neg();
        let bit = lsb.trailing_zeros() as usize;
        let prev = mask ^ lsb;
        adj_union[mask] = adj_union[prev] | adj_mask[bit];
        ext_m[mask] = ext_m[prev].saturating_mul(ext_prod[bit]);
        ext_log_m[mask] = ext_log_m[prev] + ext_log[bit];

        let mut elems = ext_m[mask];
        let mut lg = ext_log_m[mask];
        let mut rem = mask;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let mut cross = (adj_mask[i] as usize) & !mask;
            while cross != 0 {
                let j = cross.trailing_zeros() as usize;
                cross &= cross - 1;
                elems = elems.saturating_mul(pair_shared[i][j]);
                lg += pair_log[i][j];
            }
        }
        out_elems[mask] = elems;
        out_log[mask] = lg;
        out_f64[mask] = if elems < u128::MAX {
            elems as f64
        } else {
            lg.exp2()
        };
    }

    let (mut dp_peak, mut dp_flops, mut dp_total, mut dp_split) = (
        [u128::MAX; 256],
        [f64::INFINITY; 256],
        [u128::MAX; 256],
        [0u8; 256],
    );
    for i in 0..k {
        let m = 1usize << i;
        (dp_peak[m], dp_flops[m], dp_total[m]) = (0, 0.0, 0);
    }

    for mask in 1..n_masks {
        if mask.count_ones() < 2 {
            continue;
        }
        let (mut best_peak, mut best_flops, mut best_total, mut best_sub) =
            (u128::MAX, f64::INFINITY, u128::MAX, 0u8);
        let (mask_elems, mask_log, mask_f64) = (out_elems[mask], out_log[mask], out_f64[mask]);
        let rest = mask ^ (1usize << (usize::BITS - 1 - mask.leading_zeros()));
        let mut sub = rest;
        while sub > 0 {
            let other = mask ^ sub;
            let (sub_peak, other_peak) = (dp_peak[sub], dp_peak[other]);
            if sub_peak != u128::MAX
                && other_peak != u128::MAX
                && (adj_union[sub] & (other as u8)) != 0
            {
                let cand_peak = sub_peak.max(other_peak).max(mask_elems);
                if cand_peak <= best_peak {
                    let log_sum = out_log[sub] + out_log[other] + mask_log;
                    let step_flops = if log_sum < 900.0 {
                        (out_f64[sub] * out_f64[other] * mask_f64).sqrt()
                    } else {
                        (0.5 * log_sum).exp2()
                    };
                    let cand_flops = dp_flops[sub] + dp_flops[other] + step_flops;
                    let cand_total = dp_total[sub]
                        .saturating_add(dp_total[other])
                        .saturating_add(mask_elems);
                    if is_better_cost(
                        cand_peak, cand_flops, cand_total, best_peak, best_flops, best_total,
                    ) {
                        (best_peak, best_flops, best_total, best_sub) =
                            (cand_peak, cand_flops, cand_total, sub as u8);
                    }
                }
            }
            sub = (sub - 1) & rest;
        }
        (
            dp_peak[mask],
            dp_flops[mask],
            dp_total[mask],
            dp_split[mask],
        ) = (best_peak, best_flops, best_total, best_sub);
    }

    let full = n_masks - 1;
    if dp_peak[full] == u128::MAX {
        return None;
    }
    Some(ExactDpResult {
        peak: dp_peak[full],
        flops: dp_flops[full],
        total: dp_total[full],
        split: dp_split,
    })
}

fn build_from_dp_new(
    tree: &mut CoreTree,
    leaves: &[usize],
    split: &[u8; 256],
    mask: usize,
    leg_dim: &[usize],
) -> usize {
    if mask.count_ones() == 1 {
        return leaves[mask.trailing_zeros() as usize];
    }
    let left_mask = split[mask] as usize;
    let right_mask = mask ^ left_mask;
    let left = build_from_dp_new(tree, leaves, split, left_mask, leg_dim);
    let right = build_from_dp_new(tree, leaves, split, right_mask, leg_dim);
    tree.push_internal(left, right, leg_dim)
}

fn contract_subset_exact_or_greedy(
    tree: &mut CoreTree,
    roots: &[usize],
    leg_dim: &[usize],
) -> usize {
    if roots.len() == 1 {
        return roots[0];
    }
    if roots.len() == 2 {
        return tree.push_internal(roots[0], roots[1], leg_dim);
    }
    if roots.len() <= LEAF_EXACT_LIMIT
        && let Some(dp) = solve_exact_dp(tree, roots, leg_dim)
    {
        let full = (1usize << roots.len()) - 1;
        return build_from_dp_new(tree, roots, &dp.split, full, leg_dim);
    }
    merge_roots_greedy(tree, roots, leg_dim)
}

fn merge_roots_greedy(tree: &mut CoreTree, roots: &[usize], leg_dim: &[usize]) -> usize {
    type GreedyHeap = BinaryHeap<Reverse<(u128, u64, Reverse<usize>, Reverse<usize>)>>;

    let mut leg_holders = vec![[usize::MAX; 2]; leg_dim.len()];
    let mut live = vec![false; tree.nodes.len() + roots.len()];
    let mut heap: GreedyHeap = BinaryHeap::new();

    let enqueue_node = |nid: usize,
                        tree: &CoreTree,
                        live: &[bool],
                        leg_holders: &mut [[usize; 2]],
                        heap: &mut GreedyHeap| {
        let node = &tree.nodes[nid];
        let mut others: SmallVec<[(usize, u128); 8]> = SmallVec::new();
        for &leg in &node.legs {
            let dim = leg_dim[leg] as u128;
            let holders = &mut leg_holders[leg];
            let mut placed = false;
            for h in holders.iter_mut() {
                if *h != nid && *h < live.len() && live[*h] {
                    if let Some(entry) = others.iter_mut().find(|e| e.0 == *h) {
                        entry.1 = entry.1.saturating_mul(dim);
                    } else {
                        others.push((*h, dim));
                    }
                } else if !placed {
                    *h = nid;
                    placed = true;
                }
            }
        }
        for (other, shared) in others {
            let out = (node.elems / shared.max(1))
                .saturating_mul(tree.nodes[other].elems / shared.max(1));
            let flops = (out as f64) * (shared as f64);
            let (lo, hi) = if nid < other {
                (nid, other)
            } else {
                (other, nid)
            };
            heap.push(Reverse((out, flops.to_bits(), Reverse(hi), Reverse(lo))));
        }
    };

    for &nid in roots {
        live[nid] = true;
        enqueue_node(nid, tree, &live, &mut leg_holders, &mut heap);
    }

    let mut last_root = roots[0];
    while let Some(Reverse((_, _, Reverse(hi), Reverse(lo)))) = heap.pop() {
        if !live[lo] || !live[hi] {
            continue;
        }
        live[lo] = false;
        live[hi] = false;
        let merged = tree.push_internal(lo, hi, leg_dim);
        if merged >= live.len() {
            live.resize(merged + 1, false);
        }
        live[merged] = true;
        last_root = merged;
        enqueue_node(merged, tree, &live, &mut leg_holders, &mut heap);
    }
    last_root
}

fn reconfigure_tree(tree: &mut CoreTree, leg_dim: &[usize]) {
    let mut order: Vec<(u128, f64, usize)> = Vec::new();
    for sweep in 0..RECONF_SWEEPS {
        order.clear();
        for (id, node) in tree.nodes.iter().enumerate() {
            if let Some((l, r)) = node.children
                && node.leaf_count >= 3
            {
                let local_peak = node.elems.max(tree.nodes[l].elems).max(tree.nodes[r].elems);
                order.push((local_peak, node.flops, id));
            }
        }
        order.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let cold_floor = (order.first().map_or(0, |entry| entry.0) / 64).max(256);
        let mut improved_any = false;
        for (rank, &(local_peak, _, root)) in order.iter().enumerate() {
            let max_k = if rank < RECONF_HOT_NODES {
                RECONF_MAX_LEAVES
            } else if sweep == 0 && local_peak >= cold_floor {
                RECONF_MAX_LEAVES - 1
            } else {
                break;
            };
            improved_any |= reconfigure_subtree_at(tree, root, max_k, leg_dim);
        }
        if !improved_any {
            break;
        }
    }
    tree.recompute_stats();
}

fn reconfigure_subtree_at(
    tree: &mut CoreTree,
    root: usize,
    max_k: usize,
    leg_dim: &[usize],
) -> bool {
    if tree.nodes[root].children.is_none() || tree.nodes[root].leaf_count < 3 {
        return false;
    }

    let mut frontier: SmallVec<[usize; 8]> = SmallVec::new();
    let mut internals: SmallVec<[usize; 8]> = SmallVec::new();
    frontier.push(root);

    while frontier.len() < max_k {
        let mut pick_pos = usize::MAX;
        let mut pick_key = (0u128, -1.0f64, 0usize, usize::MAX);
        for (pos, &nid) in frontier.iter().enumerate() {
            let node = &tree.nodes[nid];
            if let Some((l, r)) = node.children {
                let score = node.elems.max(tree.nodes[l].elems).max(tree.nodes[r].elems);
                let key = (score, node.flops, node.leaf_count, nid);
                if pick_pos == usize::MAX
                    || key.0 > pick_key.0
                    || (key.0 == pick_key.0 && key.1 > pick_key.1)
                    || (key.0 == pick_key.0 && key.1 == pick_key.1 && key.2 > pick_key.2)
                {
                    pick_pos = pos;
                    pick_key = key;
                }
            }
        }
        if pick_pos == usize::MAX {
            break;
        }
        let nid = frontier.swap_remove(pick_pos);
        let (l, r) = tree.nodes[nid].children.expect("picked internal node");
        internals.push(nid);
        frontier.push(l);
        frontier.push(r);
    }

    if frontier.len() < 3 {
        return false;
    }

    let mut orig_peak = 0u128;
    let mut orig_flops = 0.0f64;
    let mut orig_total = 0u128;
    for &nid in &internals {
        let node = &tree.nodes[nid];
        orig_peak = orig_peak.max(node.elems);
        orig_flops += node.flops;
        orig_total = orig_total.saturating_add(node.elems);
    }

    let Some(dp) = solve_exact_dp(tree, &frontier, leg_dim) else {
        return false;
    };
    if !is_better_cost(
        dp.peak, dp.flops, dp.total, orig_peak, orig_flops, orig_total,
    ) {
        return false;
    }

    // Reuse `internals[0]` (which is `root`) at the top so `root`'s parent link
    // and every ancestor stay untouched.
    debug_assert_eq!(internals[0], root);
    let root_parent = tree.nodes[root].parent;
    let full = (1usize << frontier.len()) - 1;
    let mut recycle_cursor = 1usize;
    let rebuilt = rebuild_from_dp_in_place(
        tree,
        &frontier,
        &internals,
        &mut recycle_cursor,
        &dp.split,
        full,
        true,
        leg_dim,
    );
    debug_assert_eq!(rebuilt, root);
    debug_assert_eq!(recycle_cursor, internals.len());
    tree.nodes[root].parent = root_parent;
    true
}

#[allow(clippy::too_many_arguments)]
fn rebuild_from_dp_in_place(
    tree: &mut CoreTree,
    leaves: &[usize],
    internals: &[usize],
    recycle_cursor: &mut usize,
    split: &[u8; 256],
    mask: usize,
    is_root: bool,
    leg_dim: &[usize],
) -> usize {
    if mask.count_ones() == 1 {
        return leaves[mask.trailing_zeros() as usize];
    }
    let left_mask = split[mask] as usize;
    let right_mask = mask ^ left_mask;
    let left = rebuild_from_dp_in_place(
        tree,
        leaves,
        internals,
        recycle_cursor,
        split,
        left_mask,
        false,
        leg_dim,
    );
    let right = rebuild_from_dp_in_place(
        tree,
        leaves,
        internals,
        recycle_cursor,
        split,
        right_mask,
        false,
        leg_dim,
    );
    let target = if is_root {
        internals[0]
    } else {
        let id = internals[*recycle_cursor];
        *recycle_cursor += 1;
        id
    };
    let node = make_internal_node(&tree.nodes[left], &tree.nodes[right], left, right, leg_dim);
    tree.nodes[target] = node;
    tree.nodes[left].parent = target;
    tree.nodes[right].parent = target;
    target
}

fn emit_tree_pairs(
    tree: &CoreTree,
    node_id: usize,
    core_slots: &[usize],
    pairs: &mut Vec<(usize, usize)>,
    next_slot: &mut usize,
    peak: &mut u128,
    total: &mut u128,
) -> usize {
    let node = &tree.nodes[node_id];
    let Some((left, right)) = node.children else {
        return core_slots[node.core_leaf];
    };
    let slot_l = emit_tree_pairs(tree, left, core_slots, pairs, next_slot, peak, total);
    let slot_r = emit_tree_pairs(tree, right, core_slots, pairs, next_slot, peak, total);
    pairs.push((slot_l, slot_r));
    let out_slot = *next_slot;
    *next_slot += 1;
    *peak = (*peak).max(node.elems);
    *total = total.saturating_add(node.elems);
    out_slot
}

#[cfg(debug_assertions)]
fn debug_assert_valid_plan(metas: &[TensorMeta], plan: &ContractionPlan) {
    let mut slots: Vec<Option<TensorMeta>> = metas.iter().cloned().map(Some).collect();
    let mut peak = 0u128;
    let mut total = 0u128;
    for &(i, j) in &plan.pairs {
        let a = slots[i].take().expect("planned left slot must be live");
        let b = slots[j].take().expect("planned right slot must be live");
        debug_assert!(
            a.legs.iter().any(|l| b.legs.contains(l)),
            "planned pair ({i}, {j}) shares no leg"
        );
        let merged = contract_meta(&a, &b);
        let elems = meta_elems_u128(&merged);
        peak = peak.max(elems);
        total = total.saturating_add(elems);
        slots.push(Some(merged));
    }
    debug_assert_eq!(peak.min(usize::MAX as u128) as usize, plan.peak);
    debug_assert_eq!(total.min(usize::MAX as u128) as usize, plan.total);
}
