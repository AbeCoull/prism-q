//! Bounded subtree reconfiguration over contraction trees, both unsliced and
//! under fixed sliced legs.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use smallvec::SmallVec;

use super::LegId;
use super::plan::{ContractionPlan, TensorMeta};
use super::slice::sliced_cost;

pub(super) const LEAF_EXACT_LIMIT: usize = 8;
const RECONF_MAX_LEAVES: usize = 8;
const RECONF_HOT_NODES: usize = 64;
const RECONF_SWEEPS: usize = 2;

#[derive(Clone)]
pub(super) struct TreeNode {
    pub(super) children: Option<(usize, usize)>,
    pub(super) parent: usize,
    pub(super) leaf_count: usize,
    pub(super) core_leaf: usize,
    pub(super) elems: u128,
    pub(super) flops: f64,
    pub(super) dep: bool,
    pub(super) legs: SmallVec<[usize; 8]>,
}

#[derive(Clone)]
pub(super) struct CoreTree {
    pub(super) nodes: Vec<TreeNode>,
    pub(super) root: usize,
    pub(super) peak: u128,
    pub(super) flops: f64,
    pub(super) total: u128,
}

impl CoreTree {
    pub(super) fn from_leaves(
        comp: &[usize],
        core_elems: &[u128],
        core_legs: &[SmallVec<[usize; 8]>],
    ) -> Self {
        let mut nodes = Vec::with_capacity(comp.len() * 2);
        for &core_idx in comp {
            nodes.push(TreeNode {
                children: None,
                parent: usize::MAX,
                leaf_count: 1,
                core_leaf: core_idx,
                elems: core_elems[core_idx],
                flops: 0.0,
                dep: false,
                legs: core_legs[core_idx].clone(),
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

    pub(super) fn push_internal(&mut self, left: usize, right: usize, leg_dim: &[usize]) -> usize {
        let id = self.nodes.len();
        let node = make_internal_node(&self.nodes[left], &self.nodes[right], left, right, leg_dim);
        self.nodes[left].parent = id;
        self.nodes[right].parent = id;
        self.nodes.push(node);
        id
    }

    pub(super) fn recompute_stats(&mut self) {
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
    let mut shared_f64 = 1.0f64;

    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < a.legs.len() && ib < b.legs.len() {
        let la = a.legs[ia];
        let lb = b.legs[ib];
        if la == lb {
            let dim = leg_dim[la];
            shared_f64 *= dim as f64;
            ia += 1;
            ib += 1;
        } else if la < lb {
            let dim = leg_dim[la];
            legs.push(la);
            elems = elems.saturating_mul(dim as u128);
            ia += 1;
        } else {
            let dim = leg_dim[lb];
            legs.push(lb);
            elems = elems.saturating_mul(dim as u128);
            ib += 1;
        }
    }
    for &la in &a.legs[ia..] {
        let dim = leg_dim[la];
        legs.push(la);
        elems = elems.saturating_mul(dim as u128);
    }
    for &lb in &b.legs[ib..] {
        let dim = leg_dim[lb];
        legs.push(lb);
        elems = elems.saturating_mul(dim as u128);
    }

    let flops = if elems < u128::MAX && shared_f64.is_finite() && shared_f64 < 1e270 {
        (elems as f64) * shared_f64
    } else {
        let mut total_log = 0.0f64;
        for &la in &a.legs {
            total_log += (leg_dim[la].max(1) as f64).log2();
        }
        for &lb in &b.legs {
            if !a.legs.contains(&lb) {
                total_log += (leg_dim[lb].max(1) as f64).log2();
            }
        }
        total_log.exp2()
    };

    TreeNode {
        children: Some((left, right)),
        parent: usize::MAX,
        leaf_count: a.leaf_count + b.leaf_count,
        core_leaf: usize::MAX,
        elems,
        flops,
        dep: a.dep || b.dep,
        legs,
    }
}

#[inline(always)]
pub(super) fn is_better_cost(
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

/// Reusable DP workspace shared across `solve_exact_dp` calls in a trial or
/// reconfiguration pass.
pub(super) struct DpScratch {
    tagged: Vec<(usize, u8)>,
    adj_union: [u8; 256],
    out_bits: [u32; 256],
    out_elems: [u128; 256],
    out_log: [f64; 256],
    out_f64: [f64; 256],
    dp_peak_bits: [u32; 256],
    dp_peak: [u128; 256],
    dp_flops: [f64; 256],
    dp_total_u64: [u64; 256],
    dp_total: [u128; 256],
    pub(super) dp_split: [u8; 256],
}

impl Default for DpScratch {
    fn default() -> Self {
        Self {
            tagged: Vec::new(),
            adj_union: [0; 256],
            out_bits: [0; 256],
            out_elems: [1; 256],
            out_log: [0.0; 256],
            out_f64: [1.0; 256],
            dp_peak_bits: [u32::MAX; 256],
            dp_peak: [u128::MAX; 256],
            dp_flops: [f64::INFINITY; 256],
            dp_total_u64: [u64::MAX; 256],
            dp_total: [u128::MAX; 256],
            dp_split: [0; 256],
        }
    }
}

#[inline(always)]
fn pow2_f64(exp: u32) -> f64 {
    if exp <= 1023 {
        f64::from_bits(((exp as u64) + 1023) << 52)
    } else {
        f64::INFINITY
    }
}

struct ExactDpCost {
    peak: u128,
    flops: f64,
    total: u128,
}

fn solve_exact_dp(
    tree: &CoreTree,
    leaves: &[usize],
    leg_dim: &[usize],
    slice_weight: f64,
    peak_limit: u128,
    scratch: &mut DpScratch,
) -> Option<ExactDpCost> {
    let k = leaves.len();
    debug_assert!((2..=8).contains(&k));
    if peak_limit == 0 {
        return None;
    }

    let mut dep_mask = 0u8;
    if slice_weight > 1.0 {
        for (idx, &node_id) in leaves.iter().enumerate() {
            if tree.nodes[node_id].dep {
                dep_mask |= 1u8 << idx;
            }
        }
    }

    scratch.tagged.clear();
    for (idx, &node_id) in leaves.iter().enumerate() {
        for &leg in &tree.nodes[node_id].legs {
            scratch.tagged.push((leg, idx as u8));
        }
    }
    scratch.tagged.sort_unstable_by_key(|&(leg, _)| leg);

    let all_pow2 = scratch.tagged.iter().all(|&(leg, _)| {
        let d = leg_dim[leg];
        d > 0 && d.is_power_of_two()
    });
    if all_pow2 {
        return solve_exact_dp_pow2(scratch, k, dep_mask, leg_dim, slice_weight, peak_limit);
    }

    solve_exact_dp_general(scratch, k, dep_mask, leg_dim, slice_weight, peak_limit)
}

fn solve_exact_dp_pow2(
    scratch: &mut DpScratch,
    k: usize,
    dep_mask: u8,
    leg_dim: &[usize],
    slice_weight: f64,
    peak_limit: u128,
) -> Option<ExactDpCost> {
    let mut ext_bits = [0u32; 8];
    let mut pair_bits = [[0u32; 8]; 8];
    let mut adj_mask = [0u8; 8];
    let mut max_possible_bits = 0u32;

    let mut p = 0usize;
    let tagged_len = scratch.tagged.len();
    while p < tagged_len {
        let (leg, i) = scratch.tagged[p];
        let bits = leg_dim[leg].trailing_zeros();
        max_possible_bits = max_possible_bits.saturating_add(bits);
        if p + 1 < tagged_len && scratch.tagged[p + 1].0 == leg {
            let j = scratch.tagged[p + 1].1 as usize;
            let iu = i as usize;
            pair_bits[iu][j] += bits;
            pair_bits[j][iu] = pair_bits[iu][j];
            adj_mask[iu] |= 1u8 << j;
            adj_mask[j] |= 1u8 << iu;
            p += 2;
        } else {
            ext_bits[i as usize] += bits;
            p += 1;
        }
    }

    let n_masks = 1usize << k;
    scratch.adj_union[0] = 0;
    scratch.out_bits[0] = 0;

    for mask in 1..n_masks {
        let lsb = mask & mask.wrapping_neg();
        let bit = lsb.trailing_zeros() as usize;
        let prev = mask ^ lsb;
        scratch.adj_union[mask] = scratch.adj_union[prev] | adj_mask[bit];

        let mut bits = scratch.out_bits[prev] + ext_bits[bit];
        let adj = adj_mask[bit] as usize;
        let mut added = adj & !mask;
        while added != 0 {
            let j = added.trailing_zeros() as usize;
            added &= added - 1;
            bits += pair_bits[bit][j];
        }
        let mut removed = adj & prev;
        while removed != 0 {
            let j = removed.trailing_zeros() as usize;
            removed &= removed - 1;
            bits -= pair_bits[bit][j];
        }
        scratch.out_bits[mask] = bits;
    }

    let peak_limit_bits = 127 - peak_limit.leading_zeros();
    let full = n_masks - 1;

    if peak_limit_bits < 60 || max_possible_bits < 60 {
        for i in 0..k {
            let m = 1usize << i;
            scratch.dp_peak_bits[m] = 0;
            scratch.dp_flops[m] = 0.0;
            scratch.dp_total_u64[m] = 0;
        }
        for mask in 1..n_masks {
            if mask.count_ones() < 2 {
                continue;
            }
            let mask_bits = scratch.out_bits[mask];
            if mask_bits > peak_limit_bits {
                scratch.dp_peak_bits[mask] = u32::MAX;
                continue;
            }
            let mask_elems = 1u64 << mask_bits;
            let mask_dep = dep_mask != 0 && (dep_mask & (mask as u8)) != 0;
            let mut best_peak = peak_limit_bits;
            let mut best_flops = f64::INFINITY;
            let mut best_total = u64::MAX;
            let mut best_sub = 0u8;
            let mut found = false;
            let rest = mask ^ (1usize << (usize::BITS - 1 - mask.leading_zeros()));
            let mut sub = rest;
            while sub > 0 {
                let sub_peak = scratch.dp_peak_bits[sub];
                if sub_peak <= best_peak {
                    let other = mask ^ sub;
                    let other_peak = scratch.dp_peak_bits[other];
                    if other_peak <= best_peak && (scratch.adj_union[sub] & (other as u8)) != 0 {
                        let cand_peak = sub_peak.max(other_peak).max(mask_bits);
                        let half_bits =
                            (scratch.out_bits[sub] + scratch.out_bits[other] + mask_bits) >> 1;
                        let raw_flops = pow2_f64(half_bits);
                        let step_flops = if mask_dep {
                            raw_flops * slice_weight
                        } else {
                            raw_flops
                        };
                        let cand_flops =
                            scratch.dp_flops[sub] + scratch.dp_flops[other] + step_flops;
                        let cand_total =
                            scratch.dp_total_u64[sub] + scratch.dp_total_u64[other] + mask_elems;
                        let better = if !found || cand_peak != best_peak {
                            !found || cand_peak < best_peak
                        } else if cand_flops < best_flops * (1.0 - 1e-12) {
                            true
                        } else if best_flops < cand_flops * (1.0 - 1e-12) {
                            false
                        } else {
                            cand_total < best_total
                        };
                        if better {
                            found = true;
                            best_peak = cand_peak;
                            best_flops = cand_flops;
                            best_total = cand_total;
                            best_sub = sub as u8;
                        }
                    }
                }
                sub = (sub - 1) & rest;
            }
            scratch.dp_peak_bits[mask] = if found { best_peak } else { u32::MAX };
            scratch.dp_flops[mask] = best_flops;
            scratch.dp_total_u64[mask] = best_total;
            scratch.dp_split[mask] = best_sub;
        }
        if scratch.dp_peak_bits[full] == u32::MAX {
            return None;
        }
        return Some(ExactDpCost {
            peak: 1u128 << scratch.dp_peak_bits[full],
            flops: scratch.dp_flops[full],
            total: scratch.dp_total_u64[full] as u128,
        });
    }

    for i in 0..k {
        let m = 1usize << i;
        scratch.dp_peak_bits[m] = 0;
        scratch.dp_flops[m] = 0.0;
        scratch.dp_total[m] = 0;
    }
    for mask in 1..n_masks {
        if mask.count_ones() < 2 {
            continue;
        }
        let mask_bits = scratch.out_bits[mask];
        if mask_bits > peak_limit_bits {
            scratch.dp_peak_bits[mask] = u32::MAX;
            continue;
        }
        let mask_elems = 1u128 << mask_bits;
        let mask_dep = dep_mask != 0 && (dep_mask & (mask as u8)) != 0;
        let mut best_peak = peak_limit_bits;
        let mut best_flops = f64::INFINITY;
        let mut best_total = u128::MAX;
        let mut best_sub = 0u8;
        let mut found = false;
        let rest = mask ^ (1usize << (usize::BITS - 1 - mask.leading_zeros()));
        let mut sub = rest;
        while sub > 0 {
            let sub_peak = scratch.dp_peak_bits[sub];
            if sub_peak <= best_peak {
                let other = mask ^ sub;
                let other_peak = scratch.dp_peak_bits[other];
                if other_peak <= best_peak && (scratch.adj_union[sub] & (other as u8)) != 0 {
                    let cand_peak = sub_peak.max(other_peak).max(mask_bits);
                    let half_bits =
                        (scratch.out_bits[sub] + scratch.out_bits[other] + mask_bits) >> 1;
                    let raw_flops = pow2_f64(half_bits);
                    let step_flops = if mask_dep {
                        raw_flops * slice_weight
                    } else {
                        raw_flops
                    };
                    let cand_flops = scratch.dp_flops[sub] + scratch.dp_flops[other] + step_flops;
                    let cand_total = scratch.dp_total[sub]
                        .saturating_add(scratch.dp_total[other])
                        .saturating_add(mask_elems);
                    let better = if !found || cand_peak != best_peak {
                        !found || cand_peak < best_peak
                    } else if cand_flops < best_flops * (1.0 - 1e-12) {
                        true
                    } else if best_flops < cand_flops * (1.0 - 1e-12) {
                        false
                    } else {
                        cand_total < best_total
                    };
                    if better {
                        found = true;
                        best_peak = cand_peak;
                        best_flops = cand_flops;
                        best_total = cand_total;
                        best_sub = sub as u8;
                    }
                }
            }
            sub = (sub - 1) & rest;
        }
        scratch.dp_peak_bits[mask] = if found { best_peak } else { u32::MAX };
        scratch.dp_flops[mask] = best_flops;
        scratch.dp_total[mask] = best_total;
        scratch.dp_split[mask] = best_sub;
    }
    if scratch.dp_peak_bits[full] == u32::MAX {
        return None;
    }
    Some(ExactDpCost {
        peak: 1u128 << scratch.dp_peak_bits[full],
        flops: scratch.dp_flops[full],
        total: scratch.dp_total[full],
    })
}

fn solve_exact_dp_general(
    scratch: &mut DpScratch,
    k: usize,
    dep_mask: u8,
    leg_dim: &[usize],
    slice_weight: f64,
    peak_limit: u128,
) -> Option<ExactDpCost> {
    let mut ext_prod = [1u128; 8];
    let mut ext_log = [0.0f64; 8];
    let mut pair_shared = [[1u128; 8]; 8];
    let mut pair_log = [[0.0f64; 8]; 8];
    let mut adj_mask = [0u8; 8];

    let mut p = 0usize;
    let tagged_len = scratch.tagged.len();
    while p < tagged_len {
        let (leg, i) = scratch.tagged[p];
        let dim = leg_dim[leg];
        let lg = (dim.max(1) as f64).log2();
        if p + 1 < tagged_len && scratch.tagged[p + 1].0 == leg {
            let j = scratch.tagged[p + 1].1 as usize;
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
    scratch.adj_union[0] = 0;
    scratch.out_elems[0] = 1;
    scratch.out_log[0] = 0.0;

    for mask in 1..n_masks {
        let lsb = mask & mask.wrapping_neg();
        let bit = lsb.trailing_zeros() as usize;
        let prev = mask ^ lsb;
        scratch.adj_union[mask] = scratch.adj_union[prev] | adj_mask[bit];

        let mut lg = scratch.out_log[prev] + ext_log[bit];
        let adj = adj_mask[bit] as usize;
        let prev_elems = scratch.out_elems[prev];
        let elems = if prev_elems > 0 && prev_elems < u128::MAX {
            let mut e = prev_elems;
            let mut removed = adj & prev;
            while removed != 0 {
                let j = removed.trailing_zeros() as usize;
                removed &= removed - 1;
                e /= pair_shared[bit][j].max(1);
                lg -= pair_log[bit][j];
            }
            e = e.saturating_mul(ext_prod[bit]);
            let mut added = adj & !mask;
            while added != 0 {
                let j = added.trailing_zeros() as usize;
                added &= added - 1;
                e = e.saturating_mul(pair_shared[bit][j]);
                lg += pair_log[bit][j];
            }
            e
        } else {
            let mut e = 1u128;
            lg = 0.0;
            let mut rem = mask;
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                e = e.saturating_mul(ext_prod[i]);
                lg += ext_log[i];
                let mut cross = (adj_mask[i] as usize) & !mask;
                while cross != 0 {
                    let j = cross.trailing_zeros() as usize;
                    cross &= cross - 1;
                    e = e.saturating_mul(pair_shared[i][j]);
                    lg += pair_log[i][j];
                }
            }
            e
        };
        scratch.out_elems[mask] = elems;
        scratch.out_log[mask] = lg;
        scratch.out_f64[mask] = if elems < u128::MAX {
            elems as f64
        } else {
            lg.exp2()
        };
    }

    for i in 0..k {
        let m = 1usize << i;
        scratch.dp_peak[m] = 0;
        scratch.dp_flops[m] = 0.0;
        scratch.dp_total[m] = 0;
    }

    let capped_limit = peak_limit.min(u128::MAX - 1);
    for mask in 1..n_masks {
        if mask.count_ones() < 2 {
            continue;
        }
        let mask_elems = scratch.out_elems[mask];
        if mask_elems > capped_limit {
            scratch.dp_peak[mask] = u128::MAX;
            continue;
        }
        let (mut best_peak, mut best_flops, mut best_total, mut best_sub) =
            (capped_limit, f64::INFINITY, u128::MAX, 0u8);
        let mut found = false;
        let (mask_log, mask_f64) = (scratch.out_log[mask], scratch.out_f64[mask]);
        let mask_dep = dep_mask != 0 && (dep_mask & (mask as u8)) != 0;
        let rest = mask ^ (1usize << (usize::BITS - 1 - mask.leading_zeros()));
        let mut sub = rest;
        while sub > 0 {
            let sub_peak = scratch.dp_peak[sub];
            if sub_peak <= best_peak {
                let other = mask ^ sub;
                let other_peak = scratch.dp_peak[other];
                if other_peak <= best_peak && (scratch.adj_union[sub] & (other as u8)) != 0 {
                    let cand_peak = sub_peak.max(other_peak).max(mask_elems);
                    let log_sum = scratch.out_log[sub] + scratch.out_log[other] + mask_log;
                    let raw_flops = if log_sum < 900.0 {
                        (scratch.out_f64[sub] * scratch.out_f64[other] * mask_f64).sqrt()
                    } else {
                        (0.5 * log_sum).exp2()
                    };
                    let step_flops = if mask_dep {
                        raw_flops * slice_weight
                    } else {
                        raw_flops
                    };
                    let cand_flops = scratch.dp_flops[sub] + scratch.dp_flops[other] + step_flops;
                    let cand_total = scratch.dp_total[sub]
                        .saturating_add(scratch.dp_total[other])
                        .saturating_add(mask_elems);
                    if !found
                        || is_better_cost(
                            cand_peak, cand_flops, cand_total, best_peak, best_flops, best_total,
                        )
                    {
                        found = true;
                        (best_peak, best_flops, best_total, best_sub) =
                            (cand_peak, cand_flops, cand_total, sub as u8);
                    }
                }
            }
            sub = (sub - 1) & rest;
        }
        scratch.dp_peak[mask] = if found { best_peak } else { u128::MAX };
        scratch.dp_flops[mask] = best_flops;
        scratch.dp_total[mask] = best_total;
        scratch.dp_split[mask] = best_sub;
    }

    let full = n_masks - 1;
    if scratch.dp_peak[full] == u128::MAX {
        return None;
    }
    Some(ExactDpCost {
        peak: scratch.dp_peak[full],
        flops: scratch.dp_flops[full],
        total: scratch.dp_total[full],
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

pub(super) fn contract_subset_exact_or_greedy(
    tree: &mut CoreTree,
    roots: &[usize],
    leg_dim: &[usize],
) -> usize {
    let mut scratch = Box::new(DpScratch::default());
    contract_subset_exact_or_greedy_with_scratch(tree, roots, leg_dim, &mut scratch)
}

pub(super) fn contract_subset_exact_or_greedy_with_scratch(
    tree: &mut CoreTree,
    roots: &[usize],
    leg_dim: &[usize],
    scratch: &mut DpScratch,
) -> usize {
    if roots.len() == 1 {
        return roots[0];
    }
    if roots.len() == 2 {
        return tree.push_internal(roots[0], roots[1], leg_dim);
    }
    if roots.len() <= LEAF_EXACT_LIMIT
        && solve_exact_dp(tree, roots, leg_dim, 1.0, u128::MAX, scratch).is_some()
    {
        let full = (1usize << roots.len()) - 1;
        return build_from_dp_new(tree, roots, &scratch.dp_split, full, leg_dim);
    }
    merge_roots_greedy(tree, roots, leg_dim)
}

pub(super) fn merge_roots_greedy(tree: &mut CoreTree, roots: &[usize], leg_dim: &[usize]) -> usize {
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

pub(super) fn reconfigure_tree(tree: &mut CoreTree, leg_dim: &[usize]) {
    reconfigure_tree_with_params(tree, leg_dim, RECONF_SWEEPS, RECONF_HOT_NODES, 1.0, true);
    tree.recompute_stats();
}

pub(super) fn reconfigure_tree_with_params(
    tree: &mut CoreTree,
    leg_dim: &[usize],
    sweeps: usize,
    hot_nodes: usize,
    slice_weight: f64,
    visit_cold: bool,
) -> bool {
    let mut order: Vec<(u128, f64, usize)> = Vec::new();
    let mut dp_scratch = Box::new(DpScratch::default());
    let mut node_ver = vec![0u32; tree.nodes.len()];
    let mut opt_ver = vec![0u32; tree.nodes.len()];
    let mut opt_k = vec![0u8; tree.nodes.len()];
    let mut epoch = 1u32;
    let mut changed = false;
    for sweep in 0..sweeps {
        order.clear();
        for (id, node) in tree.nodes.iter().enumerate() {
            if let Some((l, r)) = node.children
                && node.leaf_count >= 3
            {
                let local_peak = node.elems.max(tree.nodes[l].elems).max(tree.nodes[r].elems);
                let flops = if slice_weight > 1.0 && node.dep {
                    node.flops * slice_weight
                } else {
                    node.flops
                };
                order.push((local_peak, flops, id));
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
            let max_k = if rank < hot_nodes {
                RECONF_MAX_LEAVES
            } else if visit_cold && sweep == 0 && local_peak >= cold_floor {
                RECONF_MAX_LEAVES - 1
            } else {
                break;
            };
            improved_any |= reconfigure_subtree_at(
                tree,
                root,
                max_k,
                leg_dim,
                slice_weight,
                &mut dp_scratch,
                &mut node_ver,
                &mut opt_ver,
                &mut opt_k,
                &mut epoch,
            );
        }
        changed |= improved_any;
        if !improved_any {
            break;
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn reconfigure_subtree_at(
    tree: &mut CoreTree,
    root: usize,
    max_k: usize,
    leg_dim: &[usize],
    slice_weight: f64,
    dp_scratch: &mut DpScratch,
    node_ver: &mut [u32],
    opt_ver: &mut [u32],
    opt_k: &mut [u8],
    epoch: &mut u32,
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
                let flops = if slice_weight > 1.0 && node.dep {
                    node.flops * slice_weight
                } else {
                    node.flops
                };
                let key = (score, flops, node.leaf_count, nid);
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

    let mut sub_ver = 0u32;
    for &id in internals.iter().chain(frontier.iter()) {
        sub_ver = sub_ver.max(node_ver[id]);
    }
    if opt_ver[root] > sub_ver && usize::from(opt_k[root]) >= max_k {
        return false;
    }

    let mut orig_peak = 0u128;
    let mut orig_flops = 0.0f64;
    let mut orig_total = 0u128;
    for &nid in &internals {
        let node = &tree.nodes[nid];
        orig_peak = orig_peak.max(node.elems);
        orig_flops += if slice_weight > 1.0 && node.dep {
            node.flops * slice_weight
        } else {
            node.flops
        };
        orig_total = orig_total.saturating_add(node.elems);
    }

    let Some(dp) = solve_exact_dp(
        tree,
        &frontier,
        leg_dim,
        slice_weight,
        orig_peak,
        dp_scratch,
    ) else {
        opt_ver[root] = *epoch;
        opt_k[root] = max_k as u8;
        return false;
    };
    if !is_better_cost(
        dp.peak, dp.flops, dp.total, orig_peak, orig_flops, orig_total,
    ) {
        opt_ver[root] = *epoch;
        opt_k[root] = max_k as u8;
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
        &dp_scratch.dp_split,
        full,
        true,
        leg_dim,
    );
    debug_assert_eq!(rebuilt, root);
    debug_assert_eq!(recycle_cursor, internals.len());
    tree.nodes[root].parent = root_parent;
    *epoch = epoch.wrapping_add(1);
    let write_ver = *epoch;
    for &id in &internals {
        node_ver[id] = write_ver;
    }
    *epoch = epoch.wrapping_add(1);
    if tree.nodes[root].leaf_count <= max_k {
        opt_ver[root] = *epoch;
        opt_k[root] = max_k as u8;
    } else {
        opt_ver[root] = 0;
    }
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

pub(super) fn emit_tree_pairs(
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

/// Build a [`CoreTree`] from `plan` with `sliced` legs pinned to extent 1,
/// returning `(tree, orig_leg_dim, eff_dim)` on valid degree-<=2 networks.
pub(super) fn build_sliced_tree_from_plan(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    sliced: &[LegId],
) -> Option<(CoreTree, Vec<usize>, Vec<usize>)> {
    let max_leg = metas
        .iter()
        .flat_map(|m| m.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);
    let mut orig_to_compact = vec![usize::MAX; max_leg];
    let mut leg_dim: Vec<usize> = Vec::new();
    let mut orig_leg_dim: Vec<usize> = Vec::new();
    let mut leg_holders: Vec<[usize; 2]> = Vec::new();

    let mut nodes = Vec::with_capacity(metas.len() + plan.pairs.len());
    for (slot, meta) in metas.iter().enumerate() {
        let mut legs: SmallVec<[usize; 8]> = SmallVec::with_capacity(meta.legs.len());
        let mut elems = 1u128;
        let mut dep = false;
        for (i, &orig_leg) in meta.legs.iter().enumerate() {
            if meta.legs[..i].contains(&orig_leg) {
                return None;
            }
            let dim = meta.shape[i];
            let is_sliced = sliced.contains(&orig_leg);
            let eff_dim = if is_sliced { 1 } else { dim };
            let cid = if orig_to_compact[orig_leg] == usize::MAX {
                let id = leg_dim.len();
                orig_to_compact[orig_leg] = id;
                leg_dim.push(eff_dim);
                orig_leg_dim.push(dim);
                leg_holders.push([slot, usize::MAX]);
                id
            } else {
                let id = orig_to_compact[orig_leg];
                if leg_holders[id][1] != usize::MAX {
                    return None;
                }
                leg_holders[id][1] = slot;
                id
            };
            dep |= is_sliced;
            elems = elems.saturating_mul(eff_dim as u128);
            legs.push(cid);
        }
        legs.sort_unstable();
        nodes.push(TreeNode {
            children: None,
            parent: usize::MAX,
            leaf_count: 1,
            core_leaf: slot,
            elems,
            flops: 0.0,
            dep,
            legs,
        });
    }

    let mut tree = CoreTree {
        nodes,
        root: 0,
        peak: 0,
        flops: 0.0,
        total: 0,
    };
    for &(i, j) in &plan.pairs {
        if i >= tree.nodes.len()
            || j >= tree.nodes.len()
            || i == j
            || tree.nodes[i].parent != usize::MAX
            || tree.nodes[j].parent != usize::MAX
        {
            return None;
        }
        tree.push_internal(i, j, &leg_dim);
    }
    tree.recompute_stats();
    Some((tree, orig_leg_dim, leg_dim))
}

/// Emit a [`ContractionPlan`] with unpinned element counts from a sliced
/// [`CoreTree`].
pub(super) fn emit_plan_from_sliced_tree(
    metas: &[TensorMeta],
    tree: &CoreTree,
    orig_leg_dim: &[usize],
) -> ContractionPlan {
    let metas_len = metas.len();
    let core_slots: Vec<usize> = (0..metas_len).collect();
    let mut pairs = Vec::with_capacity(tree.nodes.len().saturating_sub(metas_len));
    let mut next_slot = metas_len;
    let mut sliced_peak = 0u128;
    let mut sliced_total = 0u128;

    for id in 0..tree.nodes.len() {
        if tree.nodes[id].parent == usize::MAX && tree.nodes[id].children.is_some() {
            emit_tree_pairs(
                tree,
                id,
                &core_slots,
                &mut pairs,
                &mut next_slot,
                &mut sliced_peak,
                &mut sliced_total,
            );
        }
    }

    let mut unpinned_peak = 0u128;
    let mut unpinned_total = 0u128;
    for node in &tree.nodes {
        if node.children.is_some() {
            let mut elems = 1u128;
            for &cid in &node.legs {
                elems = elems.saturating_mul(orig_leg_dim[cid] as u128);
            }
            unpinned_peak = unpinned_peak.max(elems);
            unpinned_total = unpinned_total.saturating_add(elems);
        }
    }

    let out = ContractionPlan {
        pairs,
        peak: unpinned_peak.min(usize::MAX as u128) as usize,
        total: unpinned_total.min(usize::MAX as u128) as usize,
    };
    #[cfg(debug_assertions)]
    debug_assert_valid_plan(metas, &out);
    out
}

/// Reconfigure `plan` under `sliced` legs pinned to extent 1, keeping every
/// sliced leg in tree connectivity and weighting slice-dependent FLOPs by
/// `slice_count` so hoisted subtrees stay outside the slice loop.
pub(super) fn reconfigure_plan_with_sliced_legs(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    sliced: &[LegId],
    slice_count: usize,
    sweeps: usize,
    hot_nodes: usize,
) -> Option<ContractionPlan> {
    if plan.pairs.len() < 4 || metas.len() < 3 {
        return None;
    }

    let (mut tree, orig_leg_dim, leg_dim) = build_sliced_tree_from_plan(metas, plan, sliced)?;
    let slice_weight = if slice_count > 1 {
        slice_count as f64
    } else {
        1.0
    };
    if !reconfigure_tree_with_params(&mut tree, &leg_dim, sweeps, hot_nodes, slice_weight, false) {
        return None;
    }

    Some(emit_plan_from_sliced_tree(metas, &tree, &orig_leg_dim))
}

/// Try one Phase 1 sliced reconfiguration pass and accept only when `(peak,
/// total_flops, total)` strictly improves over `cur_key`.
pub(super) fn try_reconfigure_phase1(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    sliced: &[LegId],
    slice_count: usize,
    cap: usize,
    cur_key: (usize, usize, usize),
) -> Option<ContractionPlan> {
    let cand = reconfigure_plan_with_sliced_legs(metas, plan, sliced, slice_count, 1, 16)?;
    let cost = sliced_cost(metas, &cand, sliced, cap);
    let cand_key = (cost.peak, cost.total_flops(slice_count), cost.total);
    (cand_key < cur_key).then_some(cand)
}

#[cfg(feature = "parallel")]
fn slice_cost_wall(
    cost: &super::slice::SliceCost,
    slice_count: usize,
    cap: usize,
    threads: usize,
) -> f64 {
    let metrics = super::slice::SliceMetrics {
        peak: cost.peak,
        total: cost.total,
        hoisted_flops: cost.hoisted_flops,
        active_flops: cost.active_flops,
        active_par_flops: cost.active_par_flops,
    };
    super::slice::estimate_slice_wall(&metrics, slice_count, cap, threads)
}

/// Try one final sliced polish pass when total work clears `min_work`,
/// returning `(cand, new_peak)` only if it stays under `cap`, strictly cuts
/// total FLOPs, and (under `parallel` with `threads > 1`) does not worsen the
/// estimated parallel slice wall time.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_polish_sliced(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    sliced: &[LegId],
    slice_count: usize,
    cap: usize,
    min_work: usize,
    threads: usize,
) -> Option<(ContractionPlan, usize)> {
    if plan.pairs.len() < 4 || sliced.is_empty() {
        return None;
    }
    let old_cost = sliced_cost(metas, plan, sliced, cap);
    let old_flops = old_cost.total_flops(slice_count);
    if old_flops < min_work {
        return None;
    }
    #[cfg(feature = "parallel")]
    let wall_of = |c: &super::slice::SliceCost| {
        if threads > 1 {
            slice_cost_wall(c, slice_count, cap, threads)
        } else {
            0.0
        }
    };
    #[cfg(not(feature = "parallel"))]
    let _ = threads;

    let mut best_plan: Option<ContractionPlan> = None;
    let mut best_cost = old_cost;
    #[cfg(feature = "parallel")]
    let mut best_wall = wall_of(&best_cost);

    if let Some(cand) = reconfigure_plan_with_sliced_legs(metas, plan, sliced, slice_count, 2, 32) {
        let cand_cost = sliced_cost(metas, &cand, sliced, cap);
        #[cfg(feature = "parallel")]
        let wall_ok = wall_of(&cand_cost) <= best_wall;
        #[cfg(not(feature = "parallel"))]
        let wall_ok = true;
        if cand_cost.peak <= cap
            && cand_cost.total_flops(slice_count) < best_cost.total_flops(slice_count)
            && wall_ok
        {
            #[cfg(feature = "parallel")]
            {
                best_wall = wall_of(&cand_cost);
            }
            best_cost = cand_cost;
            best_plan = Some(cand);
        }
    }

    if best_cost.total_flops(slice_count) >= super::treesa::MIN_SLICED_TREESA_WORK {
        let seed = best_plan.as_ref().unwrap_or(plan);
        if let Some((cand, cand_cost)) =
            super::treesa::polish_sliced_treesa(metas, seed, sliced, slice_count, cap)
        {
            #[cfg(feature = "parallel")]
            let wall_ok = wall_of(&cand_cost) <= best_wall;
            #[cfg(not(feature = "parallel"))]
            let wall_ok = true;
            if cand_cost.peak <= cap
                && cand_cost.total_flops(slice_count) < best_cost.total_flops(slice_count)
                && wall_ok
            {
                best_cost = cand_cost;
                best_plan = Some(cand);
            }
        }
    }

    let cand = best_plan?;
    Some((cand, best_cost.peak))
}

#[cfg(debug_assertions)]
pub(super) fn debug_assert_valid_plan(metas: &[TensorMeta], plan: &ContractionPlan) {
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
        let merged = super::plan::contract_meta(&a, &b);
        let elems = merged
            .shape
            .iter()
            .fold(1u128, |acc, &d| acc.saturating_mul(d as u128));
        peak = peak.max(elems);
        total = total.saturating_add(elems);
        slots.push(Some(merged));
    }
    debug_assert_eq!(peak.min(usize::MAX as u128) as usize, plan.peak);
    debug_assert_eq!(total.min(usize::MAX as u128) as usize, plan.total);
}
