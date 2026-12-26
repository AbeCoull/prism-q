//! Weighted Min-Fill treewidth initializer and adaptive parallel TreeSA
//! contraction tree optimizer.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::LegId;
use super::hypercut::SimplifiedNetwork;
use super::plan::{ContractionPlan, TensorMeta};
use super::reconf::{
    CoreTree, TreeNode, build_sliced_tree_from_plan, emit_plan_from_sliced_tree,
    merge_roots_greedy, reconfigure_tree, reconfigure_tree_with_params,
};
use super::slice::{SliceCost, sliced_cost};

/// Peak element threshold after HyperCut at which unsliced TreeSA runs.
///
/// Below `1 << 22` (64 MiB per intermediate), contractions finish quickly
/// enough that extra search rivals execution time.
pub(super) const TREESA_PEAK_THRESHOLD: u128 = 1 << 22;

/// Minimum sliced multiply-add count before capped TreeSA polishes a sliced
/// plan (~3 GFLOPs, where execution clears the 10-20 ms search cost).
pub(super) const MIN_SLICED_TREESA_WORK: usize = 3_000_000_000;

const MIN_FILL_MAX_LEGS: usize = 4096;
const TREESA_REPLICAS: usize = 16;
const TREESA_SLICED_REPLICAS: usize = 8;
const TREESA_SEED: u64 = 0xD1B5_4A32_D192_ED03;
const TREESA_SLICED_SEED: u64 = 0x94D0_49BB_1331_11EB;
const MAX_FINITE_EXP2: f64 = 1000.0;
const MAX_FINITE_FLOPS: f64 = 1e305;

#[cfg(test)]
thread_local! {
    pub(super) static TREESA_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn finite_nonneg(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, MAX_FINITE_FLOPS)
    } else {
        MAX_FINITE_FLOPS
    }
}

#[inline(always)]
fn finite_flops(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(1.0, MAX_FINITE_FLOPS)
    } else {
        MAX_FINITE_FLOPS
    }
}

#[inline(always)]
fn legs_overlap(la: &[usize], lb: &[usize]) -> bool {
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < la.len() && ib < lb.len() {
        let (x, y) = (la[ia], lb[ib]);
        if x == y {
            return true;
        } else if x < y {
            ia += 1;
        } else {
            ib += 1;
        }
    }
    false
}

type MinFillKey = (u128, u128, u64, usize, usize, usize);

struct MinFillScratch {
    a_only: SmallVec<[usize; 16]>,
    b_only: SmallVec<[usize; 16]>,
}

/// Build a contraction tree for a connected component `comp` via weighted
/// line-graph Min-Fill.
///
/// Precondition: `comp` is a single connected component of `net`. Eliminates
/// the connected tensor pair adding the least weighted fill-in between their
/// unshared legs, breaking ties by output element count, multiply-adds, and
/// smallest shared leg id.
pub(super) fn build_min_fill_core_tree(net: &SimplifiedNetwork, comp: &[usize]) -> CoreTree {
    let mut tree = CoreTree::from_leaves(comp, &net.core_elems, &net.core_legs);
    if comp.len() <= 1 {
        tree.root = 0;
        tree.recompute_stats();
        return tree;
    }

    let mut global_to_local = vec![usize::MAX; net.leg_dim.len()];
    let mut local_weight: Vec<u64> = Vec::new();
    let mut local_dim: Vec<usize> = Vec::new();
    let mut local_global: Vec<usize> = Vec::new();
    let mut node_local_legs: Vec<SmallVec<[usize; 8]>> = Vec::with_capacity(comp.len() * 2);

    for &core_idx in comp {
        let mut legs: SmallVec<[usize; 8]> = SmallVec::with_capacity(net.core_legs[core_idx].len());
        for &g in &net.core_legs[core_idx] {
            let lid = if global_to_local[g] == usize::MAX {
                let id = local_weight.len();
                global_to_local[g] = id;
                local_weight.push(net.leg_weight[g].max(1) as u64);
                local_dim.push(net.leg_dim[g]);
                local_global.push(g);
                id
            } else {
                global_to_local[g]
            };
            legs.push(lid);
        }
        legs.sort_unstable();
        node_local_legs.push(legs);
    }

    let m_legs = local_weight.len();
    if m_legs == 0 || m_legs > MIN_FILL_MAX_LEGS {
        let leaves: Vec<usize> = (0..comp.len()).collect();
        tree.root = merge_roots_greedy(&mut tree, &leaves, &net.leg_dim);
        tree.recompute_stats();
        return tree;
    }

    let all_equal_weights = local_weight.iter().all(|&w| w == local_weight[0]);
    let words = m_legs.div_ceil(64).max(1);
    let mut adj = vec![0u64; m_legs * words];
    let mut leg_holders = vec![[usize::MAX; 2]; m_legs];

    for (nid, legs) in node_local_legs.iter().enumerate() {
        for (i, &la) in legs.iter().enumerate() {
            let holders = &mut leg_holders[la];
            if holders[0] == usize::MAX {
                holders[0] = nid;
            } else if holders[1] == usize::MAX {
                holders[1] = nid;
            }
            for &lb in &legs[i + 1..] {
                adj[la * words + (lb >> 6)] |= 1u64 << (lb & 63);
                adj[lb * words + (la >> 6)] |= 1u64 << (la & 63);
            }
        }
    }

    let mut heap: BinaryHeap<Reverse<MinFillKey>> = BinaryHeap::new();
    let mut live = vec![true; comp.len()];
    let mut scratch = MinFillScratch {
        a_only: SmallVec::new(),
        b_only: SmallVec::new(),
    };

    let eval_pair = |tree: &CoreTree,
                     node_local_legs: &[SmallVec<[usize; 8]>],
                     adj: &[u64],
                     scratch: &mut MinFillScratch,
                     u: usize,
                     v: usize|
     -> Option<MinFillKey> {
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        let (lu, lv) = (&node_local_legs[lo], &node_local_legs[hi]);
        scratch.a_only.clear();
        scratch.b_only.clear();
        let mut shared_dim = 1u128;
        let mut shared_count = 0usize;
        let mut min_leg = usize::MAX;

        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < lu.len() && ib < lv.len() {
            let (la, lb) = (lu[ia], lv[ib]);
            if la == lb {
                shared_count += 1;
                shared_dim = shared_dim.saturating_mul(local_dim[la] as u128);
                min_leg = min_leg.min(local_global[la]);
                ia += 1;
                ib += 1;
            } else if la < lb {
                scratch.a_only.push(la);
                ia += 1;
            } else {
                scratch.b_only.push(lb);
                ib += 1;
            }
        }
        scratch.a_only.extend_from_slice(&lu[ia..]);
        scratch.b_only.extend_from_slice(&lv[ib..]);
        if shared_count == 0 {
            return None;
        }

        let fill = if all_equal_weights {
            let mut missing = 0u64;
            for &a in &scratch.a_only {
                let row = &adj[a * words..(a + 1) * words];
                for &b in &scratch.b_only {
                    missing += ((row[b >> 6] >> (b & 63)) & 1) ^ 1;
                }
            }
            missing as u128
        } else {
            let mut weighted = 0u128;
            for &a in &scratch.a_only {
                let row = &adj[a * words..(a + 1) * words];
                let mut miss_w = 0u64;
                for &b in &scratch.b_only {
                    if (row[b >> 6] & (1u64 << (b & 63))) == 0 {
                        miss_w = miss_w.saturating_add(local_weight[b]);
                    }
                }
                weighted = weighted
                    .saturating_add((local_weight[a] as u128).saturating_mul(miss_w as u128));
            }
            weighted
        };

        let (eu, ev) = (tree.nodes[lo].elems, tree.nodes[hi].elems);
        let out_elems = if eu < u128::MAX && ev < u128::MAX && shared_dim < u128::MAX {
            (eu / shared_dim.max(1)).saturating_mul(ev / shared_dim.max(1))
        } else {
            scratch
                .a_only
                .iter()
                .chain(&scratch.b_only)
                .fold(1u128, |acc, &l| acc.saturating_mul(local_dim[l] as u128))
        };
        let flops = finite_flops((out_elems as f64) * (shared_dim as f64));
        Some((fill, out_elems, flops.to_bits(), min_leg, lo, hi))
    };

    let mut initial_pairs: Vec<(usize, usize)> = Vec::new();
    for &[h0, h1] in &leg_holders {
        if h0 != usize::MAX && h1 != usize::MAX && h0 != h1 {
            initial_pairs.push(if h0 < h1 { (h0, h1) } else { (h1, h0) });
        }
    }
    initial_pairs.sort_unstable();
    initial_pairs.dedup();
    for (u, v) in initial_pairs {
        if let Some(key) = eval_pair(&tree, &node_local_legs, &adj, &mut scratch, u, v) {
            heap.push(Reverse(key));
        }
    }

    let mut a_only: SmallVec<[usize; 16]> = SmallVec::new();
    let mut b_only: SmallVec<[usize; 16]> = SmallVec::new();
    let mut b_others: SmallVec<[usize; 16]> = SmallVec::new();
    let mut affected: SmallVec<[(usize, usize); 32]> = SmallVec::new();
    let mut neighbors: SmallVec<[usize; 16]> = SmallVec::new();

    while let Some(Reverse((_, _, _, _, lo, hi))) = heap.pop() {
        if !live[lo] || !live[hi] {
            continue;
        }
        live[lo] = false;
        live[hi] = false;

        let w = tree.push_internal(lo, hi, &net.leg_dim);
        live.push(true);

        a_only.clear();
        b_only.clear();
        let mut w_legs: SmallVec<[usize; 8]> = SmallVec::new();
        {
            let (lu, lv) = (&node_local_legs[lo], &node_local_legs[hi]);
            let (mut ia, mut ib) = (0usize, 0usize);
            while ia < lu.len() && ib < lv.len() {
                let (la, lb) = (lu[ia], lv[ib]);
                if la == lb {
                    ia += 1;
                    ib += 1;
                } else if la < lb {
                    a_only.push(la);
                    w_legs.push(la);
                    ia += 1;
                } else {
                    b_only.push(lb);
                    w_legs.push(lb);
                    ib += 1;
                }
            }
            for &la in &lu[ia..] {
                a_only.push(la);
                w_legs.push(la);
            }
            for &lb in &lv[ib..] {
                b_only.push(lb);
                w_legs.push(lb);
            }
        }

        neighbors.clear();
        for &l in &w_legs {
            let holders = &mut leg_holders[l];
            if holders[0] == lo || holders[0] == hi {
                holders[0] = w;
            } else if holders[1] == lo || holders[1] == hi {
                holders[1] = w;
            }
            let other = other_live_holder(*holders, w, &live);
            if other != usize::MAX {
                neighbors.push(other);
            }
        }
        neighbors.sort_unstable();
        neighbors.dedup();
        node_local_legs.push(w_legs);

        b_others.clear();
        for &b in &b_only {
            b_others.push(other_live_holder(leg_holders[b], w, &live));
        }

        affected.clear();
        for &a in &a_only {
            let other_a = other_live_holder(leg_holders[a], w, &live);
            for (&b, &other_b) in b_only.iter().zip(&b_others) {
                let mask_b = 1u64 << (b & 63);
                let idx_ab = a * words + (b >> 6);
                if (adj[idx_ab] & mask_b) == 0 {
                    adj[idx_ab] |= mask_b;
                    adj[b * words + (a >> 6)] |= 1u64 << (a & 63);
                    if other_a != usize::MAX && other_b != usize::MAX && other_a != other_b {
                        let pair = if other_a < other_b {
                            (other_a, other_b)
                        } else {
                            (other_b, other_a)
                        };
                        affected.push(pair);
                    }
                }
            }
        }
        affected.sort_unstable();
        affected.dedup();

        for &(px, py) in &affected {
            if legs_overlap(&node_local_legs[px], &node_local_legs[py])
                && let Some(key) = eval_pair(&tree, &node_local_legs, &adj, &mut scratch, px, py)
            {
                heap.push(Reverse(key));
            }
        }
        for &nb in &neighbors {
            if let Some(key) = eval_pair(&tree, &node_local_legs, &adj, &mut scratch, w, nb) {
                heap.push(Reverse(key));
            }
        }
    }

    let roots: Vec<usize> = live
        .iter()
        .enumerate()
        .filter_map(|(i, &is_live)| is_live.then_some(i))
        .collect();
    debug_assert_eq!(
        roots.len(),
        1,
        "connected component must reduce to one root"
    );
    tree.root = if roots.len() == 1 {
        roots[0]
    } else {
        merge_roots_greedy(&mut tree, &roots, &net.leg_dim)
    };
    tree.recompute_stats();
    tree
}

#[inline(always)]
fn other_live_holder(holders: [usize; 2], current: usize, live: &[bool]) -> usize {
    let other = if holders[0] == current {
        holders[1]
    } else {
        holders[0]
    };
    if other != usize::MAX && live[other] {
        other
    } else {
        usize::MAX
    }
}

/// Exact intermediate peak tracker for SA proposals: O(1) for power-of-two
/// leg dimensions and O(distinct_sizes) for general dimensions.
#[derive(Clone)]
enum PeakTracker {
    Pow2 {
        counts: Box<[u32; 130]>,
        max_b: usize,
    },
    General(Vec<(u128, u32)>),
}

impl PeakTracker {
    fn from_tree(tree: &CoreTree, all_pow2: bool) -> Self {
        if all_pow2 {
            let mut counts = Box::new([0u32; 130]);
            let mut max_b = 0usize;
            for node in &tree.nodes {
                if node.children.is_some() {
                    let b = pow2_bucket(node.elems);
                    counts[b] += 1;
                    max_b = max_b.max(b);
                }
            }
            Self::Pow2 { counts, max_b }
        } else {
            let mut vals: Vec<u128> = tree
                .nodes
                .iter()
                .filter(|n| n.children.is_some())
                .map(|n| n.elems)
                .collect();
            vals.sort_unstable();
            let mut entries: Vec<(u128, u32)> = Vec::new();
            for v in vals {
                if let Some(last) = entries.last_mut()
                    && last.0 == v
                {
                    last.1 += 1;
                } else {
                    entries.push((v, 1));
                }
            }
            Self::General(entries)
        }
    }

    #[inline(always)]
    fn current(&self) -> (u128, f64, u32) {
        match self {
            Self::Pow2 { counts, max_b } => {
                (bucket_value(*max_b), bucket_log(*max_b), counts[*max_b])
            }
            Self::General(entries) => match entries.last() {
                Some(&(val, count)) => (val, (val.max(1) as f64).log2(), count),
                None => (0, 0.0, 0),
            },
        }
    }

    #[inline(always)]
    fn apply(&mut self, old_vals: &[u128], new_vals: &[u128]) {
        match self {
            Self::Pow2 { counts, max_b } => {
                for &v in old_vals {
                    counts[pow2_bucket(v)] -= 1;
                }
                for &v in new_vals {
                    let nb = pow2_bucket(v);
                    counts[nb] += 1;
                    *max_b = (*max_b).max(nb);
                }
                while *max_b > 0 && counts[*max_b] == 0 {
                    *max_b -= 1;
                }
            }
            Self::General(entries) => {
                for &v in old_vals {
                    if let Ok(pos) = entries.binary_search_by_key(&v, |&(x, _)| x) {
                        if entries[pos].1 <= 1 {
                            entries.remove(pos);
                        } else {
                            entries[pos].1 -= 1;
                        }
                    }
                }
                for &v in new_vals {
                    match entries.binary_search_by_key(&v, |&(x, _)| x) {
                        Ok(pos) => entries[pos].1 += 1,
                        Err(pos) => entries.insert(pos, (v, 1)),
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn peek(&mut self, old_vals: &[u128], new_vals: &[u128]) -> (u128, f64, u32) {
        let saved_max = match self {
            Self::Pow2 { max_b, .. } => *max_b,
            Self::General(_) => 0,
        };
        self.apply(old_vals, new_vals);
        let res = self.current();
        self.apply(new_vals, old_vals);
        if let Self::Pow2 { max_b, .. } = self {
            *max_b = saved_max;
        }
        res
    }
}

#[inline(always)]
fn pow2_bucket(elems: u128) -> usize {
    if elems == 0 {
        0
    } else if elems == u128::MAX {
        129
    } else {
        (128 - elems.leading_zeros()) as usize
    }
}

#[inline(always)]
fn bucket_value(bucket: usize) -> u128 {
    match bucket {
        0 => 0,
        1..=128 => 1u128 << (bucket - 1),
        _ => u128::MAX,
    }
}

#[inline(always)]
fn bucket_log(bucket: usize) -> f64 {
    match bucket {
        0 => 0.0,
        1..=128 => (bucket - 1) as f64,
        _ => 128.0,
    }
}

#[derive(Clone, Copy)]
struct SaWeights {
    sc_weight: f64,
    peak_weight: f64,
    rw_weight: f64,
    tc_weight: f64,
    sc_target: f64,
    beta_min: f64,
    beta_max: f64,
    global_energy: bool,
}

// Three Kalachev local potential profiles (2D grids, deep chains) plus one
// global peak profile (rugged expander graphs).
const UNSLICED_PROFILES: [(SaWeights, f64); 4] = [
    (
        SaWeights {
            sc_weight: 1.5,
            peak_weight: 2.0,
            rw_weight: 0.25,
            tc_weight: 0.75,
            sc_target: 0.0,
            beta_min: 0.05,
            beta_max: 15.0,
            global_energy: false,
        },
        3.0,
    ),
    (
        SaWeights {
            sc_weight: 2.5,
            peak_weight: 3.0,
            rw_weight: 0.2,
            tc_weight: 0.5,
            sc_target: 0.0,
            beta_min: 0.02,
            beta_max: 14.0,
            global_energy: false,
        },
        5.0,
    ),
    (
        SaWeights {
            sc_weight: 2.0,
            peak_weight: 2.5,
            rw_weight: 0.15,
            tc_weight: 1.0,
            sc_target: 0.0,
            beta_min: 0.05,
            beta_max: 12.0,
            global_energy: false,
        },
        2.0,
    ),
    (
        SaWeights {
            sc_weight: 2.5,
            peak_weight: 0.0,
            rw_weight: 0.4,
            tc_weight: 0.4,
            sc_target: 0.0,
            beta_min: 0.01,
            beta_max: 15.0,
            global_energy: true,
        },
        0.0,
    ),
];

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn move_delta(
    old_logs: &[f64],
    new_logs: &[f64],
    old_local_flops: f64,
    new_local_flops: f64,
    old_log_peak: f64,
    old_peak_count: u32,
    new_log_peak: f64,
    new_peak_count: u32,
    old_total: u128,
    new_total: u128,
    old_tot_flops: f64,
    new_tot_flops: f64,
    w: &SaWeights,
) -> f64 {
    let old_p = old_log_peak + (old_peak_count as f64) / ((old_peak_count as f64) + 4.0);
    let new_p = new_log_peak + (new_peak_count as f64) / ((new_peak_count as f64) + 4.0);
    if w.global_energy {
        let d_rw = (new_total.max(1) as f64).log2() - (old_total.max(1) as f64).log2();
        let d_tc = finite_flops(new_tot_flops).log2() - finite_flops(old_tot_flops).log2();
        return w.sc_weight * (new_p - old_p) + w.rw_weight * d_rw + w.tc_weight * d_tc;
    }
    let mut d_sc = 0.0f64;
    let mut d_rw = 0.0f64;
    for (&ol, &nl) in old_logs.iter().zip(new_logs) {
        d_sc += (nl - w.sc_target).max(0.0) - (ol - w.sc_target).max(0.0);
        d_rw += nl - ol;
    }
    let d_tc = finite_flops(new_local_flops).log2() - finite_flops(old_local_flops).log2();
    w.sc_weight * d_sc + w.peak_weight * (new_p - old_p) + w.rw_weight * d_rw + w.tc_weight * d_tc
}

#[inline(always)]
fn is_better_treesa(
    a_peak: u128,
    a_total: u128,
    a_flops: f64,
    b_peak: u128,
    b_total: u128,
    b_flops: f64,
) -> bool {
    if a_peak != b_peak {
        return a_peak < b_peak;
    }
    let a_dom_flops = a_flops < b_flops * (1.0 - 1e-12);
    let b_dom_flops = b_flops < a_flops * (1.0 - 1e-12);
    if a_dom_flops && a_total <= b_total {
        return true;
    }
    if a_total < b_total && !b_dom_flops {
        return true;
    }
    a_flops < b_flops * 0.85 && (a_total as f64) <= (b_total as f64) * 1.10
}

#[inline(always)]
fn eval_merge_stats(
    a: &TreeNode,
    b: &TreeNode,
    a_log: f64,
    b_log: f64,
    leg_dim: &[usize],
    leg_log: &[f64],
) -> Option<(u128, f64, f64)> {
    let (la, lb) = (&a.legs, &b.legs);
    let (mut ia, mut ib) = (0usize, 0usize);
    let (mut shared_count, mut shared_u128, mut shared_log) = (0usize, 1u128, 0.0f64);

    while ia < la.len() && ib < lb.len() {
        let (x, y) = (la[ia], lb[ib]);
        if x == y {
            shared_count += 1;
            shared_u128 = shared_u128.saturating_mul(leg_dim[x] as u128);
            shared_log += leg_log[x];
            ia += 1;
            ib += 1;
        } else if x < y {
            ia += 1;
        } else {
            ib += 1;
        }
    }
    if shared_count == 0 {
        return None;
    }

    let out_log = (a_log + b_log - 2.0 * shared_log).max(0.0);
    let out_elems = if a.elems < u128::MAX && b.elems < u128::MAX && shared_u128 < u128::MAX {
        (a.elems / shared_u128.max(1)).saturating_mul(b.elems / shared_u128.max(1))
    } else {
        sym_diff_elems(la, lb, leg_dim)
    };
    let flops = if out_elems < u128::MAX && shared_u128 < u128::MAX && shared_log < 900.0 {
        finite_flops((out_elems as f64) * (shared_u128 as f64))
    } else {
        (out_log + shared_log).min(MAX_FINITE_EXP2).exp2()
    };
    Some((out_elems, out_log, flops))
}

fn sym_diff_elems(la: &[usize], lb: &[usize], leg_dim: &[usize]) -> u128 {
    let mut elems = 1u128;
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < la.len() && ib < lb.len() {
        let (x, y) = (la[ia], lb[ib]);
        if x == y {
            ia += 1;
            ib += 1;
        } else if x < y {
            elems = elems.saturating_mul(leg_dim[x] as u128);
            ia += 1;
        } else {
            elems = elems.saturating_mul(leg_dim[y] as u128);
            ib += 1;
        }
    }
    for &x in &la[ia..] {
        elems = elems.saturating_mul(leg_dim[x] as u128);
    }
    for &y in &lb[ib..] {
        elems = elems.saturating_mul(leg_dim[y] as u128);
    }
    elems
}

fn sym_diff_legs(la: &[usize], lb: &[usize]) -> SmallVec<[usize; 8]> {
    let mut out: SmallVec<[usize; 8]> = SmallVec::with_capacity(la.len() + lb.len());
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < la.len() && ib < lb.len() {
        let (x, y) = (la[ia], lb[ib]);
        if x == y {
            ia += 1;
            ib += 1;
        } else if x < y {
            out.push(x);
            ia += 1;
        } else {
            out.push(y);
            ib += 1;
        }
    }
    out.extend_from_slice(&la[ia..]);
    out.extend_from_slice(&lb[ib..]);
    out
}

#[inline(always)]
fn parent_flops(
    l_elems: u128,
    l_log: f64,
    r_elems: u128,
    r_log: f64,
    u_elems: u128,
    u_log: f64,
) -> f64 {
    let log_sum = l_log + r_log + u_log;
    if log_sum < 900.0 && l_elems < u128::MAX && r_elems < u128::MAX && u_elems < u128::MAX {
        finite_flops(((l_elems as f64) * (r_elems as f64) * (u_elems as f64)).sqrt())
    } else {
        (0.5 * log_sum).min(MAX_FINITE_EXP2).exp2()
    }
}

#[derive(Clone, Copy)]
enum LocalMove {
    RotL0,
    RotL1,
    RotR0,
    RotR1,
    Swap0,
    Swap1,
}

#[derive(Clone)]
struct SaState {
    tree: CoreTree,
    log_elems: Vec<f64>,
    peak_tracker: PeakTracker,
    cur_total: u128,
    hoisted_flops: f64,
    active_flops: f64,
    slice_count: usize,
}

impl SaState {
    fn from_tree(tree: CoreTree, leg_log: &[f64], all_pow2: bool, slice_count: usize) -> Self {
        let log_elems: Vec<f64> = tree
            .nodes
            .iter()
            .map(|n| n.legs.iter().map(|&l| leg_log[l]).sum())
            .collect();
        let peak_tracker = PeakTracker::from_tree(&tree, all_pow2);
        let cur_total = tree.total;
        let (mut hoisted_flops, mut active_flops) = (0.0f64, 0.0f64);
        for n in &tree.nodes {
            if n.children.is_some() {
                if n.dep {
                    active_flops = finite_nonneg(active_flops + finite_nonneg(n.flops));
                } else {
                    hoisted_flops = finite_nonneg(hoisted_flops + finite_nonneg(n.flops));
                }
            }
        }
        Self {
            tree,
            log_elems,
            peak_tracker,
            cur_total,
            hoisted_flops,
            active_flops,
            slice_count,
        }
    }

    #[inline(always)]
    fn total_flops(&self) -> f64 {
        finite_flops(self.hoisted_flops + (self.slice_count as f64) * self.active_flops)
    }

    fn refresh_sums(&mut self, internals: &[usize]) {
        let (mut h, mut a, mut t) = (0.0f64, 0.0f64, 0u128);
        for &id in internals {
            let n = &self.tree.nodes[id];
            t = t.saturating_add(n.elems);
            if n.dep {
                a = finite_nonneg(a + finite_nonneg(n.flops));
            } else {
                h = finite_nonneg(h + finite_nonneg(n.flops));
            }
        }
        self.hoisted_flops = h;
        self.active_flops = a;
        self.cur_total = t;
    }

    #[allow(clippy::too_many_arguments)]
    fn try_local_move(
        &mut self,
        u: usize,
        beta: f64,
        weights: &SaWeights,
        leg_dim: &[usize],
        leg_log: &[f64],
        rng: &mut ChaCha8Rng,
    ) -> Option<u128> {
        let (l, r) = self.tree.nodes[u].children?;
        let (l_ch, r_ch) = (self.tree.nodes[l].children, self.tree.nodes[r].children);
        let mut avail = [LocalMove::RotL0; 6];
        let mut n_avail = 0usize;
        if l_ch.is_some() {
            avail[n_avail] = LocalMove::RotL0;
            avail[n_avail + 1] = LocalMove::RotL1;
            n_avail += 2;
        }
        if r_ch.is_some() {
            avail[n_avail] = LocalMove::RotR0;
            avail[n_avail + 1] = LocalMove::RotR1;
            n_avail += 2;
        }
        if l_ch.is_some() && r_ch.is_some() {
            avail[n_avail] = LocalMove::Swap0;
            avail[n_avail + 1] = LocalMove::Swap1;
            n_avail += 2;
        }
        if n_avail == 0 {
            return None;
        }

        let mv = avail[rng.random_range(0..n_avail)];
        let (_, cur_log_peak, cur_peak_count) = self.peak_tracker.current();
        let sc_f = self.slice_count as f64;
        let u_dep = self.tree.nodes[u].dep;
        let u_scale = if u_dep { sc_f } else { 1.0 };
        let old_tot_flops = self.total_flops();

        match mv {
            LocalMove::RotL0 | LocalMove::RotL1 | LocalMove::RotR0 | LocalMove::RotR1 => {
                let is_left = matches!(mv, LocalMove::RotL0 | LocalMove::RotL1);
                let (pivot, sib, stay, promote) = if is_left {
                    let (a, b) = l_ch.expect("left internal");
                    let (s, p) = if matches!(mv, LocalMove::RotL0) {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    (l, r, s, p)
                } else {
                    let (c, d) = r_ch.expect("right internal");
                    let (s, p) = if matches!(mv, LocalMove::RotR0) {
                        (d, c)
                    } else {
                        (c, d)
                    };
                    (r, l, s, p)
                };

                let (new_p_elems, new_p_log, new_p_flops) = eval_merge_stats(
                    &self.tree.nodes[stay],
                    &self.tree.nodes[sib],
                    self.log_elems[stay],
                    self.log_elems[sib],
                    leg_dim,
                    leg_log,
                )?;
                let new_u_flops = parent_flops(
                    new_p_elems,
                    new_p_log,
                    self.tree.nodes[promote].elems,
                    self.log_elems[promote],
                    self.tree.nodes[u].elems,
                    self.log_elems[u],
                );
                let old_p_elems = self.tree.nodes[pivot].elems;
                let new_total = self
                    .cur_total
                    .saturating_sub(old_p_elems)
                    .saturating_add(new_p_elems);
                let old_p_dep = self.tree.nodes[pivot].dep;
                let new_p_dep = self.tree.nodes[stay].dep || self.tree.nodes[sib].dep;

                let old_p_flops = finite_nonneg(self.tree.nodes[pivot].flops);
                let old_u_flops = finite_nonneg(self.tree.nodes[u].flops);
                let (mut new_h, mut new_a) = (self.hoisted_flops, self.active_flops);
                for &(dep, fl) in &[
                    (old_p_dep, -old_p_flops),
                    (new_p_dep, new_p_flops),
                    (u_dep, new_u_flops - old_u_flops),
                ] {
                    if dep {
                        new_a += fl;
                    } else {
                        new_h += fl;
                    }
                }
                new_h = finite_nonneg(new_h);
                new_a = finite_nonneg(new_a);
                let new_tot_flops = finite_flops(new_h + sc_f * new_a);
                let old_local = finite_flops(
                    (if old_p_dep { sc_f } else { 1.0 }) * old_p_flops + u_scale * old_u_flops,
                );
                let new_local = finite_flops(
                    (if new_p_dep { sc_f } else { 1.0 }) * new_p_flops + u_scale * new_u_flops,
                );
                let (new_peak, new_log_peak, new_peak_count) =
                    self.peak_tracker.peek(&[old_p_elems], &[new_p_elems]);
                let delta = move_delta(
                    &[self.log_elems[pivot]],
                    &[new_p_log],
                    old_local,
                    new_local,
                    cur_log_peak,
                    cur_peak_count,
                    new_log_peak,
                    new_peak_count,
                    self.cur_total,
                    new_total,
                    old_tot_flops,
                    new_tot_flops,
                    weights,
                );
                if !delta.is_finite()
                    || (delta > 0.0 && rng.random::<f64>() >= (-beta * delta).exp())
                {
                    return None;
                }

                let (ch0, ch1) = if is_left { (stay, sib) } else { (sib, stay) };
                let new_legs =
                    sym_diff_legs(&self.tree.nodes[ch0].legs, &self.tree.nodes[ch1].legs);
                let new_lc = self.tree.nodes[ch0].leaf_count + self.tree.nodes[ch1].leaf_count;
                self.tree.nodes[pivot].children = Some((ch0, ch1));
                self.tree.nodes[pivot].leaf_count = new_lc;
                self.tree.nodes[pivot].elems = new_p_elems;
                self.tree.nodes[pivot].flops = new_p_flops;
                self.tree.nodes[pivot].dep = new_p_dep;
                self.tree.nodes[pivot].legs = new_legs;
                self.log_elems[pivot] = new_p_log;

                self.tree.nodes[u].children = if is_left {
                    Some((pivot, promote))
                } else {
                    Some((promote, pivot))
                };
                self.tree.nodes[u].flops = new_u_flops;
                self.tree.nodes[sib].parent = pivot;
                self.tree.nodes[promote].parent = u;

                self.peak_tracker.apply(&[old_p_elems], &[new_p_elems]);
                self.cur_total = new_total;
                self.hoisted_flops = new_h;
                self.active_flops = new_a;
                Some(new_peak)
            }
            LocalMove::Swap0 | LocalMove::Swap1 => {
                let (a, b) = l_ch.expect("left internal");
                let (c, d) = r_ch.expect("right internal");
                let (r1, l2) = if matches!(mv, LocalMove::Swap0) {
                    (c, d)
                } else {
                    (d, c)
                };
                let (new_l_elems, new_l_log, new_l_flops) = eval_merge_stats(
                    &self.tree.nodes[a],
                    &self.tree.nodes[r1],
                    self.log_elems[a],
                    self.log_elems[r1],
                    leg_dim,
                    leg_log,
                )?;
                let (new_r_elems, new_r_log, new_r_flops) = eval_merge_stats(
                    &self.tree.nodes[b],
                    &self.tree.nodes[l2],
                    self.log_elems[b],
                    self.log_elems[l2],
                    leg_dim,
                    leg_log,
                )?;
                let new_u_flops = parent_flops(
                    new_l_elems,
                    new_l_log,
                    new_r_elems,
                    new_r_log,
                    self.tree.nodes[u].elems,
                    self.log_elems[u],
                );
                let (old_l_elems, old_r_elems) =
                    (self.tree.nodes[l].elems, self.tree.nodes[r].elems);
                let new_total = self
                    .cur_total
                    .saturating_sub(old_l_elems)
                    .saturating_sub(old_r_elems)
                    .saturating_add(new_l_elems)
                    .saturating_add(new_r_elems);
                let new_l_dep = self.tree.nodes[a].dep || self.tree.nodes[r1].dep;
                let new_r_dep = self.tree.nodes[b].dep || self.tree.nodes[l2].dep;

                let old_l_flops = finite_nonneg(self.tree.nodes[l].flops);
                let old_r_flops = finite_nonneg(self.tree.nodes[r].flops);
                let old_u_flops = finite_nonneg(self.tree.nodes[u].flops);
                let (mut new_h, mut new_a) = (self.hoisted_flops, self.active_flops);
                for &(dep, fl) in &[
                    (self.tree.nodes[l].dep, -old_l_flops),
                    (self.tree.nodes[r].dep, -old_r_flops),
                    (new_l_dep, new_l_flops),
                    (new_r_dep, new_r_flops),
                    (u_dep, new_u_flops - old_u_flops),
                ] {
                    if dep {
                        new_a += fl;
                    } else {
                        new_h += fl;
                    }
                }
                new_h = finite_nonneg(new_h);
                new_a = finite_nonneg(new_a);
                let new_tot_flops = finite_flops(new_h + sc_f * new_a);
                let old_local = finite_flops(
                    (if self.tree.nodes[l].dep { sc_f } else { 1.0 }) * old_l_flops
                        + (if self.tree.nodes[r].dep { sc_f } else { 1.0 }) * old_r_flops
                        + u_scale * old_u_flops,
                );
                let new_local = finite_flops(
                    (if new_l_dep { sc_f } else { 1.0 }) * new_l_flops
                        + (if new_r_dep { sc_f } else { 1.0 }) * new_r_flops
                        + u_scale * new_u_flops,
                );
                let (new_peak, new_log_peak, new_peak_count) = self
                    .peak_tracker
                    .peek(&[old_l_elems, old_r_elems], &[new_l_elems, new_r_elems]);
                let delta = move_delta(
                    &[self.log_elems[l], self.log_elems[r]],
                    &[new_l_log, new_r_log],
                    old_local,
                    new_local,
                    cur_log_peak,
                    cur_peak_count,
                    new_log_peak,
                    new_peak_count,
                    self.cur_total,
                    new_total,
                    old_tot_flops,
                    new_tot_flops,
                    weights,
                );
                if !delta.is_finite()
                    || (delta > 0.0 && rng.random::<f64>() >= (-beta * delta).exp())
                {
                    return None;
                }

                let new_l_legs = sym_diff_legs(&self.tree.nodes[a].legs, &self.tree.nodes[r1].legs);
                let new_r_legs = sym_diff_legs(&self.tree.nodes[b].legs, &self.tree.nodes[l2].legs);
                let new_l_lc = self.tree.nodes[a].leaf_count + self.tree.nodes[r1].leaf_count;
                let new_r_lc = self.tree.nodes[b].leaf_count + self.tree.nodes[l2].leaf_count;

                self.tree.nodes[l].children = Some((a, r1));
                self.tree.nodes[l].leaf_count = new_l_lc;
                self.tree.nodes[l].elems = new_l_elems;
                self.tree.nodes[l].flops = new_l_flops;
                self.tree.nodes[l].dep = new_l_dep;
                self.tree.nodes[l].legs = new_l_legs;
                self.log_elems[l] = new_l_log;

                self.tree.nodes[r].children = Some((b, l2));
                self.tree.nodes[r].leaf_count = new_r_lc;
                self.tree.nodes[r].elems = new_r_elems;
                self.tree.nodes[r].flops = new_r_flops;
                self.tree.nodes[r].dep = new_r_dep;
                self.tree.nodes[r].legs = new_r_legs;
                self.log_elems[r] = new_r_log;

                self.tree.nodes[u].flops = new_u_flops;
                self.tree.nodes[r1].parent = l;
                self.tree.nodes[b].parent = r;
                self.tree.nodes[l2].parent = r;

                self.peak_tracker
                    .apply(&[old_l_elems, old_r_elems], &[new_l_elems, new_r_elems]);
                self.cur_total = new_total;
                self.hoisted_flops = new_h;
                self.active_flops = new_a;
                Some(new_peak)
            }
        }
    }
}

fn run_treesa_replica(
    start: &CoreTree,
    leg_dim: &[usize],
    leg_log: &[f64],
    all_pow2: bool,
    mut weights: SaWeights,
    n_sweeps: usize,
    rng: &mut ChaCha8Rng,
) -> CoreTree {
    let internals: Vec<usize> = start
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.children.is_some().then_some(i))
        .collect();
    if internals.len() < 2 {
        return start.clone();
    }

    let mut st = SaState::from_tree(start.clone(), leg_log, all_pow2, 1);
    let mut best_tree = st.tree.clone();
    let (mut best_peak, _, _) = st.peak_tracker.current();
    let mut best_total = st.cur_total;
    let mut best_flops = st.total_flops();
    let mut order = internals.clone();

    for sweep in 0..n_sweeps {
        let t = if n_sweeps <= 1 {
            1.0
        } else {
            sweep as f64 / (n_sweeps - 1) as f64
        };
        let beta = weights.beta_min * (weights.beta_max / weights.beta_min).powf(t);
        for i in (1..order.len()).rev() {
            let j = rng.random_range(0..=i);
            order.swap(i, j);
        }
        for &u in &order {
            if let Some(new_peak) = st.try_local_move(u, beta, &weights, leg_dim, leg_log, rng) {
                let new_flops = st.total_flops();
                if is_better_treesa(
                    new_peak,
                    st.cur_total,
                    new_flops,
                    best_peak,
                    best_total,
                    best_flops,
                ) {
                    if new_peak < best_peak && !weights.global_energy {
                        let new_log = (new_peak.max(1) as f64).log2();
                        weights.sc_target = weights.sc_target.min((new_log - 2.0).max(0.0));
                    }
                    best_peak = new_peak;
                    best_total = st.cur_total;
                    best_flops = new_flops;
                    best_tree = st.tree.clone();
                }
            }
        }
        st.refresh_sums(&internals);
    }

    best_tree.recompute_stats();
    best_tree
}

/// Run parallel TreeSA starting from `seeds`, polish the best replica with
/// bounded exact DP reconfiguration, and return it when it improves over `best`.
pub(super) fn optimize_component_treesa(
    seeds: &[CoreTree],
    best: &CoreTree,
    leg_dim: &[usize],
) -> Option<CoreTree> {
    if seeds.is_empty() || best.nodes.len() < 5 {
        return None;
    }
    #[cfg(test)]
    TREESA_CALLS.with(|c| c.set(c.get() + 1));

    let leg_log: Vec<f64> = leg_dim.iter().map(|&d| (d.max(1) as f64).log2()).collect();
    let all_pow2 = leg_dim.iter().all(|&d| d.is_power_of_two());
    let n_internals = best
        .nodes
        .iter()
        .filter(|n| n.children.is_some())
        .count()
        .max(1);
    let n_sweeps = if best.peak >= (1u128 << 26) {
        (80_000 / n_internals).clamp(180, 450)
    } else {
        (40_000 / n_internals).clamp(120, 300)
    };
    let best_log_peak = (best.peak.max(1) as f64).log2();

    let run_one = |rep: usize| -> CoreTree {
        let start = &seeds[rep % seeds.len()];
        let (mut weights, target_drop) = UNSLICED_PROFILES[rep % UNSLICED_PROFILES.len()];
        if !weights.global_energy {
            weights.sc_target = (best_log_peak - target_drop).max(0.0);
        }
        let seed = TREESA_SEED ^ ((rep as u64) << 32) ^ (n_internals as u64);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        run_treesa_replica(
            start, leg_dim, &leg_log, all_pow2, weights, n_sweeps, &mut rng,
        )
    };

    #[cfg(feature = "parallel")]
    let results: Vec<CoreTree> = if crate::backend::serial_kernels() {
        (0..TREESA_REPLICAS).map(run_one).collect()
    } else {
        (0..TREESA_REPLICAS).into_par_iter().map(run_one).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<CoreTree> = (0..TREESA_REPLICAS).map(run_one).collect();

    let mut winner = results.into_iter().min_by(|a, b| {
        a.peak
            .cmp(&b.peak)
            .then_with(|| a.flops.total_cmp(&b.flops))
            .then_with(|| a.total.cmp(&b.total))
    })?;

    reconfigure_tree(&mut winner, leg_dim);
    is_better_treesa(
        winner.peak,
        winner.total,
        winner.flops,
        best.peak,
        best.total,
        best.flops,
    )
    .then_some(winner)
}

/// Polish a heavy sliced contraction plan via capped parallel TreeSA
/// (`sc_target = log2(cap)`), keeping the peak within `cap` while reducing
/// multiply-adds weighted by slice count.
pub(super) fn polish_sliced_treesa(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    sliced: &[LegId],
    slice_count: usize,
    cap: usize,
) -> Option<(ContractionPlan, SliceCost)> {
    if plan.pairs.len() < 4 || metas.len() < 3 || sliced.is_empty() {
        return None;
    }

    let (base_tree, orig_leg_dim, eff_dim) = build_sliced_tree_from_plan(metas, plan, sliced)?;
    let eff_log: Vec<f64> = eff_dim.iter().map(|&d| (d.max(1) as f64).log2()).collect();
    let all_pow2 = orig_leg_dim.iter().all(|&d| d.is_power_of_two());
    let internals: Vec<usize> = base_tree
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.children.is_some().then_some(i))
        .collect();
    if internals.len() < 2 {
        return None;
    }

    let n_sweeps = (20_000 / internals.len()).clamp(80, 200);
    let cap_u128 = cap as u128;
    let sc_target = (cap.max(1) as f64).log2();

    let run_one = |rep: usize| -> Option<(CoreTree, f64, u128)> {
        let weights = SaWeights {
            sc_weight: if rep.is_multiple_of(2) { 2.5 } else { 3.5 },
            peak_weight: 2.5,
            rw_weight: 0.15,
            tc_weight: 1.0,
            sc_target,
            beta_min: if rep % 4 < 2 { 0.04 } else { 0.02 },
            beta_max: 14.0,
            global_energy: false,
        };
        let seed = TREESA_SLICED_SEED ^ ((rep as u64) << 32) ^ (internals.len() as u64);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut st = SaState::from_tree(base_tree.clone(), &eff_log, all_pow2, slice_count);
        let mut order = internals.clone();
        let mut best_fit: Option<(CoreTree, f64, u128)> = None;
        let (p0, _, _) = st.peak_tracker.current();
        if p0 <= cap_u128 {
            best_fit = Some((st.tree.clone(), st.total_flops(), st.cur_total));
        }

        for sweep in 0..n_sweeps {
            let t = if n_sweeps <= 1 {
                1.0
            } else {
                sweep as f64 / (n_sweeps - 1) as f64
            };
            let beta = weights.beta_min * (weights.beta_max / weights.beta_min).powf(t);
            for i in (1..order.len()).rev() {
                let j = rng.random_range(0..=i);
                order.swap(i, j);
            }
            for &u in &order {
                if let Some(new_peak) =
                    st.try_local_move(u, beta, &weights, &eff_dim, &eff_log, &mut rng)
                    && new_peak <= cap_u128
                {
                    let tf = st.total_flops();
                    let better = match &best_fit {
                        None => true,
                        Some((_, bf, bt)) => {
                            tf < *bf * (1.0 - 1e-9)
                                || (*bf >= tf * (1.0 - 1e-9) && st.cur_total < *bt)
                        }
                    };
                    if better {
                        best_fit = Some((st.tree.clone(), tf, st.cur_total));
                    }
                }
            }
            st.refresh_sums(&internals);
        }
        best_fit
    };

    #[cfg(feature = "parallel")]
    let results: Vec<Option<(CoreTree, f64, u128)>> = if crate::backend::serial_kernels() {
        (0..TREESA_SLICED_REPLICAS).map(run_one).collect()
    } else {
        (0..TREESA_SLICED_REPLICAS)
            .into_par_iter()
            .map(run_one)
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<Option<(CoreTree, f64, u128)>> =
        (0..TREESA_SLICED_REPLICAS).map(run_one).collect();

    let (mut win_tree, _, _) = results
        .into_iter()
        .flatten()
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)))?;

    let pre_plan = emit_plan_from_sliced_tree(metas, &win_tree, &orig_leg_dim);
    let pre_cost = sliced_cost(metas, &pre_plan, sliced, cap);

    let slice_weight = if slice_count > 1 {
        slice_count as f64
    } else {
        1.0
    };
    let (best_plan, best_cost) =
        if reconfigure_tree_with_params(&mut win_tree, &eff_dim, 2, 32, slice_weight, false) {
            let post_plan = emit_plan_from_sliced_tree(metas, &win_tree, &orig_leg_dim);
            let post_cost = sliced_cost(metas, &post_plan, sliced, cap);
            let post_better = post_cost.peak <= cap
                && (pre_cost.peak > cap
                    || (post_cost.total_flops(slice_count), post_cost.total)
                        < (pre_cost.total_flops(slice_count), pre_cost.total));
            if post_better {
                (post_plan, post_cost)
            } else {
                (pre_plan, pre_cost)
            }
        } else {
            (pre_plan, pre_cost)
        };

    (best_cost.peak <= cap).then_some((best_plan, best_cost))
}
