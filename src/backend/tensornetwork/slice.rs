//! Index slicing, bounded truncation and plan caching at the memory ceiling.

use std::borrow::Cow;

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::backend::tensor_peak_error;
use crate::error::Result;
use crate::limits::{LimitSource, ResolvedLimits};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::LegId;
use super::plan::{
    ContractionPlan, TensorMeta, contract_meta, contraction_result_size, join_disjoint,
    plan_with_restarts,
};
use super::tensor::{BufferPool, Tensor, contract, contract_with, transpose};
use crate::hash::FxHashMap;

/// Peak-intermediate cap, slice budget and truncation tolerance one
/// contraction runs under.
///
/// `tolerance` is the per-cut relative squared weight a bounded contraction
/// may discard; `None` keeps the contraction exact.
#[derive(Clone, Copy)]
pub(super) struct ContractionLimits {
    pub(super) peak_cap: usize,
    pub(super) peak_source: LimitSource,
    pub(super) slice_budget: usize,
    pub(super) tolerance: Option<f64>,
}

impl ContractionLimits {
    pub(super) fn new(limits: &ResolvedLimits, tolerance: Option<f64>) -> Self {
        Self {
            peak_cap: limits.tn_peak_elements(),
            peak_source: limits.tn_peak_qubits.source,
            slice_budget: limits.tn_slices.value,
            tolerance,
        }
    }
}

/// Legs fixed for a sliced contraction, in the order they were chosen.
///
/// `count` is the product of `dims`: one contraction per assignment. `peak`
/// is the largest intermediate one slice plans, in elements.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct SlicePlan {
    legs: SmallVec<[LegId; 4]>,
    dims: SmallVec<[usize; 4]>,
    pub(super) count: usize,
    pub(super) peak: usize,
}

#[cfg(test)]
impl SlicePlan {
    pub(super) fn from_legs(legs: &[LegId], dims: &[usize], peak: usize) -> Self {
        let count = dims.iter().product();
        Self {
            legs: SmallVec::from_slice(legs),
            dims: SmallVec::from_slice(dims),
            count,
            peak,
        }
    }

    #[cfg(feature = "parallel")]
    pub(super) fn legs(&self) -> &[LegId] {
        &self.legs
    }
}

thread_local! {
    pub(super) static LAST_SLICE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    pub(super) static LAST_DISCARDED: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// Slices the most recent contraction on this thread summed over, 1 when it
/// ran whole. Diagnostic for tests and tuning; not stable API.
#[doc(hidden)]
pub fn last_slice_count() -> usize {
    LAST_SLICE_COUNT.with(std::cell::Cell::get)
}

/// Relative squared weight the most recent contraction on this thread
/// discarded, summed over its cuts.
pub(super) fn last_discarded() -> f64 {
    LAST_DISCARDED.with(std::cell::Cell::get)
}

/// Cost of one slice of a plan, and the legs a further slice could act on.
///
/// `peak` is the largest intermediate, `total` sums them all, `hoisted_flops`
/// sums multiply-adds on slice-independent subtrees (executed once),
/// `active_flops` sums multiply-adds on slice-dependent steps (executed per
/// slice), and `hot` holds every leg carried by an intermediate over the cap.
/// Ranking on `total` and multiply-add work as well as `peak` carries the
/// search off a plateau, where several intermediates sit at the peak and no
/// single leg reaches all of them.
pub(super) struct SliceCost {
    pub(super) peak: usize,
    pub(super) total: usize,
    pub(super) hoisted_flops: usize,
    pub(super) active_flops: usize,
    #[cfg(feature = "parallel")]
    pub(super) active_par_flops: usize,
    pub(super) hot: Vec<LegId>,
}

impl SliceCost {
    fn total_flops(&self, slice_count: usize) -> usize {
        self.hoisted_flops
            .saturating_add(slice_count.saturating_mul(self.active_flops))
    }
}

/// Minimum contraction step multiply-adds (`m * k * n`) that dispatch in
/// parallel inside faer when outer slices run sequentially.
#[cfg(feature = "parallel")]
const INNER_PAR_FLOPS_MIN: usize = 1 << 20;

/// Minimum total slice work (complex multiply-adds) before extending a slice
/// plan for multi-wave Rayon parallelism. Below this threshold extra slicing
/// adds more scheduling overhead than it recovers.
#[cfg(feature = "parallel")]
const MIN_PAR_SLICE_WORK: usize = 1 << 18;

/// Target waves per Rayon worker when extending a slice plan for parallel
/// execution.
#[cfg(feature = "parallel")]
const PAR_SLICE_TARGET_WAVES: usize = 3;

/// Maximum total multiply-add multiplier over the cap-fitting slice plan that
/// parallel slice extension may pay to unlock concurrent waves.
#[cfg(feature = "parallel")]
const MAX_PAR_SLICE_FLOP_OVERHEAD: f64 = 2.0;

/// Maximum combined intermediate elements across concurrent slice workers:
/// 2^28 Complex64 elements (4 GiB), allowing full thread concurrency for
/// slices up to 2^24 elements on a 16-thread host while capping worker count
/// when individual slices are very large.
#[cfg(feature = "parallel")]
const MAX_CONCURRENT_SLICE_ELEMS: usize = 1 << 28;

/// Worker count for parallel slice execution: bounded by available threads,
/// slice count, and a combined intermediate memory ceiling across workers.
#[cfg(feature = "parallel")]
pub(super) fn slice_concurrency(
    slice_peak: usize,
    slice_count: usize,
    peak_cap: usize,
    threads: usize,
) -> usize {
    let mem_cap = peak_cap.max(MAX_CONCURRENT_SLICE_ELEMS);
    let by_mem = mem_cap / slice_peak.max(1);
    by_mem.clamp(1, slice_count.max(1)).min(threads.max(1))
}

fn contraction_flops(a: &TensorMeta, b: &TensorMeta) -> usize {
    let a_elems = a.num_elements();
    let mut b_free = 1usize;
    for (bi, &leg) in b.legs.iter().enumerate() {
        if !a.legs.contains(&leg) {
            b_free = b_free.saturating_mul(b.shape[bi]);
        }
    }
    a_elems.saturating_mul(b_free)
}

/// Replay `plan` over metadata with every leg in `sliced` pinned to extent 1.
///
/// Pinning rather than dropping the axis keeps every planned pair sharing the
/// legs it was planned on, so one tree serves every slice.
pub(super) fn sliced_cost(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    sliced: &[LegId],
    cap: usize,
) -> SliceCost {
    let mut dep = Vec::with_capacity(metas.len() + plan.pairs.len());
    let mut slots: Vec<Option<TensorMeta>> = metas
        .iter()
        .map(|meta| {
            let mut meta = meta.clone();
            let mut is_dep = false;
            for (axis, leg) in meta.legs.iter().enumerate() {
                if sliced.contains(leg) {
                    meta.shape[axis] = 1;
                    is_dep = true;
                }
            }
            dep.push(is_dep);
            Some(meta)
        })
        .collect();

    let mut cost = SliceCost {
        peak: 0,
        total: 0,
        hoisted_flops: 0,
        active_flops: 0,
        #[cfg(feature = "parallel")]
        active_par_flops: 0,
        hot: Vec::new(),
    };
    for &(i, j) in &plan.pairs {
        let a = slots[i].take().expect("planned pair is live");
        let b = slots[j].take().expect("planned pair is live");
        let is_dep = dep[i] || dep[j];
        dep.push(is_dep);
        let flops = contraction_flops(&a, &b);
        if is_dep {
            cost.active_flops = cost.active_flops.saturating_add(flops);
            #[cfg(feature = "parallel")]
            if flops >= INNER_PAR_FLOPS_MIN {
                cost.active_par_flops = cost.active_par_flops.saturating_add(flops);
            }
        } else {
            cost.hoisted_flops = cost.hoisted_flops.saturating_add(flops);
        }
        let result = contract_meta(&a, &b);
        let elements = result.num_elements();
        cost.peak = cost.peak.max(elements);
        cost.total = cost.total.saturating_add(elements);
        if elements > cap {
            for &leg in &result.legs {
                if !cost.hot.contains(&leg) {
                    cost.hot.push(leg);
                }
            }
        }
        slots.push(Some(result));
    }
    cost
}

/// Legs whose slices sum: shared by exactly two tensors, so fixing one splits
/// a contraction rather than an output index.
///
/// An open leg fixed the same way would want a scatter instead of a sum, and
/// the terminals holding open legs carry their own dense ceiling anyway.
fn sliceable_legs(metas: &[TensorMeta]) -> Vec<(LegId, usize)> {
    let mut seen: Vec<(LegId, usize, usize)> = Vec::new();
    for meta in metas {
        for (axis, &leg) in meta.legs.iter().enumerate() {
            match seen.iter_mut().find(|(held, _, _)| *held == leg) {
                Some((_, _, holders)) => *holders += 1,
                None => seen.push((leg, meta.shape[axis], 1)),
            }
        }
    }
    seen.into_iter()
        .filter(|&(_, dim, holders)| holders == 2 && dim > 1)
        .map(|(leg, dim, _)| (leg, dim))
        .collect()
}

#[cfg(test)]
thread_local! {
    pub(super) static SLICE_SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Pick sliced legs greedily by the peak each one buys, re-evaluating the peak
/// after every choice, until the per-slice peak fits under the cap.
///
/// Candidates come from the legs of the intermediates that are over the cap: a
/// leg none of them carries cannot bring the peak down, so the search stays on
/// a handful of ranks rather than on the leg count of the network. `None` when
/// the slice budget runs out first, or when no remaining candidate improves
/// the pair the search ranks on.
pub(super) fn choose_slices(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    limits: ContractionLimits,
) -> Option<SlicePlan> {
    #[cfg(test)]
    SLICE_SEARCHES.with(|calls| calls.set(calls.get() + 1));
    search_slices(metas, plan, limits)
}

fn effective_slice_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        if crate::backend::serial_kernels() {
            1
        } else {
            rayon::current_num_threads().max(1)
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

#[derive(Clone, Copy)]
struct SliceMetrics {
    peak: usize,
    total: usize,
    hoisted_flops: usize,
    active_flops: usize,
    #[cfg(feature = "parallel")]
    active_par_flops: usize,
}

impl SliceMetrics {
    fn total_flops(&self, slice_count: usize) -> usize {
        self.hoisted_flops
            .saturating_add(slice_count.saturating_mul(self.active_flops))
    }
}

struct StepEffect {
    step: u32,
    elem_div: usize,
    flop_div: usize,
}

struct CandMeta {
    leg: LegId,
    dim: usize,
    effects: Vec<StepEffect>,
}

/// Precomputed per-candidate impact on a fixed contraction plan.
///
/// Pinning a leg to extent 1 leaves the leg topology of every planned pair
/// intact, so each candidate leg only divides element and multiply-add counts
/// on steps that carry it and marks ancestor steps slice-dependent. Reusing
/// these tables evaluates each candidate without cloning `TensorMeta` trees.
struct SliceSearchState {
    cands: Vec<CandMeta>,
    step_out_cands: Vec<SmallVec<[u32; 8]>>,
    cur_elems: Vec<usize>,
    cur_flops: Vec<usize>,
    cur_dep: Vec<bool>,
    sliced: Vec<bool>,
    metrics: SliceMetrics,
}

impl SliceSearchState {
    fn new(metas: &[TensorMeta], plan: &ContractionPlan) -> Option<Self> {
        let raw_cands = sliceable_legs(metas);
        let num_cands = raw_cands.len();
        let num_steps = plan.pairs.len();
        let leaf_count = metas.len();

        let mut leg_to_cand: FxHashMap<LegId, u32> =
            FxHashMap::with_capacity_and_hasher(num_cands, Default::default());
        for (ci, &(leg, _)) in raw_cands.iter().enumerate() {
            leg_to_cand.insert(leg, ci as u32);
        }

        let mut leaf_holders: Vec<SmallVec<[u32; 2]>> = vec![SmallVec::new(); num_cands];
        for (slot, meta) in metas.iter().enumerate() {
            for &leg in &meta.legs {
                if let Some(&ci) = leg_to_cand.get(&leg) {
                    let holders = &mut leaf_holders[ci as usize];
                    let slot_u32 = slot as u32;
                    if !holders.contains(&slot_u32) {
                        holders.push(slot_u32);
                    }
                }
            }
        }

        let mut parent = vec![u32::MAX; leaf_count + num_steps];
        let mut slots: Vec<Option<TensorMeta>> = metas.iter().cloned().map(Some).collect();
        slots.reserve(num_steps);
        let mut cur_elems = Vec::with_capacity(num_steps);
        let mut cur_flops = Vec::with_capacity(num_steps);
        let mut step_out_cands: Vec<SmallVec<[u32; 8]>> = Vec::with_capacity(num_steps);
        let mut cand_out: Vec<Vec<u32>> = vec![Vec::new(); num_cands];
        let mut cand_flop: Vec<Vec<u32>> = vec![Vec::new(); num_cands];

        let mut peak = 0usize;
        let mut total = 0usize;
        let mut hoisted_flops = 0usize;
        for (step, &(i, j)) in plan.pairs.iter().enumerate() {
            let dst = (leaf_count + step) as u32;
            parent[i] = dst;
            parent[j] = dst;
            let a = slots[i].take().expect("planned pair is live");
            let b = slots[j].take().expect("planned pair is live");
            let flops = contraction_flops(&a, &b);
            if flops == usize::MAX {
                return None;
            }
            let step_u32 = step as u32;
            for &leg in &a.legs {
                if let Some(&ci) = leg_to_cand.get(&leg) {
                    cand_flop[ci as usize].push(step_u32);
                }
            }
            for &leg in &b.legs {
                if !a.legs.contains(&leg)
                    && let Some(&ci) = leg_to_cand.get(&leg)
                {
                    cand_flop[ci as usize].push(step_u32);
                }
            }
            let result = contract_meta(&a, &b);
            let elems = result.num_elements();
            if elems == usize::MAX {
                return None;
            }
            let mut out_c: SmallVec<[u32; 8]> = SmallVec::new();
            for &leg in &result.legs {
                if let Some(&ci) = leg_to_cand.get(&leg) {
                    cand_out[ci as usize].push(step_u32);
                    if !out_c.contains(&ci) {
                        out_c.push(ci);
                    }
                }
            }
            step_out_cands.push(out_c);
            cur_elems.push(elems);
            cur_flops.push(flops);
            peak = peak.max(elems);
            total = total.checked_add(elems)?;
            hoisted_flops = hoisted_flops.checked_add(flops)?;
            slots.push(Some(result));
        }

        let mut cands = Vec::with_capacity(num_cands);
        let mut dep_steps: Vec<u32> = Vec::new();
        for (ci, &(leg, dim)) in raw_cands.iter().enumerate() {
            dep_steps.clear();
            for &leaf in &leaf_holders[ci] {
                let mut cur = parent[leaf as usize];
                while cur != u32::MAX {
                    dep_steps.push(cur - leaf_count as u32);
                    cur = parent[cur as usize];
                }
            }
            dep_steps.sort_unstable();
            dep_steps.dedup();

            let outs = &cand_out[ci];
            let flops = &cand_flop[ci];
            let mut oi = 0usize;
            let mut fi = 0usize;
            let mut effects = Vec::with_capacity(dep_steps.len());
            for &step in &dep_steps {
                let mut elem_div = 1usize;
                while oi < outs.len() && outs[oi] == step {
                    elem_div = elem_div.checked_mul(dim)?;
                    oi += 1;
                }
                let mut flop_div = 1usize;
                while fi < flops.len() && flops[fi] == step {
                    flop_div = flop_div.checked_mul(dim)?;
                    fi += 1;
                }
                effects.push(StepEffect {
                    step,
                    elem_div,
                    flop_div,
                });
            }
            debug_assert_eq!(oi, outs.len());
            debug_assert_eq!(fi, flops.len());

            cands.push(CandMeta { leg, dim, effects });
        }

        Some(Self {
            cands,
            step_out_cands,
            cur_elems,
            cur_flops,
            cur_dep: vec![false; num_steps],
            sliced: vec![false; num_cands],
            metrics: SliceMetrics {
                peak,
                total,
                hoisted_flops,
                active_flops: 0,
                #[cfg(feature = "parallel")]
                active_par_flops: 0,
            },
        })
    }

    fn eval_candidate(&self, ci: usize) -> SliceMetrics {
        let mut total = self.metrics.total;
        let mut hoisted_flops = self.metrics.hoisted_flops;
        let mut active_flops = self.metrics.active_flops;
        #[cfg(feature = "parallel")]
        let mut active_par_flops = self.metrics.active_par_flops;
        let mut touched_peak = false;
        let effs = &self.cands[ci].effects;

        for eff in effs {
            let s = eff.step as usize;
            let old_e = self.cur_elems[s];
            if eff.elem_div > 1 {
                let new_e = old_e / eff.elem_div;
                total -= old_e - new_e;
                if old_e == self.metrics.peak {
                    touched_peak = true;
                }
            }
            let old_f = self.cur_flops[s];
            let new_f = if eff.flop_div > 1 {
                old_f / eff.flop_div
            } else {
                old_f
            };
            if self.cur_dep[s] {
                active_flops -= old_f - new_f;
                #[cfg(feature = "parallel")]
                {
                    if old_f >= INNER_PAR_FLOPS_MIN {
                        active_par_flops -= old_f;
                    }
                    if new_f >= INNER_PAR_FLOPS_MIN {
                        active_par_flops += new_f;
                    }
                }
            } else {
                hoisted_flops -= old_f;
                active_flops += new_f;
                #[cfg(feature = "parallel")]
                if new_f >= INNER_PAR_FLOPS_MIN {
                    active_par_flops += new_f;
                }
            }
        }

        let peak = if touched_peak {
            let mut max_e = 0usize;
            let mut ei = 0usize;
            for (s, &e) in self.cur_elems.iter().enumerate() {
                while ei < effs.len() && (effs[ei].step as usize) < s {
                    ei += 1;
                }
                let val = if ei < effs.len() && effs[ei].step as usize == s && effs[ei].elem_div > 1
                {
                    e / effs[ei].elem_div
                } else {
                    e
                };
                max_e = max_e.max(val);
            }
            max_e
        } else {
            self.metrics.peak
        };

        SliceMetrics {
            peak,
            total,
            hoisted_flops,
            active_flops,
            #[cfg(feature = "parallel")]
            active_par_flops,
        }
    }

    fn commit(&mut self, ci: usize, next_metrics: SliceMetrics) {
        self.sliced[ci] = true;
        for eff in &self.cands[ci].effects {
            let s = eff.step as usize;
            if eff.elem_div > 1 {
                self.cur_elems[s] /= eff.elem_div;
            }
            if eff.flop_div > 1 {
                self.cur_flops[s] /= eff.flop_div;
            }
            self.cur_dep[s] = true;
        }
        self.metrics = next_metrics;
    }

    fn hot_candidates(&self, cap: usize, seen: &mut [bool], out: &mut Vec<usize>) {
        out.clear();
        seen.fill(false);
        for (s, &elems) in self.cur_elems.iter().enumerate() {
            if elems > cap {
                for &ci in &self.step_out_cands[s] {
                    let idx = ci as usize;
                    if !self.sliced[idx] && !seen[idx] {
                        seen[idx] = true;
                        out.push(idx);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
fn estimate_slice_wall(
    metrics: &SliceMetrics,
    count: usize,
    peak_cap: usize,
    threads: usize,
) -> f64 {
    let inner_par = crate::backend::hybrid::performance_cores()
        .map_or(8, |p| p.count)
        .min(threads)
        .max(1) as f64;
    let conc = slice_concurrency(metrics.peak, count, peak_cap, threads);
    let hoisted = metrics.hoisted_flops as f64 / inner_par.min(2.0);
    let active_wall = if conc <= 1 {
        let par_part = metrics.active_par_flops as f64 / inner_par;
        let seq_part = metrics
            .active_flops
            .saturating_sub(metrics.active_par_flops) as f64;
        count as f64 * (par_part + seq_part)
    } else {
        let waves = count.div_ceil(conc);
        let balance = if conc < 4 {
            1.0
        } else if waves == 1 {
            1.12
        } else if waves == 2 {
            1.03
        } else {
            1.0
        };
        let per_worker = (count as f64 / conc as f64).max(waves as f64 * 0.85);
        per_worker * balance * metrics.active_flops as f64
    };
    hoisted + active_wall
}

fn search_slices(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    limits: ContractionLimits,
) -> Option<SlicePlan> {
    search_slices_for_threads(metas, plan, limits, effective_slice_threads())
}

pub(super) fn search_slices_for_threads(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    limits: ContractionLimits,
    threads: usize,
) -> Option<SlicePlan> {
    let Some(mut state) = SliceSearchState::new(metas, plan) else {
        return search_slices_fallback(metas, plan, limits, threads);
    };
    let mut legs: SmallVec<[LegId; 4]> = SmallVec::new();
    let mut dims: SmallVec<[usize; 4]> = SmallVec::new();
    let mut count = 1usize;
    let mut seen = vec![false; state.cands.len()];
    let mut hot: Vec<usize> = Vec::new();

    while state.metrics.peak > limits.peak_cap {
        state.hot_candidates(limits.peak_cap, &mut seen, &mut hot);
        let mut best: Option<(SliceMetrics, usize, usize)> = None;
        for &ci in &hot {
            let dim = state.cands[ci].dim;
            let next_count = count.saturating_mul(dim);
            if next_count > limits.slice_budget {
                continue;
            }
            let candidate = state.eval_candidate(ci);
            let cand_flops = candidate.total_flops(next_count);
            if best.as_ref().is_none_or(|(held, held_flops, _)| {
                (candidate.peak, candidate.total, cand_flops) < (held.peak, held.total, *held_flops)
            }) {
                best = Some((candidate, cand_flops, ci));
            }
        }
        let (candidate, _, ci) = best?;
        if (candidate.peak, candidate.total) >= (state.metrics.peak, state.metrics.total) {
            return None;
        }
        let leg = state.cands[ci].leg;
        let dim = state.cands[ci].dim;
        legs.push(leg);
        dims.push(dim);
        count *= dim;
        state.commit(ci, candidate);
    }

    if legs.is_empty() {
        return None;
    }

    #[cfg(feature = "parallel")]
    {
        if threads > 1 {
            let base_flops = state.metrics.total_flops(count);
            let target_slices = threads
                .saturating_mul(PAR_SLICE_TARGET_WAVES)
                .min(limits.slice_budget);
            if base_flops >= MIN_PAR_SLICE_WORK && count < target_slices {
                let max_flops = (base_flops as f64) * MAX_PAR_SLICE_FLOP_OVERHEAD;
                let mem_cap = limits.peak_cap.max(MAX_CONCURRENT_SLICE_ELEMS);
                let target_peak = (mem_cap / threads).max(1);
                let mut best_wall =
                    estimate_slice_wall(&state.metrics, count, limits.peak_cap, threads);
                let mut best_plan = SlicePlan {
                    legs: legs.clone(),
                    dims: dims.clone(),
                    count,
                    peak: state.metrics.peak,
                };

                while count < target_slices {
                    let hot_cap = if state.metrics.peak > target_peak {
                        target_peak
                    } else {
                        (state.metrics.peak / 4).max(1)
                    };
                    state.hot_candidates(hot_cap, &mut seen, &mut hot);
                    let cur_wall =
                        estimate_slice_wall(&state.metrics, count, limits.peak_cap, threads);
                    let need_peak_drop = state.metrics.peak > target_peak;

                    let mut next_choice: Option<(SliceMetrics, f64, usize, usize)> = None;
                    for &ci in &hot {
                        let dim = state.cands[ci].dim;
                        let next_count = count.saturating_mul(dim);
                        if next_count > limits.slice_budget {
                            continue;
                        }
                        let candidate = state.eval_candidate(ci);
                        let cand_flops = candidate.total_flops(next_count);
                        if (cand_flops as f64) > max_flops {
                            continue;
                        }
                        let cand_wall =
                            estimate_slice_wall(&candidate, next_count, limits.peak_cap, threads);
                        let better = match &next_choice {
                            None => true,
                            Some((held, held_wall, held_flops, _)) => {
                                let cand_wins_wall = cand_wall < cur_wall;
                                let held_wins_wall = *held_wall < cur_wall;
                                if need_peak_drop && !cand_wins_wall && !held_wins_wall {
                                    (candidate.peak, candidate.total, cand_flops)
                                        < (held.peak, held.total, *held_flops)
                                } else {
                                    (cand_wall.to_bits(), cand_flops, candidate.peak)
                                        < (held_wall.to_bits(), *held_flops, held.peak)
                                }
                            }
                        };
                        if better {
                            next_choice = Some((candidate, cand_wall, cand_flops, ci));
                        }
                    }

                    let Some((candidate, cand_wall, _, ci)) = next_choice else {
                        break;
                    };
                    if (candidate.peak, candidate.total)
                        >= (state.metrics.peak, state.metrics.total)
                        && cand_wall >= cur_wall
                    {
                        break;
                    }
                    let leg = state.cands[ci].leg;
                    let dim = state.cands[ci].dim;
                    legs.push(leg);
                    dims.push(dim);
                    count *= dim;
                    state.commit(ci, candidate);
                    if cand_wall < best_wall {
                        best_wall = cand_wall;
                        best_plan = SlicePlan {
                            legs: legs.clone(),
                            dims: dims.clone(),
                            count,
                            peak: state.metrics.peak,
                        };
                    }
                }
                return Some(best_plan);
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = threads;

    Some(SlicePlan {
        legs,
        dims,
        count,
        peak: state.metrics.peak,
    })
}

/// Fallback when an unsliced contraction plan saturates `usize` arithmetic.
fn search_slices_fallback(
    metas: &[TensorMeta],
    plan: &ContractionPlan,
    limits: ContractionLimits,
    threads: usize,
) -> Option<SlicePlan> {
    let _ = threads;
    let candidates = sliceable_legs(metas);
    let mut legs: SmallVec<[LegId; 4]> = SmallVec::new();
    let mut dims: SmallVec<[usize; 4]> = SmallVec::new();
    let mut count = 1usize;
    let mut cost = sliced_cost(metas, plan, &legs, limits.peak_cap);

    while cost.peak > limits.peak_cap {
        let mut best: Option<(SliceCost, usize, LegId, usize)> = None;
        for &leg in &cost.hot {
            if legs.contains(&leg) {
                continue;
            }
            let Some(&(_, dim)) = candidates.iter().find(|&&(held, _)| held == leg) else {
                continue;
            };
            let next_count = count.saturating_mul(dim);
            if next_count > limits.slice_budget {
                continue;
            }
            legs.push(leg);
            let candidate = sliced_cost(metas, plan, &legs, limits.peak_cap);
            legs.pop();
            let cand_flops = candidate.total_flops(next_count);
            if best.as_ref().is_none_or(|(held, held_flops, _, _)| {
                (candidate.peak, candidate.total, cand_flops) < (held.peak, held.total, *held_flops)
            }) {
                best = Some((candidate, cand_flops, leg, dim));
            }
        }
        let (candidate, _, leg, dim) = best?;
        if (candidate.peak, candidate.total) >= (cost.peak, cost.total) {
            return None;
        }
        legs.push(leg);
        dims.push(dim);
        count *= dim;
        cost = candidate;
    }

    if legs.is_empty() {
        return None;
    }

    Some(SlicePlan {
        legs,
        dims,
        count,
        peak: cost.peak,
    })
}

/// Copy `tensor` with each axis named in `pinned` held at one index and kept
/// at extent 1.
pub(super) fn pin_axes(tensor: &Tensor, pinned: &[(usize, usize)]) -> Tensor {
    let rank = tensor.rank();
    let mut strides: SmallVec<[usize; 6]> = SmallVec::from_elem(1usize, rank);
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * tensor.shape[axis + 1];
    }

    let mut shape = tensor.shape.clone();
    let mut source = 0usize;
    for &(axis, index) in pinned {
        source += index * strides[axis];
        shape[axis] = 1;
    }

    let total: usize = shape.iter().product();
    let mut data = Vec::with_capacity(total);
    let mut counter: SmallVec<[usize; 6]> = SmallVec::from_elem(0usize, rank);
    for _ in 0..total {
        data.push(tensor.data[source]);
        for axis in (0..rank).rev() {
            if shape[axis] == 1 {
                continue;
            }
            counter[axis] += 1;
            source += strides[axis];
            if counter[axis] < shape[axis] {
                break;
            }
            counter[axis] = 0;
            source -= strides[axis] * shape[axis];
        }
    }

    Tensor {
        data,
        shape,
        legs: tensor.legs.clone(),
    }
}

/// `(axis, slice_leg_index)` pairs for one slice-dependent leaf tensor.
type LeafPinMap = SmallVec<[(usize, usize); 4]>;

/// Pre-contracted slice-independent subtrees and active schedule shared across
/// every slice of one [`contract_slices`] call.
struct PreparedSlices {
    leaf_count: usize,
    total_slots: usize,
    dep_leaves: Vec<(usize, LeafPinMap)>,
    dep: Vec<bool>,
    hoisted: Vec<Option<Tensor>>,
    disjoint_clean: Vec<Tensor>,
    active_pairs: Vec<(usize, usize, usize)>,
    dep_roots: SmallVec<[usize; 4]>,
}

/// Contract every slice-independent subtree once and record the active pairs
/// and leaf pin maps each slice replays.
fn prepare_slices(tensors: &[Tensor], plan: &ContractionPlan, slice: &SlicePlan) -> PreparedSlices {
    let leaf_count = tensors.len();
    let total_slots = leaf_count + plan.pairs.len();
    let mut dep = vec![false; total_slots];
    let mut dep_leaves: Vec<(usize, LeafPinMap)> = Vec::new();
    let mut leaf_consumed = vec![false; leaf_count];
    let mut hoisted: Vec<Option<Tensor>> = vec![None; plan.pairs.len()];

    for (slot, tensor) in tensors.iter().enumerate() {
        let pinned_map: LeafPinMap = tensor
            .legs
            .iter()
            .enumerate()
            .filter_map(|(axis, leg)| {
                slice
                    .legs
                    .iter()
                    .position(|held| held == leg)
                    .map(|which| (axis, which))
            })
            .collect();
        if !pinned_map.is_empty() {
            dep[slot] = true;
            dep_leaves.push((slot, pinned_map));
        }
    }

    let mut active_pairs = Vec::new();
    let mut pre_pool = BufferPool::default();
    for (step, &(i, j)) in plan.pairs.iter().enumerate() {
        let dst = leaf_count + step;
        let is_dep = dep[i] || dep[j];
        dep[dst] = is_dep;
        if is_dep {
            active_pairs.push((i, j, dst));
        } else {
            let owned_a = if i < leaf_count {
                leaf_consumed[i] = true;
                None
            } else {
                Some(hoisted[i - leaf_count].take().expect("clean operand live"))
            };
            let owned_b = if j < leaf_count {
                leaf_consumed[j] = true;
                None
            } else {
                Some(hoisted[j - leaf_count].take().expect("clean operand live"))
            };
            let a_ref = owned_a.as_ref().unwrap_or_else(|| &tensors[i]);
            let b_ref = owned_b.as_ref().unwrap_or_else(|| &tensors[j]);
            let out = contract_with(a_ref, b_ref, &mut pre_pool);
            if let Some(a) = owned_a {
                pre_pool.give(a.data);
            }
            if let Some(b) = owned_b {
                pre_pool.give(b.data);
            }
            hoisted[step] = Some(out);
        }
    }

    let mut used_by_active = vec![false; total_slots];
    for &(i, j, _) in &active_pairs {
        used_by_active[i] = true;
        used_by_active[j] = true;
    }

    let mut disjoint_clean = Vec::new();
    for slot in 0..leaf_count {
        if !dep[slot] && !leaf_consumed[slot] && !used_by_active[slot] {
            disjoint_clean.push(tensors[slot].clone());
        }
    }
    for (step, held) in hoisted.iter_mut().enumerate() {
        if held.is_some() && !used_by_active[leaf_count + step] {
            disjoint_clean.push(held.take().expect("checked is_some"));
        }
    }

    let mut dep_roots = SmallVec::new();
    for &(leaf_slot, _) in &dep_leaves {
        if !used_by_active[leaf_slot] {
            dep_roots.push(leaf_slot);
        }
    }
    for &(_, _, dst) in &active_pairs {
        if !used_by_active[dst] {
            dep_roots.push(dst);
        }
    }

    PreparedSlices {
        leaf_count,
        total_slots,
        dep_leaves,
        dep,
        hoisted,
        disjoint_clean,
        active_pairs,
        dep_roots,
    }
}

#[cfg(test)]
pub(super) fn slice_hoist_stats(
    tensors: &[Tensor],
    plan: &ContractionPlan,
    slice: &SlicePlan,
) -> (usize, usize, usize) {
    let prepared = prepare_slices(tensors, plan, slice);
    let hoisted_pairs = plan.pairs.len() - prepared.active_pairs.len();
    (
        hoisted_pairs,
        prepared.active_pairs.len(),
        prepared.disjoint_clean.len(),
    )
}

/// Replay the slice-dependent portion of `prepared` for slice `index`,
/// borrowing hoisted clean tensors directly and recycling `slots` and `pool`.
fn run_prepared_slice(
    tensors: &[Tensor],
    prepared: &PreparedSlices,
    slice: &SlicePlan,
    index: usize,
    slots: &mut [Option<Tensor>],
    pool: &mut BufferPool,
) -> Tensor {
    let mut values: SmallVec<[usize; 4]> = SmallVec::new();
    let mut rest = index;
    for &dim in &slice.dims {
        values.push(rest % dim);
        rest /= dim;
    }

    for (leaf_slot, pinned_map) in &prepared.dep_leaves {
        let pinned: SmallVec<[(usize, usize); 4]> = pinned_map
            .iter()
            .map(|&(axis, which)| (axis, values[which]))
            .collect();
        slots[*leaf_slot] = Some(pin_axes(&tensors[*leaf_slot], &pinned));
    }

    for &(i, j, dst) in &prepared.active_pairs {
        let owned_a = prepared.dep[i].then(|| slots[i].take().expect("dep operand live"));
        let owned_b = prepared.dep[j].then(|| slots[j].take().expect("dep operand live"));
        let a_ref = owned_a.as_ref().unwrap_or_else(|| {
            if i < prepared.leaf_count {
                &tensors[i]
            } else {
                prepared.hoisted[i - prepared.leaf_count]
                    .as_ref()
                    .expect("hoisted operand live")
            }
        });
        let b_ref = owned_b.as_ref().unwrap_or_else(|| {
            if j < prepared.leaf_count {
                &tensors[j]
            } else {
                prepared.hoisted[j - prepared.leaf_count]
                    .as_ref()
                    .expect("hoisted operand live")
            }
        });
        let out = contract_with(a_ref, b_ref, pool);
        if let Some(a) = owned_a {
            pool.give(a.data);
        }
        if let Some(b) = owned_b {
            pool.give(b.data);
        }
        slots[dst] = Some(out);
    }

    if prepared.dep_roots.len() == 1 {
        slots[prepared.dep_roots[0]].take().expect("dep root live")
    } else {
        let roots: Vec<Option<Tensor>> = prepared
            .dep_roots
            .iter()
            .map(|&root| slots[root].take())
            .collect();
        join_disjoint(roots, pool)
    }
}

/// Add `addend` into `total` elementwise, taking it whole when there is no
/// running total yet, and returning `addend`'s buffer to `pool` when merged.
fn accumulate_slice_with_pool(
    total: Option<Tensor>,
    addend: Tensor,
    pool: Option<&mut BufferPool>,
) -> Tensor {
    let Some(mut total) = total else {
        return addend;
    };
    debug_assert_eq!(total.legs, addend.legs, "slices leave the same open legs");
    for (slot, term) in total.data.iter_mut().zip(&addend.data) {
        *slot += term;
    }
    if let Some(pool) = pool {
        pool.give(addend.data);
    }
    total
}

/// Sum the slices of `plan` over every assignment of the sliced legs.
///
/// Slice-independent subtrees are contracted once ahead of the loop and
/// borrowed across every slice. Under `parallel`, up to [`slice_concurrency`]
/// workers pull slices dynamically, each reusing one [`BufferPool`] inside
/// `with_serial_kernels` so inner GEMMs and transposes stay sequential without
/// oversubscribing threads.
pub(super) fn contract_slices(
    tensors: &[Tensor],
    plan: &ContractionPlan,
    slice: &SlicePlan,
    peak_cap: usize,
) -> Tensor {
    let prepared = prepare_slices(tensors, plan, slice);
    if prepared.dep_leaves.is_empty() {
        let mut pool = BufferPool::default();
        let slots: Vec<Option<Tensor>> = prepared.disjoint_clean.into_iter().map(Some).collect();
        let mut out = join_disjoint(slots, &mut pool);
        let scale = slice.count as f64;
        for val in &mut out.data {
            *val *= scale;
        }
        return out;
    }

    let summed = {
        #[cfg(feature = "parallel")]
        {
            let concurrency = if crate::backend::serial_kernels() {
                1
            } else {
                slice_concurrency(
                    slice.peak,
                    slice.count,
                    peak_cap,
                    rayon::current_num_threads().max(1),
                )
            };
            if concurrency <= 1 {
                let mut slots: Vec<Option<Tensor>> = vec![None; prepared.total_slots];
                let mut pool = BufferPool::default();
                let mut total = None;
                for index in 0..slice.count {
                    let part =
                        run_prepared_slice(tensors, &prepared, slice, index, &mut slots, &mut pool);
                    total = Some(accumulate_slice_with_pool(total, part, Some(&mut pool)));
                }
                total.expect("a slice plan holds at least one slice")
            } else {
                let next = std::sync::atomic::AtomicUsize::new(0);
                (0..concurrency)
                    .into_par_iter()
                    .map(|_| {
                        crate::backend::with_serial_kernels(|| {
                            let mut slots: Vec<Option<Tensor>> = vec![None; prepared.total_slots];
                            let mut pool = BufferPool::default();
                            let mut total = None;
                            loop {
                                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if index >= slice.count {
                                    break;
                                }
                                let part = run_prepared_slice(
                                    tensors, &prepared, slice, index, &mut slots, &mut pool,
                                );
                                total =
                                    Some(accumulate_slice_with_pool(total, part, Some(&mut pool)));
                            }
                            total
                        })
                    })
                    .reduce(
                        || None,
                        |left, right| match (left, right) {
                            (Some(a), Some(b)) => {
                                Some(accumulate_slice_with_pool(Some(a), b, None))
                            }
                            (Some(a), None) | (None, Some(a)) => Some(a),
                            (None, None) => None,
                        },
                    )
                    .expect("a slice plan holds at least one slice")
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            let _ = peak_cap;
            let mut slots: Vec<Option<Tensor>> = vec![None; prepared.total_slots];
            let mut pool = BufferPool::default();
            let mut total = None;
            for index in 0..slice.count {
                let part =
                    run_prepared_slice(tensors, &prepared, slice, index, &mut slots, &mut pool);
                total = Some(accumulate_slice_with_pool(total, part, Some(&mut pool)));
            }
            total.expect("a slice plan holds at least one slice")
        }
    };

    if prepared.disjoint_clean.is_empty() {
        return summed;
    }

    let mut final_slots = Vec::with_capacity(1 + prepared.disjoint_clean.len());
    final_slots.push(Some(summed));
    for clean in prepared.disjoint_clean {
        final_slots.push(Some(clean));
    }
    let mut pool = BufferPool::default();
    join_disjoint(final_slots, &mut pool)
}

/// Replay `plan` over `tensors`, holding the peak to the tensor-network cap.
///
/// A contraction whose planned peak fits runs whole. One that does not is
/// brought under the cap by the levers the limits allow, in order: bond
/// truncation when a tolerance is set, then index slicing over whatever is
/// still above the cap. Only a contraction over the cap after both is
/// rejected, and `backend` and `operation` name it. Every terminal contracts
/// through here, so all of them take that route.
pub(super) fn contract_within(
    tensors: &mut Vec<Tensor>,
    plan: &ContractionPlan,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    let mut pool = BufferPool::default();
    contract_within_with_pool(tensors, plan, limits, backend, operation, &mut pool)
}

pub(super) fn contract_within_with_pool(
    tensors: &mut Vec<Tensor>,
    plan: &ContractionPlan,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
    pool: &mut BufferPool,
) -> Result<Tensor> {
    if plan.peak <= limits.peak_cap {
        LAST_DISCARDED.with(|weight| weight.set(0.0));
        LAST_SLICE_COUNT.with(|count| count.set(1));
        return Ok(replay_plan_with_pool(tensors, plan, pool));
    }
    contract_reusing(tensors, plan, None, limits, backend, operation)
}

/// [`contract_within`], taking the slices from `slices` when that cache holds
/// a choice for the same network, plan and limits, and filling it otherwise.
fn contract_reusing(
    tensors: &mut Vec<Tensor>,
    plan: &ContractionPlan,
    slices: Option<&mut Option<CachedSlices>>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    LAST_DISCARDED.with(|weight| weight.set(0.0));
    if plan.peak <= limits.peak_cap {
        LAST_SLICE_COUNT.with(|count| count.set(1));
        return Ok(replay_plan(tensors, plan));
    }
    match limits.tolerance {
        Some(tolerance) => {
            contract_truncated(tensors, slices, limits, tolerance, backend, operation)
        }
        None => slice_to_fit(tensors, plan, slices, limits, backend, operation),
    }
}

/// Sum the slices that bring `plan` under the cap, or reject when the slice
/// budget cannot reach it.
///
/// The search replays the plan once per candidate leg at every step, so a
/// caller that contracts one network shape repeatedly passes `slices` to
/// search once per shape.
fn slice_to_fit(
    tensors: &mut Vec<Tensor>,
    plan: &ContractionPlan,
    slices: Option<&mut Option<CachedSlices>>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    let search = |tensors: &[Tensor]| {
        let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
        choose_slices(&metas, plan, limits)
    };
    let fresh;
    let slice = match slices {
        Some(cache) => {
            let key = slice_key(tensors, plan, limits);
            if cache.as_ref().is_none_or(|held| held.key != key) {
                *cache = Some(CachedSlices {
                    key,
                    slice: search(tensors),
                });
            }
            cache.as_ref().expect("cache filled above").slice.as_ref()
        }
        None => {
            fresh = search(tensors);
            fresh.as_ref()
        }
    };
    let Some(slice) = slice else {
        return Err(tensor_peak_error(
            backend,
            operation,
            plan.peak,
            limits.peak_cap,
            limits.peak_source,
        ));
    };
    LAST_SLICE_COUNT.with(|count| count.set(slice.count));
    let summed = contract_slices(tensors, plan, slice, limits.peak_cap);
    tensors.clear();
    Ok(summed)
}

/// Contract with intermediate bonds truncated at `tolerance`, slicing
/// whatever truncation leaves above the cap.
///
/// Each pass plans the live network, replays it as far as the cap allows, and
/// factors the operand of the first pair that would cross it. Keeping that
/// operand in factored form is what pays: the next plan contracts the small
/// side against the partner rather than the whole tensor. A pass that fails
/// to lower the peak and total it ranks on hands the rest to slicing, which
/// also bounds the loop, since both counts fall on every pass that continues.
fn contract_truncated(
    tensors: &mut Vec<Tensor>,
    slices: Option<&mut Option<CachedSlices>>,
    limits: ContractionLimits,
    tolerance: f64,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    let mut discarded = 0.0f64;
    let mut ranked = (usize::MAX, usize::MAX);
    loop {
        let plan = plan_with_restarts(tensors);
        if plan.peak <= limits.peak_cap {
            LAST_SLICE_COUNT.with(|count| count.set(1));
            LAST_DISCARDED.with(|weight| weight.set(discarded));
            return Ok(replay_plan(tensors, &plan));
        }
        if (plan.peak, plan.total) >= ranked {
            let summed = slice_to_fit(tensors, &plan, slices, limits, backend, operation)?;
            LAST_DISCARDED.with(|weight| weight.set(discarded));
            return Ok(summed);
        }
        ranked = (plan.peak, plan.total);
        let Some(step) = truncate_one(tensors, &plan, limits.peak_cap, tolerance) else {
            let plan = plan_with_restarts(tensors);
            let summed = slice_to_fit(tensors, &plan, slices, limits, backend, operation)?;
            LAST_DISCARDED.with(|weight| weight.set(discarded));
            return Ok(summed);
        };
        discarded += step;
    }
}

/// Replay `plan` until a pair would cross `cap`, then factor one of that
/// pair's operands and put both halves back among the live tensors.
///
/// Returns the relative squared weight the cut discarded, or `None` when
/// neither operand admits a cut that shrinks the blocked result. `tensors`
/// holds the network as far as the replay got either way, so the caller
/// replans rather than reusing `plan`.
fn truncate_one(
    tensors: &mut Vec<Tensor>,
    plan: &ContractionPlan,
    cap: usize,
    tolerance: f64,
) -> Option<f64> {
    let mut slots: Vec<Option<Tensor>> = std::mem::take(tensors).into_iter().map(Some).collect();
    let mut blocked = None;
    for &(i, j) in &plan.pairs {
        let a = slots[i].take().expect("planned pair is live");
        let b = slots[j].take().expect("planned pair is live");
        if contraction_result_size(&TensorMeta::of(&a), &TensorMeta::of(&b)) > cap {
            blocked = Some((a, b));
            break;
        }
        slots.push(Some(contract(&a, &b)));
    }

    let mut live: Vec<Tensor> = slots.into_iter().flatten().collect();
    let Some((a, b)) = blocked else {
        *tensors = live;
        return None;
    };

    let shared: SmallVec<[LegId; 6]> = a
        .legs
        .iter()
        .filter(|leg| b.legs.contains(leg))
        .copied()
        .collect();
    let bond = 1 + live
        .iter()
        .chain([&a, &b])
        .flat_map(|tensor| tensor.legs.iter().copied())
        .max()
        .expect("the blocked pair carries legs");
    let (first, second) = if free_size(&a, &shared) >= free_size(&b, &shared) {
        (a, b)
    } else {
        (b, a)
    };

    let cut = split_bond(&first, &shared, bond, tolerance)
        .map(|parts| (parts, false))
        .or_else(|| split_bond(&second, &shared, bond, tolerance).map(|parts| (parts, true)));

    let Some(((far, near, discarded), second_was_cut)) = cut else {
        live.push(first);
        live.push(second);
        *tensors = live;
        return None;
    };
    live.push(far);
    live.push(near);
    live.push(if second_was_cut { first } else { second });
    *tensors = live;
    Some(discarded)
}

/// Element count of the legs `tensor` does not share with its partner.
fn free_size(tensor: &Tensor, shared: &[LegId]) -> usize {
    tensor
        .legs
        .iter()
        .enumerate()
        .filter(|(_, leg)| !shared.contains(leg))
        .map(|(axis, _)| tensor.shape[axis])
        .product::<usize>()
        .max(1)
}

/// Factor `tensor` across the cut that puts the legs in `near` on one side,
/// joining the halves through a new `bond` truncated at `tolerance`.
///
/// Returns the far half, the near half carrying the singular values, and the
/// relative squared weight the cut discarded. `None` when the cut leaves one
/// side empty, or when the kept rank would not shrink the contraction the
/// caller is trying to fit, in which case holding the tensor whole is both
/// cheaper and exact.
pub(super) fn split_bond(
    tensor: &Tensor,
    near: &[LegId],
    bond: LegId,
    tolerance: f64,
) -> Option<(Tensor, Tensor, f64)> {
    let far_axes: SmallVec<[usize; 6]> = (0..tensor.rank())
        .filter(|&axis| !near.contains(&tensor.legs[axis]))
        .collect();
    let near_axes: SmallVec<[usize; 6]> = (0..tensor.rank())
        .filter(|&axis| near.contains(&tensor.legs[axis]))
        .collect();
    if far_axes.is_empty() || near_axes.is_empty() {
        return None;
    }

    let rows: usize = far_axes.iter().map(|&axis| tensor.shape[axis]).product();
    let cols: usize = near_axes.iter().map(|&axis| tensor.shape[axis]).product();

    let mut perm: SmallVec<[usize; 6]> = far_axes.clone();
    perm.extend_from_slice(&near_axes);
    let ordered = if perm
        .iter()
        .enumerate()
        .all(|(axis, &source)| axis == source)
    {
        Cow::Borrowed(tensor)
    } else {
        Cow::Owned(transpose(tensor, &perm))
    };

    let zero = Complex64::new(0.0, 0.0);
    let mut column_major = vec![zero; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            column_major[col * rows + row] = ordered.data[row * cols + col];
        }
    }
    let factored = crate::backend::mps::svd(&column_major, rows, cols);

    let total: f64 = factored.s.iter().map(|value| value * value).sum();
    if total <= 0.0 {
        return None;
    }
    let chi = kept_rank(&factored.s, total * tolerance);
    if chi >= rows {
        return None;
    }
    let discarded = factored.s[chi..]
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        / total;

    let mut far_shape: SmallVec<[usize; 6]> =
        far_axes.iter().map(|&axis| tensor.shape[axis]).collect();
    let mut far_legs: SmallVec<[LegId; 6]> =
        far_axes.iter().map(|&axis| tensor.legs[axis]).collect();
    far_shape.push(chi);
    far_legs.push(bond);
    let mut far_data = vec![zero; rows * chi];
    for row in 0..rows {
        for rank in 0..chi {
            far_data[row * chi + rank] = factored.u[rank * rows + row];
        }
    }

    let mut near_shape: SmallVec<[usize; 6]> = smallvec::smallvec![chi];
    let mut near_legs: SmallVec<[LegId; 6]> = smallvec::smallvec![bond];
    for &axis in &near_axes {
        near_shape.push(tensor.shape[axis]);
        near_legs.push(tensor.legs[axis]);
    }
    let mut near_data = vec![zero; chi * cols];
    for rank in 0..chi {
        let value = factored.s[rank];
        for col in 0..cols {
            near_data[rank * cols + col] = factored.vt[rank * cols + col] * value;
        }
    }

    Some((
        Tensor {
            data: far_data,
            shape: far_shape,
            legs: far_legs,
        },
        Tensor {
            data: near_data,
            shape: near_shape,
            legs: near_legs,
        },
        discarded,
    ))
}

/// Shortest prefix of the descending `values` that leaves at most `budget` of
/// squared weight behind, and never fewer than one.
pub(super) fn kept_rank(values: &[f64], budget: f64) -> usize {
    let mut discarded = 0.0f64;
    let mut kept = values.len();
    for (index, &value) in values.iter().enumerate().rev() {
        discarded += value * value;
        if discarded > budget {
            break;
        }
        kept = index;
    }
    kept.max(1)
}

/// Contract `tensors` along `plan`. Pairs the plan leaves uncontracted share
/// no leg and go to [`join_disjoint`].
pub(super) fn replay_plan(tensors: &mut Vec<Tensor>, plan: &ContractionPlan) -> Tensor {
    let mut pool = BufferPool::default();
    replay_plan_with_pool(tensors, plan, &mut pool)
}

/// [`replay_plan`] reusing caller-owned `pool` across multiple contractions.
pub(super) fn replay_plan_with_pool(
    tensors: &mut Vec<Tensor>,
    plan: &ContractionPlan,
    pool: &mut BufferPool,
) -> Tensor {
    let mut slots: Vec<Option<Tensor>> = std::mem::take(tensors).into_iter().map(Some).collect();
    for &(i, j) in &plan.pairs {
        let a_tensor = slots[i].take().expect("planned pair is live");
        let b_tensor = slots[j].take().expect("planned pair is live");
        debug_assert!(
            a_tensor.legs.iter().any(|leg| b_tensor.legs.contains(leg)),
            "planned pair shares a leg"
        );
        slots.push(Some(contract_with(&a_tensor, &b_tensor, pool)));
        pool.give(a_tensor.data);
        pool.give(b_tensor.data);
    }

    join_disjoint(slots, pool)
}

/// One sweep position's plan, with the fingerprint of the metadata it was
/// planned from, the slices last chosen at that position, and any cached
/// shot-independent clean frontier.
pub(super) struct CachedPlan {
    pub(super) fingerprint: u64,
    plan: ContractionPlan,
    slices: Option<CachedSlices>,
    frontier: Option<CleanFrontier>,
}

/// Shot-independent tensors and dirty pair schedule for an unsliced cached
/// contraction whose clean leaves stay identical across shots.
struct CleanFrontier {
    dirty_hash: u64,
    kind: FrontierKind,
}

enum FrontierKind {
    Constant(Tensor),
    Partial {
        total_slots: usize,
        dirty_leaves: Vec<(usize, usize, SmallVec<[LegId; 6]>)>,
        clean_tensors: Vec<(usize, Tensor)>,
        dirty_pairs: Vec<(usize, usize, usize)>,
    },
}

/// Slice choice for the network, plan and limits that [`slice_key`] folds,
/// `None` when the budget could not reach the cap.
struct CachedSlices {
    key: u64,
    slice: Option<SlicePlan>,
}

#[cfg(test)]
impl CachedPlan {
    pub(super) fn cached_slice(&self) -> Option<Option<&SlicePlan>> {
        self.slices.as_ref().map(|held| held.slice.as_ref())
    }

    pub(super) fn frontier_pair_counts(&self) -> Option<(usize, usize)> {
        let frontier = self.frontier.as_ref()?;
        let total = self.plan.pairs.len();
        let dirty = match &frontier.kind {
            FrontierKind::Constant(_) => 0,
            FrontierKind::Partial { dirty_pairs, .. } => dirty_pairs.len(),
        };
        Some((total - dirty, dirty))
    }
}

fn fold(hash: u64, word: usize) -> u64 {
    (hash ^ word as u64).wrapping_mul(0x0000_0100_0000_01b3)
}

/// FNV-1a fold of the tensor count, then each tensor's rank, shape, and leg
/// ids in order: everything the planner reads.
fn metadata_fingerprint(tensors: &[Tensor]) -> u64 {
    let mut hash = fold(0xcbf2_9ce4_8422_2325, tensors.len());
    for tensor in tensors {
        hash = fold(hash, tensor.rank());
        for &dim in &tensor.shape {
            hash = fold(hash, dim);
        }
        for &leg in &tensor.legs {
            hash = fold(hash, leg);
        }
    }
    hash
}

/// [`metadata_fingerprint`] computed directly from the kept subset of
/// `backend_tensors` and their bra leg map, without cloning tensor data.
pub(super) fn doubled_metadata_fingerprint(
    backend_tensors: &[Tensor],
    keep: &[bool],
    kept_count: usize,
    bra_legs: &[LegId],
) -> u64 {
    let mut hash = fold(0xcbf2_9ce4_8422_2325, kept_count * 2);
    for (tensor, &kept) in backend_tensors.iter().zip(keep) {
        if !kept {
            continue;
        }
        hash = fold(hash, tensor.rank());
        for &dim in &tensor.shape {
            hash = fold(hash, dim);
        }
        for &leg in &tensor.legs {
            hash = fold(hash, leg);
        }
        hash = fold(hash, tensor.rank());
        for &dim in &tensor.shape {
            hash = fold(hash, dim);
        }
        for &leg in &tensor.legs {
            hash = fold(hash, bra_legs[leg]);
        }
    }
    hash
}

fn dirty_mask_hash(dirty: &[bool]) -> u64 {
    let mut hash = fold(0xcbf2_9ce4_8422_2325, dirty.len());
    for (idx, &d) in dirty.iter().enumerate() {
        if d {
            hash = fold(hash, idx);
        }
    }
    hash
}

/// [`metadata_fingerprint`] extended with the plan's pairs, the cap, the
/// slice budget, and the active thread count: everything [`choose_slices`] reads.
fn slice_key(tensors: &[Tensor], plan: &ContractionPlan, limits: ContractionLimits) -> u64 {
    let mut hash = fold(metadata_fingerprint(tensors), plan.pairs.len());
    for &(i, j) in &plan.pairs {
        hash = fold(fold(hash, i), j);
    }
    fold(
        fold(fold(hash, limits.peak_cap), limits.slice_budget),
        effective_slice_threads(),
    )
}

/// The entry in `slot` when its fingerprint matches `tensors`; otherwise plan
/// afresh, overwrite the slot, and return that.
pub(super) fn cached_plan<'s>(
    tensors: &[Tensor],
    slot: &'s mut Option<CachedPlan>,
) -> &'s mut CachedPlan {
    let fingerprint = metadata_fingerprint(tensors);
    if slot
        .as_ref()
        .is_none_or(|cached| cached.fingerprint != fingerprint)
    {
        *slot = Some(CachedPlan {
            fingerprint,
            plan: plan_with_restarts(tensors),
            slices: None,
            frontier: None,
        });
    }
    slot.as_mut().expect("slot filled above")
}

/// Replay `slot`'s cached clean frontier over `backend_tensors` when `fingerprint`
/// and `dirty_mask` match, avoiding clean leaf clones and clean subtree contractions.
pub(super) fn try_contract_frontier(
    backend_tensors: &[Tensor],
    fingerprint: u64,
    dirty_mask: &[bool],
    slot: &Option<CachedPlan>,
) -> Option<Tensor> {
    let cached = slot.as_ref()?;
    if cached.fingerprint != fingerprint {
        return None;
    }
    let frontier = cached.frontier.as_ref()?;
    if frontier.dirty_hash != dirty_mask_hash(dirty_mask) {
        return None;
    }
    LAST_SLICE_COUNT.with(|count| count.set(1));
    LAST_DISCARDED.with(|weight| weight.set(0.0));
    match &frontier.kind {
        FrontierKind::Constant(tensor) => Some(tensor.clone()),
        FrontierKind::Partial {
            total_slots,
            dirty_leaves,
            clean_tensors,
            dirty_pairs,
        } => {
            let mut slots: Vec<Option<Tensor>> = vec![None; *total_slots];
            for &(src_idx, ket_slot, ref bra_l) in dirty_leaves {
                let t = &backend_tensors[src_idx];
                slots[ket_slot] = Some(t.clone());
                slots[ket_slot + 1] = Some(Tensor {
                    data: t.data.iter().map(Complex64::conj).collect(),
                    shape: t.shape.clone(),
                    legs: bra_l.clone(),
                });
            }
            for &(slot_id, ref t) in clean_tensors {
                slots[slot_id] = Some(t.clone());
            }
            let mut pool = BufferPool::default();
            for &(i, j, dst) in dirty_pairs {
                let a_tensor = slots[i].take().expect("dirty pair operand live");
                let b_tensor = slots[j].take().expect("dirty pair operand live");
                slots[dst] = Some(contract_with(&a_tensor, &b_tensor, &mut pool));
                pool.give(a_tensor.data);
                pool.give(b_tensor.data);
            }
            Some(join_disjoint(slots, &mut pool))
        }
    }
}

/// Contract `tensors` using `slot`, populating a [`CleanFrontier`] on an
/// unsliced pass so repeat shots reuse every clean subtree.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_cached_with_frontier(
    tensors: &mut Vec<Tensor>,
    leaf_dirty: &[bool],
    dirty_leaves: Vec<(usize, usize, SmallVec<[LegId; 6]>)>,
    dirty_mask: &[bool],
    slot: &mut Option<CachedPlan>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    let cached = cached_plan(tensors, slot);
    if cached.plan.peak > limits.peak_cap || tensors.is_empty() {
        return contract_reusing(
            tensors,
            &cached.plan,
            Some(&mut cached.slices),
            limits,
            backend,
            operation,
        );
    }

    LAST_SLICE_COUNT.with(|count| count.set(1));
    LAST_DISCARDED.with(|weight| weight.set(0.0));

    let input_len = tensors.len();
    let total_slots = input_len + cached.plan.pairs.len();
    let mut dirty = Vec::with_capacity(total_slots);
    dirty.extend_from_slice(leaf_dirty);

    let mut slots: Vec<Option<Tensor>> = std::mem::take(tensors).into_iter().map(Some).collect();
    slots.reserve(cached.plan.pairs.len());
    let mut clean_tensors: Vec<(usize, Tensor)> = Vec::new();
    let mut dirty_pairs: Vec<(usize, usize, usize)> = Vec::new();
    let mut pool = BufferPool::default();

    for &(i, j) in &cached.plan.pairs {
        let dst = slots.len();
        let di = dirty[i];
        let dj = dirty[j];
        let is_dirty = di || dj;
        dirty.push(is_dirty);

        let a_tensor = slots[i].take().expect("planned pair is live");
        let b_tensor = slots[j].take().expect("planned pair is live");
        if is_dirty {
            if !di {
                clean_tensors.push((i, a_tensor.clone()));
            }
            if !dj {
                clean_tensors.push((j, b_tensor.clone()));
            }
            dirty_pairs.push((i, j, dst));
        }
        slots.push(Some(contract_with(&a_tensor, &b_tensor, &mut pool)));
        pool.give(a_tensor.data);
        pool.give(b_tensor.data);
    }

    let mut any_live_dirty = false;
    for (idx, held) in slots.iter().enumerate() {
        if let Some(t) = held {
            if dirty[idx] {
                any_live_dirty = true;
            } else if !dirty_leaves.is_empty() {
                clean_tensors.push((idx, t.clone()));
            }
        }
    }

    let result = join_disjoint(slots, &mut pool);
    let dirty_hash = dirty_mask_hash(dirty_mask);
    let kind = if dirty_leaves.is_empty() && !any_live_dirty && dirty_pairs.is_empty() {
        FrontierKind::Constant(result.clone())
    } else {
        FrontierKind::Partial {
            total_slots,
            dirty_leaves,
            clean_tensors,
            dirty_pairs,
        }
    };
    cached.frontier = Some(CleanFrontier { dirty_hash, kind });
    Ok(result)
}

/// Peak intermediate element count [`contract_cached`] allocates for `tensors`
/// under `limits`, or the peak error when exact slicing cannot reach the cap.
///
/// When `slot` is given, the planned tree and any exact slice choice are stored
/// in it so the first shot reuses both without replanning or re-searching.
pub(super) fn preflight_peak(
    tensors: &[Tensor],
    slot: Option<&mut Option<CachedPlan>>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<usize> {
    if let Some(slot) = slot {
        let cached = cached_plan(tensors, slot);
        if cached.plan.peak <= limits.peak_cap {
            return Ok(cached.plan.peak);
        }
        if limits.tolerance.is_some() {
            return Ok(limits.peak_cap);
        }
        let key = slice_key(tensors, &cached.plan, limits);
        if cached.slices.as_ref().is_none_or(|held| held.key != key) {
            let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
            cached.slices = Some(CachedSlices {
                key,
                slice: choose_slices(&metas, &cached.plan, limits),
            });
        }
        return match cached
            .slices
            .as_ref()
            .expect("cache filled above")
            .slice
            .as_ref()
        {
            Some(slice) => Ok(slice.peak),
            None => Err(tensor_peak_error(
                backend,
                operation,
                cached.plan.peak,
                limits.peak_cap,
                limits.peak_source,
            )),
        };
    }

    let plan = plan_with_restarts(tensors);
    if plan.peak <= limits.peak_cap {
        return Ok(plan.peak);
    }
    if limits.tolerance.is_some() {
        return Ok(limits.peak_cap);
    }
    let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
    match search_slices(&metas, &plan, limits) {
        Some(slice) => Ok(slice.peak),
        None => Err(tensor_peak_error(
            backend,
            operation,
            plan.peak,
            limits.peak_cap,
            limits.peak_source,
        )),
    }
}

/// [`contract_within`] on the plan cached in `slot`, which also keeps the slice
/// choice, so a sweep that revisits one network shape plans and slices it once.
pub(super) fn contract_cached(
    tensors: &mut Vec<Tensor>,
    slot: &mut Option<CachedPlan>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    let mut pool = BufferPool::default();
    contract_cached_with_pool(tensors, slot, limits, backend, operation, &mut pool)
}

/// [`contract_cached`] reusing caller-owned `pool` when the cached plan fits
/// without slicing or truncation.
pub(super) fn contract_cached_with_pool(
    tensors: &mut Vec<Tensor>,
    slot: &mut Option<CachedPlan>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
    pool: &mut BufferPool,
) -> Result<Tensor> {
    let cached = cached_plan(tensors, slot);
    if cached.plan.peak <= limits.peak_cap {
        LAST_DISCARDED.with(|weight| weight.set(0.0));
        LAST_SLICE_COUNT.with(|count| count.set(1));
        return Ok(replay_plan_with_pool(tensors, &cached.plan, pool));
    }
    contract_reusing(
        tensors,
        &cached.plan,
        Some(&mut cached.slices),
        limits,
        backend,
        operation,
    )
}
