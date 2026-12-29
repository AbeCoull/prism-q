//! Contraction planning over tensor shapes and legs.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::error::Result;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::LegId;
use super::slice::{ContractionLimits, contract_within};
pub(super) use super::split::{
    DIAG_ZERO_SQ_TOL, has_branching_2q_topology, is_diagonal_rank4, split_for_refinement,
    split_rank4_with_mode,
};
#[cfg(test)]
pub(super) use super::split::{split_diagonal_rank4, split_low_rank4};
use super::tensor::{BufferPool, Tensor, contract_with};

/// Shape and legs of a tensor, all the planner reads.
#[derive(Clone)]
pub(super) struct TensorMeta {
    pub(super) shape: SmallVec<[usize; 6]>,
    pub(super) legs: SmallVec<[LegId; 6]>,
}

impl TensorMeta {
    pub(super) fn of(tensor: &Tensor) -> Self {
        Self {
            shape: SmallVec::from_slice(&tensor.shape),
            legs: SmallVec::from_slice(&tensor.legs),
        }
    }

    pub(super) fn num_elements(&self) -> usize {
        self.shape
            .iter()
            .copied()
            .fold(1usize, usize::saturating_mul)
            .max(1)
    }
}

/// Pair order for one contraction, with the two counts plans are ranked by.
///
/// `pairs` holds slot indices, inputs first, each result appended at the next
/// index. `peak` is the largest result element count; `total` sums them and
/// breaks peak ties.
#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct ContractionPlan {
    pub(super) pairs: Vec<(usize, usize)>,
    pub(super) peak: usize,
    pub(super) total: usize,
}

/// Noisy passes per temperature once the greedy plan's peak intermediate
/// reaches [`RESTART_PEAK_THRESHOLD`].
///
/// Sized against the temperature sweep on `hardware_efficient_ansatz(n, 7)`
/// scalar networks: first improvements appeared as late as a temperature's
/// 23rd pass, and a fully fruitless 32-pass sweep cost 110 ms per
/// temperature against the multi-second contraction the threshold
/// guarantees.
const PLAN_RESTARTS_PER_TEMPERATURE: u64 = 32;

/// Peak intermediate element count at which the noisy restarts run.
///
/// Below it the contraction is cheap enough that extra planning passes cost
/// more than a better tree returns; the depth-swept bench rows peak an order
/// of magnitude under this and stay on the single greedy pass.
pub(super) const RESTART_PEAK_THRESHOLD: usize = 1 << 22;

/// Peak intermediate element count at which HyperCut and subtree
/// reconfiguration run.
///
/// Below `1 << 20` (16 MiB) contractions finish in a few milliseconds where
/// partitioning and reconfiguration overhead would rival execution time.
pub(super) const HYPERCUT_PEAK_THRESHOLD: usize = 1 << 20;

/// Planned elements at which the same refinement runs under
/// [`HYPERCUT_PEAK_THRESHOLD`].
///
/// A light-cone network can hold a low peak across many contractions. From
/// `1 << 21` elements in all, those take longer than the refinement does to plan
/// them; near `1 << 20` the two break even.
pub(super) const HYPERCUT_TOTAL_THRESHOLD: usize = 1 << 21;

/// Peak intermediate element count at which the net size change greedy pass
/// competes with the result size greedy pass when HyperCut does not run.
const MEM_REMOVED_PEAK_THRESHOLD: usize = 1 << 17;

/// Noise scales for the restart sweep, in doublings of the size key.
///
/// Measured on `hardware_efficient_ansatz(n, 7)` scalar networks under the
/// per-pass seeding: 0.25 and below found nothing at n = 50 in 32 passes,
/// 2.0 and 4.0 found nothing at either width, and 0.5 and 1.0 carried every
/// improvement seen.
const PLAN_NOISE_TEMPERATURES: [f64; 2] = [0.5, 1.0];

/// Fixed base seed for the restart noise, so one network always maps to one
/// tree.
///
/// Planning runs inside `&self` queries that cannot reach the run rng, and
/// drawing from it would shift the measurement outcome stream relative to the
/// other backends. Each (temperature, pass) reseeds from this base, so a
/// pass's noise does not depend on how early the passes before it aborted.
const PLAN_NOISE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

pub(super) fn contraction_result_size(a: &TensorMeta, b: &TensorMeta) -> usize {
    let mut a_free_size = 1usize;
    let mut b_free_size = 1usize;
    for (ai, &a_leg) in a.legs.iter().enumerate() {
        let shared = b.legs.contains(&a_leg);
        if !shared {
            a_free_size = a_free_size.saturating_mul(a.shape[ai]);
        }
    }
    for (bi, &b_leg) in b.legs.iter().enumerate() {
        let shared = a.legs.contains(&b_leg);
        if !shared {
            b_free_size = b_free_size.saturating_mul(b.shape[bi]);
        }
    }
    a_free_size.saturating_mul(b_free_size)
}

/// Compute the free legs of `a` then `b`, in each operand's axis order,
/// matching the result [`contract`](super::tensor::contract) builds for the same pair.
pub(super) fn contract_meta(a: &TensorMeta, b: &TensorMeta) -> TensorMeta {
    let mut shape: SmallVec<[usize; 6]> = SmallVec::new();
    let mut legs: SmallVec<[LegId; 6]> = SmallVec::new();
    for (ai, &leg) in a.legs.iter().enumerate() {
        if !b.legs.contains(&leg) {
            shape.push(a.shape[ai]);
            legs.push(leg);
        }
    }
    for (bi, &leg) in b.legs.iter().enumerate() {
        if !a.legs.contains(&leg) {
            shape.push(b.shape[bi]);
            legs.push(leg);
        }
    }
    TensorMeta { shape, legs }
}

/// Candidates ordered by `(size(C) - size(A) - size(B), size(C), higher slot, lower slot)`.
type MemRemovedHeap = BinaryHeap<Reverse<(i64, usize, Reverse<usize>, Reverse<usize>)>>;

/// Noisy-pass candidates as `(key, higher slot, lower slot)`, reversed into
/// [`PairQueue`] order.
type PairHeap = BinaryHeap<Reverse<(u64, Reverse<usize>, Reverse<usize>)>>;

/// Candidate pairs of one planning pass, popped by size key, then by the
/// higher slot id descending, then the lower.
///
/// The key is the result element count, scaled by Gumbel noise on a noisy
/// planning pass. Newest-first on ties keeps the contraction on its frontier
/// instead of letting fresh tensors accumulate legs. Reversing the tie-break
/// raises peak intermediates 16x on `hardware_efficient_ansatz(50, 3)`.
///
/// The exact pass needs no heap. Each pair is queued when its higher slot
/// fills, so the higher slot never decreases from one push to the next, and
/// one slot's pairs go in ascending lower slot. A stack of `(lower, higher)`
/// pairs per size, sizes ascending, therefore holds each size's next pair on
/// top, and pops come out in the heap's order without its sift. Stacks below
/// `lowest` are empty.
enum PairQueue<'r> {
    Exact {
        sizes: Vec<(usize, Vec<(usize, usize)>)>,
        lowest: usize,
    },
    MemRemoved {
        heap: MemRemovedHeap,
    },
    Noisy {
        heap: PairHeap,
        rng: &'r mut ChaCha8Rng,
        temperature: f64,
    },
}

/// Compute the noisy size key for one candidate pair.
///
/// Multiplies by `2^(temperature * gumbel)` and compares the result through its
/// bit pattern, which orders positive floats numerically.
fn pair_key(cost: usize, rng: &mut ChaCha8Rng, temperature: f64) -> u64 {
    use rand::RngExt;
    let uniform: f64 = rng.random::<f64>();
    let gumbel = -(-uniform.max(f64::MIN_POSITIVE).ln()).ln();
    ((cost as f64) * (temperature * gumbel).exp2()).to_bits()
}

impl PairQueue<'_> {
    /// Queue `slot` against every slot in `others`, each lower than `slot` and
    /// listed in the order the legs were walked.
    ///
    /// Each entry carries the extent of the leg it was found through, so the
    /// extents of one slot's entries multiply to the shared size and the result
    /// size follows from the two element counts without walking either leg list.
    ///
    /// The noisy arm draws one key per entry, in that order and twice for a pair
    /// sharing two legs. The exact arm drops the repeat, which would carry the
    /// same key.
    fn push_pairs(
        &mut self,
        elements: &[usize],
        slot: usize,
        others: &mut SmallVec<[(usize, usize); 8]>,
    ) {
        let cost = |other: usize, shared: usize| {
            let shared = shared.max(1);
            (elements[slot] / shared).saturating_mul(elements[other] / shared)
        };
        match self {
            Self::Exact { sizes, lowest } => {
                others.sort_unstable_by_key(|&(other, _)| other);
                let mut rest = &others[..];
                while let Some(&(other, extent)) = rest.first() {
                    let mut shared = extent;
                    rest = &rest[1..];
                    while let Some(&(_, extent)) = rest.first().filter(|&&(next, _)| next == other)
                    {
                        shared = shared.saturating_mul(extent);
                        rest = &rest[1..];
                    }
                    let size = cost(other, shared);
                    let at = match sizes.binary_search_by_key(&size, |&(key, _)| key) {
                        Ok(at) => at,
                        Err(at) => {
                            sizes.insert(at, (size, Vec::new()));
                            at
                        }
                    };
                    sizes[at].1.push((other, slot));
                    *lowest = (*lowest).min(at);
                }
            }
            Self::MemRemoved { heap } => {
                others.sort_unstable_by_key(|&(other, _)| other);
                let mut rest = &others[..];
                while let Some(&(other, extent)) = rest.first() {
                    let mut shared = extent;
                    rest = &rest[1..];
                    while let Some(&(_, extent)) = rest.first().filter(|&&(next, _)| next == other)
                    {
                        shared = shared.saturating_mul(extent);
                        rest = &rest[1..];
                    }
                    let size = cost(other, shared);
                    let diff =
                        (size as i128) - (elements[slot] as i128) - (elements[other] as i128);
                    let diff = diff.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                    heap.push(Reverse((diff, size, Reverse(slot), Reverse(other))));
                }
            }
            Self::Noisy {
                heap,
                rng,
                temperature,
            } => {
                for &(other, _) in others.iter() {
                    let shared = others
                        .iter()
                        .filter(|&&(held, _)| held == other)
                        .map(|&(_, extent)| extent)
                        .fold(1usize, usize::saturating_mul);
                    let key = pair_key(cost(other, shared), rng, *temperature);
                    heap.push(Reverse((key, Reverse(slot), Reverse(other))));
                }
            }
        }
    }

    /// Pop the cheapest queued pair whose members are both still live, lower
    /// slot first.
    ///
    /// Returns `None` once no two live tensors share a leg.
    fn pop_live(&mut self, live: &[bool]) -> Option<(usize, usize)> {
        let live = |i: usize, j: usize| live[i] && live[j];
        match self {
            Self::Exact { sizes, lowest } => {
                while let Some((_, stack)) = sizes.get_mut(*lowest) {
                    match stack.pop() {
                        Some((i, j)) if live(i, j) => return Some((i, j)),
                        Some(_) => {}
                        None => *lowest += 1,
                    }
                }
                None
            }
            Self::MemRemoved { heap } => {
                while let Some(Reverse((_, _, Reverse(j), Reverse(i)))) = heap.pop() {
                    if live(i, j) {
                        return Some((i, j));
                    }
                }
                None
            }
            Self::Noisy { heap, .. } => {
                while let Some(Reverse((_, Reverse(j), Reverse(i)))) = heap.pop() {
                    if live(i, j) {
                        return Some((i, j));
                    }
                }
                None
            }
        }
    }
}

/// Record `slot` against each of its legs and queue it against every live tensor
/// already sharing one.
///
/// Each leg keeps two holder entries, and `slot` takes the first that is empty
/// or names a contracted tensor. The `held != slot` test keeps a tensor
/// carrying one leg twice from queuing against itself. The backend builds such
/// a tensor only from a gate that names one qubit twice, which is outside its
/// contract: every network built from distinct targets carries each leg at most
/// once per tensor.
///
/// # Panics
///
/// If a leg already has two live holders: contraction is pairwise, so a third
/// tensor on one leg has no meaning.
fn queue_slot_pairs(
    meta: &TensorMeta,
    live: &[bool],
    elements: &[usize],
    slot: usize,
    leg_holders: &mut [[usize; 2]],
    queue: &mut PairQueue,
) {
    let mut others: SmallVec<[(usize, usize); 8]> = SmallVec::new();
    for (&leg, &extent) in meta.legs.iter().zip(&meta.shape) {
        let mut placed = false;
        for held in &mut leg_holders[leg] {
            if *held != slot && live.get(*held).is_some_and(|&alive| alive) {
                others.push((*held, extent));
            } else if !placed {
                *held = slot;
                placed = true;
            }
        }
        assert!(placed, "a leg joins at most two tensors");
    }
    queue.push_pairs(elements, slot, &mut others);
}

/// Run one greedy planning pass over the metadata, deterministic when `noise`
/// is `None` and Gumbel-perturbed otherwise.
///
/// Returns `None` as soon as a result exceeds `abort_above` elements: the pass
/// can no longer beat the plan holding that peak, and abandoning it keeps a
/// failed restart from paying for a full walk. Peak ties complete, since they
/// can still win on `total`. Also `None` once the summed elements pass
/// `total_budget`.
pub(super) fn plan_pairs(
    slots: Vec<TensorMeta>,
    noise: Option<(&mut ChaCha8Rng, f64)>,
    abort_above: usize,
    total_budget: usize,
) -> Option<ContractionPlan> {
    let queue = match noise {
        None => PairQueue::Exact {
            sizes: Vec::new(),
            lowest: 0,
        },
        Some((rng, temperature)) => PairQueue::Noisy {
            heap: BinaryHeap::new(),
            rng,
            temperature,
        },
    };
    plan_with_queue(slots, queue, abort_above, total_budget)
}

/// Run one deterministic greedy pass ordered by `size(C) - (size(A) + size(B))`.
///
/// Prefers absorbing gates into an existing frontier over merging gate blocks
/// in the interior of a deep circuit.
pub(super) fn plan_mem_removed(
    slots: Vec<TensorMeta>,
    abort_above: usize,
    total_budget: usize,
) -> Option<ContractionPlan> {
    let queue = PairQueue::MemRemoved {
        heap: BinaryHeap::new(),
    };
    plan_with_queue(slots, queue, abort_above, total_budget)
}

fn plan_with_queue(
    mut slots: Vec<TensorMeta>,
    mut queue: PairQueue<'_>,
    abort_above: usize,
    total_budget: usize,
) -> Option<ContractionPlan> {
    let legs = slots
        .iter()
        .flat_map(|meta| meta.legs.iter().copied())
        .max()
        .map_or(0, |leg| leg + 1);
    let mut leg_holders = vec![[usize::MAX; 2]; legs];

    let mut live = vec![true; slots.len()];
    let mut elements: Vec<usize> = slots.iter().map(TensorMeta::num_elements).collect();
    for (slot, meta) in slots.iter().enumerate() {
        queue_slot_pairs(meta, &live, &elements, slot, &mut leg_holders, &mut queue);
    }

    let mut plan = ContractionPlan {
        pairs: Vec::new(),
        peak: 0,
        total: 0,
    };
    while let Some((i, j)) = queue.pop_live(&live) {
        live[i] = false;
        live[j] = false;
        let result = contract_meta(&slots[i], &slots[j]);
        let size = result.num_elements();
        if size > abort_above {
            return None;
        }
        plan.peak = plan.peak.max(size);
        plan.total = plan.total.saturating_add(size);
        if plan.total > total_budget {
            return None;
        }
        plan.pairs.push((i, j));
        live.push(true);
        elements.push(size);
        queue_slot_pairs(
            &result,
            &live,
            &elements,
            slots.len(),
            &mut leg_holders,
            &mut queue,
        );
        slots.push(result);
    }
    Some(plan)
}

#[cfg(test)]
thread_local! {
    pub(super) static PLANNER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static HYPERCUT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static RESTART_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Product of dimensions of legs held by a single tensor (the irreducible
/// element count of the final contracted tensor).
pub(super) fn open_output_elements(tensors: &[Tensor]) -> usize {
    let max_leg = tensors
        .iter()
        .flat_map(|t| t.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);
    let mut counts = vec![0u8; max_leg];
    let mut dims = vec![1usize; max_leg];
    for t in tensors {
        for (&leg, &dim) in t.legs.iter().zip(&t.shape) {
            counts[leg] = counts[leg].saturating_add(1);
            dims[leg] = dim;
        }
    }
    let mut open = 1usize;
    for (count, dim) in counts.into_iter().zip(dims) {
        if count == 1 {
            open = open.saturating_mul(dim);
        }
    }
    open
}

/// Total complex multiply-add count of `plan` over `tensors`.
pub(super) fn plan_flops(tensors: &[Tensor], plan: &ContractionPlan) -> u128 {
    let mut slots: Vec<Option<TensorMeta>> =
        tensors.iter().map(|t| Some(TensorMeta::of(t))).collect();
    slots.reserve(plan.pairs.len());
    let mut flops = 0u128;
    for &(i, j) in &plan.pairs {
        let a = slots[i].take().expect("valid plan slot");
        let b = slots[j].take().expect("valid plan slot");
        let mut step = a
            .shape
            .iter()
            .fold(1u128, |acc, &d| acc.saturating_mul(d as u128));
        for (bi, &leg) in b.legs.iter().enumerate() {
            if !a.legs.contains(&leg) {
                step = step.saturating_mul(b.shape[bi] as u128);
            }
        }
        flops = flops.saturating_add(step);
        slots.push(Some(contract_meta(&a, &b)));
    }
    flops
}

/// Return whether refined plan `a` on `a_tensors` is strictly better than `b`
/// on `b_tensors` by peak, breaking ties by multiply-add count above
/// [`HYPERCUT_PEAK_THRESHOLD`] and by total element count at or below it.
pub(super) fn is_better_refined_plan(
    a_tensors: &[Tensor],
    a: &ContractionPlan,
    b_tensors: &[Tensor],
    b: &ContractionPlan,
) -> bool {
    if a.peak != b.peak {
        return a.peak < b.peak;
    }
    if a.peak > HYPERCUT_PEAK_THRESHOLD {
        let a_flops = plan_flops(a_tensors, a);
        let b_flops = plan_flops(b_tensors, b);
        if a_flops != b_flops {
            return a_flops < b_flops;
        }
    }
    a.total < b.total
}

/// Plan `tensors`, splitting low-rank `[2, 2, 2, 2]` tensors before HyperCut
/// refinement when the greedy plan clears the refinement thresholds.
pub(super) fn plan_network(tensors: &mut Vec<Tensor>) -> ContractionPlan {
    let greedy = greedy_plan(tensors);
    refine_network(tensors, greedy)
}

/// Plan `tensors` with an explicit `allow_non_diag_rank2` flag precomputed on
/// the single-layer ket cone before doubling.
pub(super) fn plan_network_with_mode(
    tensors: &mut Vec<Tensor>,
    allow_non_diag_rank2: bool,
) -> ContractionPlan {
    let greedy = greedy_plan(tensors);
    refine_network_with_mode(tensors, greedy, allow_non_diag_rank2)
}

/// Refine `greedy` on `tensors`, splitting low-rank `[2, 2, 2, 2]` tensors first
/// when refinement runs and the greedy peak exceeds the open output size.
pub(super) fn refine_network(
    tensors: &mut Vec<Tensor>,
    greedy: ContractionPlan,
) -> ContractionPlan {
    let (plan, pending) = refine_network_deferred(tensors, greedy);
    finish_network_treesa(tensors, plan, pending)
}

/// First stage of [`refine_network`], deferring TreeSA escalation until
/// [`finish_network_treesa`].
fn refine_network_deferred(
    tensors: &mut Vec<Tensor>,
    greedy: ContractionPlan,
) -> (ContractionPlan, Option<super::hypercut::PendingTreeSa>) {
    if needs_refinement(&greedy)
        && open_output_elements(tensors) < greedy.peak
        && split_for_refinement(tensors) > 0
    {
        let split_greedy = greedy_plan(tensors);
        return refine_plan_deferred(tensors, split_greedy);
    }
    refine_plan_deferred(tensors, greedy)
}

/// Refine `greedy` on `tensors` using an explicit `allow_non_diag_rank2` flag
/// for splitting ahead of refinement.
pub(super) fn refine_network_with_mode(
    tensors: &mut Vec<Tensor>,
    greedy: ContractionPlan,
    allow_non_diag_rank2: bool,
) -> ContractionPlan {
    if needs_refinement(&greedy)
        && open_output_elements(tensors) < greedy.peak
        && split_rank4_with_mode(tensors, allow_non_diag_rank2) > 0
    {
        let split_greedy = greedy_plan(tensors);
        return refine_plan(tensors, split_greedy);
    }
    refine_plan(tensors, greedy)
}

/// Winner chosen by [`refine_competing_networks`].
pub(super) enum CompetingWinner {
    First(ContractionPlan),
    Second(ContractionPlan),
}

/// Refine and compare two competing networks (`tensors_a` against `tensors_b`),
/// avoiding duplicate HyperCut work when both simplify to structurally identical
/// core graphs or when splitting rank-4 tensors on `tensors_a` already drops
/// its total below `min_a_total_for_b`, and running deferred TreeSA at most once
/// on the winner.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_competing_networks(
    tensors_a: &mut Vec<Tensor>,
    greedy_a: ContractionPlan,
    allow_non_diag_rank2_a: Option<bool>,
    tensors_b: &mut Vec<Tensor>,
    greedy_b: ContractionPlan,
    allow_split_b: bool,
    min_a_total_for_b: Option<usize>,
    tie_prefers_b: bool,
) -> CompetingWinner {
    let mut a_splits = 0usize;
    let a_greedy = if needs_refinement(&greedy_a) && open_output_elements(tensors_a) < greedy_a.peak
    {
        a_splits = match allow_non_diag_rank2_a {
            Some(flag) => split_rank4_with_mode(tensors_a, flag),
            None => split_for_refinement(tensors_a),
        };
        if a_splits > 0 {
            greedy_plan(tensors_a)
        } else {
            greedy_a
        }
    } else {
        greedy_a
    };

    let mut b_splits = 0usize;
    let b_greedy = if allow_split_b
        && needs_refinement(&greedy_b)
        && open_output_elements(tensors_b) < greedy_b.peak
    {
        b_splits = split_for_refinement(tensors_b);
        if b_splits > 0 {
            greedy_plan(tensors_b)
        } else {
            greedy_b
        }
    } else {
        greedy_b
    };

    let pick_b = |ta: &[Tensor],
                  plan_a: &ContractionPlan,
                  tb: &[Tensor],
                  plan_b: &ContractionPlan|
     -> bool {
        if min_a_total_for_b.is_some_and(|min| plan_a.total < min) {
            return false;
        }
        if tie_prefers_b {
            !is_better_refined_plan(ta, plan_a, tb, plan_b)
        } else {
            is_better_refined_plan(tb, plan_b, ta, plan_a)
        }
    };

    if !needs_refinement(&a_greedy) && min_a_total_for_b.is_some_and(|min| a_greedy.total < min) {
        let plan_a = refine_plan(tensors_a, a_greedy);
        return CompetingWinner::First(plan_a);
    }

    if needs_refinement(&a_greedy) && needs_refinement(&b_greedy) {
        let metas_a: Vec<TensorMeta> = tensors_a.iter().map(TensorMeta::of).collect();
        let metas_b: Vec<TensorMeta> = tensors_b.iter().map(TensorMeta::of).collect();
        let simp_a = super::hypercut::simplify_metas(&metas_a);
        let simp_b = super::hypercut::simplify_metas(&metas_b);

        if let (Some(sa), Some(sb)) = (simp_a, simp_b) {
            if sa.structurally_eq(&sb) {
                #[cfg(test)]
                HYPERCUT_CALLS.with(|calls| calls.set(calls.get() + 1));
                let ((cand_a, pend_a), (cand_b, pend_b)) =
                    super::hypercut::plan_hypercut_reconf_shared_pair(
                        &metas_a, sa, &a_greedy, &metas_b, sb, &b_greedy,
                    );
                let (plan_a, pending_a) =
                    if (cand_a.peak, cand_a.total) < (a_greedy.peak, a_greedy.total) {
                        (cand_a, pend_a)
                    } else {
                        (a_greedy, None)
                    };
                let (plan_b, pending_b) =
                    if (cand_b.peak, cand_b.total) < (b_greedy.peak, b_greedy.total) {
                        (cand_b, pend_b)
                    } else {
                        (b_greedy, None)
                    };
                return finish_winner(
                    tensors_a, plan_a, pending_a, tensors_b, plan_b, pending_b, pick_b,
                );
            }

            if let Some(min) = min_a_total_for_b
                && a_splits > b_splits
            {
                let (plan_a, pending_a) = refine_plan_with_simplified(&metas_a, a_greedy, Some(sa));
                if plan_a.total < min {
                    let plan_a = finish_network_treesa(tensors_a, plan_a, pending_a);
                    return CompetingWinner::First(plan_a);
                }
                let (plan_b, pending_b) = refine_plan_with_simplified(&metas_b, b_greedy, Some(sb));
                return finish_winner(
                    tensors_a, plan_a, pending_a, tensors_b, plan_b, pending_b, pick_b,
                );
            }

            #[cfg(feature = "parallel")]
            if !crate::backend::serial_kernels() {
                let ((plan_a, pending_a), (plan_b, pending_b)) = rayon::join(
                    || refine_plan_with_simplified(&metas_a, a_greedy, Some(sa)),
                    || refine_plan_with_simplified(&metas_b, b_greedy, Some(sb)),
                );
                return finish_winner(
                    tensors_a, plan_a, pending_a, tensors_b, plan_b, pending_b, pick_b,
                );
            }

            let (plan_a, pending_a) = refine_plan_with_simplified(&metas_a, a_greedy, Some(sa));
            if min_a_total_for_b.is_some_and(|min| plan_a.total < min) {
                let plan_a = finish_network_treesa(tensors_a, plan_a, pending_a);
                return CompetingWinner::First(plan_a);
            }
            let (plan_b, pending_b) = refine_plan_with_simplified(&metas_b, b_greedy, Some(sb));
            return finish_winner(
                tensors_a, plan_a, pending_a, tensors_b, plan_b, pending_b, pick_b,
            );
        }
    }

    let (plan_a, pending_a) = refine_plan_deferred(tensors_a, a_greedy);
    if min_a_total_for_b.is_some_and(|min| plan_a.total < min) {
        let plan_a = finish_network_treesa(tensors_a, plan_a, pending_a);
        return CompetingWinner::First(plan_a);
    }
    let (plan_b, pending_b) = refine_plan_deferred(tensors_b, b_greedy);
    finish_winner(
        tensors_a, plan_a, pending_a, tensors_b, plan_b, pending_b, pick_b,
    )
}

fn finish_winner(
    tensors_a: &[Tensor],
    plan_a: ContractionPlan,
    pending_a: Option<super::hypercut::PendingTreeSa>,
    tensors_b: &[Tensor],
    plan_b: ContractionPlan,
    pending_b: Option<super::hypercut::PendingTreeSa>,
    pick_b: impl FnOnce(&[Tensor], &ContractionPlan, &[Tensor], &ContractionPlan) -> bool,
) -> CompetingWinner {
    if pick_b(tensors_a, &plan_a, tensors_b, &plan_b) {
        let plan_b = finish_network_treesa(tensors_b, plan_b, pending_b);
        CompetingWinner::Second(plan_b)
    } else {
        let plan_a = finish_network_treesa(tensors_a, plan_a, pending_a);
        CompetingWinner::First(plan_a)
    }
}

/// Complete any deferred TreeSA pass from [`refine_network_deferred`] on the
/// winning network.
fn finish_network_treesa(
    tensors: &[Tensor],
    best: ContractionPlan,
    pending: Option<super::hypercut::PendingTreeSa>,
) -> ContractionPlan {
    let Some(pending) = pending else {
        return best;
    };
    let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
    if let Some(candidate) = super::hypercut::finish_pending_treesa(&metas, pending) {
        return candidate;
    }
    best
}

/// Plan greedily, then refine with HyperCut and subtree reconfiguration once
/// the greedy peak reaches [`HYPERCUT_PEAK_THRESHOLD`] or its total reaches
/// [`HYPERCUT_TOTAL_THRESHOLD`], and with noisy restarts once the peak reaches
/// [`RESTART_PEAK_THRESHOLD`], keeping the best plan by peak then total.
///
/// The greedy plan competes, so the peak never rises. Below every threshold
/// the single pass pays one metadata copy and no more.
pub(super) fn plan_with_restarts(tensors: &[Tensor]) -> ContractionPlan {
    refine_plan(tensors, greedy_plan(tensors))
}

/// The single greedy pass [`plan_with_restarts`] starts from.
pub(super) fn greedy_plan(tensors: &[Tensor]) -> ContractionPlan {
    #[cfg(test)]
    PLANNER_CALLS.with(|calls| calls.set(calls.get() + 1));
    let slots: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
    plan_pairs(slots, None, usize::MAX, usize::MAX).expect("unbounded pass completes")
}

/// Whether [`refine_plan`] would search past `greedy`.
pub(super) fn needs_refinement(greedy: &ContractionPlan) -> bool {
    greedy.peak >= HYPERCUT_PEAK_THRESHOLD || greedy.total >= HYPERCUT_TOTAL_THRESHOLD
}

/// The refinement half of [`plan_with_restarts`], on `tensors`' greedy plan.
pub(super) fn refine_plan(tensors: &[Tensor], greedy: ContractionPlan) -> ContractionPlan {
    let (plan, pending) = refine_plan_deferred(tensors, greedy);
    finish_network_treesa(tensors, plan, pending)
}

pub(super) fn refine_plan_deferred(
    tensors: &[Tensor],
    greedy: ContractionPlan,
) -> (ContractionPlan, Option<super::hypercut::PendingTreeSa>) {
    let run_hypercut = needs_refinement(&greedy);
    let run_mem_removed = !run_hypercut && greedy.peak >= MEM_REMOVED_PEAK_THRESHOLD;
    let run_restarts = greedy.peak >= RESTART_PEAK_THRESHOLD;
    if !run_mem_removed && !run_hypercut && !run_restarts {
        return (greedy, None);
    }

    let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
    let pre_simp = if run_hypercut {
        super::hypercut::simplify_metas(&metas)
    } else {
        None
    };
    refine_plan_with_simplified(&metas, greedy, pre_simp)
}

fn refine_plan_with_simplified(
    metas: &[TensorMeta],
    greedy: ContractionPlan,
    pre_simplified: Option<super::hypercut::SimplifiedNetwork>,
) -> (ContractionPlan, Option<super::hypercut::PendingTreeSa>) {
    let run_hypercut = needs_refinement(&greedy);
    let run_mem_removed = !run_hypercut && greedy.peak >= MEM_REMOVED_PEAK_THRESHOLD;
    let run_restarts = greedy.peak >= RESTART_PEAK_THRESHOLD;
    if !run_mem_removed && !run_hypercut && !run_restarts {
        return (greedy, None);
    }

    let mut best = greedy;

    if run_mem_removed
        && let Some(candidate) = plan_mem_removed(metas.to_vec(), best.peak, best.total)
        && (candidate.peak, candidate.total) < (best.peak, best.total)
    {
        best = candidate;
    }

    let mut hypercut_ran = false;
    let mut pending_treesa = None;
    if run_hypercut {
        #[cfg(test)]
        HYPERCUT_CALLS.with(|calls| calls.set(calls.get() + 1));
        if let Some(simplified) = pre_simplified {
            let (candidate, pending) =
                super::hypercut::plan_hypercut_reconf_from_simplified(metas, simplified, &best);
            hypercut_ran = true;
            if (candidate.peak, candidate.total) < (best.peak, best.total) {
                best = candidate;
                pending_treesa = pending;
            }
        }
    }

    if run_restarts && !hypercut_ran && best.peak >= RESTART_PEAK_THRESHOLD {
        #[cfg(test)]
        RESTART_CALLS.with(|calls| calls.set(calls.get() + 1));
        let bound = best.peak;
        let restart = |index: u64| {
            let temp_index = index / PLAN_RESTARTS_PER_TEMPERATURE;
            let pass = index % PLAN_RESTARTS_PER_TEMPERATURE;
            let temperature = PLAN_NOISE_TEMPERATURES[temp_index as usize];
            let pass_seed = PLAN_NOISE_SEED ^ ((temp_index << 32) | pass);
            let mut rng = ChaCha8Rng::seed_from_u64(pass_seed);
            plan_pairs(
                metas.to_vec(),
                Some((&mut rng, temperature)),
                bound,
                usize::MAX,
            )
        };
        let passes = PLAN_NOISE_TEMPERATURES.len() as u64 * PLAN_RESTARTS_PER_TEMPERATURE;
        #[cfg(feature = "parallel")]
        let candidates: Vec<Option<ContractionPlan>> = if crate::backend::serial_kernels() {
            (0..passes).map(restart).collect()
        } else {
            (0..passes).into_par_iter().map(restart).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let candidates: Vec<Option<ContractionPlan>> = (0..passes).map(restart).collect();
        best = candidates
            .into_iter()
            .flatten()
            .fold(best, |best, candidate| {
                if (candidate.peak, candidate.total) < (best.peak, best.total) {
                    candidate
                } else {
                    best
                }
            });
    }

    (best, pending_treesa)
}

/// Multiply out the tensors left once no pair shares a leg, smallest first.
///
/// Reached when every connected component has collapsed to a single tensor, and
/// stable from there: merging two tensors that share no leg with anything cannot
/// create a shared leg. For disjoint operands the greedy cost reduces to the
/// product of their element counts, so smallest-first is the same choice a scan
/// over every pair would make, without the scan.
pub(super) fn join_disjoint(mut slots: Vec<Option<Tensor>>, pool: &mut BufferPool) -> Tensor {
    let mut by_size: BinaryHeap<Reverse<(usize, usize)>> = slots
        .iter()
        .enumerate()
        .filter_map(|(idx, held)| held.as_ref().map(|t| Reverse((t.num_elements(), idx))))
        .collect();

    while by_size.len() > 1 {
        let Reverse((_, i)) = by_size.pop().expect("two or more queued");
        let Reverse((_, j)) = by_size.pop().expect("two or more queued");
        let a_tensor = slots[i].take().expect("queued slots are live");
        let b_tensor = slots[j].take().expect("queued slots are live");
        let merged = contract_with(&a_tensor, &b_tensor, pool);
        pool.give(a_tensor.data);
        pool.give(b_tensor.data);
        by_size.push(Reverse((merged.num_elements(), slots.len())));
        slots.push(Some(merged));
    }

    let Reverse((_, last)) = by_size.pop().expect("the network is never empty");
    slots[last].take().expect("queued slots are live")
}

/// Contract an entire tensor network along a planned pair order.
///
/// Planning walks metadata only; the replay in [`contract_within`] is where
/// data moves.
pub(super) fn greedy_contract(
    tensors: &mut Vec<Tensor>,
    limits: ContractionLimits,
    backend: &str,
    operation: &str,
) -> Result<Tensor> {
    debug_assert!(!tensors.is_empty());

    let plan = plan_network(tensors);
    contract_within(tensors, &plan, limits, backend, operation)
}
