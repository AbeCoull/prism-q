//! Contraction planning over tensor shapes and legs.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::error::Result;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::LegId;
use super::slice::{ContractionLimits, contract_within};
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

pub(super) const DIAG_ZERO_SQ_TOL: f64 = 1e-24;
const SCHMIDT_REL_SQ_TOL: f64 = 1e-24;
const JACOBI_MAX_SWEEPS: usize = 15;
const JACOBI_ORTHO_SQ_TOL: f64 = 1e-30;

pub(super) fn is_diagonal_rank4(t: &Tensor) -> bool {
    if t.shape.as_slice() != [2, 2, 2, 2] {
        return false;
    }
    let l = &t.legs;
    if l[0] == l[1] || l[0] == l[2] || l[0] == l[3] || l[1] == l[2] || l[1] == l[3] || l[2] == l[3]
    {
        return false;
    }
    for (idx, val) in t.data.iter().enumerate() {
        if !matches!(idx, 0 | 5 | 10 | 15) && val.norm_sqr() > DIAG_ZERO_SQ_TOL {
            return false;
        }
    }
    true
}

enum Rank4Factor {
    /// Exact rank-1 separable factor: `[2, 2]` on `[l0, l2]` and `[2, 2]` on `[l1, l3]`.
    Rank1([Complex64; 4], [Complex64; 4]),
    /// Exact rank-2 factor: `[2, 2, 2]` on `[l0, l2, bond]` and `[2, 2, 2]` on `[bond, l1, l3]`.
    Rank2([Complex64; 8], [Complex64; 8]),
}

/// Test whether two normalized length-4 complex vectors are collinear within
/// `zero_sq_tol`, returning `([c0, c1], basis)` such that `v0 == c0 * basis`
/// and `v1 == c1 * basis`.
#[inline]
fn try_rank1_two_vecs(
    v0: [Complex64; 4],
    v1: [Complex64; 4],
    zero_sq_tol: f64,
) -> Option<([Complex64; 2], [Complex64; 4])> {
    let n0: f64 = v0.iter().map(Complex64::norm_sqr).sum();
    let n1: f64 = v1.iter().map(Complex64::norm_sqr).sum();
    let one = Complex64::new(1.0, 0.0);
    if n0 >= n1 {
        if n0 == 0.0 {
            return Some(([Complex64::new(0.0, 0.0); 2], v0));
        }
        let dot: Complex64 = v0.iter().zip(&v1).map(|(a, b)| a.conj() * b).sum();
        let coeff = dot / n0;
        let res: f64 = v0
            .iter()
            .zip(&v1)
            .map(|(a, b)| (*b - coeff * *a).norm_sqr())
            .sum();
        if res <= zero_sq_tol {
            return Some(([one, coeff], v0));
        }
    } else {
        let dot: Complex64 = v1.iter().zip(&v0).map(|(a, b)| a.conj() * b).sum();
        let coeff = dot / n1;
        let res: f64 = v1
            .iter()
            .zip(&v0)
            .map(|(a, b)| (*b - coeff * *a).norm_sqr())
            .sum();
        if res <= zero_sq_tol {
            return Some(([coeff, one], v1));
        }
    }
    None
}

/// Test whether a normalized 4x4 matrix (stored column-major as `cols[c][r]`)
/// has exact rank 1 within `zero_sq_tol`, returning `(basis, coeffs)` such that
/// `cols[c][r] == basis[r] * coeffs[c]`.
#[inline]
fn try_rank1_4x4(
    cols: [[Complex64; 4]; 4],
    zero_sq_tol: f64,
) -> Option<([Complex64; 4], [Complex64; 4])> {
    let mut best_c = 0usize;
    let mut best_norm_sq = 0.0;
    for (c, col) in cols.iter().enumerate() {
        let nsq: f64 = col.iter().map(Complex64::norm_sqr).sum();
        if nsq > best_norm_sq {
            best_norm_sq = nsq;
            best_c = c;
        }
    }
    let zero = Complex64::new(0.0, 0.0);
    if best_norm_sq == 0.0 {
        return Some(([zero; 4], [zero; 4]));
    }
    let basis = cols[best_c];
    let mut coeffs = [zero; 4];
    let mut res_sq = 0.0;
    for (c, col) in cols.iter().enumerate() {
        if c == best_c {
            coeffs[c] = Complex64::new(1.0, 0.0);
            continue;
        }
        let dot: Complex64 = basis.iter().zip(col).map(|(a, b)| a.conj() * b).sum();
        let coeff = dot / best_norm_sq;
        coeffs[c] = coeff;
        for (a, b) in basis.iter().zip(col) {
            res_sq += (*b - coeff * *a).norm_sqr();
        }
    }
    if res_sq <= zero_sq_tol {
        Some((basis, coeffs))
    } else {
        None
    }
}

/// Factor a `[2, 2, 2, 2]` tensor `T[o0, o1, i0, i1]` across the bipartition
/// `(o0, i0) | (o1, i1)` when its exact operator-Schmidt rank is 1 or 2.
///
/// When `allow_non_diag_rank2` is false, only computational-basis diagonal
/// tensors and rank-1 separable tensors split, leaving non-diagonal rank-2
/// gates intact on 1D chains where splitting doubles HyperCut's core graph
/// without improving contraction treewidth.
fn factor_low_rank4(t: &Tensor, allow_non_diag_rank2: bool) -> Option<Rank4Factor> {
    if t.shape.as_slice() != [2, 2, 2, 2] {
        return None;
    }
    let l = &t.legs;
    if l[0] == l[1] || l[0] == l[2] || l[0] == l[3] || l[1] == l[2] || l[1] == l[3] || l[2] == l[3]
    {
        return None;
    }

    let d = &t.data;
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let mut max_abs = 0.0f64;
    for z in d {
        let a = z.re.abs().max(z.im.abs());
        if !a.is_finite() {
            return None;
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return Some(Rank4Factor::Rank1([zero; 4], [zero; 4]));
    }

    let inv_scale = 1.0 / max_abs;
    let scale_sqrt = max_abs.sqrt();
    let mut sd = [zero; 16];
    let mut norm_sqr = 0.0;
    for (dst, &src) in sd.iter_mut().zip(d) {
        let scaled = src * inv_scale;
        *dst = scaled;
        norm_sqr += scaled.norm_sqr();
    }
    let zero_sq_tol = norm_sqr * SCHMIDT_REL_SQ_TOL;

    // Fast path 1: computational-basis diagonal (CZ, Rzz, CPhase) under relative tolerance.
    let off_diag = sd[1].norm_sqr()
        + sd[2].norm_sqr()
        + sd[3].norm_sqr()
        + sd[4].norm_sqr()
        + sd[6].norm_sqr()
        + sd[7].norm_sqr()
        + sd[8].norm_sqr()
        + sd[9].norm_sqr()
        + sd[11].norm_sqr()
        + sd[12].norm_sqr()
        + sd[13].norm_sqr()
        + sd[14].norm_sqr();
    if off_diag <= zero_sq_tol {
        let row0 = [sd[0], zero, zero, sd[5]];
        let row3 = [sd[10], zero, zero, sd[15]];
        if let Some(([a0, a3], b_row)) = try_rank1_two_vecs(row0, row3, zero_sq_tol) {
            return Some(Rank4Factor::Rank1(
                [a0 * scale_sqrt, zero, zero, a3 * scale_sqrt],
                [b_row[0] * scale_sqrt, zero, zero, b_row[3] * scale_sqrt],
            ));
        }
        return Some(Rank4Factor::Rank2(
            [one, zero, zero, zero, zero, zero, zero, one],
            [d[0], zero, zero, d[5], d[10], zero, zero, d[15]],
        ));
    }

    // Fast path 2: qubit 0 controls qubit 1 (CX, CY, Cu).
    let off_ctrl0 = sd[2].norm_sqr()
        + sd[3].norm_sqr()
        + sd[6].norm_sqr()
        + sd[7].norm_sqr()
        + sd[8].norm_sqr()
        + sd[9].norm_sqr()
        + sd[12].norm_sqr()
        + sd[13].norm_sqr();
    if off_ctrl0 <= zero_sq_tol {
        let row0 = [sd[0], sd[1], sd[4], sd[5]];
        let row3 = [sd[10], sd[11], sd[14], sd[15]];
        if let Some(([a0, a3], b_row)) = try_rank1_two_vecs(row0, row3, zero_sq_tol) {
            return Some(Rank4Factor::Rank1(
                [a0 * scale_sqrt, zero, zero, a3 * scale_sqrt],
                [
                    b_row[0] * scale_sqrt,
                    b_row[1] * scale_sqrt,
                    b_row[2] * scale_sqrt,
                    b_row[3] * scale_sqrt,
                ],
            ));
        }
        if !allow_non_diag_rank2 {
            return None;
        }
        return Some(Rank4Factor::Rank2(
            [one, zero, zero, zero, zero, zero, zero, one],
            [d[0], d[1], d[4], d[5], d[10], d[11], d[14], d[15]],
        ));
    }

    // Fast path 3: qubit 1 controls qubit 0 (reversed CX, CY, Cu).
    let off_ctrl1 = sd[1].norm_sqr()
        + sd[3].norm_sqr()
        + sd[9].norm_sqr()
        + sd[11].norm_sqr()
        + sd[4].norm_sqr()
        + sd[6].norm_sqr()
        + sd[12].norm_sqr()
        + sd[14].norm_sqr();
    if off_ctrl1 <= zero_sq_tol {
        let col0 = [sd[0], sd[2], sd[8], sd[10]];
        let col3 = [sd[5], sd[7], sd[13], sd[15]];
        if let Some(([b0, b3], a_col)) = try_rank1_two_vecs(col0, col3, zero_sq_tol) {
            return Some(Rank4Factor::Rank1(
                [
                    a_col[0] * scale_sqrt,
                    a_col[1] * scale_sqrt,
                    a_col[2] * scale_sqrt,
                    a_col[3] * scale_sqrt,
                ],
                [b0 * scale_sqrt, zero, zero, b3 * scale_sqrt],
            ));
        }
        if !allow_non_diag_rank2 {
            return None;
        }
        return Some(Rank4Factor::Rank2(
            [d[0], d[5], d[2], d[7], d[8], d[13], d[10], d[15]],
            [one, zero, zero, zero, zero, zero, zero, one],
        ));
    }

    // Normalized columns of M[(o0, i0), (o1, i1)].
    let orig_cols = [
        [sd[0], sd[2], sd[8], sd[10]],
        [sd[1], sd[3], sd[9], sd[11]],
        [sd[4], sd[6], sd[12], sd[14]],
        [sd[5], sd[7], sd[13], sd[15]],
    ];

    // Fast path 4: general exact rank-1 separable tensor (e.g. H tensor H, Rx tensor Ry).
    if let Some((l_s, r_s)) = try_rank1_4x4(orig_cols, zero_sq_tol) {
        return Some(Rank4Factor::Rank1(
            [
                l_s[0] * scale_sqrt,
                l_s[1] * scale_sqrt,
                l_s[2] * scale_sqrt,
                l_s[3] * scale_sqrt,
            ],
            [
                r_s[0] * scale_sqrt,
                r_s[1] * scale_sqrt,
                r_s[2] * scale_sqrt,
                r_s[3] * scale_sqrt,
            ],
        ));
    }

    if !allow_non_diag_rank2 {
        return None;
    }

    // General exact 4x4 one-sided Jacobi SVD on normalized M[(o0, i0), (o1, i1)].
    // Columns of `w` store M's columns; `w * v^H == M / max_abs` is invariant across rotations.
    let mut w = orig_cols;
    let mut v = [
        [one, zero, zero, zero],
        [zero, one, zero, zero],
        [zero, zero, one, zero],
        [zero, zero, zero, one],
    ];

    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = zero;
                for (&wp, &wq) in w[p].iter().zip(&w[q]) {
                    alpha += wp.norm_sqr();
                    beta += wq.norm_sqr();
                    gamma += wp.conj() * wq;
                }
                let gamma_sq = gamma.norm_sqr();
                if gamma_sq <= JACOBI_ORTHO_SQ_TOL * alpha * beta {
                    continue;
                }
                rotated = true;
                let gamma_abs = gamma_sq.sqrt();
                let z = gamma / gamma_abs;
                let tau = (alpha - beta) / (2.0 * gamma_abs);
                let denom = tau.abs() + tau.hypot(1.0);
                let t_rot = if tau >= 0.0 {
                    1.0 / denom
                } else {
                    -1.0 / denom
                };
                let c = 1.0 / t_rot.hypot(1.0);
                let s = t_rot * c;
                let zs = z * s;
                let z_conj_s = z.conj() * s;
                for r in 0..4 {
                    let wp = w[p][r];
                    let wq = w[q][r];
                    w[p][r] = wp * c + wq * z_conj_s;
                    w[q][r] = wq * c - wp * zs;

                    let vp = v[p][r];
                    let vq = v[q][r];
                    v[p][r] = vp * c + vq * z_conj_s;
                    v[q][r] = vq * c - vp * zs;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let sig_sq = [
        w[0].iter().map(Complex64::norm_sqr).sum::<f64>(),
        w[1].iter().map(Complex64::norm_sqr).sum::<f64>(),
        w[2].iter().map(Complex64::norm_sqr).sum::<f64>(),
        w[3].iter().map(Complex64::norm_sqr).sum::<f64>(),
    ];
    let mut ord = [0usize, 1, 2, 3];
    for i in 0..3 {
        let mut best = i;
        for j in (i + 1)..4 {
            if sig_sq[ord[j]] > sig_sq[ord[best]] {
                best = j;
            }
        }
        ord.swap(i, best);
    }

    let s0_sq = sig_sq[ord[0]];
    if s0_sq == 0.0 {
        return Some(Rank4Factor::Rank1([zero; 4], [zero; 4]));
    }
    let s1_sq = sig_sq[ord[1]];
    let s2_sq = sig_sq[ord[2]];

    if s1_sq <= s0_sq * SCHMIDT_REL_SQ_TOL {
        let k0 = ord[0];
        let sqrt_s0 = s0_sq.sqrt().sqrt();
        let inv_sqrt_s0 = 1.0 / sqrt_s0;
        let mut l_s = [zero; 4];
        let mut r_s = [zero; 4];
        for i in 0..4 {
            l_s[i] = w[k0][i] * inv_sqrt_s0;
            r_s[i] = v[k0][i].conj() * sqrt_s0;
        }
        let mut err_sq = 0.0;
        for c in 0..4 {
            for r in 0..4 {
                err_sq += (orig_cols[c][r] - l_s[r] * r_s[c]).norm_sqr();
            }
        }
        if err_sq <= norm_sqr * 1e-22 {
            let mut l_data = [zero; 4];
            let mut r_data = [zero; 4];
            for i in 0..4 {
                l_data[i] = l_s[i] * scale_sqrt;
                r_data[i] = r_s[i] * scale_sqrt;
            }
            return Some(Rank4Factor::Rank1(l_data, r_data));
        }
        return None;
    }

    if s2_sq <= s0_sq * SCHMIDT_REL_SQ_TOL {
        let mut l_s = [zero; 8];
        let mut r_s = [zero; 8];
        for b in 0..2 {
            let k = ord[b];
            let sqrt_s = sig_sq[k].sqrt().sqrt();
            let inv_sqrt_s = 1.0 / sqrt_s;
            for r in 0..4 {
                l_s[(r << 1) | b] = w[k][r] * inv_sqrt_s;
            }
            for c in 0..4 {
                r_s[(b << 2) | c] = v[k][c].conj() * sqrt_s;
            }
        }
        let mut err_sq = 0.0;
        for c in 0..4 {
            for r in 0..4 {
                let approx = l_s[r << 1] * r_s[c] + l_s[(r << 1) | 1] * r_s[4 + c];
                err_sq += (orig_cols[c][r] - approx).norm_sqr();
            }
        }
        if err_sq <= norm_sqr * 1e-22 {
            let mut l_data = [zero; 8];
            let mut r_data = [zero; 8];
            for i in 0..8 {
                l_data[i] = l_s[i] * scale_sqrt;
                r_data[i] = r_s[i] * scale_sqrt;
            }
            return Some(Rank4Factor::Rank2(l_data, r_data));
        }
    }

    None
}

/// Return whether the qubit interaction graph implied by gate tensors in
/// `tensors` has any qubit wire touching at least three distinct partner wires
/// (2D grids, heavy-hex, 3-regular QAOA, or general branching graphs, as
/// opposed to 1D chains and rings).
///
/// For doubled open-leg queries (such as reduced density matrices), call this
/// on the single-layer ket cone before doubling so an open qubit's distinct ket
/// and bra legs do not inflate its neighbor's degree.
pub(super) fn has_branching_2q_topology(tensors: &[Tensor]) -> bool {
    let max_leg = tensors
        .iter()
        .flat_map(|t| t.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);
    if max_leg == 0 {
        return false;
    }

    let mut parent: Vec<usize> = (0..max_leg).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    };

    for t in tensors {
        let l = &t.legs;
        let rank = t.shape.len();
        if rank >= 2 && rank.is_multiple_of(2) && t.shape.iter().all(|&d| d == 2) {
            let k = rank / 2;
            let distinct = (0..rank).all(|i| !l[i + 1..].contains(&l[i]));
            if distinct {
                for i in 0..k {
                    union(&mut parent, l[i], l[i + k]);
                }
            }
        }
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for t in tensors {
        if t.shape.as_slice() != [2, 2, 2, 2] {
            continue;
        }
        let l = &t.legs;
        if l[0] == l[1]
            || l[0] == l[2]
            || l[0] == l[3]
            || l[1] == l[2]
            || l[1] == l[3]
            || l[2] == l[3]
        {
            continue;
        }
        let a = find(&mut parent, l[0]);
        let b = find(&mut parent, l[1]);
        if a != b {
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    edges.dedup();

    let mut deg = vec![0u16; max_leg];
    for (u, v) in edges {
        deg[u] = deg[u].saturating_add(1);
        deg[v] = deg[v].saturating_add(1);
        if deg[u] >= 3 || deg[v] >= 3 {
            return true;
        }
    }
    false
}

/// Split exact low-rank `[2, 2, 2, 2]` tensors into factor pairs, replacing
/// each tensor in place and pushing its partner to the end so existing slot
/// indices stay valid.
///
/// When `allow_non_diag_rank2` is false, non-diagonal rank-2 gates remain
/// unsplit while computational-basis diagonal and rank-1 tensors still split.
pub(super) fn split_rank4_with_mode(tensors: &mut Vec<Tensor>, allow_non_diag_rank2: bool) -> bool {
    let rank4_count = tensors
        .iter()
        .filter(|t| t.shape.as_slice() == [2, 2, 2, 2])
        .count();
    if rank4_count == 0 {
        return false;
    }
    let mut next_leg = tensors
        .iter()
        .flat_map(|t| t.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);
    let orig_len = tensors.len();
    tensors.reserve(rank4_count);
    let mut split_any = false;
    for idx in 0..orig_len {
        let Some(factor) = factor_low_rank4(&tensors[idx], allow_non_diag_rank2) else {
            continue;
        };
        let t = &tensors[idx];
        let (l0, l1, l2, l3) = (t.legs[0], t.legs[1], t.legs[2], t.legs[3]);
        match factor {
            Rank4Factor::Rank1(l_data, r_data) => {
                tensors[idx] = Tensor {
                    data: l_data.to_vec(),
                    shape: smallvec::smallvec![2, 2],
                    legs: smallvec::smallvec![l0, l2],
                };
                tensors.push(Tensor {
                    data: r_data.to_vec(),
                    shape: smallvec::smallvec![2, 2],
                    legs: smallvec::smallvec![l1, l3],
                });
            }
            Rank4Factor::Rank2(l_data, r_data) => {
                let bond = next_leg;
                next_leg += 1;
                tensors[idx] = Tensor {
                    data: l_data.to_vec(),
                    shape: smallvec::smallvec![2, 2, 2],
                    legs: smallvec::smallvec![l0, l2, bond],
                };
                tensors.push(Tensor {
                    data: r_data.to_vec(),
                    shape: smallvec::smallvec![2, 2, 2],
                    legs: smallvec::smallvec![bond, l1, l3],
                });
            }
        }
        split_any = true;
    }
    split_any
}

/// Split exact operator-Schmidt rank-1 and rank-2 `[2, 2, 2, 2]` tensors into
/// factor pairs, replacing each tensor in place and pushing its partner to the
/// end so existing slot indices stay valid.
#[cfg(test)]
pub(super) fn split_low_rank4(tensors: &mut Vec<Tensor>) -> bool {
    split_rank4_with_mode(tensors, true)
}

/// Split rank-4 tensors ahead of HyperCut refinement, enabling non-diagonal
/// rank-2 splitting on branching topologies (max qubit degree >= 3) while
/// keeping 1D chains on diagonal and rank-1 splitting.
pub(super) fn split_for_refinement(tensors: &mut Vec<Tensor>) -> bool {
    let allow_non_diag_rank2 = has_branching_2q_topology(tensors);
    split_rank4_with_mode(tensors, allow_non_diag_rank2)
}

/// Test alias for [`split_low_rank4`] kept for existing diagonal-split tests.
#[cfg(test)]
pub(super) fn split_diagonal_rank4(tensors: &mut Vec<Tensor>) -> bool {
    split_low_rank4(tensors)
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

/// Stage-1 half of [`refine_network`], deferring TreeSA escalation so callers
/// comparing plain and fused networks run TreeSA once on the winner.
pub(super) fn refine_network_deferred(
    tensors: &mut Vec<Tensor>,
    greedy: ContractionPlan,
) -> (ContractionPlan, Option<super::hypercut::PendingTreeSa>) {
    if needs_refinement(&greedy)
        && open_output_elements(tensors) < greedy.peak
        && split_for_refinement(tensors)
    {
        let split_greedy = greedy_plan(tensors);
        return refine_plan_deferred(tensors, split_greedy);
    }
    refine_plan_deferred(tensors, greedy)
}

/// Refine `greedy` on `tensors` using an explicit `allow_non_diag_rank2` flag
/// for pre-refinement splitting.
pub(super) fn refine_network_with_mode(
    tensors: &mut Vec<Tensor>,
    greedy: ContractionPlan,
    allow_non_diag_rank2: bool,
) -> ContractionPlan {
    if needs_refinement(&greedy)
        && open_output_elements(tensors) < greedy.peak
        && split_rank4_with_mode(tensors, allow_non_diag_rank2)
    {
        let split_greedy = greedy_plan(tensors);
        return refine_plan(tensors, split_greedy);
    }
    refine_plan(tensors, greedy)
}

/// Complete any deferred TreeSA pass from [`refine_network_deferred`] on the
/// winning network.
pub(super) fn finish_network_treesa(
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
    let mut best = greedy;

    if run_mem_removed
        && let Some(candidate) = plan_mem_removed(metas.clone(), best.peak, best.total)
        && (candidate.peak, candidate.total) < (best.peak, best.total)
    {
        best = candidate;
    }

    let mut hypercut_ran = false;
    let mut pending_treesa = None;
    if run_hypercut {
        #[cfg(test)]
        HYPERCUT_CALLS.with(|calls| calls.set(calls.get() + 1));
        if let Some((candidate, pending)) =
            super::hypercut::plan_hypercut_reconf_deferred(&metas, &best)
        {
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
                metas.clone(),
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
