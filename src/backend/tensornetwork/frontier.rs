//! Clean frontier caching and replay for repeated tensor-network contractions
//! whose unmeasured subtrees stay constant across conditional sampling shots.

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::error::Result;

use super::LegId;
use super::plan::join_disjoint;
use super::slice::{
    CachedPlan, ContractionLimits, cached_plan, contract_reusing, fold,
    reset_last_contraction_stats,
};
use super::tensor::{BufferPool, Tensor, contract_with};

/// Shot-independent tensors and dirty pair schedule for an unsliced cached
/// contraction whose clean leaves stay identical across shots.
pub(super) struct CleanFrontier {
    dirty_hash: u64,
    kind: FrontierKind,
}

enum FrontierKind {
    Constant(Tensor),
    Partial {
        total_slots: usize,
        dirty_leaves: Vec<(usize, usize, SmallVec<[LegId; 6]>)>,
        clean_tensors: Vec<Tensor>,
        clean_index: Vec<usize>,
        dirty_pairs: Vec<(usize, usize, usize)>,
        live_dirty_roots: SmallVec<[usize; 2]>,
        live_clean_roots: SmallVec<[usize; 2]>,
    },
}

impl CleanFrontier {
    #[cfg(test)]
    pub(super) fn dirty_pair_count(&self) -> usize {
        match &self.kind {
            FrontierKind::Constant(_) => 0,
            FrontierKind::Partial { dirty_pairs, .. } => dirty_pairs.len(),
        }
    }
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

/// Replay `frontier` over `backend_tensors`, borrowing clean frontier tensors
/// without cloning and reusing `slots` and `pool`.
fn replay_frontier_kind(
    backend_tensors: &[Tensor],
    kind: &FrontierKind,
    slots: &mut Vec<Option<Tensor>>,
    pool: &mut BufferPool,
) -> Tensor {
    match kind {
        FrontierKind::Constant(tensor) => tensor.clone(),
        FrontierKind::Partial {
            total_slots,
            dirty_leaves,
            clean_tensors,
            clean_index,
            dirty_pairs,
            live_dirty_roots,
            live_clean_roots,
        } => {
            slots.clear();
            slots.resize(*total_slots, None);
            for &(src_idx, ket_slot, ref bra_l) in dirty_leaves {
                let t = &backend_tensors[src_idx];
                slots[ket_slot] = Some(t.clone());
                slots[ket_slot + 1] = Some(Tensor {
                    data: t.data.iter().map(Complex64::conj).collect(),
                    shape: t.shape.clone(),
                    legs: bra_l.clone(),
                });
            }
            for &(i, j, dst) in dirty_pairs {
                let owned_a = (clean_index[i] == usize::MAX)
                    .then(|| slots[i].take().expect("dirty pair operand live"));
                let owned_b = (clean_index[j] == usize::MAX)
                    .then(|| slots[j].take().expect("dirty pair operand live"));
                let a_ref = owned_a
                    .as_ref()
                    .unwrap_or_else(|| &clean_tensors[clean_index[i]]);
                let b_ref = owned_b
                    .as_ref()
                    .unwrap_or_else(|| &clean_tensors[clean_index[j]]);
                slots[dst] = Some(contract_with(a_ref, b_ref, pool));
                if let Some(a) = owned_a {
                    pool.give(a.data);
                }
                if let Some(b) = owned_b {
                    pool.give(b.data);
                }
            }
            if live_clean_roots.is_empty() && live_dirty_roots.len() == 1 {
                return slots[live_dirty_roots[0]]
                    .take()
                    .expect("single dirty root live");
            }
            let mut roots: Vec<Option<Tensor>> =
                Vec::with_capacity(live_dirty_roots.len() + live_clean_roots.len());
            for &root in live_dirty_roots {
                roots.push(slots[root].take());
            }
            for &ci in live_clean_roots {
                roots.push(Some(clean_tensors[ci].clone()));
            }
            join_disjoint(roots, pool)
        }
    }
}

/// Replay `cached`'s frontier when the caller has already verified that the
/// network topology and dirty mask match the shot that built it.
pub(super) fn replay_verified_frontier(
    backend_tensors: &[Tensor],
    cached: &CachedPlan,
    slots: &mut Vec<Option<Tensor>>,
    pool: &mut BufferPool,
) -> Tensor {
    reset_last_contraction_stats();
    let frontier = cached
        .frontier
        .as_ref()
        .expect("verified frontier slot is populated");
    replay_frontier_kind(backend_tensors, &frontier.kind, slots, pool)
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
    reset_last_contraction_stats();
    let mut slots = Vec::new();
    let mut pool = BufferPool::default();
    Some(replay_frontier_kind(
        backend_tensors,
        &frontier.kind,
        &mut slots,
        &mut pool,
    ))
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

    reset_last_contraction_stats();

    let input_len = tensors.len();
    let total_slots = input_len + cached.plan.pairs.len();
    let mut dirty = Vec::with_capacity(total_slots);
    dirty.extend_from_slice(leaf_dirty);

    let mut slots: Vec<Option<Tensor>> = std::mem::take(tensors).into_iter().map(Some).collect();
    slots.reserve(cached.plan.pairs.len());
    let mut clean_tensors: Vec<Tensor> = Vec::new();
    let mut clean_index: Vec<usize> = vec![usize::MAX; total_slots];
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
                clean_index[i] = clean_tensors.len();
                clean_tensors.push(a_tensor.clone());
            }
            if !dj {
                clean_index[j] = clean_tensors.len();
                clean_tensors.push(b_tensor.clone());
            }
            dirty_pairs.push((i, j, dst));
        }
        slots.push(Some(contract_with(&a_tensor, &b_tensor, &mut pool)));
        pool.give(a_tensor.data);
        pool.give(b_tensor.data);
    }

    let mut live_dirty_roots: SmallVec<[usize; 2]> = SmallVec::new();
    let mut live_clean_roots: SmallVec<[usize; 2]> = SmallVec::new();
    for (idx, held) in slots.iter().enumerate() {
        if let Some(t) = held {
            if dirty[idx] {
                live_dirty_roots.push(idx);
            } else if !dirty_leaves.is_empty() {
                let ci = clean_tensors.len();
                clean_index[idx] = ci;
                clean_tensors.push(t.clone());
                live_clean_roots.push(ci);
            }
        }
    }

    let result = join_disjoint(slots, &mut pool);
    let dirty_hash = dirty_mask_hash(dirty_mask);
    let kind = if dirty_leaves.is_empty() && live_dirty_roots.is_empty() && dirty_pairs.is_empty() {
        FrontierKind::Constant(result.clone())
    } else {
        FrontierKind::Partial {
            total_slots,
            dirty_leaves,
            clean_tensors,
            clean_index,
            dirty_pairs,
            live_dirty_roots,
            live_clean_roots,
        }
    };
    cached.frontier = Some(CleanFrontier { dirty_hash, kind });
    Ok(result)
}
