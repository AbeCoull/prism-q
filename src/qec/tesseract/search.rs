//! A* shortest-path hypergraph MLE search, lazy dual-ascent heuristic, and
//! reusable per-thread scratch state for [`super::TesseractDecoder`].

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::super::bposd::BpOsdScratch;
use super::super::decoder::{ShotDecoder, xor_sorted_u32};
use super::{Component, NONE, TesseractDecoder};
use crate::error::PrismError;

/// Multiplicative safety margin on admissible lower bounds so IEEE-754 rounding
/// cannot push `g + h` past the true optimal path weight.
const HEURISTIC_SAFETY: f64 = 1.0 - 1e-12;
const WEIGHT_EPS: f64 = 1e-12;
const INITIAL_VISITED_CAP: usize = 1024;

/// Compact arena-allocated A* search node (32 bytes).
#[derive(Clone, Copy)]
pub(super) struct SearchNode {
    pub(super) g: f64,
    pub(super) lit_start: u32,
    pub(super) lit_len: u32,
    pub(super) parent: u32,
    pub(super) err_id: u32,
    pub(super) branch_det: u32,
    pub(super) branch_prefix_len: u32,
}

const _: () = assert!(std::mem::size_of::<SearchNode>() == 32);

/// Priority-queue entry ordered as a min-heap on `(f, lit_len, node_idx)`.
#[derive(Clone, Copy)]
struct HeapEntry {
    f: f64,
    lit_len: u32,
    node_idx: u32,
    evaluated: bool,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.lit_len == other.lit_len
            && self.node_idx == other.node_idx
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.lit_len.cmp(&self.lit_len))
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

#[derive(Clone, Copy)]
struct VisitedSlot {
    hash: u64,
    node_idx: u32,
    stamp: u32,
}

/// Stamp-reset open-addressing table indexing visited residual detector sets
/// stored in [`TesseractScratch::lit_arena`].
struct VisitedTable {
    slots: Vec<VisitedSlot>,
    stamp: u32,
    count: usize,
}

impl VisitedTable {
    fn new(enabled: bool) -> Self {
        let cap = if enabled { INITIAL_VISITED_CAP } else { 0 };
        Self {
            slots: vec![
                VisitedSlot {
                    hash: 0,
                    node_idx: NONE,
                    stamp: 0,
                };
                cap
            ],
            stamp: 0,
            count: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        if self.stamp == u32::MAX {
            for slot in &mut self.slots {
                slot.stamp = 0;
            }
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.count = 0;
    }

    #[inline]
    fn hash_slice(lit: &[u32]) -> u64 {
        let mut h = 0x517C_C1B7_2722_0A95u64 ^ (lit.len() as u64);
        for &d in lit {
            h = (h ^ u64::from(d)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 30;
        }
        h
    }

    #[inline]
    fn contains(&self, lit: &[u32], nodes: &[SearchNode], lit_arena: &[u32]) -> bool {
        if self.count == 0 {
            return false;
        }
        let mask = self.slots.len() - 1;
        let hash = Self::hash_slice(lit);
        let mut idx = (hash as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot.stamp != self.stamp {
                return false;
            }
            if slot.hash == hash {
                let other = nodes[slot.node_idx as usize];
                let start = other.lit_start as usize;
                let end = start + other.lit_len as usize;
                if &lit_arena[start..end] == lit {
                    return true;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, node_idx: u32, nodes: &[SearchNode], lit_arena: &[u32]) -> bool {
        if self.slots.is_empty() {
            self.slots.resize(
                INITIAL_VISITED_CAP,
                VisitedSlot {
                    hash: 0,
                    node_idx: NONE,
                    stamp: 0,
                },
            );
            self.stamp = 1;
        }
        if (self.count + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let node = nodes[node_idx as usize];
        let start = node.lit_start as usize;
        let lit = &lit_arena[start..start + node.lit_len as usize];
        let hash = Self::hash_slice(lit);
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot.stamp != self.stamp {
                self.slots[idx] = VisitedSlot {
                    hash,
                    node_idx,
                    stamp: self.stamp,
                };
                self.count += 1;
                return true;
            }
            if slot.hash == hash {
                let other = nodes[slot.node_idx as usize];
                let o_start = other.lit_start as usize;
                let o_end = o_start + other.lit_len as usize;
                if &lit_arena[o_start..o_end] == lit {
                    return false;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(INITIAL_VISITED_CAP);
        let mask = new_cap - 1;
        let cur_stamp = self.stamp;
        let mut next = vec![
            VisitedSlot {
                hash: 0,
                node_idx: NONE,
                stamp: 0,
            };
            new_cap
        ];
        for &slot in &self.slots {
            if slot.stamp != cur_stamp {
                continue;
            }
            let mut idx = (slot.hash as usize) & mask;
            while next[idx].stamp == cur_stamp {
                idx = (idx + 1) & mask;
            }
            next[idx] = slot;
        }
        self.slots = next;
    }
}

/// Unexplainable syndrome error returned when a shot lies outside the model's
/// column space.
#[derive(Debug, Clone, Copy)]
pub(in crate::qec) struct ImpossibleSyndrome {
    pub(super) detector: u32,
}

impl ImpossibleSyndrome {
    pub(super) fn into_error(self, shot: usize) -> PrismError {
        PrismError::InvalidParameter {
            message: format!(
                "shot {shot}: syndrome containing D{} cannot be explained by the detector error \
                 model",
                self.detector
            ),
        }
    }
}

/// Per-shot summary returned by the internal Tesseract solver.
#[derive(Debug, Clone, Copy)]
pub(super) struct ShotStats {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) total_weight: f64,
    pub(super) low_confidence: bool,
    pub(super) used_fallback: bool,
    pub(super) node_expansions: usize,
}

enum OrderOutcome {
    Solved {
        weight: f64,
        pruned: bool,
        expansions: usize,
    },
    Exhausted {
        pruned: bool,
        expansions: usize,
    },
}

enum ComponentOutcome {
    Solved { weight: f64, expansions: usize },
    LowConfidence { expansions: usize },
    Impossible,
}

/// Reusable per-thread search buffers and lazy fallback scratch.
pub(in crate::qec) struct TesseractScratch {
    comp_active_stamp: Vec<u32>,
    cur_shot_stamp: u32,
    active_comps: Vec<u32>,
    comp_lit: Vec<Vec<u32>>,
    comp_best_obs: Vec<u64>,

    nodes: Vec<SearchNode>,
    lit_arena: Vec<u32>,
    pq: BinaryHeap<HeapEntry>,
    child_lit: Vec<u32>,

    blocked_stamp: Vec<u32>,
    cur_blocked_stamp: u32,

    err_rem_stamp: Vec<u32>,
    cur_dual_stamp: u32,
    err_step_stamp: Vec<u32>,
    cur_step_stamp: u32,
    err_rem_w: Vec<f64>,
    cur_min_w: Vec<f64>,
    rem_lit_bits: Vec<u64>,
    dual_order: Vec<u32>,

    visited: VisitedTable,
    bp_scratch: Option<Box<BpOsdScratch>>,
}

impl TesseractScratch {
    pub(super) fn new(decoder: &TesseractDecoder) -> Self {
        let num_comps = decoder.components.len();
        let max_dets = decoder
            .components
            .iter()
            .map(|c| c.num_detectors)
            .max()
            .unwrap_or(0);
        let max_errs = decoder
            .components
            .iter()
            .map(|c| c.err_weight.len())
            .max()
            .unwrap_or(0);
        let max_det_words = max_dets.div_ceil(64);
        Self {
            comp_active_stamp: vec![0; num_comps],
            cur_shot_stamp: 0,
            active_comps: Vec::with_capacity(num_comps.min(16)),
            comp_lit: (0..num_comps).map(|_| Vec::new()).collect(),
            comp_best_obs: vec![0; decoder.obs_words],

            nodes: Vec::with_capacity(256),
            lit_arena: Vec::with_capacity(1024),
            pq: BinaryHeap::with_capacity(256),
            child_lit: Vec::with_capacity(64),

            blocked_stamp: vec![0; max_errs],
            cur_blocked_stamp: 0,

            err_rem_stamp: vec![0; max_errs],
            cur_dual_stamp: 0,
            err_step_stamp: vec![0; max_errs],
            cur_step_stamp: 0,
            err_rem_w: vec![0.0; max_errs],
            cur_min_w: vec![0.0; max_dets],
            rem_lit_bits: vec![0; max_det_words],
            dual_order: Vec::with_capacity(64),

            visited: VisitedTable::new(decoder.options.no_revisit_dets),
            bp_scratch: None,
        }
    }

    #[inline(always)]
    fn next_shot_stamp(&mut self) -> u32 {
        if self.cur_shot_stamp == u32::MAX {
            self.comp_active_stamp.fill(0);
            self.cur_shot_stamp = 1;
        } else {
            self.cur_shot_stamp += 1;
        }
        self.cur_shot_stamp
    }

    #[inline(always)]
    fn next_blocked_stamp(&mut self) -> u32 {
        if self.cur_blocked_stamp == u32::MAX {
            self.blocked_stamp.fill(0);
            self.cur_blocked_stamp = 1;
        } else {
            self.cur_blocked_stamp += 1;
        }
        self.cur_blocked_stamp
    }

    #[inline(always)]
    fn next_dual_stamp(&mut self) -> u32 {
        if self.cur_dual_stamp == u32::MAX {
            self.err_rem_stamp.fill(0);
            self.cur_dual_stamp = 1;
        } else {
            self.cur_dual_stamp += 1;
        }
        self.cur_dual_stamp
    }

    #[inline(always)]
    fn next_step_stamp(&mut self) -> u32 {
        if self.cur_step_stamp == u32::MAX {
            self.err_step_stamp.fill(0);
            self.cur_step_stamp = 1;
        } else {
            self.cur_step_stamp += 1;
        }
        self.cur_step_stamp
    }
}

impl TesseractDecoder {
    /// Decode one shot-major detector row into `out_row` (which must be zeroed
    /// by the caller), returning search diagnostics.
    pub(super) fn solve_shot_internal(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        s: &mut TesseractScratch,
    ) -> std::result::Result<ShotStats, ImpossibleSyndrome> {
        let shot_stamp = s.next_shot_stamp();
        s.active_comps.clear();
        let mut first_lit = NONE;

        for (word_idx, &word) in row.iter().enumerate() {
            let mut bits = word;
            let base = word_idx * 64;
            while bits != 0 {
                let d = base + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if d >= self.num_detectors {
                    break;
                }
                if first_lit == NONE {
                    first_lit = d as u32;
                }
                let (comp_id, local_d) = self.det_to_comp[d];
                if comp_id == NONE {
                    return Err(ImpossibleSyndrome { detector: d as u32 });
                }
                let cid = comp_id as usize;
                if s.comp_active_stamp[cid] != shot_stamp {
                    s.comp_active_stamp[cid] = shot_stamp;
                    s.comp_lit[cid].clear();
                    s.active_comps.push(comp_id);
                }
                s.comp_lit[cid].push(local_d);
            }
        }

        if s.active_comps.is_empty() {
            return Ok(ShotStats {
                total_weight: 0.0,
                low_confidence: false,
                used_fallback: false,
                node_expansions: 0,
            });
        }

        let mut total_weight = 0.0;
        let mut total_expansions = 0usize;
        let mut shot_low_conf = false;
        let num_active = s.active_comps.len();

        for active_idx in 0..num_active {
            let cid = s.active_comps[active_idx] as usize;
            let comp = &self.components[cid];
            match self.solve_component(comp, cid, s) {
                ComponentOutcome::Solved { weight, expansions } => {
                    total_weight += weight;
                    total_expansions += expansions;
                    for (dst, &src) in out_row.iter_mut().zip(&s.comp_best_obs) {
                        *dst ^= src;
                    }
                }
                ComponentOutcome::LowConfidence { expansions } => {
                    total_expansions += expansions;
                    shot_low_conf = true;
                    if self.fallback.is_some() {
                        break;
                    }
                }
                ComponentOutcome::Impossible => {
                    let local_d = s.comp_lit[cid][0] as usize;
                    return Err(ImpossibleSyndrome {
                        detector: comp.local_to_global[local_d],
                    });
                }
            }
        }

        if shot_low_conf {
            if let Some(ref bp) = self.fallback {
                out_row.fill(0);
                let bp_scratch = s.bp_scratch.get_or_insert_with(|| Box::new(bp.scratch()));
                bp.decode_shot(row, out_row, bp_scratch)
                    .map_err(|_| ImpossibleSyndrome {
                        detector: first_lit,
                    })?;
                return Ok(ShotStats {
                    total_weight: 0.0,
                    low_confidence: false,
                    used_fallback: true,
                    node_expansions: total_expansions,
                });
            }
            return Ok(ShotStats {
                total_weight,
                low_confidence: true,
                used_fallback: false,
                node_expansions: total_expansions,
            });
        }

        Ok(ShotStats {
            total_weight,
            low_confidence: false,
            used_fallback: false,
            node_expansions: total_expansions,
        })
    }

    fn solve_component(
        &self,
        comp: &Component,
        comp_idx: usize,
        s: &mut TesseractScratch,
    ) -> ComponentOutcome {
        let mut best_weight = f64::INFINITY;
        let mut any_solved = false;
        let mut any_pruned = false;
        let mut total_expansions = 0usize;
        s.comp_best_obs.fill(0);

        let num_orders = self.options.num_det_orders;
        for order_idx in 0..num_orders {
            let order_rank = if order_idx == 0 {
                None
            } else {
                Some(comp.det_orders[order_idx - 1].as_slice())
            };
            match self.run_order(comp, comp_idx, order_rank, best_weight, s) {
                OrderOutcome::Solved {
                    weight,
                    pruned,
                    expansions,
                } => {
                    total_expansions += expansions;
                    any_pruned |= pruned;
                    if !any_solved || weight + WEIGHT_EPS < best_weight {
                        best_weight = weight;
                        any_solved = true;
                        self.record_best_obs(comp, s);
                    }
                    if !pruned {
                        // Provably optimal; additional detector orderings cannot improve it.
                        break;
                    }
                }
                OrderOutcome::Exhausted { pruned, expansions } => {
                    total_expansions += expansions;
                    any_pruned |= pruned;
                    if !pruned && !any_solved {
                        return ComponentOutcome::Impossible;
                    }
                }
            }
        }

        if any_solved {
            ComponentOutcome::Solved {
                weight: best_weight,
                expansions: total_expansions,
            }
        } else if any_pruned {
            ComponentOutcome::LowConfidence {
                expansions: total_expansions,
            }
        } else {
            ComponentOutcome::Impossible
        }
    }

    /// Reconstruct observables from the winning goal node stored at `s.nodes.last()`.
    fn record_best_obs(&self, comp: &Component, s: &mut TesseractScratch) {
        s.comp_best_obs.fill(0);
        let obs_words = self.obs_words;
        if obs_words == 0 {
            return;
        }
        // The winning goal node index was stored in `s.child_lit[0]` by `run_order`.
        let mut cur = s.child_lit[0];
        while cur != NONE {
            let node = s.nodes[cur as usize];
            if node.err_id != NONE {
                let base = node.err_id as usize * obs_words;
                for (dst, &mask) in s
                    .comp_best_obs
                    .iter_mut()
                    .zip(&comp.err_obs[base..base + obs_words])
                {
                    *dst ^= mask;
                }
            }
            cur = node.parent;
        }
    }

    fn run_order(
        &self,
        comp: &Component,
        comp_idx: usize,
        order_rank: Option<&[u32]>,
        upper_bound: f64,
        s: &mut TesseractScratch,
    ) -> OrderOutcome {
        s.nodes.clear();
        s.lit_arena.clear();
        s.pq.clear();
        if self.options.no_revisit_dets {
            s.visited.clear();
        }

        let root_len = s.comp_lit[comp_idx].len() as u32;
        s.lit_arena.extend_from_slice(&s.comp_lit[comp_idx]);
        s.nodes.push(SearchNode {
            g: 0.0,
            lit_start: 0,
            lit_len: root_len,
            parent: NONE,
            err_id: NONE,
            branch_det: NONE,
            branch_prefix_len: 0,
        });

        let root_stamp = s.next_blocked_stamp();
        let root_h = dual_ascent_heuristic(comp, 0, root_len as usize, root_stamp, s);
        if !root_h.is_finite() {
            return OrderOutcome::Exhausted {
                pruned: false,
                expansions: 0,
            };
        }
        if root_h >= upper_bound - WEIGHT_EPS {
            return OrderOutcome::Exhausted {
                pruned: true,
                expansions: 0,
            };
        }

        s.pq.push(HeapEntry {
            f: root_h,
            lit_len: root_len,
            node_idx: 0,
            evaluated: true,
        });

        let det_beam = self.options.det_beam;
        let pqlimit = self.options.pqlimit;
        let no_revisit = self.options.no_revisit_dets;
        let mut min_lit_seen = root_len;
        let mut pruned = false;
        let mut expansions = 0usize;

        while let Some(entry) = s.pq.pop() {
            if entry.f >= upper_bound - WEIGHT_EPS {
                pruned = true;
                break;
            }
            let node = s.nodes[entry.node_idx as usize];
            if node.lit_len == 0 {
                s.child_lit.clear();
                s.child_lit.push(entry.node_idx);
                return OrderOutcome::Solved {
                    weight: node.g,
                    pruned,
                    expansions,
                };
            }

            if let Some(beam) = det_beam
                && node.lit_len > min_lit_seen.saturating_add(beam as u32)
            {
                pruned = true;
                continue;
            }

            let lit_start = node.lit_start as usize;
            let lit_len = node.lit_len as usize;
            if no_revisit
                && s.visited.contains(
                    &s.lit_arena[lit_start..lit_start + lit_len],
                    &s.nodes,
                    &s.lit_arena,
                )
            {
                pruned = true;
                continue;
            }

            let blocked_stamp = reconstruct_blocked(comp, entry.node_idx, s);

            if !entry.evaluated {
                let h_dual = dual_ascent_heuristic(comp, lit_start, lit_len, blocked_stamp, s);
                if !h_dual.is_finite() {
                    continue;
                }
                let new_f = node.g + h_dual;
                if new_f >= upper_bound - WEIGHT_EPS {
                    pruned = true;
                    continue;
                }
                if let Some(next) = s.pq.peek()
                    && new_f > next.f
                {
                    s.pq.push(HeapEntry {
                        f: new_f,
                        lit_len: node.lit_len,
                        node_idx: entry.node_idx,
                        evaluated: true,
                    });
                    continue;
                }
            }

            if no_revisit && !s.visited.insert(entry.node_idx, &s.nodes, &s.lit_arena) {
                pruned = true;
                continue;
            }

            expansions += 1;
            if node.lit_len < min_lit_seen {
                min_lit_seen = node.lit_len;
            }

            // Pick the lit detector with the fewest unblocked incident errors.
            let mut best_det = NONE;
            let mut best_deg = usize::MAX;
            let mut best_rank = u32::MAX;
            let mut dead_end = false;
            for idx in lit_start..lit_start + lit_len {
                let d = s.lit_arena[idx] as usize;
                let e0 = comp.det_err_offsets[d] as usize;
                let e1 = comp.det_err_offsets[d + 1] as usize;
                let mut deg = 0usize;
                for &e in &comp.det_err_list[e0..e1] {
                    if s.blocked_stamp[e as usize] != blocked_stamp {
                        deg += 1;
                    }
                }
                if deg == 0 {
                    dead_end = true;
                    break;
                }
                let rank = match order_rank {
                    Some(ranks) => ranks[d],
                    None => d as u32,
                };
                if deg < best_deg || (deg == best_deg && rank < best_rank) {
                    best_deg = deg;
                    best_rank = rank;
                    best_det = d as u32;
                }
            }
            if dead_end {
                continue;
            }

            let e_start = comp.det_err_offsets[best_det as usize] as usize;
            let e_end = comp.det_err_offsets[best_det as usize + 1] as usize;
            let beam_cap = det_beam.map(|b| min_lit_seen.saturating_add(b as u32));

            let mut hit_pqlimit = false;
            for pos in 0..(e_end - e_start) {
                let err_id = comp.det_err_list[e_start + pos];
                if s.blocked_stamp[err_id as usize] == blocked_stamp {
                    continue;
                }
                // Incrementally block every earlier sibling and this error itself.
                s.blocked_stamp[err_id as usize] = blocked_stamp;

                let child_g = node.g + comp.err_weight[err_id as usize];
                if child_g >= upper_bound - WEIGHT_EPS {
                    pruned = true;
                    continue;
                }

                let ed0 = comp.err_det_offsets[err_id as usize] as usize;
                let ed1 = comp.err_det_offsets[err_id as usize + 1] as usize;
                xor_sorted_u32(
                    &s.lit_arena[lit_start..lit_start + lit_len],
                    &comp.err_det_list[ed0..ed1],
                    &mut s.child_lit,
                );

                let child_lit_len = s.child_lit.len() as u32;
                if let Some(cap) = beam_cap
                    && child_lit_len > cap
                {
                    pruned = true;
                    continue;
                }

                if let Some(limit) = pqlimit
                    && s.nodes.len() >= limit
                {
                    pruned = true;
                    hit_pqlimit = true;
                    break;
                }

                if child_lit_len == 0 {
                    let child_idx = s.nodes.len() as u32;
                    s.nodes.push(SearchNode {
                        g: child_g,
                        lit_start: 0,
                        lit_len: 0,
                        parent: entry.node_idx,
                        err_id,
                        branch_det: best_det,
                        branch_prefix_len: (pos + 1) as u32,
                    });
                    s.pq.push(HeapEntry {
                        f: child_g,
                        lit_len: 0,
                        node_idx: child_idx,
                        evaluated: true,
                    });
                    continue;
                }

                let h_frac =
                    fractional_heuristic(comp, &s.child_lit, &s.blocked_stamp, blocked_stamp);
                if !h_frac.is_finite() {
                    continue;
                }
                let child_f = child_g + h_frac;
                if child_f >= upper_bound - WEIGHT_EPS {
                    pruned = true;
                    continue;
                }

                let child_lit_start = s.lit_arena.len() as u32;
                s.lit_arena.extend_from_slice(&s.child_lit);
                let child_idx = s.nodes.len() as u32;
                s.nodes.push(SearchNode {
                    g: child_g,
                    lit_start: child_lit_start,
                    lit_len: child_lit_len,
                    parent: entry.node_idx,
                    err_id,
                    branch_det: best_det,
                    branch_prefix_len: (pos + 1) as u32,
                });
                s.pq.push(HeapEntry {
                    f: child_f,
                    lit_len: child_lit_len,
                    node_idx: child_idx,
                    evaluated: false,
                });
            }

            if hit_pqlimit {
                // A complete solution can still be queued behind cheaper lower bounds.
                // `HeapEntry` orders as a min-heap, so `max` is the lightest one.
                let queued = s.pq.iter().filter(|e| e.lit_len == 0).max().copied();
                if let Some(goal) = queued {
                    s.child_lit.clear();
                    s.child_lit.push(goal.node_idx);
                    return OrderOutcome::Solved {
                        weight: s.nodes[goal.node_idx as usize].g,
                        pruned,
                        expansions,
                    };
                }
                break;
            }
        }

        OrderOutcome::Exhausted { pruned, expansions }
    }
}

/// Stamp every error blocked on the path from root to `node_idx`.
#[inline]
fn reconstruct_blocked(comp: &Component, node_idx: u32, s: &mut TesseractScratch) -> u32 {
    let stamp = s.next_blocked_stamp();
    let mut cur = node_idx;
    while cur != NONE {
        let node = s.nodes[cur as usize];
        if node.parent == NONE {
            break;
        }
        let start = comp.det_err_offsets[node.branch_det as usize] as usize;
        let end = start + node.branch_prefix_len as usize;
        for &e in &comp.det_err_list[start..end] {
            s.blocked_stamp[e as usize] = stamp;
        }
        cur = node.parent;
    }
    stamp
}

/// Admissible fractional lower bound `sum_{d in lit} min_{e in E(d)\B} (w_e / |e|)`.
///
/// Returns `f64::INFINITY` immediately when any lit detector has no unblocked
/// incident error.
#[inline]
fn fractional_heuristic(
    comp: &Component,
    lit: &[u32],
    blocked_stamp: &[u32],
    cur_blocked_stamp: u32,
) -> f64 {
    let mut total = 0.0;
    for &d in lit {
        let start = comp.det_err_offsets[d as usize] as usize;
        let end = comp.det_err_offsets[d as usize + 1] as usize;
        let mut found = false;
        for &e in &comp.det_err_unit_list[start..end] {
            if blocked_stamp[e as usize] != cur_blocked_stamp {
                total += comp.err_unit_weight[e as usize];
                found = true;
                break;
            }
        }
        if !found {
            return f64::INFINITY;
        }
    }
    total * HEURISTIC_SAFETY
}

/// Single-pass greedy dual-ascent lower bound over the unblocked hypergraph.
///
/// Uses bitset-masked neighbor lookup and the precomputed detector-pair table
/// when available, falling back to direct incident-error scanning on oversized
/// components.
fn dual_ascent_heuristic(
    comp: &Component,
    lit_start: usize,
    lit_len: usize,
    blocked_stamp: u32,
    s: &mut TesseractScratch,
) -> f64 {
    s.dual_order.clear();
    for idx in lit_start..lit_start + lit_len {
        let d = s.lit_arena[idx];
        let e0 = comp.det_err_offsets[d as usize] as usize;
        let e1 = comp.det_err_offsets[d as usize + 1] as usize;
        let mut min_w = f64::INFINITY;
        for &e in &comp.det_err_list[e0..e1] {
            if s.blocked_stamp[e as usize] != blocked_stamp {
                min_w = comp.err_weight[e as usize];
                break;
            }
        }
        if !min_w.is_finite() {
            return f64::INFINITY;
        }
        s.cur_min_w[d as usize] = min_w;
        s.dual_order.push(d);
    }

    // Order lit detectors by descending initial min weight so heavier dual
    // variables lock in first. Insertion sort avoids call overhead on small sets.
    let k = s.dual_order.len();
    for i in 1..k {
        let d = s.dual_order[i];
        let key = s.cur_min_w[d as usize];
        let mut j = i;
        while j > 0 {
            let prev = s.dual_order[j - 1];
            let prev_w = s.cur_min_w[prev as usize];
            if prev_w > key || (prev_w == key && prev < d) {
                break;
            }
            s.dual_order[j] = prev;
            j -= 1;
        }
        s.dual_order[j] = d;
    }

    let dual_stamp = s.next_dual_stamp();
    for i in 0..k {
        let d = s.dual_order[i] as usize;
        s.rem_lit_bits[d / 64] |= 1u64 << (d % 64);
    }

    let mut total_dual = 0.0;
    let det_words = comp.det_words;

    if comp.has_pair_table && !comp.det_nbr_bits.is_empty() {
        for i in 0..k {
            let d_i = s.dual_order[i] as usize;
            s.rem_lit_bits[d_i / 64] &= !(1u64 << (d_i % 64));
            let y_i = s.cur_min_w[d_i];
            if y_i <= 0.0 {
                continue;
            }
            total_dual += y_i;
            let step_stamp = s.next_step_stamp();
            let nbr_base = d_i * det_words;
            for w in 0..det_words {
                let mut mask = comp.det_nbr_bits[nbr_base + w] & s.rem_lit_bits[w];
                let word_base = w * 64;
                while mask != 0 {
                    let d_k = word_base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    for &e in comp.pair_errors(d_i as u32, d_k as u32) {
                        let e_idx = e as usize;
                        if s.blocked_stamp[e_idx] == blocked_stamp {
                            continue;
                        }
                        if s.err_rem_stamp[e_idx] != dual_stamp {
                            s.err_rem_stamp[e_idx] = dual_stamp;
                            s.err_rem_w[e_idx] = comp.err_weight[e_idx];
                        }
                        if s.err_step_stamp[e_idx] != step_stamp {
                            s.err_step_stamp[e_idx] = step_stamp;
                            s.err_rem_w[e_idx] = (s.err_rem_w[e_idx] - y_i).max(0.0);
                        }
                        let rw = s.err_rem_w[e_idx];
                        if rw < s.cur_min_w[d_k] {
                            s.cur_min_w[d_k] = rw;
                        }
                    }
                }
            }
        }
    } else if comp.has_pair_table {
        for i in 0..k {
            let d_i = s.dual_order[i] as usize;
            s.rem_lit_bits[d_i / 64] &= !(1u64 << (d_i % 64));
            let y_i = s.cur_min_w[d_i];
            if y_i <= 0.0 {
                continue;
            }
            total_dual += y_i;
            let step_stamp = s.next_step_stamp();
            for j in (i + 1)..k {
                let d_k = s.dual_order[j] as usize;
                for &e in comp.pair_errors(d_i as u32, d_k as u32) {
                    let e_idx = e as usize;
                    if s.blocked_stamp[e_idx] == blocked_stamp {
                        continue;
                    }
                    if s.err_rem_stamp[e_idx] != dual_stamp {
                        s.err_rem_stamp[e_idx] = dual_stamp;
                        s.err_rem_w[e_idx] = comp.err_weight[e_idx];
                    }
                    if s.err_step_stamp[e_idx] != step_stamp {
                        s.err_step_stamp[e_idx] = step_stamp;
                        s.err_rem_w[e_idx] = (s.err_rem_w[e_idx] - y_i).max(0.0);
                    }
                    let rw = s.err_rem_w[e_idx];
                    if rw < s.cur_min_w[d_k] {
                        s.cur_min_w[d_k] = rw;
                    }
                }
            }
        }
    } else {
        for i in 0..k {
            let d_i = s.dual_order[i] as usize;
            s.rem_lit_bits[d_i / 64] &= !(1u64 << (d_i % 64));
            let y_i = s.cur_min_w[d_i];
            if y_i <= 0.0 {
                continue;
            }
            total_dual += y_i;
            let e0 = comp.det_err_offsets[d_i] as usize;
            let e1 = comp.det_err_offsets[d_i + 1] as usize;
            for &e in &comp.det_err_list[e0..e1] {
                let e_idx = e as usize;
                if s.blocked_stamp[e_idx] == blocked_stamp {
                    continue;
                }
                if s.err_rem_stamp[e_idx] != dual_stamp {
                    s.err_rem_stamp[e_idx] = dual_stamp;
                    s.err_rem_w[e_idx] = comp.err_weight[e_idx];
                }
                let rw = (s.err_rem_w[e_idx] - y_i).max(0.0);
                s.err_rem_w[e_idx] = rw;
                let ed0 = comp.err_det_offsets[e_idx] as usize;
                let ed1 = comp.err_det_offsets[e_idx + 1] as usize;
                for &d_k in &comp.err_det_list[ed0..ed1] {
                    let dk = d_k as usize;
                    if (s.rem_lit_bits[dk / 64] >> (dk % 64)) & 1 != 0 && rw < s.cur_min_w[dk] {
                        s.cur_min_w[dk] = rw;
                    }
                }
            }
        }
    }

    debug_assert!(s.rem_lit_bits[..det_words].iter().all(|&w| w == 0));
    total_dual * HEURISTIC_SAFETY
}
