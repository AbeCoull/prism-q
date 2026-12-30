//! Ordered-statistics (OSD) and localized-statistics (LSD) post-processing.

use std::cmp::Reverse;

use super::scratch::BpOsdScratch;
use super::{BpOsdDecoder, OsdMethod, Unexplained};
use crate::backend::word_ops::xor_words;
use crate::qec::decoder::{uf_find, xor_sorted_u32};
use crate::sim::compiled::get_bit;

impl BpOsdDecoder {
    /// A converged BP decision satisfies the syndrome but can carry a
    /// zero-syndrome cycle (a stabilizer or a logical) on top of a lighter
    /// solution. Rerun the OSD search restricted to the decision's support and
    /// the checks it touches, which keeps the cost proportional to its size.
    pub(super) fn refine_support(&self, prior: &[f64], s: &mut BpOsdScratch) {
        let mut count = 0;
        for column in 0..self.num_columns {
            if s.solution[column] != 0 {
                s.order[count] = column as u32;
                count += 1;
            }
        }
        if count < 2 {
            return;
        }
        let posterior = &s.posterior;
        s.order[..count].sort_unstable_by(|&a, &b| {
            posterior[a as usize]
                .total_cmp(&posterior[b as usize])
                .then(a.cmp(&b))
        });
        s.row_stamp += 1;
        s.rows.clear();
        for &column in &s.order[..count] {
            for &slot in self.slots_of(column) {
                let check = self.slot_check[slot as usize] as usize;
                if s.row_mark[check] != s.row_stamp {
                    s.row_mark[check] = s.row_stamp;
                    s.row_local[check] = s.rows.len() as u32;
                    s.rows.push(check as u32);
                }
            }
        }
        let support_weight = |s: &BpOsdScratch| -> f64 {
            s.order[..count]
                .iter()
                .filter(|&&column| s.solution[column as usize] != 0)
                .map(|&column| prior[column as usize])
                .sum()
        };
        let decision_weight = support_weight(s);
        let max_rank = count.min(s.rows.len());
        let refined = self.ordered_statistics(prior, s, count, max_rank);
        debug_assert!(refined.is_ok(), "the BP decision explains the syndrome");
        if support_weight(s) > decision_weight {
            for &column in &s.order[..count] {
                s.solution[column as usize] = 1;
            }
        }
    }

    /// Pick pivots among columns `s.order[..count]` over rows `s.rows`, in column
    /// order, stopping after `max_rank`. Returns the rank; pivot positions land in
    /// `s.pivot_position`.
    ///
    /// Rows swap in `s.rows` and `s.row_local` so that pivot `r` ends on row `r`.
    /// `s.transform` holds the product of the row operations at `s.stride` words a
    /// column, for the pivot rows only: every other column is still a unit vector.
    pub(super) fn eliminate(&self, s: &mut BpOsdScratch, count: usize, max_rank: usize) -> usize {
        let rows = s.rows.len();
        let words = rows.div_ceil(64).max(1);
        s.stride = words;
        s.touched[..words].fill(0);
        let mut rank = 0;
        for position in 0..count {
            if rank == max_rank || rank == rows {
                break;
            }
            let reduced = &mut s.reduced[..words];
            reduced.fill(0);
            let column = s.order[position];
            self.add_reduced_column(reduced, column, &s.transform, &s.row_local, words, rank);
            let touched = &mut s.touched[..words];
            let Some(pivot) = pick_pivot(reduced, touched, rank) else {
                continue;
            };

            // A row no operation has reached is zero in every stored column.
            let stored = get_bit(touched, pivot) || get_bit(touched, rank);
            swap_bits(reduced, pivot, rank);
            swap_bits(touched, pivot, rank);
            let (columns, rest) = s.transform.split_at_mut(rank * words);
            rest[..words].copy_from_slice(reduced);
            reduced[rank / 64] ^= 1 << (rank % 64);
            for (t, r) in touched.iter_mut().zip(reduced.iter()) {
                *t |= r;
            }
            if stored {
                for column in columns.chunks_exact_mut(words) {
                    swap_bits(column, pivot, rank);
                    if get_bit(column, rank) {
                        xor_words(column, reduced);
                    }
                }
            }

            s.rows.swap(pivot, rank);
            s.row_local[s.rows[pivot] as usize] = pivot as u32;
            s.row_local[s.rows[rank] as usize] = rank as u32;
            s.pivot_position[rank] = position as u32;
            rank += 1;
        }
        rank
    }

    fn slots_of(&self, column: u32) -> &[u32] {
        let begin = self.column_offsets[column as usize] as usize;
        let end = self.column_offsets[column as usize + 1] as usize;
        &self.column_slots[begin..end]
    }

    /// XOR check-matrix column `column`, mapped through the row transform, into
    /// `out`, which may keep only the leading words.
    #[inline(always)]
    fn add_reduced_column(
        &self,
        out: &mut [u64],
        column: u32,
        transform: &[u64],
        row_local: &[u32],
        stride: usize,
        rank: usize,
    ) {
        for &slot in self.slots_of(column) {
            let row = row_local[self.slot_check[slot as usize] as usize] as usize;
            add_transformed_row(out, transform, stride, rank, row);
        }
    }

    /// Search the OSD candidates over columns `s.order[..count]` (sorted most
    /// likely error first) and rows `s.rows`, and write the least-weight
    /// solution over those columns into `s.solution`.
    pub(super) fn ordered_statistics(
        &self,
        prior: &[f64],
        s: &mut BpOsdScratch,
        count: usize,
        max_rank: usize,
    ) -> std::result::Result<(), Unexplained> {
        let rank = self.eliminate(s, count, max_rank);
        let words = s.stride;
        let rank_words = rank.div_ceil(64);
        let base = &mut s.base[..words];
        base.fill(0);
        for (row, &check) in s.rows.iter().enumerate() {
            if s.syndrome[check as usize] != 0 {
                add_transformed_row(base, &s.transform, words, rank, row);
            }
        }
        if (rank..s.rows.len()).any(|row| get_bit(base, row)) {
            return Err(Unexplained);
        }

        s.is_pivot[..count].fill(false);
        for &position in &s.pivot_position[..rank] {
            s.is_pivot[position as usize] = true;
        }
        s.free.clear();
        for position in 0..count {
            if !s.is_pivot[position] {
                s.free.push(position as u32);
            }
        }
        let candidates = match self.options.osd_method {
            OsdMethod::Zero => 0,
            OsdMethod::CombinationSweep { .. } => s.free.len(),
            OsdMethod::Exhaustive { order } => order.min(s.free.len()),
        };

        // Reduced column of each candidate free position, packed over pivot rows.
        s.columns[..candidates * rank_words].fill(0);
        for (candidate, &position) in s.free[..candidates].iter().enumerate() {
            let column = &mut s.columns[candidate * rank_words..][..rank_words];
            let source = s.order[position as usize];
            self.add_reduced_column(column, source, &s.transform, &s.row_local, words, rank);
        }

        let column_weight =
            |s: &BpOsdScratch, position: u32| prior[s.order[position as usize] as usize];
        let pivot_weight = |s: &BpOsdScratch, x: &[u64]| {
            let mut total = 0.0;
            for (w, &bits) in x.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let r = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    total += prior[s.order[s.pivot_position[r] as usize] as usize];
                }
            }
            total
        };

        s.trial[..rank_words].copy_from_slice(&s.base[..rank_words]);
        let mut best_weight = pivot_weight(s, &s.trial[..rank_words]);
        let mut best = Flips::None;
        match self.options.osd_method {
            OsdMethod::Zero => {}
            OsdMethod::CombinationSweep { order } => {
                for f in 0..candidates {
                    for w in 0..rank_words {
                        s.trial[w] = s.base[w] ^ s.columns[f * rank_words + w];
                    }
                    let weight =
                        column_weight(s, s.free[f]) + pivot_weight(s, &s.trial[..rank_words]);
                    if weight < best_weight {
                        best_weight = weight;
                        best = Flips::One(f);
                    }
                }
                let pairs = order.min(candidates);
                for f1 in 0..pairs {
                    for f2 in f1 + 1..pairs {
                        for w in 0..rank_words {
                            s.trial[w] = s.base[w]
                                ^ s.columns[f1 * rank_words + w]
                                ^ s.columns[f2 * rank_words + w];
                        }
                        let weight = column_weight(s, s.free[f1])
                            + column_weight(s, s.free[f2])
                            + pivot_weight(s, &s.trial[..rank_words]);
                        if weight < best_weight {
                            best_weight = weight;
                            best = Flips::Two(f1, f2);
                        }
                    }
                }
            }
            OsdMethod::Exhaustive { .. } => {
                // Gray-code walk: each step toggles one free column.
                let mut pattern = 0u32;
                for step in 1..1u32 << candidates {
                    let f = step.trailing_zeros() as usize;
                    pattern ^= 1 << f;
                    for w in 0..rank_words {
                        s.trial[w] ^= s.columns[f * rank_words + w];
                    }
                    let mut free_weight = 0.0;
                    let mut bits = pattern;
                    while bits != 0 {
                        free_weight += column_weight(s, s.free[bits.trailing_zeros() as usize]);
                        bits &= bits - 1;
                    }
                    let weight = free_weight + pivot_weight(s, &s.trial[..rank_words]);
                    if weight < best_weight {
                        best_weight = weight;
                        best = Flips::Pattern(pattern);
                    }
                }
            }
        }

        for &column in &s.order[..count] {
            s.solution[column as usize] = 0;
        }
        s.trial[..rank_words].copy_from_slice(&s.base[..rank_words]);
        let flip = |s: &mut BpOsdScratch, f: usize| {
            s.solution[s.order[s.free[f] as usize] as usize] = 1;
            for w in 0..rank_words {
                s.trial[w] ^= s.columns[f * rank_words + w];
            }
        };
        match best {
            Flips::None => {}
            Flips::One(f) => flip(s, f),
            Flips::Two(f1, f2) => {
                flip(s, f1);
                flip(s, f2);
            }
            Flips::Pattern(pattern) => {
                for f in 0..candidates {
                    if pattern >> f & 1 == 1 {
                        flip(s, f);
                    }
                }
            }
        }
        for r in 0..rank {
            let column = s.order[s.pivot_position[r] as usize] as usize;
            s.solution[column] = (s.trial[r / 64] >> (r % 64)) as u8 & 1;
        }
        Ok(())
    }

    /// Localized Statistics Decoding (BP+LSD, Hillmann et al.,
    /// <https://arxiv.org/abs/2406.18655>): grow detector clusters from defect
    /// frontiers in ascending posterior LLR order using an incremental GF(2)
    /// column space basis, then run [`Self::ordered_statistics`] independently
    /// on each cluster's interior columns.
    pub(super) fn localized_statistics_decode(
        &self,
        prior: &[f64],
        s: &mut BpOsdScratch,
    ) -> std::result::Result<(), Unexplained> {
        let rows = self.num_detectors;
        let cols = self.num_columns;
        s.ensure_lsd(rows, cols);

        for (rank, &col) in s.order[..cols].iter().enumerate() {
            s.lsd_col_rank[col as usize] = rank as u32;
        }
        s.lsd_consumed[..cols].fill(false);
        s.lsd_in_heap[..cols].fill(false);
        s.lsd_heap.clear();
        s.solution.fill(0);

        let mut num_invalid = 0usize;
        for d in 0..rows {
            s.lsd_parent[d] = d as u32;
            s.lsd_checks[d].clear();
            s.lsd_checks[d].push(d as u32);
            s.lsd_rem[d].clear();
            s.lsd_basis[d].clear();
            if s.syndrome[d] != 0 {
                s.lsd_rem[d].push(d as u32);
                s.lsd_has_defect[d] = true;
                num_invalid += 1;
                let begin = self.check_offsets[d] as usize;
                let end = self.check_offsets[d + 1] as usize;
                for &col in &self.slot_column[begin..end] {
                    let c = col as usize;
                    if !s.lsd_in_heap[c] {
                        s.lsd_in_heap[c] = true;
                        s.lsd_heap.push(Reverse((s.lsd_col_rank[c], col)));
                    }
                }
            } else {
                s.lsd_has_defect[d] = false;
            }
        }

        while num_invalid > 0 {
            let Some(Reverse((_, col_u32))) = s.lsd_heap.pop() else {
                return Err(Unexplained);
            };
            let column = col_u32 as usize;
            s.lsd_in_heap[column] = false;
            if s.lsd_consumed[column] {
                continue;
            }

            let slots = self.slots_of(col_u32);
            if slots.is_empty() {
                continue;
            }

            let mut touches_invalid = false;
            for &slot in slots {
                let d = self.slot_check[slot as usize] as usize;
                let root = uf_find(&mut s.lsd_parent, d);
                if !s.lsd_rem[root].is_empty() {
                    touches_invalid = true;
                    break;
                }
            }
            if !touches_invalid {
                continue;
            }

            s.lsd_consumed[column] = true;
            s.lsd_absorbed_valid.clear();

            let first_d = self.slot_check[slots[0] as usize] as usize;
            let mut root = uf_find(&mut s.lsd_parent, first_d);
            for &slot in &slots[1..] {
                let d = self.slot_check[slot as usize] as usize;
                let other = uf_find(&mut s.lsd_parent, d);
                if other == root {
                    continue;
                }
                let root_invalid = !s.lsd_rem[root].is_empty();
                let other_invalid = !s.lsd_rem[other].is_empty();
                if !root_invalid {
                    s.lsd_absorbed_valid.extend_from_slice(&s.lsd_checks[root]);
                }
                if !other_invalid {
                    s.lsd_absorbed_valid.extend_from_slice(&s.lsd_checks[other]);
                }

                let (dst, src) = if s.lsd_checks[root].len() >= s.lsd_checks[other].len() {
                    (root, other)
                } else {
                    (other, root)
                };
                s.lsd_parent[src] = dst as u32;
                s.lsd_has_defect[dst] |= s.lsd_has_defect[src];
                s.lsd_has_defect[src] = false;
                let mut moved_checks = std::mem::take(&mut s.lsd_checks[src]);
                s.lsd_checks[dst].append(&mut moved_checks);
                let moved_rem = std::mem::take(&mut s.lsd_rem[src]);
                xor_sorted_u32(&s.lsd_rem[dst], &moved_rem, &mut s.lsd_tmp);
                std::mem::swap(&mut s.lsd_rem[dst], &mut s.lsd_tmp);
                reduce_with_basis(&mut s.lsd_rem[dst], &s.lsd_basis, &mut s.lsd_tmp);
                let now_invalid = !s.lsd_rem[dst].is_empty();
                num_invalid = num_invalid - usize::from(root_invalid) - usize::from(other_invalid)
                    + usize::from(now_invalid);
                root = dst;
            }

            s.lsd_vec.clear();
            for &slot in slots {
                s.lsd_vec.push(self.slot_check[slot as usize]);
            }
            if !s.lsd_vec.is_sorted() {
                s.lsd_vec.sort_unstable();
            }
            reduce_with_basis(&mut s.lsd_vec, &s.lsd_basis, &mut s.lsd_tmp);
            if let Some(&pivot) = s.lsd_vec.first() {
                std::mem::swap(&mut s.lsd_basis[pivot as usize], &mut s.lsd_vec);
                let was_invalid = !s.lsd_rem[root].is_empty();
                if was_invalid {
                    reduce_with_basis(&mut s.lsd_rem[root], &s.lsd_basis, &mut s.lsd_tmp);
                    if s.lsd_rem[root].is_empty() {
                        num_invalid -= 1;
                    }
                }
            }

            if !s.lsd_rem[root].is_empty() {
                for idx in 0..s.lsd_absorbed_valid.len() {
                    let d = s.lsd_absorbed_valid[idx] as usize;
                    let c_begin = self.check_offsets[d] as usize;
                    let c_end = self.check_offsets[d + 1] as usize;
                    for &col in &self.slot_column[c_begin..c_end] {
                        let c = col as usize;
                        if !s.lsd_consumed[c] && !s.lsd_in_heap[c] {
                            s.lsd_in_heap[c] = true;
                            s.lsd_heap.push(Reverse((s.lsd_col_rank[c], col)));
                        }
                    }
                }
            }
        }

        for r in 0..rows {
            if s.lsd_parent[r] as usize != r || !s.lsd_has_defect[r] {
                continue;
            }
            s.row_stamp += 1;
            s.rows.clear();
            for &d in &s.lsd_checks[r] {
                s.row_mark[d as usize] = s.row_stamp;
                s.row_local[d as usize] = s.rows.len() as u32;
                s.rows.push(d);
            }

            s.lsd_col_stamp += 1;
            let mut count = 0usize;
            for idx in 0..s.rows.len() {
                let d = s.rows[idx] as usize;
                let begin = self.check_offsets[d] as usize;
                let end = self.check_offsets[d + 1] as usize;
                for &col in &self.slot_column[begin..end] {
                    let col_usize = col as usize;
                    if s.lsd_col_mark[col_usize] == s.lsd_col_stamp {
                        continue;
                    }
                    s.lsd_col_mark[col_usize] = s.lsd_col_stamp;
                    let interior = self.slots_of(col).iter().all(|&slot| {
                        s.row_mark[self.slot_check[slot as usize] as usize] == s.row_stamp
                    });
                    if interior {
                        s.order[count] = col;
                        count += 1;
                    }
                }
            }

            let posterior = &s.posterior;
            s.order[..count].sort_unstable_by(|&a, &b| {
                posterior[a as usize]
                    .total_cmp(&posterior[b as usize])
                    .then(a.cmp(&b))
            });
            let max_rank = count.min(s.rows.len());
            self.ordered_statistics(prior, s, count, max_rank)?;
        }
        Ok(())
    }
}

fn reduce_with_basis(vec: &mut Vec<u32>, basis: &[Vec<u32>], tmp: &mut Vec<u32>) {
    while let Some(&pivot) = vec.first() {
        let row = &basis[pivot as usize];
        if row.is_empty() {
            break;
        }
        xor_sorted_u32(vec, row, tmp);
        std::mem::swap(vec, tmp);
    }
}

/// XOR the image of unit row `row` under the row transform into `out`, which may
/// keep only the leading words.
#[inline(always)]
fn add_transformed_row(out: &mut [u64], transform: &[u64], stride: usize, rank: usize, row: usize) {
    if row < rank {
        xor_words(out, &transform[row * stride..][..stride]);
    } else if let Some(word) = out.get_mut(row / 64) {
        *word ^= 1 << (row % 64);
    }
}

/// First set row of `reduced` at or past `rank`, preferring rows outside `touched`
/// because they leave the stored transform columns unchanged.
#[inline(always)]
fn pick_pivot(reduced: &[u64], touched: &[u64], rank: usize) -> Option<usize> {
    let mut fallback = None;
    let mut live = !0u64 << (rank % 64);
    for w in rank / 64..reduced.len() {
        let word = reduced[w] & live;
        live = !0;
        let fresh = word & !touched[w];
        if fresh != 0 {
            return Some(w * 64 + fresh.trailing_zeros() as usize);
        }
        if fallback.is_none() && word != 0 {
            fallback = Some(w * 64 + word.trailing_zeros() as usize);
        }
    }
    fallback
}

#[inline(always)]
fn swap_bits(words: &mut [u64], a: usize, b: usize) {
    let differ = (words[a / 64] >> (a % 64) ^ words[b / 64] >> (b % 64)) & 1;
    words[a / 64] ^= differ << (a % 64);
    words[b / 64] ^= differ << (b % 64);
}

/// Free-column flips of the best OSD candidate.
#[derive(Debug, Clone, Copy)]
pub(super) enum Flips {
    None,
    One(usize),
    Two(usize, usize),
    Pattern(u32),
}
