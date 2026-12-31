//! Shot and count sampling from a terminal state or probability vector.
//!
//! Serves the terminal-measurement fast paths: outcomes are drawn directly
//! from the final distribution instead of re-running the circuit per shot.

use std::collections::HashMap;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::shots::{build_cdf, sample_from_cdf};
use super::thresholds::{MAX_DENSE_COUNT_BINS, SEARCHED_CDF_MAX_LEN};
#[cfg(feature = "parallel")]
use super::thresholds::{
    MIN_COUNT_WALK_WORKERS, MIN_PAR_COUNT_WALK, MIN_PAR_SHOT_WALK, MIN_SHOT_WALK_WORKERS,
};
use crate::backend::simd::pack_masked_bits;
use crate::error::Result;
use crate::limits::ResolvedLimits;

#[derive(Clone)]
struct CompactMeasurementMap {
    cbits: Vec<usize>,
    qubits: Vec<usize>,
    prefix_bits: Option<usize>,
    pext_mask: Option<u64>,
}

impl CompactMeasurementMap {
    fn new(meas_map: &[(usize, usize)], num_classical_bits: usize) -> Self {
        let mut final_qubit_for_cbit = vec![None; num_classical_bits];
        for &(qubit, cbit) in meas_map {
            final_qubit_for_cbit[cbit] = Some(qubit);
        }

        let mut cbits = Vec::with_capacity(meas_map.len());
        let mut qubits = Vec::with_capacity(meas_map.len());
        for (cbit, qubit) in final_qubit_for_cbit.into_iter().enumerate() {
            if let Some(qubit) = qubit {
                cbits.push(cbit);
                qubits.push(qubit);
            }
        }

        let prefix_bits = qubits
            .iter()
            .enumerate()
            .all(|(bit, &qubit)| bit == qubit)
            .then_some(qubits.len());

        let pext_mask = if qubits.len() <= u64::BITS as usize
            && qubits.iter().all(|&qubit| qubit < u64::BITS as usize)
            && qubits.windows(2).all(|w| w[0] < w[1])
        {
            let mut mask = 0u64;
            for &qubit in &qubits {
                mask |= 1u64 << qubit;
            }
            Some(mask)
        } else {
            None
        };

        Self {
            cbits,
            qubits,
            prefix_bits,
            pext_mask,
        }
    }

    #[inline]
    fn num_bits(&self) -> usize {
        self.cbits.len()
    }

    #[inline]
    fn compact_key(&self, state_idx: usize) -> usize {
        debug_assert!(self.num_bits() < usize::BITS as usize);
        if let Some(bits) = self.prefix_bits {
            return state_idx & ((1usize << bits) - 1);
        }
        if let Some(mask) = self.pext_mask {
            return pack_masked_bits(state_idx, mask);
        }

        let mut key = 0usize;
        for (bit, &qubit) in self.qubits.iter().enumerate() {
            key |= ((state_idx >> qubit) & 1) << bit;
        }
        key
    }

    /// Whether the map reads every qubit from its lowest one up to `num_qubits`, each into
    /// one classical bit. The states of one key are then neighbours in the vector.
    #[cfg(feature = "parallel")]
    fn reads_whole_top(&self, num_qubits: usize) -> bool {
        let seen = self.qubits.iter().fold(0usize, |seen, &q| seen | 1 << q);
        let width = seen.count_ones() as usize;
        width == self.num_bits() && seen.trailing_zeros() as usize + width == num_qubits
    }

    /// State index holding `key` at the measured qubits and zero at the others.
    #[cfg(feature = "parallel")]
    fn state_index_of(&self, key: usize) -> usize {
        self.qubits
            .iter()
            .enumerate()
            .fold(0, |idx, (bit, &qubit)| idx | (((key >> bit) & 1) << qubit))
    }

    #[inline]
    fn direct_state_key(&self, state_len: usize) -> bool {
        self.prefix_bits == Some(self.num_bits()) && (1usize << self.num_bits()) == state_len
    }

    #[inline(always)]
    fn fill_shot_from_state_index(&self, state_idx: usize, shot: &mut [bool]) {
        for (&qubit, &cbit) in self.qubits.iter().zip(self.cbits.iter()) {
            shot[cbit] = (state_idx >> qubit) & 1 == 1;
        }
    }

    #[inline(always)]
    fn packed_key_from_compact(&self, key: usize, m_words: usize) -> Vec<u64> {
        let mut packed = vec![0u64; m_words];
        for (bit, &cbit) in self.cbits.iter().enumerate() {
            if (key >> bit) & 1 == 1 {
                packed[cbit / 64] |= 1u64 << (cbit % 64);
            }
        }
        packed
    }

    #[inline(always)]
    fn packed_key_from_state_index(&self, state_idx: usize, m_words: usize) -> Vec<u64> {
        let mut packed = vec![0u64; m_words];
        for (&qubit, &cbit) in self.qubits.iter().zip(self.cbits.iter()) {
            if (state_idx >> qubit) & 1 == 1 {
                packed[cbit / 64] |= 1u64 << (cbit % 64);
            }
        }
        packed
    }
}

/// Entries per task of a walk over the terminal state.
#[cfg(feature = "parallel")]
const WALK_CHUNK: usize = crate::backend::MIN_PAR_ELEMS;

#[cfg(feature = "parallel")]
fn walk_splits(len: usize, min_len: usize, min_workers: usize) -> bool {
    len >= min_len
        && !crate::backend::serial_kernels()
        && rayon::current_num_threads() >= min_workers
}

fn build_outcome_distribution<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    map: &CompactMeasurementMap,
) -> Vec<f64> {
    let outcomes = 1usize << map.num_bits();

    #[cfg(feature = "parallel")]
    {
        if items.len() >= crate::backend::MIN_PAR_ELEMS && outcomes <= (1usize << 16) {
            return items
                .par_chunks(crate::backend::MIN_PAR_ELEMS)
                .enumerate()
                .map(|(chunk_idx, chunk)| {
                    let mut local = vec![0.0f64; outcomes];
                    let base = chunk_idx * crate::backend::MIN_PAR_ELEMS;
                    for (offset, item) in chunk.iter().enumerate() {
                        let key = map.compact_key(base + offset);
                        local[key] += weight(item);
                    }
                    local
                })
                .reduce(
                    || vec![0.0f64; outcomes],
                    |mut a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                        a
                    },
                );
        }

        if map.reads_whole_top(items.len().ilog2() as usize)
            && walk_splits(items.len(), MIN_PAR_COUNT_WALK, MIN_COUNT_WALK_WORKERS)
        {
            return gather_outcomes(items, weight, map);
        }
    }

    let mut probs = vec![0.0f64; outcomes];
    for (idx, item) in items.iter().enumerate() {
        probs[map.compact_key(idx)] += weight(item);
    }
    probs
}

/// Outcome weights read per key rather than scattered per state, so tasks write apart.
///
/// Each key adds its states in ascending index order, the order of the serial scatter,
/// and so holds the same bits. Only for a map that [`reads_whole_top`]: with a high qubit
/// unmeasured, each key would jump across the vector where the scatter reads in order.
///
/// [`reads_whole_top`]: CompactMeasurementMap::reads_whole_top
#[cfg(feature = "parallel")]
fn gather_outcomes<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    map: &CompactMeasurementMap,
) -> Vec<f64> {
    let states_per_key = items.len() >> map.num_bits();
    let low: Vec<usize> = (0..WALK_CHUNK).map(|key| map.state_index_of(key)).collect();

    let mut probs = vec![0.0f64; 1 << map.num_bits()];
    probs
        .par_chunks_mut(WALK_CHUNK)
        .enumerate()
        .for_each(|(chunk, probs)| {
            let high = map.state_index_of(chunk * WALK_CHUNK);
            for (p, &low) in probs.iter_mut().zip(&low) {
                for item in &items[high | low..][..states_per_key] {
                    *p += weight(item);
                }
            }
        });
    probs
}

fn packed_counts_from_dense(
    compact_counts: Vec<u64>,
    map: &CompactMeasurementMap,
    m_words: usize,
) -> HashMap<Vec<u64>, u64> {
    let nonzero = compact_counts.iter().filter(|&&count| count != 0).count();
    let mut counts = HashMap::with_capacity(nonzero);
    for (key, count) in compact_counts.into_iter().enumerate() {
        if count != 0 {
            counts.insert(map.packed_key_from_compact(key, m_words), count);
        }
    }
    counts
}

fn packed_counts_from_sparse(
    compact_counts: HashMap<usize, u64>,
    map: &CompactMeasurementMap,
    m_words: usize,
) -> HashMap<Vec<u64>, u64> {
    let mut counts = HashMap::with_capacity(compact_counts.len());
    for (key, count) in compact_counts {
        counts.insert(map.packed_key_from_compact(key, m_words), count);
    }
    counts
}

fn sample_counts_from_outcome_distribution<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    map: &CompactMeasurementMap,
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> HashMap<Vec<u64>, u64> {
    let m_words = num_classical_bits.div_ceil(64).max(1);
    let dense = || -> Vec<f64> { items.iter().map(&weight).collect() };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    if items.len() > SEARCHED_CDF_MAX_LEN || items.len() >= num_shots {
        let mut uniforms: Vec<f64> = (0..num_shots).map(|_| rng.random()).collect();
        uniforms.sort_unstable_by(f64::total_cmp);
        let Some(hits) = merged_cdf_hits(items, &weight, &uniforms) else {
            return searched_cdf_counts(&dense(), uniforms.into_iter(), map, m_words);
        };
        return hits
            .into_iter()
            .map(|(key, count)| (map.packed_key_from_compact(key, m_words), count))
            .collect();
    }
    searched_cdf_counts(&dense(), (0..num_shots).map(|_| rng.random()), map, m_words)
}

fn searched_cdf_counts(
    probs: &[f64],
    uniforms: impl Iterator<Item = f64>,
    map: &CompactMeasurementMap,
    m_words: usize,
) -> HashMap<Vec<u64>, u64> {
    let cdf = build_cdf(probs);

    if probs.len() <= MAX_DENSE_COUNT_BINS {
        let mut compact_counts = vec![0u64; probs.len()];
        for r in uniforms {
            compact_counts[sample_from_cdf(&cdf, r)] += 1;
        }
        return packed_counts_from_dense(compact_counts, map, m_words);
    }

    let mut compact_counts = HashMap::with_capacity(uniforms.size_hint().0.min(probs.len()));
    for r in uniforms {
        *compact_counts.entry(sample_from_cdf(&cdf, r)).or_insert(0) += 1;
    }
    packed_counts_from_sparse(compact_counts, map, m_words)
}

/// The serial running total of `weight` at each [`WALK_CHUNK`] boundary, bit for bit,
/// from 0 to the end of `items`. `None` on a negative or NaN weight, or when too many chunks
/// need the serial sum.
///
/// Totals inside one binade share an ulp, so moving a total by an even number of ulps
/// moves every later rounded total by the same amount, ties to even included. Each chunk
/// is summed from the bottom of the binade that an approximate pass puts it in, once per
/// parity, and the exact total picks which gain to add. A chunk that crosses a binade is
/// summed from its exact total. An even spread crosses once per doubling, weights that keep
/// doubling in every chunk, so a quarter of the chunks is the limit. The approximate pass
/// puts a crossing at most one chunk away from its place, unless the total is held at a
/// power of two; twice the crossings bounds that case.
#[cfg(feature = "parallel")]
fn running_totals<T: Sync>(items: &[T], weight: impl Fn(&T) -> f64 + Sync) -> Option<Vec<f64>> {
    let binade = |x: f64| f64::from_bits(x.to_bits() & f64::INFINITY.to_bits());

    let sums: Vec<f64> = items
        .par_chunks(WALK_CHUNK)
        .map(|chunk| {
            let mut sum = 0.0;
            let mut valid = true;
            for item in chunk {
                let w = weight(item);
                valid &= w >= 0.0;
                sum += w;
            }
            valid.then_some(sum)
        })
        .collect::<Option<_>>()?;

    let mut approx = 0.0;
    let mut crossings = 0usize;
    let floors: Vec<f64> = sums
        .iter()
        .map(|sum| {
            let floor = binade(approx);
            approx += sum;
            crossings += usize::from(binade(approx) != floor);
            floor
        })
        .collect();
    if 4 * crossings > sums.len() {
        return None;
    }

    let gains: Vec<Option<[f64; 2]>> = items
        .par_chunks(WALK_CHUNK)
        .zip(&floors)
        .map(|(chunk, &floor)| {
            if !floor.is_normal() {
                return None;
            }
            let odd = f64::from_bits(floor.to_bits() + 1);
            let mut ends = [floor, odd];
            for item in chunk {
                let w = weight(item);
                ends[0] += w;
                ends[1] += w;
            }
            (ends[1] < 2.0 * floor).then(|| [ends[0] - floor, ends[1] - odd])
        })
        .collect();

    let mut totals = Vec::with_capacity(sums.len() + 1);
    let mut total = 0.0f64;
    let mut serial_chunks = 0usize;
    totals.push(total);
    for (c, chunk) in items.chunks(WALK_CHUNK).enumerate() {
        if sums[c] != 0.0 {
            let shifted = gains[c]
                .filter(|_| binade(total) == floors[c])
                .map(|gain| total + gain[(total.to_bits() & 1) as usize])
                .filter(|&end| end < 2.0 * floors[c]);
            total = match shifted {
                Some(end) => end,
                None => {
                    serial_chunks += 1;
                    if serial_chunks > 2 * crossings {
                        return None;
                    }
                    chunk.iter().fold(total, |acc, item| acc + weight(item))
                }
            };
        }
        totals.push(total);
    }
    Some(totals)
}

/// Results of `walk` over the chunks of `items` that hold any of the ascending `draws`, in
/// order. `walk` takes the index of the chunk's first entry, the chunk, its exact starting
/// total and its draws; `passed` tells whether a total is past a draw. `None` where
/// [`running_totals`] declines.
#[cfg(feature = "parallel")]
fn split_walk<T: Sync, D: Sync, R: Send>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    draws: &[D],
    passed: impl Fn(&D, f64) -> bool,
    walk: impl Fn(usize, &[T], f64, &[D]) -> R + Sync,
) -> Option<Vec<R>> {
    let totals = running_totals(items, weight)?;
    let mut cuts: Vec<usize> = totals
        .iter()
        .map(|&total| draws.partition_point(|draw| passed(draw, total)))
        .collect();
    cuts[0] = 0;
    cuts[totals.len() - 1] = draws.len();

    let walked = items
        .par_chunks(WALK_CHUNK)
        .enumerate()
        .filter(|&(c, _)| cuts[c] != cuts[c + 1])
        .map(|(c, chunk)| {
            let draws = &draws[cuts[c]..cuts[c + 1]];
            walk(c * WALK_CHUNK, chunk, totals[c], draws)
        })
        .collect();
    Some(walked)
}

/// [`merged_cdf_hits`] on [`split_walk`].
#[cfg(feature = "parallel")]
fn split_cdf_hits<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    sorted: &[f64],
) -> Option<Vec<(usize, u64)>> {
    let last = items.len() - 1;
    let passed = |&u: &f64, total: f64| u < total;
    let parts = split_walk(
        items,
        &weight,
        sorted,
        passed,
        |base, chunk, acc, sorted| {
            let mut hits = Vec::new();
            merge_cdf_range(chunk, &weight, base, last, acc, sorted, &mut hits);
            hits
        },
    )?;

    let mut hits: Vec<(usize, u64)> = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for (index, count) in parts.into_iter().flatten() {
        match hits.last_mut() {
            Some(last) if last.0 == index => last.1 += count,
            _ => hits.push((index, count)),
        }
    }
    Some(hits)
}

/// Each nonzero outcome index of `items` with its hit count when the ascending
/// `sorted` uniforms walk one cumulative pass, `None` on a negative or NaN weight.
///
/// Every uniform lands where [`sample_from_cdf`] on [`build_cdf`] puts it: the
/// first index whose cumulative weight exceeds it, or, when it equals a run of
/// cumulative weights, the last index of that run. A negative weight breaks the
/// monotone order the equivalence rests on.
fn merged_cdf_hits<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    sorted: &[f64],
) -> Option<Vec<(usize, u64)>> {
    let last = items.len().checked_sub(1)?;
    #[cfg(feature = "parallel")]
    if walk_splits(items.len(), MIN_PAR_COUNT_WALK, MIN_COUNT_WALK_WORKERS)
        && let Some(hits) = split_cdf_hits(items, &weight, sorted)
    {
        return Some(hits);
    }
    let mut hits = Vec::new();
    merge_cdf_range(items, &weight, 0, last, 0.0, sorted, &mut hits).then_some(hits)
}

/// [`merged_cdf_hits`] over the entries from `base`, whose running total starts at `acc`.
/// Returns false on a negative or NaN weight.
fn merge_cdf_range<T>(
    items: &[T],
    weight: impl Fn(&T) -> f64,
    base: usize,
    last: usize,
    mut acc: f64,
    sorted: &[f64],
    hits: &mut Vec<(usize, u64)>,
) -> bool {
    let mut held = 0u64;
    let mut prev = if base == 0 { f64::NEG_INFINITY } else { acc };
    let mut next = 0usize;
    for (i, item) in (base..).zip(items) {
        let p = weight(item);
        if p.is_nan() || p < 0.0 {
            return false;
        }
        acc += p;
        let cumulative = if i == last { 1.0 } else { acc };
        let start = next;
        while next < sorted.len() && sorted[next] < cumulative {
            next += 1;
        }
        let tied = sorted[start..next]
            .iter()
            .take_while(|&&r| r == prev)
            .count();
        held += tied as u64;
        if held != 0 {
            hits.push((i - 1, held));
        }
        held = (next - start - tied) as u64;
        prev = cumulative;
    }
    held += (sorted.len() - next) as u64;
    if held != 0 {
        hits.push((base + items.len() - 1, held));
    }
    true
}

fn sorted_thresholds(num_shots: usize, seed: u64) -> Vec<(f64, usize)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut thresholds: Vec<_> = (0..num_shots)
        .map(|shot| (rng.random::<f64>(), shot))
        .collect();
    thresholds.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    thresholds
}

/// Call `hit` with `(state, shot)` for each ascending threshold: the entry whose running total
/// reaches it, counted from `base` and `cumulative`, or the last entry past the final total.
fn walk_thresholds<T>(
    items: &[T],
    weight: impl Fn(&T) -> f64,
    base: usize,
    mut cumulative: f64,
    thresholds: &[(f64, usize)],
    mut hit: impl FnMut((usize, usize)),
) {
    let mut rest = thresholds.iter().copied();
    let Some((mut due, mut shot)) = rest.next() else {
        return;
    };
    for (state_idx, item) in (base..).zip(items) {
        cumulative += weight(item);
        while due <= cumulative {
            hit((state_idx, shot));
            let Some(next) = rest.next() else {
                return;
            };
            (due, shot) = next;
        }
    }

    let fallback_idx = (base + items.len()).saturating_sub(1);
    hit((fallback_idx, shot));
    rest.for_each(|(_, shot)| hit((fallback_idx, shot)));
}

/// The `(state, shot)` pairs of [`walk_thresholds`] over all of `items`, on [`split_walk`].
#[cfg(feature = "parallel")]
fn split_threshold_hits<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Copy + Sync,
    thresholds: &[(f64, usize)],
) -> Option<Vec<Vec<(usize, usize)>>> {
    let passed = |&(r, _): &(f64, usize), total: f64| r <= total;
    split_walk(
        items,
        weight,
        thresholds,
        passed,
        |base, chunk, total, thresholds| {
            let mut hits = Vec::with_capacity(thresholds.len());
            walk_thresholds(chunk, weight, base, total, thresholds, |hit| hits.push(hit));
            hits
        },
    )
}

fn streaming_shots<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Copy + Sync,
    map: &CompactMeasurementMap,
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    let thresholds = sorted_thresholds(num_shots, seed);
    let mut shots = vec![vec![false; num_classical_bits]; num_shots];
    let fill = |(state_idx, shot): (usize, usize)| {
        map.fill_shot_from_state_index(state_idx, &mut shots[shot]);
    };
    #[cfg(feature = "parallel")]
    if walk_splits(items.len(), MIN_PAR_SHOT_WALK, MIN_SHOT_WALK_WORKERS)
        && let Some(hits) = split_threshold_hits(items, weight, &thresholds)
    {
        hits.into_iter().flatten().for_each(fill);
        return shots;
    }
    walk_thresholds(items, weight, 0, 0.0, &thresholds, fill);
    shots
}

fn streaming_counts<T>(
    items: &[T],
    weight: impl Fn(&T) -> f64,
    map: &CompactMeasurementMap,
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> HashMap<Vec<u64>, u64> {
    let thresholds = sorted_thresholds(num_shots, seed);
    let m_words = num_classical_bits.div_ceil(64).max(1);
    let mut counts = HashMap::with_capacity(num_shots.min(items.len()));
    let mut cumulative = 0.0f64;
    let mut next = 0usize;

    for (state_idx, item) in items.iter().enumerate() {
        cumulative += weight(item);
        let start = next;
        while next < thresholds.len() && thresholds[next].0 <= cumulative {
            next += 1;
        }
        let hits = next - start;
        if hits != 0 {
            let packed = map.packed_key_from_state_index(state_idx, m_words);
            *counts.entry(packed).or_insert(0) += hits as u64;
        }
    }

    let fallback_idx = items.len().saturating_sub(1);
    let fallback_hits = thresholds.len() - next;
    if fallback_hits != 0 {
        let packed = map.packed_key_from_state_index(fallback_idx, m_words);
        *counts.entry(packed).or_insert(0) += fallback_hits as u64;
    }

    counts
}

fn sample_counts_from_weights<T: Sync>(
    items: &[T],
    weight: impl Fn(&T) -> f64 + Sync,
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    max_dense_bits: usize,
) -> HashMap<Vec<u64>, u64> {
    if num_shots == 0 {
        return HashMap::new();
    }

    let map = CompactMeasurementMap::new(meas_map, num_classical_bits);
    if map.num_bits() == 0 {
        let m_words = num_classical_bits.div_ceil(64).max(1);
        return HashMap::from([(vec![0u64; m_words], num_shots as u64)]);
    }

    if map.num_bits() > max_dense_bits {
        return streaming_counts(items, weight, &map, num_classical_bits, num_shots, seed);
    }
    if map.direct_state_key(items.len()) {
        return sample_counts_from_outcome_distribution(
            items,
            weight,
            &map,
            num_classical_bits,
            num_shots,
            seed,
        );
    }
    let outcome = build_outcome_distribution(items, weight, &map);
    sample_counts_from_outcome_distribution(
        &outcome,
        |&p| p,
        &map,
        num_classical_bits,
        num_shots,
        seed,
    )
}

pub(super) fn sample_shots_from_probs(
    probs: &[f64],
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    if meas_map.is_empty() {
        return vec![vec![false; num_classical_bits]; num_shots];
    }

    let map = CompactMeasurementMap::new(meas_map, num_classical_bits);
    if map.num_bits() == 0 {
        return vec![vec![false; num_classical_bits]; num_shots];
    }

    streaming_shots(probs, |&p| p, &map, num_classical_bits, num_shots, seed)
}

pub(super) fn sample_counts_from_probs(
    probs: &[f64],
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> HashMap<Vec<u64>, u64> {
    sample_counts_from_weights(
        probs,
        |&p| p,
        meas_map,
        num_classical_bits,
        num_shots,
        seed,
        limits.dense_outcome_bits,
    )
}

/// Counts from a walk that maps the ascending uniforms to one state index each, as
/// the device sampler does. `None` when `walk` declines; the caller then samples the
/// probability vector.
pub(super) fn sample_counts_from_walk(
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    walk: impl FnOnce(&[f64]) -> Result<Option<Vec<u32>>>,
) -> Result<Option<HashMap<Vec<u64>, u64>>> {
    if num_shots == 0 {
        return Ok(Some(HashMap::new()));
    }
    let m_words = num_classical_bits.div_ceil(64).max(1);
    let map = (!meas_map.is_empty())
        .then(|| CompactMeasurementMap::new(meas_map, num_classical_bits))
        .filter(|map| map.num_bits() != 0);
    let Some(map) = map else {
        return Ok(Some(HashMap::from([(
            vec![0u64; m_words],
            num_shots as u64,
        )])));
    };

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut uniforms: Vec<f64> = (0..num_shots).map(|_| rng.random()).collect();
    uniforms.sort_unstable_by(f64::total_cmp);
    let Some(indices) = walk(&uniforms)? else {
        return Ok(None);
    };
    let in_place_mask = (map.qubits.iter().zip(&map.cbits).all(|(&q, &c)| q == c)
        && map.cbits.iter().all(|&c| c < u64::BITS as usize))
    .then(|| map.qubits.iter().fold(0u64, |m, &q| m | (1u64 << q)));
    let run_count = indices.chunk_by(|a, b| a == b).count();
    let cap = run_count.min(1usize << map.num_bits().min(30));
    let mut counts = HashMap::with_capacity(cap);
    if let Some(mask) = in_place_mask {
        if m_words == 1 {
            for run in indices.chunk_by(|a, b| a == b) {
                *counts.entry(vec![(run[0] as u64) & mask]).or_insert(0) += run.len() as u64;
            }
        } else {
            for run in indices.chunk_by(|a, b| a == b) {
                let mut packed = vec![0u64; m_words];
                packed[0] = (run[0] as u64) & mask;
                *counts.entry(packed).or_insert(0) += run.len() as u64;
            }
        }
    } else {
        for run in indices.chunk_by(|a, b| a == b) {
            let packed = map.packed_key_from_state_index(run[0] as usize, m_words);
            *counts.entry(packed).or_insert(0) += run.len() as u64;
        }
    }
    Ok(Some(counts))
}

/// Shot rows from a walk that maps the ascending thresholds to one state index each;
/// see [`sample_counts_from_walk`].
pub(super) fn sample_shots_from_walk(
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    walk: impl FnOnce(&[f64]) -> Result<Option<Vec<u32>>>,
) -> Result<Option<Vec<Vec<bool>>>> {
    let mut shots = vec![vec![false; num_classical_bits]; num_shots];
    if meas_map.is_empty() || num_shots == 0 {
        return Ok(Some(shots));
    }
    let map = CompactMeasurementMap::new(meas_map, num_classical_bits);
    if map.num_bits() == 0 {
        return Ok(Some(shots));
    }

    let thresholds = sorted_thresholds(num_shots, seed);
    let sorted: Vec<f64> = thresholds.iter().map(|&(u, _)| u).collect();
    let Some(indices) = walk(&sorted)? else {
        return Ok(None);
    };
    for (&(_, shot), &state_idx) in thresholds.iter().zip(&indices) {
        map.fill_shot_from_state_index(state_idx as usize, &mut shots[shot]);
    }
    Ok(Some(shots))
}

pub(super) fn sample_shots_from_state(
    state: &[Complex64],
    norm_sq: f64,
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    if meas_map.is_empty() {
        return vec![vec![false; num_classical_bits]; num_shots];
    }

    let map = CompactMeasurementMap::new(meas_map, num_classical_bits);
    if map.num_bits() == 0 {
        return vec![vec![false; num_classical_bits]; num_shots];
    }

    streaming_shots(
        state,
        move |amp| amp.norm_sqr() * norm_sq,
        &map,
        num_classical_bits,
        num_shots,
        seed,
    )
}

pub(super) fn sample_shots_from_real_state(
    amps: &[f64],
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    if meas_map.is_empty() {
        return vec![vec![false; num_classical_bits]; num_shots];
    }

    let map = CompactMeasurementMap::new(meas_map, num_classical_bits);
    if map.num_bits() == 0 {
        return vec![vec![false; num_classical_bits]; num_shots];
    }

    streaming_shots(amps, |&a| a * a, &map, num_classical_bits, num_shots, seed)
}

pub(super) fn sample_counts_from_real_state(
    amps: &[f64],
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> HashMap<Vec<u64>, u64> {
    sample_counts_from_weights(
        amps,
        |&a| a * a,
        meas_map,
        num_classical_bits,
        num_shots,
        seed,
        limits.dense_outcome_bits,
    )
}

pub(super) fn sample_counts_from_state(
    state: &[Complex64],
    norm_sq: f64,
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> HashMap<Vec<u64>, u64> {
    sample_counts_from_weights(
        state,
        |amp| amp.norm_sqr() * norm_sq,
        meas_map,
        num_classical_bits,
        num_shots,
        seed,
        limits.dense_outcome_bits,
    )
}

#[cfg(test)]
#[path = "terminal_sampling_tests.rs"]
mod tests;
