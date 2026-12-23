//! Bit-sliced rays: one word holds one wire of 64 rays, so a reversible gate costs a few
//! word operations for every 64 rays.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::lower::{Dense, Read, is_zero};
use super::plan::{LIFT, OCTANTS, Program, SplitStep, Step, Weights};
use crate::backend::word_ops::xor_words;
use crate::engines::compiled::transpose_64x64_dispatch;

/// Bit rows one weight table indexes, so a flush reads a byte per ray.
const TABLE_ROWS: usize = 8;
const VACANT: u32 = u32::MAX;
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// One bit per lane.
type Row = Vec<u64>;

/// A bit read from several wires, with the wires every ray agrees on folded away.
enum Reading {
    Fixed(bool),
    /// The bit read from the listed wires, inverted when the flag is set.
    Varying(SmallVec<[usize; 4]>, bool),
}

/// Live rays of one bitstring, and scratch reused between bitstrings.
///
/// A lane is a ray slot; `alive` marks the slots in use. Below 64 lanes the count is a
/// power of two, above it a multiple of 64, so doubling is a shift or an append. A wire
/// every ray agrees on lives in `fixed` and has no row.
///
/// The weight of a lane is the product of `LIFT^lifts`, `scalar`, its octant phase in `octants` (a
/// three-bit counter, one row per bit), `local[q][bit]` over its wires, the `table` entry
/// its `pending` rows select, and its entry of `weights`.
#[derive(Default)]
pub(super) struct Rays {
    lanes: usize,
    fixed: Vec<Option<bool>>,
    rows: Vec<Row>,
    alive: Row,
    scalar: Complex64,
    lifts: i32,
    octants: [Row; 3],
    local: Vec<[Complex64; 2]>,
    pending: Vec<Row>,
    table: Vec<Complex64>,
    /// Empty until the first flush, which reads as one on every lane.
    weights: Vec<Complex64>,
    upper: Row,
    mask: Row,
    spare: Vec<Row>,
    keys: Vec<u64>,
    kept: Vec<Complex64>,
    slots: Vec<u32>,
}

fn double(row: &mut Row, lanes: usize) {
    if lanes < 64 {
        let low = row[0] & ((1 << lanes) - 1);
        row[0] = low | low << lanes;
    } else {
        row.extend_from_within(..);
    }
}

fn fill(row: &mut Row, words: usize, bit: bool) {
    row.clear();
    row.resize(words, if bit { !0 } else { 0 });
}

fn and_words(dst: &mut [u64], src: &[u64]) {
    dst.iter_mut().zip(src).for_each(|(d, s)| *d &= s);
}

/// Transpose the 8x8 bit matrix whose rows are the bytes of `x`.
#[inline(always)]
fn transpose_8x8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^ t ^ (t << 28)
}

impl Rays {
    /// `<bits|U|0^n>` for the circuit `program` was compiled from.
    pub(super) fn trace(&mut self, program: &Program, bits: &[bool]) -> Complex64 {
        self.start(bits);
        for step in &program.steps {
            match step {
                Step::Flip { target, controls } => self.flip(*target, controls),
                Step::Octant { wires, read, power } => self.octant(wires, *read, *power),
                Step::Phase {
                    wires,
                    read,
                    factors,
                } => self.phase(wires, *read, *factors),
                Step::Split(split) => self.split(split),
                Step::Dense { dense, merge } => self.dense(dense, *merge),
                Step::Retire(q) => self.retire(*q),
                Step::Pin {
                    qubit,
                    bit,
                    compact,
                } => self.pin(*qubit, *bit, *compact),
            }
            if self.lanes == 0 {
                return Complex64::default();
            }
        }
        debug_assert!(self.live() <= 1 << program.log2_lanes.min(63));
        program.scalar.times(self.total(), self.lifts)
    }

    fn words(&self) -> usize {
        self.alive.len()
    }

    fn start(&mut self, bits: &[bool]) {
        self.lanes = 1;
        self.fixed.clear();
        self.fixed.extend(bits.iter().map(|&b| Some(b)));
        self.rows.resize_with(bits.len(), Row::new);
        self.local.clear();
        self.local.resize(bits.len(), [ONE; 2]);
        self.alive.clear();
        self.alive.push(1);
        self.scalar = ONE;
        self.lifts = 0;
        for row in &mut self.octants {
            fill(row, 1, false);
        }
        self.spare.append(&mut self.pending);
        self.table.clear();
        self.table.push(ONE);
        self.weights.clear();
    }

    /// Give `q` a row of its own, ahead of a change that sets rays apart on it.
    fn vary(&mut self, q: usize) {
        if let Some(bit) = self.fixed[q].take() {
            let words = self.words();
            fill(&mut self.rows[q], words, bit);
        } else {
            self.settle(q);
        }
    }

    /// Move the local phase of `q` to the rays before its bit changes.
    fn settle(&mut self, q: usize) {
        let factors = std::mem::replace(&mut self.local[q], [ONE; 2]);
        if factors != [ONE; 2] {
            let mut row = self.reserve_pending(1);
            row.extend_from_slice(&self.rows[q]);
            self.pending.push(row);
            self.extend_table(&factors);
        }
    }

    fn read(&self, wires: &[usize], read: Read) -> Reading {
        let mut varying = SmallVec::new();
        let mut parity = false;
        for &q in wires {
            match (self.fixed[q], read) {
                (None, _) => varying.push(q),
                (Some(false), Read::And) => return Reading::Fixed(false),
                (Some(true), Read::And) => {}
                (Some(bit), Read::Parity) => parity ^= bit,
            }
        }
        if varying.is_empty() {
            return Reading::Fixed(parity || read == Read::And);
        }
        Reading::Varying(varying, parity)
    }

    fn read_rows(&self, out: &mut Row, wires: &[usize], read: Read) {
        out.clear();
        out.extend_from_slice(&self.rows[wires[0]]);
        for &q in &wires[1..] {
            match read {
                Read::And => and_words(out, &self.rows[q]),
                Read::Parity => xor_words(out, &self.rows[q]),
            }
        }
    }

    fn flip(&mut self, target: usize, controls: &[usize]) {
        let controls = match self.read(controls, Read::And) {
            Reading::Fixed(false) => return,
            Reading::Fixed(true) => {
                self.local[target].swap(0, 1);
                match &mut self.fixed[target] {
                    Some(bit) => *bit = !*bit,
                    None => self.rows[target].iter_mut().for_each(|w| *w = !*w),
                }
                return;
            }
            Reading::Varying(controls, _) => controls,
        };
        self.vary(target);
        let mut row = std::mem::take(&mut self.rows[target]);
        match controls[..] {
            [c] => xor_words(&mut row, &self.rows[c]),
            [c0, c1] => {
                let controls = self.rows[c0].iter().zip(&self.rows[c1]);
                for (w, (a, b)) in row.iter_mut().zip(controls) {
                    *w ^= a & b;
                }
            }
            _ => {
                let mut mask = std::mem::take(&mut self.mask);
                self.read_rows(&mut mask, &controls, Read::And);
                xor_words(&mut row, &mask);
                self.mask = mask;
            }
        }
        self.rows[target] = row;
    }

    fn octant(&mut self, wires: &[usize], read: Read, power: u8) {
        match self.read(wires, read) {
            Reading::Fixed(bit) => {
                if bit {
                    self.scalar *= OCTANTS[power as usize];
                }
            }
            Reading::Varying(wires, inverted) => {
                let mut mask = std::mem::take(&mut self.mask);
                self.read_rows(&mut mask, &wires, read);
                if inverted {
                    self.scalar *= OCTANTS[power as usize];
                }
                self.add_octant(&mask, if inverted { 8 - power } else { power });
                self.mask = mask;
            }
        }
    }

    /// Advance the octant counter by `power` on the lanes of `row`.
    fn add_octant(&mut self, row: &[u64], power: u8) {
        let [ones, twos, fours] = &mut self.octants;
        if power == 4 {
            xor_words(fours, row);
            return;
        }
        let spread = |bit: u8| if power >> bit & 1 == 1 { !0u64 } else { 0 };
        let (p0, p1, p2) = (spread(0), spread(1), spread(2));
        let counter = ones.iter_mut().zip(twos.iter_mut()).zip(fours.iter_mut());
        for (((a, b), c), &m) in counter.zip(row) {
            let carry = *a & m & p0;
            *a ^= m & p0;
            let addend = m & p1;
            let next = (*b & addend) | (carry & (*b ^ addend));
            *b ^= addend ^ carry;
            *c ^= (m & p2) ^ next;
        }
    }

    fn phase(&mut self, wires: &[usize], read: Read, mut factors: [Complex64; 2]) {
        match self.read(wires, read) {
            Reading::Fixed(bit) => self.scalar *= factors[bit as usize],
            Reading::Varying(wires, inverted) => {
                if inverted {
                    factors.swap(0, 1);
                }
                if let [q] = wires[..] {
                    self.local[q][0] *= factors[0];
                    self.local[q][1] *= factors[1];
                    return;
                }
                let mut row = self.reserve_pending(1);
                self.read_rows(&mut row, &wires, read);
                self.pending.push(row);
                self.extend_table(&factors);
            }
        }
    }

    /// Make room for `count` pending rows and hand out an empty one.
    fn reserve_pending(&mut self, count: usize) -> Row {
        if self.pending.len() + count > TABLE_ROWS {
            self.flush();
        }
        self.spare_row()
    }

    fn spare_row(&mut self) -> Row {
        let mut row = self.spare.pop().unwrap_or_default();
        row.clear();
        row
    }

    /// Fold `factors`, indexed by the most recent pending rows, into the table.
    fn extend_table(&mut self, factors: &[Complex64]) {
        let base = self.table.len();
        for &factor in &factors[1..] {
            for i in 0..base {
                self.table.push(self.table[i] * factor);
            }
        }
        if factors[0] != ONE {
            self.table[..base].iter_mut().for_each(|t| *t *= factors[0]);
        }
    }

    /// Apply the pending table to every lane.
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        if self.weights.is_empty() {
            self.weights.resize(self.lanes, ONE);
        }
        let mut table = [Complex64::default(); 1 << TABLE_ROWS];
        table[..self.table.len()].copy_from_slice(&self.table);
        for (w, lanes) in self.weights.chunks_mut(64).enumerate() {
            let mut rows = [0u64; TABLE_ROWS];
            for (slot, row) in rows.iter_mut().zip(&self.pending) {
                *slot = row[w];
            }
            for (byte, lanes) in lanes.chunks_mut(8).enumerate() {
                let gathered = rows.iter().enumerate().fold(0, |acc, (i, row)| {
                    acc | (row >> (8 * byte) & 0xff) << (8 * i)
                });
                let indices = transpose_8x8(gathered).to_le_bytes();
                for (weight, index) in lanes.iter_mut().zip(indices) {
                    *weight *= table[index as usize];
                }
            }
        }
        self.spare.append(&mut self.pending);
        self.table.clear();
        self.table.push(ONE);
    }

    /// Move the octant counter and the pending table into the weights.
    fn flush_octants(&mut self) {
        self.flush();
        for i in 0..3 {
            let mut row = self.spare_row();
            row.resize(self.words(), 0);
            std::mem::swap(&mut row, &mut self.octants[i]);
            self.pending.push(row);
        }
        self.extend_table(&OCTANTS);
        self.flush();
    }

    /// Append a copy of every lane and mark the copies in `upper`.
    fn double(&mut self) {
        let lanes = self.lanes;
        let varying = self.rows.iter_mut().zip(&self.fixed);
        for row in varying
            .filter_map(|(row, fixed)| fixed.is_none().then_some(row))
            .chain(&mut self.octants)
            .chain(&mut self.pending)
            .chain([&mut self.alive])
        {
            double(row, lanes);
        }
        if !self.weights.is_empty() {
            self.weights.extend_from_within(..);
        }
        self.upper.clear();
        if lanes < 64 {
            self.upper.push(((1 << lanes) - 1) << lanes);
        } else {
            self.upper.resize(lanes / 64, 0);
            self.upper.resize(lanes / 32, !0);
        }
        self.lanes = 2 * lanes;
    }

    fn split(&mut self, split: &SplitStep) {
        if let Some(log2_bound) = split.merge {
            self.merge(log2_bound);
            if self.lanes == 0 {
                return;
            }
        }
        let controls = match self.read(&split.controls, Read::And) {
            Reading::Fixed(false) => return,
            Reading::Fixed(true) => SmallVec::new(),
            Reading::Varying(controls, _) => controls,
        };
        for &q in &split.flips {
            self.vary(q);
        }
        self.double();
        let words = self.words();
        let mut selected = self.spare_row();
        match self.read(&split.selector, Read::Parity) {
            Reading::Fixed(bit) => fill(&mut selected, words, bit),
            Reading::Varying(wires, inverted) => {
                self.read_rows(&mut selected, &wires, Read::Parity);
                if inverted {
                    selected.iter_mut().for_each(|w| *w = !*w);
                }
            }
        }
        let mut open = self.spare_row();
        if controls.is_empty() {
            fill(&mut open, words, true);
        } else {
            self.read_rows(&mut open, &controls, Read::And);
        }
        let upper = std::mem::take(&mut self.upper);
        for ((alive, open), u) in self.alive.iter_mut().zip(&open).zip(&upper) {
            *alive &= open | !u;
        }

        match split.weights {
            Weights::Octant { stay, hop } => {
                let mut mask = std::mem::take(&mut self.mask);
                for (lane, power) in stay.into_iter().chain(hop).enumerate() {
                    if power == 0 {
                        continue;
                    }
                    let spread = |bit: usize| if lane >> bit & 1 == 1 { 0 } else { !0u64 };
                    let (row, half) = (spread(0), spread(1));
                    mask.clear();
                    mask.extend(
                        selected
                            .iter()
                            .zip(&upper)
                            .map(|(s, u)| (s ^ row) & (u ^ half)),
                    );
                    self.add_octant(&mask, power);
                }
                self.mask = mask;
                self.spare.push(selected);
            }
            Weights::General { stay, hop } => {
                let mut table: SmallVec<[Complex64; 8]> = SmallVec::new();
                if !controls.is_empty() {
                    table.extend([ONE; 4]);
                }
                table.extend([stay[0], stay[1], hop[0], hop[1]]);
                let mut taken = self.reserve_pending(3);
                taken.extend_from_slice(&upper);
                if stay[0] == stay[1] && hop[0] == hop[1] {
                    self.spare.push(selected);
                    table = table.into_iter().step_by(2).collect();
                } else {
                    self.pending.push(selected);
                }
                self.pending.push(taken);
                if !controls.is_empty() {
                    let mut row = self.spare_row();
                    row.extend_from_slice(&open);
                    self.pending.push(row);
                }
                self.extend_table(&table);
            }
        }

        and_words(&mut open, &upper);
        for &q in &split.flips {
            xor_words(&mut self.rows[q], &open);
        }
        self.spare.push(open);
        self.upper = upper;
    }

    fn dense(&mut self, dense: &Dense, merge: Option<usize>) {
        if let Some(log2_bound) = merge {
            self.merge(log2_bound);
            if self.lanes == 0 {
                return;
            }
        }
        for &q in &dense.targets {
            self.vary(q);
        }
        self.flush_octants();
        let k = dense.targets.len();
        let dim = 1usize << k;
        let words = self.words();
        let targets: Vec<Row> = dense
            .targets
            .iter()
            .map(|&q| self.rows[q].clone())
            .collect();
        let alive = std::mem::take(&mut self.alive);
        let mut weights = std::mem::take(&mut self.weights);
        weights.resize(64 * words, Complex64::default());

        let varying = self.rows.iter_mut().zip(&self.fixed);
        for row in varying
            .filter_map(|(row, fixed)| fixed.is_none().then_some(row))
            .chain(&mut self.octants)
        {
            for _ in 1..dense.hops.len() {
                row.extend_from_within(..words);
            }
        }
        self.weights.reserve(weights.len() * dense.hops.len());
        for (copy, &hop) in dense.hops.iter().enumerate() {
            for (i, &q) in dense.targets.iter().enumerate() {
                if hop >> (k - 1 - i) & 1 == 1 {
                    self.rows[q][copy * words..][..words]
                        .iter_mut()
                        .for_each(|w| *w = !*w);
                }
            }
            for (w, &live) in alive.iter().enumerate() {
                let mut live = live;
                for lane in 0..64 {
                    let row = targets
                        .iter()
                        .fold(0, |acc, t| acc << 1 | (t[w] >> lane & 1) as usize);
                    let entry = dense.matrix[row * dim + (row ^ hop)];
                    if is_zero(entry) {
                        live &= !(1 << lane);
                    }
                    self.weights.push(weights[64 * w + lane] * entry);
                }
                self.alive.push(live);
            }
        }
        self.lanes = 64 * words * dense.hops.len();
        self.compact_if_sparse();
    }

    fn pin(&mut self, q: usize, bit: bool, compact: bool) {
        match self.fixed[q] {
            Some(value) => {
                if value != bit {
                    self.lanes = 0;
                }
            }
            None => {
                let drop = if bit { 0 } else { !0 };
                for (alive, w) in self.alive.iter_mut().zip(&self.rows[q]) {
                    *alive &= w ^ drop;
                }
                let factors = std::mem::replace(&mut self.local[q], [ONE; 2]);
                self.scalar *= factors[bit as usize];
                self.fixed[q] = Some(bit);
                if compact {
                    self.compact_if_sparse();
                }
            }
        }
    }

    fn retire(&mut self, q: usize) {
        if self.fixed[q].is_none() {
            self.settle(q);
            self.fixed[q] = Some(false);
        }
    }

    fn live(&self) -> usize {
        self.alive.iter().map(|w| w.count_ones() as usize).sum()
    }

    fn compact_if_sparse(&mut self) {
        let live = self.live();
        if live == 0 {
            self.lanes = 0;
        } else if self.lanes >= 128 && 2 * live <= self.lanes {
            self.flush();
            self.repack(false);
        }
    }

    /// Sum rays that hold the same bitstring into one.
    fn merge(&mut self, log2_bound: usize) {
        self.flush_octants();
        self.repack(true);
        debug_assert!(self.live() <= 1 << log2_bound.min(63));
    }

    /// Rebuild the lanes from the live rays. Each is packed into a key holding its
    /// varying wires, and its octant counter too unless rays with one bitstring are to be
    /// summed, which needs the counters already flushed.
    fn repack(&mut self, dedupe: bool) {
        let live = self.live();
        let mut packed: Vec<Row> = Vec::with_capacity(self.rows.len() + 3);
        let varying: Vec<usize> = (0..self.rows.len())
            .filter(|&q| self.fixed[q].is_none())
            .collect();
        packed.extend(varying.iter().map(|&q| std::mem::take(&mut self.rows[q])));
        if !dedupe {
            packed.extend(self.octants.iter_mut().map(std::mem::take));
        }
        let key_words = packed.len().div_ceil(64);
        let weighted = !self.weights.is_empty();
        self.keys.clear();
        self.kept.clear();
        let mask = (2 * live).next_power_of_two() - 1;
        if dedupe {
            self.slots.clear();
            self.slots.resize(mask + 1, VACANT);
        }

        let mut blocks = vec![[0u64; 64]; key_words];
        let mut count = 0;
        for w in 0..self.alive.len() {
            let mut live = self.alive[w];
            if live == 0 {
                continue;
            }
            for (block, rows) in blocks.iter_mut().zip(packed.chunks(64)) {
                block.fill(0);
                for (word, row) in block.iter_mut().zip(rows) {
                    *word = row[w];
                }
                transpose_64x64_dispatch(block);
            }
            while live != 0 {
                let lane = live.trailing_zeros() as usize;
                live &= live - 1;
                self.keys.extend(blocks.iter().map(|block| block[lane]));
                if dedupe && let Some(first) = self.find_or_claim(count, key_words, mask) {
                    self.keys.truncate(count * key_words);
                    self.kept[first] += self.weights[64 * w + lane];
                    continue;
                }
                if weighted {
                    self.kept.push(self.weights[64 * w + lane]);
                }
                count += 1;
            }
        }
        if dedupe {
            count = self.drop_cancelled(key_words);
        }

        self.lanes = if count < 64 {
            count.next_power_of_two()
        } else {
            count.next_multiple_of(64)
        };
        let words = self.lanes.div_ceil(64);
        fill(&mut self.alive, words, true);
        if count == 0 || !count.is_multiple_of(64) {
            self.alive[words - 1] = (1 << (count % 64)) - 1;
        }
        for row in &mut packed {
            fill(row, words, false);
        }
        for w in 0..words {
            let lanes = &self.keys[64 * w * key_words..];
            for (b, rows) in packed.chunks_mut(64).enumerate() {
                let block = &mut blocks[b];
                block.fill(0);
                for (word, key) in block.iter_mut().zip(lanes.chunks(key_words)) {
                    *word = key[b];
                }
                transpose_64x64_dispatch(block);
                for (row, word) in rows.iter_mut().zip(block.iter()) {
                    row[w] = *word;
                }
            }
        }
        if dedupe {
            for row in &mut self.octants {
                fill(row, words, false);
            }
        } else {
            for (octant, row) in self.octants.iter_mut().zip(packed.drain(varying.len()..)) {
                *octant = row;
            }
        }
        for (q, row) in varying.into_iter().zip(packed) {
            self.rows[q] = row;
        }
        std::mem::swap(&mut self.weights, &mut self.kept);
        if weighted {
            self.weights.resize(self.lanes, Complex64::default());
        }
        if count == 0 {
            self.lanes = 0;
        }
    }

    /// Index of the earlier key equal to key number `at`, the last one stored, or `None`
    /// after claiming a slot for it.
    fn find_or_claim(&mut self, at: usize, key_words: usize, mask: usize) -> Option<usize> {
        let (seen, key) = self.keys.split_at(at * key_words);
        let hash = key.iter().fold(0u64, |h, &k| {
            let mixed = (h ^ k).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            mixed ^ mixed >> 32
        });
        let mut slot = hash as usize & mask;
        loop {
            let first = self.slots[slot];
            if first == VACANT {
                self.slots[slot] = at as u32;
                return None;
            }
            let first = first as usize;
            if seen[first * key_words..][..key_words] == *key {
                return Some(first);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Remove merged rays whose weights summed to exactly zero; returns how many stay.
    /// The moduli of the splits are held in [`Program::scalar`], so the sums keep growing
    /// and are brought back into range here.
    fn drop_cancelled(&mut self, key_words: usize) -> usize {
        let mut count = 0;
        let mut largest = 0.0f64;
        for at in 0..self.kept.len() {
            if self.kept[at] != Complex64::default() {
                largest = largest.max(self.kept[at].l1_norm());
                self.kept[count] = self.kept[at];
                self.keys
                    .copy_within(at * key_words..(at + 1) * key_words, count * key_words);
                count += 1;
            }
        }
        self.kept.truncate(count);
        if largest > LIFT {
            self.kept.iter_mut().for_each(|w| *w /= LIFT);
            self.lifts += 1;
        }
        count
    }

    fn total(&mut self) -> Complex64 {
        for q in 0..self.fixed.len() {
            if self.fixed[q].is_none() {
                self.settle(q);
            }
        }
        if self.weights.is_empty() && self.pending.is_empty() {
            return self.scalar * self.count_octants();
        }
        self.flush_octants();
        let mut sum = Complex64::default();
        for (lanes, &alive) in self.weights.chunks(64).zip(&self.alive) {
            for (lane, weight) in lanes.iter().enumerate() {
                if alive >> lane & 1 == 1 {
                    sum += weight;
                }
            }
        }
        self.scalar * sum
    }

    /// Sum of the live octant phases, exact up to the final conversion.
    fn count_octants(&self) -> Complex64 {
        let mut counts = [0i64; 8];
        for (w, &alive) in self.alive.iter().enumerate() {
            let [a, b, c] = [0, 1, 2].map(|i: usize| self.octants[i][w]);
            for (k, count) in counts.iter_mut().enumerate() {
                let pick = |row: u64, bit: usize| if k >> bit & 1 == 1 { row } else { !row };
                *count += (alive & pick(a, 0) & pick(b, 1) & pick(c, 2)).count_ones() as i64;
            }
        }
        (0..4)
            .map(|k| OCTANTS[k] * (counts[k] - counts[k + 4]) as f64)
            .sum()
    }
}
