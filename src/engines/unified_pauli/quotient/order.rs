//! Orders of commuting rotations that keep few Pauli strings distinguishable.
//!
//! Which strings can be told apart after some rotations have been applied depends on the
//! set applied, not on their order, so [`Cut`] prices a set and a schedule is a path of
//! sets. Everything the search reads (which generators anticommute, the row space of the X
//! masks) survives an invertible CNOT network, so schedules do too.

use std::collections::hash_map::Entry;

use super::frame::Rotation;
use super::gf2::{Echelon, dot, lowest_bit, set_bits, xor_into};
use crate::circuit::SmallVec;
use crate::hash::{FxBuildHasher, FxHashMap};

/// Generator pairs tested for commutation before the window narrows.
const MAX_PAIR_TESTS: usize = 1 << 24;
/// Ready rotations the greedy search prices at each step.
const MAX_GREEDY_CANDIDATES: usize = 64;
const MAX_REFINE_PASSES: usize = 8;
/// Passes that pair up cuts to find lighter ones.
const MAX_CUT_PASSES: usize = 4;

/// Peak and total of a schedule under the width bound, compared in that order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Cost {
    pub(super) peak: u32,
    /// `log2` of the bounds summed over every boundary.
    pub(super) log_total: f64,
}

impl Cost {
    const ZERO: Self = Self {
        peak: 0,
        log_total: f64::NEG_INFINITY,
    };

    pub(super) fn of(widths: &[u32]) -> Self {
        widths.iter().fold(Self::ZERO, |cost, &w| cost.then(w))
    }

    fn then(self, width: u32) -> Self {
        let (a, b) = (self.log_total, f64::from(width));
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        Self {
            peak: self.peak.max(width),
            log_total: hi + (lo - hi).exp2().ln_1p() / std::f64::consts::LN_2,
        }
    }

    pub(super) fn better_than(&self, other: &Self) -> bool {
        self.peak < other.peak
            || (self.peak == other.peak && self.log_total < other.log_total - 1e-9)
    }
}

/// Rotations in backward order with the pairs whose order matters.
pub(super) struct Schedule<'a> {
    gates: Vec<&'a Rotation>,
    /// Earlier rotations each one must follow, within `window`.
    before: Vec<SmallVec<[u32; 4]>>,
    after: Vec<Vec<u32>>,
    /// A rotation also follows every one more than this many places earlier.
    window: usize,
    /// Distinct nonzero X masks, and which one each rotation carries.
    masks: Vec<&'a [u64]>,
    class: Vec<Option<u32>>,
    members: Vec<Vec<u32>>,
    /// Label of each rotation: its X words, then the parity of its Z mask on each class.
    labels: Vec<Vec<u64>>,
    mask_words: usize,
    /// Light vectors spanning `flips`. Applying every rotation whose class one of them
    /// holds takes a dimension off the span of the masks left.
    cuts: Vec<Vec<u64>>,
    /// Cuts holding each class.
    cuts_at: Vec<SmallVec<[u32; 4]>>,
    /// Row space of the matrix whose columns are `masks`. Its reduced echelon form is the
    /// same for every basis of the register.
    flips: Echelon,
}

/// Take `work` word operations off `budget`, or return `None` when it holds fewer.
fn spend(budget: &mut u64, work: usize) -> Option<()> {
    *budget = budget.checked_sub(work as u64)?;
    Some(())
}

impl<'a> Schedule<'a> {
    /// `None` when there is nothing to reorder or `budget` word operations do not cover
    /// the setup.
    pub(super) fn new(gates: Vec<&'a Rotation>, budget: &mut u64) -> Option<Self> {
        let m = gates.len();
        if m < 3 {
            return None;
        }
        let window = (MAX_PAIR_TESTS / m).max(16).min(m);
        let mask_words = gates[0].x.len();
        spend(budget, m * window * mask_words)?;
        let mut before = vec![SmallVec::new(); m];
        let mut after = vec![Vec::new(); m];
        let mut pairs = 0;
        for j in 1..m {
            for i in j.saturating_sub(window)..j {
                if gates[j].anticommutes(&gates[i].x, &gates[i].z) {
                    before[j].push(i as u32);
                    after[i].push(j as u32);
                    pairs += 1;
                }
            }
        }
        if pairs == m * (m - 1) / 2 {
            return None;
        }

        let mut index: FxHashMap<&[u64], u32> = FxHashMap::with_hasher(FxBuildHasher);
        let mut masks: Vec<&[u64]> = Vec::new();
        let mut members: Vec<Vec<u32>> = Vec::new();
        let mut class = Vec::with_capacity(m);
        for (j, gate) in gates.iter().enumerate() {
            if lowest_bit(&gate.x).is_none() {
                class.push(None);
                continue;
            }
            let c = match index.entry(&gate.x) {
                Entry::Occupied(seen) => *seen.get(),
                Entry::Vacant(slot) => {
                    masks.push(&gate.x);
                    members.push(Vec::new());
                    *slot.insert(masks.len() as u32 - 1)
                }
            };
            members[c as usize].push(j as u32);
            class.push(Some(c));
        }
        spend(budget, m * masks.len() * mask_words)?;
        let labels = gates
            .iter()
            .map(|gate| {
                let mut label = gate.x.to_vec();
                label.resize(mask_words + masks.len().div_ceil(64), 0);
                for (c, mask) in masks.iter().enumerate() {
                    if dot(&gate.z, mask) {
                        label[mask_words + c / 64] |= 1 << (c % 64);
                    }
                }
                label
            })
            .collect();
        let flips = row_space(&masks);
        spend(budget, 64 * mask_words * masks.len())?;
        spend(budget, flips.work() as usize)?;
        let cuts = light_basis(&flips, budget);
        let mut cuts_at = vec![SmallVec::new(); masks.len()];
        for (k, cut) in cuts.iter().enumerate() {
            for c in set_bits(cut) {
                cuts_at[c].push(k as u32);
            }
        }
        Some(Self {
            gates,
            before,
            after,
            window,
            masks,
            class,
            members,
            labels,
            mask_words,
            cuts,
            cuts_at,
            flips,
        })
    }

    fn len(&self) -> usize {
        self.gates.len()
    }

    /// Bounds along `order`, which must apply every rotation.
    #[cfg(test)]
    pub(super) fn widths(&self, order: &[u32]) -> Vec<u32> {
        let mut cut = Cut::new(self);
        let mut widths = vec![cut.width()];
        for &g in order {
            cut.apply(self, g);
            widths.push(cut.width());
        }
        widths
    }

    /// Whether `order` applies every rotation once and keeps the order of each pair that
    /// anticommutes.
    pub(super) fn is_legal(&self, order: &[u32]) -> bool {
        let mut place = vec![usize::MAX; self.len()];
        for (p, &g) in order.iter().enumerate() {
            place[g as usize] = p;
        }
        order.len() == self.len()
            && !place.contains(&usize::MAX)
            && (1..self.len()).all(|j| {
                (0..j).all(|i| {
                    place[i] < place[j]
                        || !self.gates[j].anticommutes(&self.gates[i].x, &self.gates[i].z)
                })
            })
    }
}

fn row_space(masks: &[&[u64]]) -> Echelon {
    let mut space = Echelon::new(masks.len());
    let mut row = vec![0u64; space.width()];
    for q in 0..64 * masks.first().map_or(0, |mask| mask.len()) {
        row.fill(0);
        for (c, mask) in masks.iter().enumerate() {
            if mask[q / 64] >> (q % 64) & 1 == 1 {
                row[c / 64] |= 1 << (c % 64);
            }
        }
        space.insert(&row);
    }
    space
}

/// Basis of `space` made lighter by adding pairs of its vectors while `budget` lasts.
fn light_basis(space: &Echelon, budget: &mut u64) -> Vec<Vec<u64>> {
    let mut cuts: Vec<Vec<u64>> = space.rows().map(<[u64]>::to_vec).collect();
    cuts.sort_unstable_by_key(|cut| lowest_bit(cut));
    let weight = |cut: &[u64]| cut.iter().map(|w| w.count_ones()).sum::<u32>();
    for _ in 0..MAX_CUT_PASSES {
        if spend(budget, cuts.len() * cuts.len() * space.width()).is_none() {
            break;
        }
        let mut lighter = false;
        for i in 0..cuts.len() {
            for j in 0..cuts.len() {
                if i == j {
                    continue;
                }
                let joined: u32 = cuts[i]
                    .iter()
                    .zip(&cuts[j])
                    .map(|(a, b)| (a ^ b).count_ones())
                    .sum();
                if joined < weight(&cuts[i]) {
                    let other = cuts[j].clone();
                    xor_into(&mut cuts[i], &other);
                    lighter = true;
                }
            }
        }
        if !lighter {
            break;
        }
    }
    cuts
}

/// Bound on the distinguishable strings once a set of rotations has been applied.
#[derive(Clone)]
struct Cut {
    /// Labels applied, on the classes still open.
    labels: Echelon,
    /// Row space of the open X masks, one column per class.
    flips: Echelon,
    /// Rotations left in each class.
    left: Vec<u32>,
    /// Label words with the bits of closed classes cleared.
    open: Vec<u64>,
    full_rank: usize,
    scratch: Vec<u64>,
}

impl Cut {
    fn new(schedule: &Schedule<'_>) -> Self {
        let classes = schedule.masks.len();
        Self {
            labels: Echelon::new(64 * schedule.mask_words + classes),
            left: schedule.members.iter().map(|m| m.len() as u32).collect(),
            open: vec![u64::MAX; schedule.mask_words + classes.div_ceil(64)],
            full_rank: schedule.flips.rank(),
            flips: schedule.flips.clone(),
            scratch: Vec::new(),
        }
    }

    fn width(&self) -> u32 {
        (self.labels.rank() + self.flips.rank() - self.full_rank) as u32
    }

    fn work(&self) -> u64 {
        self.labels.work() + self.flips.work()
    }

    /// Label of `g` on the open classes, in the scratch buffer the caller puts back.
    fn label(&mut self, schedule: &Schedule<'_>, g: u32) -> Vec<u64> {
        let mut label = std::mem::take(&mut self.scratch);
        label.clear();
        let words = schedule.labels[g as usize].iter().zip(&self.open);
        label.extend(words.map(|(l, open)| l & open));
        label
    }

    fn apply(&mut self, schedule: &Schedule<'_>, g: u32) {
        let label = self.label(schedule, g);
        self.labels.insert(&label);
        self.scratch = label;
        let Some(c) = schedule.class[g as usize] else {
            return;
        };
        let c = c as usize;
        self.left[c] -= 1;
        if self.left[c] == 0 {
            self.open[schedule.mask_words + c / 64] &= !(1 << (c % 64));
            self.flips.drop_column(c);
            self.labels.drop_column(64 * schedule.mask_words + c);
        }
    }

    /// What [`apply`](Self::apply) would add to the width.
    fn change(&mut self, schedule: &Schedule<'_>, g: u32) -> i32 {
        let mut label = self.label(schedule, g);
        self.labels.reduce(&mut label);
        let grew = label.iter().any(|&w| w != 0);
        let mut change = i32::from(grew);
        if let Some(c) = schedule.class[g as usize].map(|c| c as usize)
            && self.left[c] == 1
            && self
                .flips
                .pivot_row(c)
                .is_some_and(|row| row.iter().map(|w| w.count_ones()).sum::<u32>() == 1)
        {
            // Closing the class also loses a label dimension when the unit vector of its
            // column is a label, up to the one being added.
            let col = 64 * schedule.mask_words + c;
            let row = self.labels.pivot_row(col);
            let rest = |w: usize| {
                let unit = if w == col / 64 { 1 << (col % 64) } else { 0 };
                row.map_or(0, |row| row[w]) ^ unit
            };
            let lost = (0..label.len()).all(|w| rest(w) == 0)
                || (grew && label.iter().enumerate().all(|(w, &l)| rest(w) == l));
            change -= 1 + i32::from(lost);
        }
        self.scratch = label;
        change
    }
}

/// Partial schedule of a beam.
#[derive(Clone)]
struct Partial {
    cut: Cut,
    done: Vec<u64>,
    order: Vec<u32>,
    cost: Cost,
}

impl Partial {
    fn new(schedule: &Schedule<'_>) -> Self {
        Self {
            cut: Cut::new(schedule),
            done: vec![0; schedule.len().div_ceil(64)],
            order: Vec::with_capacity(schedule.len()),
            cost: Cost::ZERO.then(0),
        }
    }

    fn is_done(&self, g: u32) -> bool {
        self.done[g as usize / 64] >> (g % 64) & 1 == 1
    }

    fn apply(&mut self, schedule: &Schedule<'_>, g: u32) {
        self.cut.apply(schedule, g);
        self.done[g as usize / 64] |= 1 << (g % 64);
        self.order.push(g);
        self.cost = self.cost.then(self.cut.width());
    }

    /// First rotation not yet applied.
    fn front(&self) -> usize {
        self.done
            .iter()
            .position(|&w| w != u64::MAX)
            .map_or(self.done.len() * 64, |w| {
                w * 64 + self.done[w].trailing_ones() as usize
            })
    }

    /// Rotations to apply, in order, before every class of `cut` is closed. Adds the
    /// dependencies looked at to `visited`.
    fn closure(
        &self,
        schedule: &Schedule<'_>,
        cut: &[u64],
        seen: &mut [u64],
        visited: &mut u64,
    ) -> Vec<u32> {
        seen.copy_from_slice(&self.done);
        let mut todo: Vec<u32> = Vec::new();
        let mut add = |g: u32, todo: &mut Vec<u32>| {
            let bit = 1 << (g % 64);
            if seen[g as usize / 64] & bit == 0 {
                seen[g as usize / 64] |= bit;
                todo.push(g);
            }
        };
        for c in set_bits(cut) {
            for &g in &schedule.members[c] {
                add(g, &mut todo);
            }
        }
        let front = self.front();
        let mut floor = front;
        let mut next = 0;
        while next < todo.len() {
            let g = todo[next];
            next += 1;
            *visited += 1 + schedule.before[g as usize].len() as u64;
            for &p in &schedule.before[g as usize] {
                add(p, &mut todo);
            }
            let must = (g as usize).saturating_sub(schedule.window);
            while floor < must {
                add(floor as u32, &mut todo);
                floor += 1;
            }
        }
        todo.sort_unstable();
        todo
    }
}

/// Repeatedly apply the rotations that close one cut, keeping `beam` partial schedules
/// and trying the `branch` cheapest cuts of each. `None` once `budget` word operations
/// are spent.
pub(super) fn wavefront(
    schedule: &Schedule<'_>,
    beam: usize,
    branch: usize,
    budget: &mut u64,
) -> Option<Vec<u32>> {
    let cuts = &schedule.cuts;
    let mut frontier = vec![Partial::new(schedule)];
    let mut best: Option<Partial> = None;
    let mut seen = vec![0u64; schedule.len().div_ceil(64)];
    while !frontier.is_empty() {
        let mut next: Vec<Partial> = Vec::new();
        for state in frontier {
            let mut moves: Vec<Vec<u32>> = Vec::new();
            let mut spent = (cuts.len() * (seen.len() + schedule.flips.width())) as u64;
            for cut in cuts {
                let open: Vec<u64> = cut
                    .iter()
                    .zip(&state.cut.open[schedule.mask_words..])
                    .map(|(c, open)| c & open)
                    .collect();
                if open.iter().any(|&w| w != 0) {
                    moves.push(state.closure(schedule, &open, &mut seen, &mut spent));
                }
            }
            moves.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            moves.dedup();
            moves.truncate(branch);
            let mut state = Some(state);
            let last = moves.len().saturating_sub(1);
            for (k, closure) in moves.iter().enumerate() {
                let mut child = if k == last {
                    state.take().expect("taken once, by the last move")
                } else {
                    state.clone().expect("taken by the last move only")
                };
                let start = child.cut.work();
                for &g in closure {
                    child.apply(schedule, g);
                }
                spent += child.cut.work() - start;
                next.push(child);
            }
            *budget = budget.checked_sub(spent)?;
            if let Some(finished) = state
                && best
                    .as_ref()
                    .is_none_or(|b| finished.cost.better_than(&b.cost))
            {
                best = Some(finished);
            }
        }
        next.sort_by(|a, b| {
            let rank = |p: &Partial| (p.cost.peak, p.cut.flips.rank());
            rank(a)
                .cmp(&rank(b))
                .then_with(|| a.cost.log_total.total_cmp(&b.cost.log_total))
                .then_with(|| a.order.cmp(&b.order))
        });
        // The width reads the applied set alone, so of two orders of one set only the
        // cheaper can lead anywhere better.
        let mut kept: Vec<Partial> = Vec::with_capacity(beam.min(next.len()));
        for state in next {
            if kept.len() == beam {
                break;
            }
            if !kept.iter().any(|k| k.done == state.done) {
                kept.push(state);
            }
        }
        frontier = kept;
    }
    let mut best = best?;
    for g in 0..schedule.len() as u32 {
        if !best.is_done(g) {
            best.order.push(g);
        }
    }
    Some(best.order)
}

/// Apply at each step the ready rotation that adds least to the width, preferring the
/// lightest open cut and then the original order.
pub(super) fn greedy(schedule: &Schedule<'_>, budget: &mut u64) -> Option<Vec<u32>> {
    let m = schedule.len();
    let cuts = &schedule.cuts;
    let mut state = Partial::new(schedule);
    let mut waiting: Vec<u32> = schedule.before.iter().map(|b| b.len() as u32).collect();
    let mut ready: Vec<u32> = (0..m as u32)
        .filter(|&g| waiting[g as usize] == 0)
        .collect();
    // Rotations each cut still waits for.
    let mut weights: Vec<u32> = cuts
        .iter()
        .map(|cut| set_bits(cut).map(|c| state.cut.left[c]).sum())
        .collect();
    while !ready.is_empty() {
        spend(budget, ready.len().min(MAX_GREEDY_CANDIDATES))?;
        let start = state.cut.work();
        let limit = state.front() + schedule.window;
        let mut best: Option<((i32, u32, u32), usize)> = None;
        for (k, &g) in ready.iter().enumerate().take(MAX_GREEDY_CANDIDATES) {
            if g as usize > limit {
                break;
            }
            let change = state.cut.change(schedule, g);
            let lightest = schedule.class[g as usize].and_then(|c| {
                let holding = schedule.cuts_at[c as usize].iter();
                holding.map(|&k| weights[k as usize]).min()
            });
            let lightest = lightest.unwrap_or(u32::MAX);
            let key = (change, lightest, g);
            if best.is_none_or(|(b, _)| key < b) {
                best = Some((key, k));
            }
        }
        let g = ready.remove(best.expect("the first rotation left is always ready").1);
        state.apply(schedule, g);
        if let Some(c) = schedule.class[g as usize] {
            for &k in &schedule.cuts_at[c as usize] {
                weights[k as usize] -= 1;
            }
        }
        for &j in &schedule.after[g as usize] {
            waiting[j as usize] -= 1;
            if waiting[j as usize] == 0 {
                let at = ready.partition_point(|&r| r < j);
                ready.insert(at, j);
            }
        }
        *budget = budget.checked_sub(state.cut.work() - start)?;
    }
    Some(state.order)
}

/// Exchange neighbours that commute while that lowers the width between them, the only
/// one an exchange changes. Stops early once `budget` is spent.
pub(super) fn refine(schedule: &Schedule<'_>, order: &mut [u32], budget: &mut u64) {
    for _ in 0..MAX_REFINE_PASSES {
        let mut cut = Cut::new(schedule);
        let start = cut.work();
        let mut changed = false;
        for p in 0..order.len() {
            if let Some(&b) = order.get(p + 1) {
                let a = order[p];
                let (ga, gb) = (schedule.gates[a as usize], schedule.gates[b as usize]);
                if !ga.anticommutes(&gb.x, &gb.z)
                    && cut.change(schedule, b) < cut.change(schedule, a)
                {
                    order.swap(p, p + 1);
                    changed = true;
                }
            }
            cut.apply(schedule, order[p]);
            if cut.work() - start > *budget {
                *budget = 0;
                return;
            }
        }
        *budget -= cut.work() - start;
        if !changed {
            return;
        }
    }
}
