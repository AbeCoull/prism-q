//! Contraction of a cone's folded ket and bra histories.
//!
//! Each vertex carries one binary variable per cost layer that reaches the observable, for
//! the ket and for the bra. The two copies of an unmeasured vertex meet at its last cost
//! layer, past which its mixers cancel. Every gate becomes a factor on two variables, and
//! the expectation is the sum of their product over all assignments.
//!
//! Flipping all variables at once fixes each cost and mixer factor and negates the factor
//! of each measured vertex. With an even number of those the two halves of the sum agree,
//! so one variable is held at zero and the result doubled.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::engines::chronos::cone::Cone;
use crate::engines::chronos::order::{Order, search};

mod adjoint;
mod tables;
use adjoint::Tape;
pub(super) use tables::GateTables;
use tables::{cost_label, mixer_label, observable_label};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Entries of a message computed together, the reach of one table of low index bits.
const BLOCK_BITS: u32 = 8;
const BLOCK: usize = 1 << BLOCK_BITS;
/// Message bits from which one contraction step is worth splitting across threads.
#[cfg(feature = "parallel")]
const PARALLEL_BITS: u32 = 14;
/// Marks a factor whose other variable is the one held at zero.
const PINNED: u8 = u8::MAX;

/// Buffer holding `2^bits` entries, one of several of that size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    bits: u8,
    index: u16,
}

/// Sum over one variable of the product of every factor that names it.
///
/// Bit `j` of an output index is the value of the scope variable eliminated `j`-th soonest.
/// Each message read has the summed variable at bit 0 and the scope variables of its mask
/// above it, in scope order.
#[derive(Debug, Clone)]
struct Step {
    out_bits: u8,
    /// Whether this variable carries its vertex's share of the uniform input state.
    halve: bool,
    out: Slot,
    /// Label and scope position of each gate factor; the summed variable indexes the row.
    gates: SmallVec<[(u32, u8); 4]>,
    gate_mask: u64,
    messages: SmallVec<[Read; 2]>,
}

/// A message read by a step.
#[derive(Debug, Clone, Copy)]
struct Read {
    slot: Slot,
    /// Step that wrote it.
    step: u32,
    mask: u64,
}

/// Contraction of one cone, free of angles.
#[derive(Debug, Clone)]
pub(super) struct FoldPlan {
    steps: Vec<Step>,
    /// Scope of the largest message.
    pub(super) width: u32,
    /// Complex products one evaluation computes.
    pub(super) work: u128,
    /// Weight classes of its cost gates, sorted.
    classes: Vec<u32>,
    pub(super) sizes: FoldSizes,
}

/// Entries of the buffers one contraction fills.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct FoldSizes {
    /// Message buffers of `2^i` entries, by `i`.
    slots: Vec<u16>,
    largest_gate: u128,
    /// All messages of a gradient together, and the gate tables of all its steps.
    tape_messages: u128,
    tape_gates: u128,
}

impl FoldSizes {
    /// Grow to what buffers hold that have also served `other`.
    pub(super) fn absorb(&mut self, other: &Self) {
        self.slots
            .resize(self.slots.len().max(other.slots.len()), 0);
        for (mine, theirs) in self.slots.iter_mut().zip(&other.slots) {
            *mine = (*mine).max(*theirs);
        }
        self.largest_gate = self.largest_gate.max(other.largest_gate);
        self.tape_messages = self.tape_messages.max(other.tape_messages);
        self.tape_gates = self.tape_gates.max(other.tape_gates);
    }

    pub(super) fn value_bytes(&self) -> u128 {
        let messages = self.slots.iter().enumerate();
        let messages: u128 = messages.map(|(i, &count)| u128::from(count) << i).sum();
        16 * (messages + self.largest_gate)
    }

    /// Every message is held with its adjoint.
    pub(super) fn gradient_bytes(&self) -> u128 {
        16 * (2 * self.tape_messages + self.tape_gates + self.largest_gate)
    }
}

/// Reusable buffers of [`FoldPlan::eval`].
#[derive(Default)]
pub(super) struct FoldWorkspace {
    pools: Vec<Vec<Vec<Complex64>>>,
    gates: Vec<Complex64>,
    low: Vec<[u32; BLOCK]>,
    tape: Tape,
}

impl FoldWorkspace {
    fn buffer(&mut self, slot: Slot) -> &mut Vec<Complex64> {
        let bits = slot.bits as usize;
        if self.pools.len() <= bits {
            self.pools.resize_with(bits + 1, Vec::new);
        }
        let pool = &mut self.pools[bits];
        if pool.len() <= slot.index as usize {
            pool.resize_with(slot.index as usize + 1, Vec::new);
        }
        &mut pool[slot.index as usize]
    }

    fn message(&self, slot: Slot) -> &[Complex64] {
        &self.pools[slot.bits as usize][slot.index as usize]
    }
}

struct Factor {
    a: u32,
    b: u32,
    label: u32,
    /// Label of the same gate with its rows and columns exchanged.
    transposed: u32,
}

fn factors(cone: &Cone) -> (usize, Vec<Factor>, Vec<u32>) {
    let depth = cone.depth as usize;
    let n = cone.num_vertices();
    let mut first = Vec::with_capacity(n);
    let mut count = 0u32;
    let mut out = Vec::new();
    let mut push = |a, b, label, transposed| {
        out.push(Factor {
            a,
            b,
            label,
            transposed,
        });
    };
    let layers = |v: usize| depth - (cone.dist[v] as usize).max(1);
    let var = |first: &[u32], v: usize, t: usize, side: usize| {
        let met = v >= cone.roots as usize && t == layers(v);
        first[v] + 2 * t as u32 + if met { 0 } else { side as u32 }
    };
    for v in 0..n {
        first.push(count);
        let last = layers(v);
        let measured = v < cone.roots as usize;
        count += 2 * last as u32 + 1 + u32::from(measured);
        for t in 1..=last {
            for side in 0..2 {
                let label = mixer_label(t - 1, side);
                let (a, b) = (var(&first, v, t - 1, side), var(&first, v, t, side));
                push(a, b, label, label);
            }
        }
        if measured {
            let (ket, bra) = (var(&first, v, last, 0), var(&first, v, last, 1));
            let labels = [false, true].map(|from_bra| observable_label(depth, from_bra));
            push(ket, bra, labels[0], labels[1]);
        }
    }
    for &(v, w, class) in &cone.edges {
        let (v, w) = (v as usize, w as usize);
        for t in 0..depth - cone.dist[v].min(cone.dist[w]) as usize {
            for side in 0..2 {
                let label = cost_label(depth, t, side, class);
                push(
                    var(&first, v, t, side),
                    var(&first, w, t, side),
                    label,
                    label,
                );
            }
        }
    }
    (count as usize, out, first)
}

/// Hands out buffer indices so that a buffer is free again once its reader has run.
#[derive(Default)]
struct SlotPool {
    free: Vec<Vec<u16>>,
    made: Vec<u16>,
}

impl SlotPool {
    fn take(&mut self, bits: usize) -> Slot {
        if self.made.len() <= bits {
            self.made.resize(bits + 1, 0);
            self.free.resize_with(bits + 1, Vec::new);
        }
        let index = self.free[bits].pop().unwrap_or_else(|| {
            self.made[bits] += 1;
            self.made[bits] - 1
        });
        Slot {
            bits: bits as u8,
            index,
        }
    }

    fn give(&mut self, slot: Slot) {
        self.free[slot.bits as usize].push(slot.index);
    }
}

impl FoldPlan {
    /// Plan the contraction of `cone`, or return the message bits it would need when those
    /// pass `max_bits`.
    pub(super) fn new(cone: &Cone, restarts: usize, seed: u64, max_bits: u32) -> Result<Self, u32> {
        let (variables, factors, first) = factors(cone);
        let pairs = |pin: Option<u32>| {
            factors
                .iter()
                .map(|f| (f.a, f.b))
                .filter(move |&(a, b)| Some(a) != pin && Some(b) != pin)
        };
        let pin = cone.roots.is_multiple_of(2).then(|| {
            let order = search(variables, pairs(None), 1, seed);
            most_shared(variables, &order)
        });
        let mut order = search(variables, pairs(pin), restarts, seed);
        if let Some(pin) = pin {
            // The pinned variable has no neighbors left, so its place does not matter.
            let at = order.sequence.iter().position(|&v| v == pin);
            let at = at.expect("the order covers every variable");
            order.sequence.remove(at);
            order.scopes.remove(at);
        }
        let width = order.scopes.iter().map(Vec::len).max().unwrap_or(0) as u32;
        // Masks of scope positions are 64-bit words.
        if width > max_bits.min(63) {
            return Err(width);
        }
        let mut plan = Self::lower(variables, &factors, &first, pin, &order, width);
        plan.classes = cone.edges.iter().map(|e| e.2).collect();
        plan.classes.sort_unstable();
        plan.classes.dedup();
        Ok(plan)
    }

    fn lower(
        variables: usize,
        factors: &[Factor],
        first: &[u32],
        pin: Option<u32>,
        order: &Order,
        width: u32,
    ) -> Self {
        let mut rank = vec![u32::MAX; variables];
        for (at, &v) in order.sequence.iter().enumerate() {
            rank[v as usize] = at as u32;
        }
        let mut gates = vec![SmallVec::<[(u32, u32); 4]>::new(); order.sequence.len()];
        for f in factors {
            // The factor belongs to whichever of its variables goes first.
            let (ra, rb) = (rank[f.a as usize], rank[f.b as usize]);
            let (at, label, other) = if ra < rb {
                (ra, f.label, rb)
            } else {
                (rb, f.transposed, ra)
            };
            gates[at as usize].push((label, other));
        }
        let mut halve = vec![false; order.sequence.len()];
        for &v in first {
            // Pinning halves the sum once, which pays for the pinned vertex.
            if Some(v) != pin {
                halve[rank[v as usize] as usize] = true;
            }
        }
        let pinned_first = pin.is_some_and(|p| first.contains(&p));
        if let (Some(_), false) = (pin, pinned_first) {
            // Doubling cancels the share of an arbitrary vertex instead.
            let at = rank[first[0] as usize];
            halve[at as usize] = false;
        }

        let mut waiting = vec![SmallVec::<[(Slot, u32, Vec<u32>); 2]>::new(); order.sequence.len()];
        let mut slots = SlotPool::default();
        let mut steps = Vec::with_capacity(order.sequence.len());
        let mut work = 0u128;
        let mut sizes = FoldSizes::default();
        for (at, scope) in order.scopes.iter().enumerate() {
            let mut scope: Vec<u32> = scope.iter().map(|&v| rank[v as usize]).collect();
            scope.sort_unstable();
            let position = |r: u32| scope.binary_search(&r).expect("in scope") as u8;
            let mut gate_mask = 0;
            let step_gates = gates[at]
                .iter()
                .map(|&(label, other)| {
                    if other == u32::MAX {
                        return (label, PINNED);
                    }
                    gate_mask |= 1u64 << position(other);
                    (label, position(other))
                })
                .collect();
            let read = std::mem::take(&mut waiting[at]);
            let messages: SmallVec<[Read; 2]> = read
                .iter()
                .map(|&(slot, step, ref names)| {
                    let mask = names.iter().fold(0, |mask, &r| mask | 1u64 << position(r));
                    Read { slot, step, mask }
                })
                .collect();
            let out = slots.take(scope.len());
            for read in &messages {
                slots.give(read.slot);
            }
            work += (messages.len() as u128 + 1) << (scope.len() + 1);
            let gate = 2u128 << gate_mask.count_ones();
            sizes.largest_gate = sizes.largest_gate.max(gate);
            sizes.tape_gates += gate;
            sizes.tape_messages += 1 << scope.len();
            steps.push(Step {
                out_bits: scope.len() as u8,
                halve: halve[at],
                out,
                gates: step_gates,
                gate_mask,
                messages,
            });
            if let Some((&next, rest)) = scope.split_first() {
                waiting[next as usize].push((out, at as u32, rest.to_vec()));
            }
        }
        sizes.slots = slots.made;
        Self {
            steps,
            width,
            work,
            classes: Vec::new(),
            sizes,
        }
    }

    /// The expectation at the angles of `tables`. Its imaginary part is rounding error.
    pub(super) fn eval(
        &self,
        tables: &GateTables,
        ws: &mut FoldWorkspace,
        threaded: bool,
    ) -> Complex64 {
        let mut total = ONE;
        for step in &self.steps {
            step.fill_gates(tables, &mut ws.gates);
            let mut out = std::mem::take(ws.buffer(step.out));
            out.resize(1 << step.out_bits, ZERO);
            let mut low = std::mem::take(&mut ws.low);
            {
                let mut inputs: SmallVec<[(&[Complex64], u64); 4]> = SmallVec::new();
                inputs.push((&ws.gates, step.gate_mask));
                for read in &step.messages {
                    inputs.push((ws.message(read.slot), read.mask));
                }
                contract(&inputs, &mut out, &mut low, threaded);
            }
            ws.low = low;
            if step.out_bits == 0 {
                total *= out[0];
            }
            *ws.buffer(step.out) = out;
        }
        total
    }
}

/// The variable that shrinks the most work when it no longer varies.
fn most_shared(variables: usize, order: &Order) -> u32 {
    let mut saved = vec![0.0f64; variables];
    for (&v, scope) in order.sequence.iter().zip(&order.scopes) {
        let entries = (scope.len() as f64).exp2();
        for &x in scope.iter().chain([&v]) {
            saved[x as usize] += entries;
        }
    }
    let best = (0..variables).max_by(|&a, &b| saved[a].total_cmp(&saved[b]).then(b.cmp(&a)));
    best.unwrap_or(0) as u32
}

impl Step {
    /// Multiply the gate factors into one table over the scope variables they name.
    fn fill_gates(&self, tables: &GateTables, out: &mut Vec<Complex64>) {
        out.clear();
        out.resize(self.gate_entries(), ONE);
        self.write_gates(tables, out);
    }

    fn gate_entries(&self) -> usize {
        2 << self.gate_mask.count_ones()
    }

    fn write_gates(&self, tables: &GateTables, out: &mut [Complex64]) {
        let half = if self.halve { 0.5 } else { 1.0 };
        out.fill(Complex64::new(half, 0.0));
        for &(label, position) in &self.gates {
            let table = &tables.values[label as usize];
            let shift = self.column_shift(position);
            for (i, value) in out.iter_mut().enumerate() {
                *value *= table[gate_entry(i, shift)];
            }
        }
    }

    /// Bit of a gate table index that holds the scope variable at `position`.
    fn column_shift(&self, position: u8) -> Option<u32> {
        (position != PINNED).then(|| (self.gate_mask & ((1u64 << position) - 1)).count_ones() + 1)
    }
}

/// Entry of a 2x2 table that index `i` reads: the summed variable picks the row.
#[inline(always)]
fn gate_entry(i: usize, shift: Option<u32>) -> usize {
    2 * (i & 1) + shift.map_or(0, |s| i >> s & 1)
}

/// Bits of `index` under `mask`, packed towards bit 0.
#[inline(always)]
fn gather(index: u64, mut mask: u64) -> usize {
    let mut out = 0;
    let mut at = 0;
    while mask != 0 {
        out |= (index >> mask.trailing_zeros() & 1) << at;
        at += 1;
        mask &= mask - 1;
    }
    out as usize
}

fn fill_low(inputs: &[(&[Complex64], u64)], low: &mut Vec<[u32; BLOCK]>) {
    low.resize(low.len().max(inputs.len()), [0; BLOCK]);
    for (table, &(_, mask)) in low.iter_mut().zip(inputs) {
        for (i, entry) in table.iter_mut().enumerate() {
            *entry = 2 * gather(i as u64, mask) as u32;
        }
    }
}

/// `out[i] = sum over s of the product of input[2 gather(i, mask) + s]`.
fn contract(
    inputs: &[(&[Complex64], u64)],
    out: &mut [Complex64],
    low: &mut Vec<[u32; BLOCK]>,
    threaded: bool,
) {
    fill_low(inputs, low);
    let low = &low[..inputs.len()];
    let block = |(b, out): (usize, &mut [Complex64])| {
        let base = (b as u64) << BLOCK_BITS;
        let mut zero = [ONE; BLOCK];
        let mut one = [ONE; BLOCK];
        for (k, (&(input, mask), low)) in inputs.iter().zip(low).enumerate() {
            let input = &input[2 * gather(base, mask)..];
            let rows = zero.iter_mut().zip(&mut one).zip(low).take(out.len());
            if k == 0 {
                for ((zero, one), &at) in rows {
                    let pair = &input[at as usize..at as usize + 2];
                    (*zero, *one) = (pair[0], pair[1]);
                }
            } else {
                for ((zero, one), &at) in rows {
                    let pair = &input[at as usize..at as usize + 2];
                    *zero *= pair[0];
                    *one *= pair[1];
                }
            }
        }
        for ((out, zero), one) in out.iter_mut().zip(&zero).zip(&one) {
            *out = zero + one;
        }
    };
    #[cfg(feature = "parallel")]
    if threaded && out.len() >= 1 << PARALLEL_BITS {
        out.par_chunks_mut(BLOCK).enumerate().for_each(block);
        return;
    }
    let _ = threaded;
    out.chunks_mut(BLOCK).enumerate().for_each(block);
}
