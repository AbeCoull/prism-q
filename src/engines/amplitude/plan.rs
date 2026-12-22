//! Backward program and the ray bound that decides, before any ray exists, whether the
//! walk fits its budget.

use std::cell::Cell;
use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Range;

use num_complex::Complex64;
use smallvec::SmallVec;

use super::lower::{
    Backward, Dense, Item, Ket, Op, Prefix, Read, Split, Wires, lower_gate, only_phases,
};
use super::schedule::{Scheduler, Task, schedule};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, ResourceKind, Result};
use crate::gates::Gate;
use crate::limits::{Limit, LimitKnob, resource_limit_error};

pub(super) const BACKEND: &str = "amplitude";

/// Largest distance from an eighth root of unity that rounding of an exact one leaves.
const OCTANT_EPS: f64 = 1e-15;

/// `e^{i pi k / 4}` for `k` in `0..8`.
pub(super) const OCTANTS: [Complex64; 8] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    Complex64::new(0.0, 1.0),
    Complex64::new(-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    Complex64::new(-1.0, 0.0),
    Complex64::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    Complex64::new(0.0, -1.0),
    Complex64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
];

/// Costs of one step for every 64 rays, in units of one word operation.
const SPLIT_COST: f64 = 32.0;
const PHASE_COST: f64 = 25.0;
const MERGE_COST: f64 = 4000.0;
const COMPACT_COST: f64 = 2000.0;

/// Gates in a row on live qubits after which the forward scan stops to let the walk try
/// for a refusal.
const QUIET_GATES: usize = 512;

const LIFT_LOG2: i32 = 100;
/// `2^LIFT_LOG2`. Moduli and weights are rescaled by it when they pass it.
pub(super) const LIFT: f64 = (1u128 << LIFT_LOG2) as f64;

/// `value * LIFT^lifts`, for a product whose modulus can leave the range of an `f64`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Scaled {
    value: Complex64,
    lifts: i32,
}

impl Scaled {
    fn new(value: Complex64) -> Self {
        Self { value, lifts: 0 }
    }

    /// Multiply by a factor of modulus at most one that is not close to zero.
    fn shrink(&mut self, factor: Complex64) {
        self.value *= factor;
        if self.value.norm_sqr() * LIFT * LIFT < 1.0 {
            self.value *= LIFT;
            self.lifts -= 1;
        }
    }

    /// `self * other * LIFT^lifts`.
    pub(super) fn times(self, other: Complex64, lifts: i32) -> Complex64 {
        let log2 = LIFT_LOG2 * (self.lifts + lifts);
        // One factor would underflow before the product does.
        let half = log2 / 2;
        self.value * other * 2f64.powi(half) * 2f64.powi(log2 - half)
    }
}

/// How far, as a power of two, the copies one gate makes may pass the limit before they
/// are merged. A gate on one or two qubits never needs more.
const COPY_MARGIN: usize = 2;

fn octant(z: Complex64) -> Option<u8> {
    OCTANTS
        .iter()
        .position(|w| (z - w).norm_sqr() < OCTANT_EPS * OCTANT_EPS)
        .map(|k| k as u8)
}

/// Weights of a [`Split`] by selector bit.
#[derive(Debug, Clone, Copy)]
pub(super) enum Weights {
    /// Every weight is one shared modulus times `e^{i pi k / 4}`; the modulus is folded
    /// into [`Program::scalar`].
    Octant { stay: [u8; 2], hop: [u8; 2] },
    General {
        stay: [Complex64; 2],
        hop: [Complex64; 2],
    },
}

#[derive(Debug, Clone)]
pub(super) struct SplitStep {
    pub(super) controls: Wires,
    pub(super) flips: Wires,
    pub(super) selector: Wires,
    pub(super) weights: Weights,
    /// Sum the rays that hold one bitstring first, leaving at most two to this many.
    pub(super) merge: Option<usize>,
}

/// One step of the backward walk.
#[derive(Debug, Clone)]
pub(super) enum Step {
    Flip {
        target: usize,
        controls: Wires,
    },
    Octant {
        wires: Wires,
        read: Read,
        power: u8,
    },
    Phase {
        wires: Wires,
        read: Read,
        factors: [Complex64; 2],
    },
    Split(Box<SplitStep>),
    Dense {
        dense: Box<Dense>,
        merge: Option<usize>,
    },
    /// Forget a wire nothing reads any more.
    Retire(usize),
    /// Rays whose bit differs from the ket's have zero overlap. `compact` is set when
    /// shedding the dead lanes pays for itself.
    Pin {
        qubit: usize,
        bit: bool,
        compact: bool,
    },
}

#[derive(Debug, Clone)]
pub(super) struct Program {
    pub(super) num_qubits: usize,
    pub(super) steps: Vec<Step>,
    pub(super) scalar: Scaled,
    /// Smallest limit that admits the program.
    pub(super) log2_rays: usize,
    /// Bound on the lanes, which also counts rays waiting to be merged.
    pub(super) log2_lanes: usize,
}

fn mix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// GF(2) form of one wire over the branch choices, the requested bits and the products
/// of earlier forms, each generator hashed to a random word so a sum is one xor.
///
/// `id` names the form and `free` is its part that varies between rays, zero on a wire
/// every ray agrees on.
#[derive(Debug, Clone, Copy, Default)]
struct Form {
    id: u64,
    free: u64,
    negated: bool,
}

impl Form {
    fn add(&mut self, other: Form) {
        self.id ^= other.id;
        self.free ^= other.free;
        self.negated ^= other.negated;
    }

    fn times(self, other: Form) -> Form {
        let plain = |f: Form| Form {
            negated: false,
            ..f
        };
        let (a, b) = (plain(self), plain(other));
        let mut product = if a.id == 0 || b.id == 0 {
            Form::default()
        } else if a.id == b.id {
            a
        } else {
            let id = mix(a.id.min(b.id) ^ a.id.max(b.id).rotate_left(32));
            let free = if a.free | b.free == 0 { 0 } else { mix(id) };
            Form {
                id,
                free,
                negated: false,
            }
        };
        if self.negated {
            product.add(b);
        }
        if other.negated {
            product.add(a);
        }
        product.negated ^= self.negated && other.negated;
        product
    }
}

/// Bound on the distinct live bitstrings at each point of the walk. Each split at
/// most doubles the count, and it never passes two to the rank of the varying forms of
/// the wires still in play, leaving out wires computed from the others. The rank bound is
/// what lets a compute and uncompute pair, or a diffusion layer over the same qubits,
/// stay flat.
///
/// Forms are 64-bit hashes, so the rank saturates at 64 and could come out low if two
/// independent sets of forms collided. Only the budget would be off: rays are merged by
/// their full bitstrings.
struct RayBound {
    forms: Vec<Form>,
    /// Varying parts that decide the wire, for a wire built by flips from a bit every ray
    /// agreed on. Empty on any other wire.
    factors: Vec<SmallVec<[u64; 4]>>,
    log2: usize,
    drawn: u64,
    /// A wire was pinned or dropped since the rank was last taken.
    stale: bool,
}

/// Factors past which a computed wire is counted as if it were free.
const MAX_FACTORS: usize = 8;

/// GF(2) row basis, one word for each leading bit.
struct Basis([u64; 64]);

impl Basis {
    fn reduce(&self, mut word: u64) -> u64 {
        while word != 0 {
            let row = self.0[63 - word.leading_zeros() as usize];
            if row == 0 {
                break;
            }
            word ^= row;
        }
        word
    }

    /// Add `word`; returns how much the rank grew.
    fn insert(&mut self, word: u64) -> usize {
        let word = self.reduce(word);
        if word == 0 {
            return 0;
        }
        self.0[63 - word.leading_zeros() as usize] = word;
        1
    }
}

/// Bounds around one split, as powers of two.
struct Growth {
    /// Distinct bitstrings going in.
    distinct: usize,
    /// Copies the split makes of each lane.
    copies: usize,
}

impl RayBound {
    fn new(num_qubits: usize) -> Self {
        Self {
            forms: (0..num_qubits)
                .map(|q| Form {
                    id: mix(q as u64),
                    ..Form::default()
                })
                .collect(),
            factors: vec![SmallVec::new(); num_qubits],
            log2: 0,
            drawn: 0,
            stale: false,
        }
    }

    fn rank(&self) -> usize {
        let mut basis = Basis([0; 64]);
        let mut rank = 0;
        let wires = || self.forms.iter().zip(&self.factors);
        for (form, _) in wires().filter(|(_, factors)| factors.is_empty()) {
            rank += basis.insert(form.free);
        }
        for (form, factors) in wires().filter(|(_, factors)| !factors.is_empty()) {
            if factors.iter().any(|&factor| basis.reduce(factor) != 0) {
                rank += basis.insert(form.free);
            }
        }
        rank
    }

    fn flip(&mut self, target: usize, controls: &[usize]) {
        let one = Form {
            negated: true,
            ..Form::default()
        };
        let product = controls
            .iter()
            .fold(one, |acc, &c| acc.times(self.forms[c]));
        let computed = self.forms[target].free == 0 || !self.factors[target].is_empty();
        self.forms[target].add(product);
        if product.free == 0 {
            return;
        }
        let factors = &mut self.factors[target];
        if self.forms[target].free != 0 && computed && factors.len() + controls.len() <= MAX_FACTORS
        {
            factors.extend(controls.iter().map(|&c| self.forms[c].free));
        } else {
            factors.clear();
        }
    }

    /// Branch `flips` over `log2_width` choices; returns the bound going in.
    fn branch(&mut self, flips: &[usize], independent: bool, log2_width: usize) -> usize {
        if std::mem::take(&mut self.stale) {
            self.log2 = self.log2.min(self.rank());
        }
        let distinct = self.log2;
        let mut fresh = Form::default();
        for (i, &q) in flips.iter().enumerate() {
            if i == 0 || independent {
                self.drawn += 1;
                let id = mix(self.drawn | 1 << 63);
                fresh = Form {
                    id,
                    free: mix(id),
                    negated: false,
                };
            }
            self.forms[q].add(fresh);
            self.factors[q].clear();
        }
        self.log2 = (distinct + log2_width).min(self.rank());
        distinct
    }

    fn pin(&mut self, q: usize, bit: bool) {
        let mut constraint = self.forms[q];
        if constraint.free == 0 {
            return;
        }
        constraint.negated ^= bit;
        let pivot = 63 - constraint.free.leading_zeros();
        for form in &mut self.forms {
            if form.free >> pivot & 1 == 1 {
                form.add(constraint);
            }
        }
        for factor in self.factors.iter_mut().flatten() {
            if *factor >> pivot & 1 == 1 {
                *factor ^= constraint.free;
            }
        }
        self.stale = true;
    }

    fn retire(&mut self, q: usize) {
        self.stale |= self.forms[q].free != 0;
        self.forms[q] = Form::default();
        self.factors[q].clear();
    }
}

struct Compiler {
    bound: RayBound,
    steps: Vec<Step>,
    scalar: Scaled,
    peak: usize,
    cap: Limit,
    /// One entry for each split in `steps`.
    growth: Vec<Growth>,
    /// Runs of phase gates by instruction index, each after the first number of `steps`.
    /// They are lowered once the ray bound has passed, so a refusal does not pay for them.
    deferred: Vec<(usize, Range<usize>)>,
}

impl Compiler {
    /// Check the rays a split leaves, and the copies it makes of the `growth.distinct`
    /// that go in, against the limit.
    fn admit(&mut self, growth: Growth) -> Result<()> {
        let copied = (growth.distinct + growth.copies).saturating_sub(COPY_MARGIN);
        let needed = self.bound.log2.max(copied);
        self.peak = self.peak.max(needed);
        self.growth.push(growth);
        if needed <= self.cap.value {
            return Ok(());
        }
        let count = |log2: usize| 1u128 << log2.min(127);
        Err(resource_limit_error(
            BACKEND,
            "walking one bitstring back through the branching gates",
            ResourceKind::Entries,
            count(needed),
            count(self.cap.value),
            LimitKnob::AmplitudeBranches,
            self.cap.source,
        ))
    }

    fn push_phase(&mut self, wires: Wires, read: Read, factors: [Complex64; 2]) {
        if wires.is_empty() {
            self.scalar.shrink(factors[usize::from(read == Read::And)]);
            return;
        }
        if factors[0].norm_sqr() >= 0.25
            && let Some(power) = octant(factors[1] / factors[0])
        {
            self.scalar.shrink(factors[0]);
            if power != 0 {
                self.steps.push(Step::Octant { wires, read, power });
            }
            return;
        }
        self.steps.push(Step::Phase {
            wires,
            read,
            factors,
        });
    }

    fn split_weights(&mut self, split: &Split) -> Weights {
        let modulus = split.stay[0].norm();
        let read = |z: Complex64| octant(z / modulus);
        if split.controls.is_empty()
            && let (Some(s0), Some(s1), Some(h0), Some(h1)) = (
                read(split.stay[0]),
                read(split.stay[1]),
                read(split.hop[0]),
                read(split.hop[1]),
            )
        {
            self.scalar.shrink(modulus.into());
            return Weights::Octant {
                stay: [s0, s1],
                hop: [h0, h1],
            };
        }
        Weights::General {
            stay: split.stay,
            hop: split.hop,
        }
    }

    fn push_op(&mut self, op: Op) -> Result<()> {
        match op {
            Op::Flip { target, controls } => {
                self.bound.flip(target, &controls);
                self.steps.push(Step::Flip { target, controls });
            }
            Op::Swap(..) => unreachable!("the walk renames wires at a swap"),
            Op::Phase {
                wires,
                read,
                factors,
            } => self.push_phase(wires, read, factors),
            Op::Split(split) => {
                let distinct = self.bound.branch(&split.flips, false, 1);
                self.admit(Growth {
                    distinct,
                    copies: 1,
                })?;
                let weights = self.split_weights(&split);
                let Split {
                    controls,
                    flips,
                    selector,
                    ..
                } = *split;
                self.steps.push(Step::Split(Box::new(SplitStep {
                    controls,
                    flips,
                    selector,
                    weights,
                    merge: None,
                })));
            }
            Op::Dense(dense) => {
                let log2_width = dense.row_width.next_power_of_two().trailing_zeros() as usize;
                let distinct = self.bound.branch(&dense.targets, true, log2_width);
                self.admit(Growth {
                    distinct,
                    copies: dense.hops.len().next_power_of_two().trailing_zeros() as usize,
                })?;
                self.steps.push(Step::Dense { dense, merge: None });
            }
        }
        Ok(())
    }

    fn push_task(&mut self, task: Task) -> Result<()> {
        match task {
            Task::Phases(run) => self.deferred.push((self.steps.len(), run)),
            Task::Op(op) => return self.push_op(op),
            Task::Ket(Ket::Pin(qubit, bit)) => {
                self.bound.pin(qubit, bit);
                self.steps.push(Step::Pin {
                    qubit,
                    bit,
                    compact: false,
                });
            }
            Task::Ket(Ket::Weight(q, factors)) => {
                self.push_phase(smallvec::smallvec![q], Read::And, factors);
                self.bound.retire(q);
                self.steps.push(Step::Retire(q));
            }
        }
        Ok(())
    }

    fn lower_deferred(&mut self, circuit: &Circuit) -> Result<()> {
        let mut steps = std::mem::take(&mut self.steps).into_iter();
        let mut moved = 0;
        let mut ops = Vec::new();
        for (at, run) in std::mem::take(&mut self.deferred) {
            self.steps.extend(steps.by_ref().take(at - moved));
            moved = at;
            for index in run {
                if let Some((gate, targets)) = gate_at(circuit, index)? {
                    lower_gate(gate, targets, &mut ops);
                }
            }
            for op in ops.drain(..) {
                self.push_op(op)?;
            }
        }
        self.steps.extend(steps);
        Ok(())
    }

    /// Merge or compact where the work it saves on the rest of the walk passes its own
    /// cost; returns the bound on the lanes.
    fn place_merges(&mut self) -> usize {
        let mut growth = self.growth.iter().rev();
        let mut rest = 0.0f64;
        let mut worth_merging = Vec::with_capacity(self.growth.len());
        for step in self.steps.iter_mut().rev() {
            match step {
                Step::Flip { .. } | Step::Octant { .. } | Step::Retire(_) => rest += 1.0,
                Step::Phase { .. } => rest += PHASE_COST,
                Step::Pin { compact, .. } => *compact = rest > COMPACT_COST,
                Step::Split(_) | Step::Dense { .. } => {
                    let copies = growth.next().map_or(0, |g| g.copies);
                    rest = SPLIT_COST + rest * (1u64 << copies) as f64;
                    worth_merging.push(rest);
                }
            }
        }

        let mut lanes = 0;
        let mut peak = 0;
        let splits = self.steps.iter_mut().filter_map(|step| match step {
            Step::Split(split) => Some(&mut split.merge),
            Step::Dense { merge, .. } => Some(merge),
            _ => None,
        });
        for ((merge, growth), rest) in splits.zip(&self.growth).zip(worth_merging.iter().rev()) {
            let excess = lanes - growth.distinct.min(lanes);
            let saved = rest * (1.0 - 0.5f64.powi(excess as i32));
            if excess > 0 && (saved > MERGE_COST || lanes + growth.copies > self.cap.value) {
                *merge = Some(growth.distinct);
                lanes = growth.distinct;
            }
            lanes += growth.copies;
            peak = peak.max(lanes);
        }
        peak
    }
}

fn reject(what: &str) -> PrismError {
    PrismError::IncompatibleBackend {
        backend: BACKEND.into(),
        reason: format!("an amplitude needs a unitary circuit, but this one holds {what}"),
    }
}

/// The gate at `index`, `None` for a barrier, and an error for anything not unitary.
fn gate_at(circuit: &Circuit, index: usize) -> Result<Option<(&Gate, &[usize])>> {
    match &circuit.instructions[index] {
        Instruction::Gate { gate, targets } => {
            gate.validate_for_circuit(targets, circuit.num_qubits)?;
            Ok(Some((gate, targets)))
        }
        Instruction::Barrier { .. } => Ok(None),
        Instruction::Measure { .. } => Err(reject("a measurement")),
        Instruction::Reset { .. } => Err(reject("a reset")),
        Instruction::Conditional { .. } | Instruction::Region(_) => {
            Err(reject("classical control"))
        }
        Instruction::Save { .. } => Err(reject("a save point")),
    }
}

/// Yields the tasks of a circuit last first, with wires renamed so that no swap is left.
struct Walk<'a> {
    circuit: &'a Circuit,
    items: Vec<Item>,
    /// Instructions of the current item that are still to walk.
    run: Range<usize>,
    gate: Backward,
    wires: Vec<usize>,
    renamed: bool,
    /// Set while some qubits are not resolved. The walk stops ahead of a gate on one.
    resolved: Option<&'a Prefix>,
    stopped: bool,
}

impl Walk<'_> {
    /// Whether the instruction at `index` only multiplies phases and can run now.
    fn is_open_phase(&self, index: usize, held: &Scheduler) -> bool {
        matches!(
            &self.circuit.instructions[index],
            Instruction::Gate { gate, targets }
                if !self.renamed && only_phases(gate) && held.is_open(targets)
        )
    }

    fn is_unresolved(&self, index: usize) -> bool {
        self.resolved
            .is_some_and(|prefix| !prefix.leaves_whole(&self.circuit.instructions[index]))
    }

    fn next(&mut self, held: &Scheduler) -> Result<Option<Task>> {
        loop {
            let mut op = match self.gate.next() {
                Some(op) => op,
                None if !self.run.is_empty() => {
                    let end = self.run.end;
                    while !self.run.is_empty()
                        && self.is_open_phase(self.run.end - 1, held)
                        && !self.is_unresolved(self.run.end - 1)
                    {
                        self.run.end -= 1;
                    }
                    if self.run.end < end {
                        return Ok(Some(Task::Phases(self.run.end..end)));
                    }
                    let index = end - 1;
                    if self.is_unresolved(index) {
                        self.stopped = true;
                        return Ok(None);
                    }
                    self.run.end = index;
                    if let Some((gate, targets)) = gate_at(self.circuit, index)? {
                        self.gate.load(gate, targets, 0);
                    }
                    continue;
                }
                None => match self.items.pop() {
                    None => {
                        self.stopped = self.resolved.is_some();
                        return Ok(None);
                    }
                    Some(Item::Run(run)) => {
                        self.run = run;
                        continue;
                    }
                    Some(Item::Tail { index, done }) => {
                        if let Some((gate, targets)) = gate_at(self.circuit, index)? {
                            self.gate.load(gate, targets, done);
                        }
                        continue;
                    }
                    Some(Item::Op(op)) => op,
                    Some(Item::Ket(ket)) => {
                        return Ok(Some(Task::Ket(match ket {
                            Ket::Pin(q, bit) => Ket::Pin(self.wires[q], bit),
                            Ket::Weight(q, factors) => Ket::Weight(self.wires[q], factors),
                        })));
                    }
                },
            };
            if let Op::Swap(a, b) = op {
                self.wires.swap(a, b);
                self.renamed = true;
                continue;
            }
            if self.renamed {
                op.relabel(&self.wires);
            }
            return Ok(Some(Task::Op(op)));
        }
    }
}

/// Resolve the instructions from `next` on until none is left, every qubit is live, or
/// `quiet` gates in a row had nothing to resolve; returns where it stopped.
fn scan(circuit: &Circuit, prefix: &mut Prefix, mut next: usize, quiet: usize) -> Result<usize> {
    let instructions = &circuit.instructions;
    while next < instructions.len() && !prefix.all_live() {
        let run = instructions[next..]
            .iter()
            .take(quiet)
            .take_while(|instruction| prefix.leaves_whole(instruction))
            .count();
        prefix.push_run(next..next + run);
        next += run;
        if run == quiet || next == instructions.len() {
            break;
        }
        if let Some((gate, targets)) = gate_at(circuit, next)? {
            prefix.push_gate(next, gate, targets);
        }
        next += 1;
    }
    Ok(next)
}

/// Walk `items` backward into steps. With `resolved` set the result is worth only its
/// refusal: the walk ends ahead of the first gate on a qubit that is not live there, and
/// up to that point it takes the tasks a full walk would, so it refuses nothing that a
/// full walk admits.
fn walk(
    circuit: &Circuit,
    items: Vec<Item>,
    resolved: Option<&Prefix>,
    scalar: Complex64,
    cap: Limit,
) -> Result<Compiler> {
    let num_qubits = circuit.num_qubits;
    let mut compiler = Compiler {
        bound: RayBound::new(num_qubits),
        steps: Vec::new(),
        scalar: Scaled::new(scalar),
        peak: 0,
        cap,
        growth: Vec::new(),
        deferred: Vec::new(),
    };
    let mut walk = Walk {
        circuit,
        items,
        run: 0..0,
        gate: Backward::default(),
        wires: (0..num_qubits).collect(),
        renamed: false,
        resolved,
        stopped: false,
    };
    let stopped = Cell::new(false);
    schedule(
        num_qubits,
        |held| {
            let task = walk.next(held)?;
            stopped.set(walk.stopped);
            Ok(task)
        },
        |task| {
            if stopped.get() {
                return Ok(());
            }
            compiler.push_task(task)
        },
    )?;
    Ok(compiler)
}

/// Lower `circuit` into a backward program, stopping at the first split that takes the
/// ray bound past `cap`.
pub(super) fn compile(circuit: &Circuit, cap: Limit) -> Result<Program> {
    let num_qubits = circuit.num_qubits;
    let end = circuit.instructions.len();
    let mut prefix = Prefix::new(num_qubits);
    let mut rest = scan(circuit, &mut prefix, 0, QUIET_GATES)?;
    if rest < end && !prefix.all_live() {
        walk(
            circuit,
            vec![Item::Run(rest..end)],
            Some(&prefix),
            prefix.scalar,
            cap,
        )?;
        rest = scan(circuit, &mut prefix, rest, usize::MAX)?;
    }
    prefix.push_run(rest..end);
    prefix.finish();

    let mut compiler = walk(circuit, prefix.items, None, prefix.scalar, cap)?;
    compiler.lower_deferred(circuit)?;
    let log2_lanes = compiler.place_merges();
    Ok(Program {
        num_qubits,
        steps: compiler.steps,
        scalar: compiler.scalar,
        log2_rays: compiler.peak,
        log2_lanes,
    })
}
