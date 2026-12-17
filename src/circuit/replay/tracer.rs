//! Provenance steps, fusion recipes, and pass-tracing state.

use std::ops::Range;

use super::super::parameter::Parameters;
use super::super::{Circuit, Instruction};
use crate::gates::Gate;

/// One factor of a fused payload, naming a template instruction and how its
/// matrix enters the product.
///
/// Embedding and SWAP conjugation are both multiplicative, so a nested recipe
/// splices into an enclosing one by rewriting each step's placement flag rather
/// than by materializing the inner product.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Step {
    /// The 2x2 matrix of the template gate.
    M1 { src: u32 },
    /// The 2x2 matrix widened to a qubit pair; `high` selects `kron(I, M)`.
    E1 { src: u32, high: bool },
    /// The 4x4 matrix of the template gate, conjugated by SWAP when `swapped`.
    M2 { src: u32, swapped: bool },
    /// The Rzz matrix with a template Rz's angle.
    Rzz { src: u32 },
    /// One diagonal factor of a complete pair product.
    Project {
        steps: Box<[Step]>,
        part: DiagPart,
        high: Option<bool>,
        slot: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum DiagPart {
    First,
    Second,
    Phase,
}

impl Step {
    pub(super) fn is_constant(&self, sources: &[bool]) -> bool {
        match self {
            Self::M1 { src } | Self::E1 { src, .. } | Self::M2 { src, .. } | Self::Rzz { src } => {
                sources[*src as usize]
            }
            Self::Project { steps, .. } => steps.iter().all(|step| step.is_constant(sources)),
        }
    }

    /// Widen a 1q step onto a pair, as the high factor or the low one. A step
    /// already at pair width is unaffected.
    pub(super) fn embed(self, high: bool) -> Step {
        match self {
            Step::M1 { src } => Step::E1 { src, high },
            Step::Project {
                steps,
                part,
                high: None,
                slot,
            } if !matches!(part, DiagPart::Phase) => Step::Project {
                steps,
                part,
                high: Some(high),
                slot,
            },
            other => other,
        }
    }

    /// Re-orient this step for an enclosing pair in the opposite target order.
    pub(super) fn orient(self, swapped: bool) -> Step {
        if !swapped {
            return self;
        }
        match self {
            Step::M1 { .. } => self,
            Step::E1 { src, high } => Step::E1 { src, high: !high },
            Step::M2 { src, swapped } => Step::M2 {
                src,
                swapped: !swapped,
            },
            Step::Project {
                steps,
                part,
                high: Some(high),
                slot,
            } => Step::Project {
                steps,
                part,
                high: Some(!high),
                slot,
            },
            other => other,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct StepRange {
    pub(super) range: Range<u32>,
    pub(super) slot: Option<u32>,
}

impl StepRange {
    pub(super) fn new(range: Range<u32>) -> Self {
        Self { range, slot: None }
    }
}

/// How one payload inside the fused skeleton is rebuilt from the template.
#[derive(Clone, Debug)]
pub(super) enum Recipe {
    /// Product of 2x2 factors, applied left to right onto the accumulator.
    /// The flag is the diagonality the captured block had, which downstream
    /// batching read.
    Mat2(StepRange, bool),
    /// Product of 4x4 factors, with the captured block's diagonality.
    Mat4(StepRange, bool),
    /// The angle of a template gate, carried through unfused.
    Angle(u32),
    Phase(StepRange),
    Parity(StepRange),
}

/// Where a rebuilt payload is written back into the skeleton.
#[derive(Clone, Debug)]
pub(super) struct Site {
    pub(super) instruction: u32,
    /// Index of the payload inside a batch gate; 0 for single-payload gates.
    pub(super) entry: u32,
    pub(super) recipe: Recipe,
}

/// A decision a pass made from a matrix rather than from the gate sequence.
///
/// Recipes rebuild payloads, but a pass that dropped or renamed a block chose
/// the shape of the stream itself. Each guard re-tests one such choice against
/// the new angles, and a binding that flips any of them re-runs the pipeline.
#[derive(Clone, Debug)]
pub(super) enum Guard {
    /// A 1q run emitted as `Fused`: it must stay non-identity, unrecognizable
    /// as a named gate, and as diagonal as it was, the three properties fusion
    /// read off it. Absorption into a 4x4 downstream leaves it with no payload
    /// of its own, so no site can carry this check.
    Fuses1q(StepRange, bool),
    /// A 1q block whose diagonality decided how the stage planner ordered it.
    Diag1q(StepRange, bool),
    /// A 2q block whose diagonality decided whether a same-pair run collapsed.
    Diag4q(StepRange, bool),
    Phase2q(StepRange),
}

/// The fused block structure of a template, with a recipe per angle-derived
/// payload.
#[derive(Clone, Debug)]
pub(crate) struct FusionPlan {
    pub(super) steps: Vec<Step>,
    pub(super) sites: Vec<Site>,
    pub(super) guard_steps: Vec<Step>,
    pub(super) guards: Vec<Guard>,
    pub(super) shared_2x2_count: u32,
    pub(super) shared_4x4_count: u32,
}

/// Provenance of one instruction: an ordered recipe per payload it carries.
pub(super) type Prov = Vec<Vec<Step>>;

/// Entry index naming the single payload of an instruction rather than one entry of a
/// batch.
pub(crate) const WHOLE: u32 = u32::MAX;

/// Where a source's matrix sits inside the payload being built.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Place {
    /// Same width as the source.
    Plain,
    /// Widened to a pair as the low factor.
    Low,
    /// Widened to a pair as the high factor.
    High,
    /// Same width, target order reversed.
    Swapped,
}

impl Place {
    pub(super) fn apply(self, step: Step) -> Step {
        match self {
            Place::Plain => step,
            Place::Low => step.embed(false),
            Place::High => step.embed(true),
            Place::Swapped => step.orient(true),
        }
    }
}

/// Records how each pass builds its output stream out of its input stream.
///
/// Inactive by default so the ordinary fusion path skips every update. A pass
/// that meets a construct with no recipe calls [`bail`](Tracer::bail), and
/// capture falls back to running fusion per binding.
pub(crate) struct Tracer {
    pub(crate) on: bool,
    pub(super) bailed: bool,
    pub(super) constant_sources: Vec<bool>,
    /// Provenance of the stream entering the current pass.
    pub(super) input: Vec<Prov>,
    /// Provenance of the stream the current pass is building.
    pub(super) output: Vec<Prov>,
    /// Flat pool of steps the recorded guards index into.
    pub(super) guard_steps: Vec<Step>,
    pub(super) guards: Vec<Guard>,
    /// Lengths and bail state at the start of the current pass, so a pass that
    /// returns its input unchanged leaves nothing behind.
    pub(super) marks: (usize, usize, bool),
}

impl Tracer {
    pub(crate) fn off() -> Self {
        Self {
            on: false,
            bailed: false,
            constant_sources: Vec::new(),
            input: Vec::new(),
            output: Vec::new(),
            guard_steps: Vec::new(),
            guards: Vec::new(),
            marks: (0, 0, false),
        }
    }

    /// Start tracing a template whose instructions are their own sources,
    /// marking every instruction not bound by `params` as constant.
    pub(crate) fn tracking(circuit: &Circuit, params: &Parameters) -> Self {
        let mut constant_sources = vec![true; circuit.instructions.len()];
        for link in params.links() {
            if let Some(slot) = constant_sources.get_mut(link.instruction) {
                *slot = false;
            }
        }
        Self::tracking_with_constants(circuit, constant_sources)
    }

    #[cfg(test)]
    pub(crate) fn tracking_all(circuit: &Circuit) -> Self {
        Self::tracking_with_constants(circuit, vec![false; circuit.instructions.len()])
    }

    pub(crate) fn tracking_with_constants(circuit: &Circuit, constant_sources: Vec<bool>) -> Self {
        let input = circuit
            .instructions
            .iter()
            .enumerate()
            .map(|(i, inst)| identity_prov(i as u32, inst))
            .collect();
        Self {
            on: true,
            bailed: false,
            constant_sources,
            input,
            output: Vec::new(),
            guard_steps: Vec::new(),
            guards: Vec::new(),
            marks: (0, 0, false),
        }
    }

    pub(crate) fn bail(&mut self) {
        if self.on {
            self.bailed = true;
        }
    }

    pub(crate) fn sources_are_constant(&self, sources: &[(usize, Place)]) -> bool {
        self.on
            && !sources.is_empty()
            && sources.iter().all(|&(i, _)| {
                let [payload] = self.input[i].as_slice() else {
                    return false;
                };
                !payload.is_empty()
                    && payload
                        .iter()
                        .all(|step| step.is_constant(&self.constant_sources))
            })
    }

    /// Begin a pass. Output provenance accumulates until [`commit`](Self::commit).
    pub(crate) fn begin(&mut self) {
        if self.on {
            self.output = Vec::with_capacity(self.input.len());
            self.marks = (self.guards.len(), self.guard_steps.len(), self.bailed);
        }
    }

    /// Carry input instruction `i` through unchanged.
    pub(crate) fn keep(&mut self, i: usize) {
        if self.on {
            let p = self.input[i].clone();
            self.output.push(p);
        }
    }

    /// Ordered steps of input instruction `i`, placed by `place`.
    pub(super) fn placed(&mut self, i: usize, place: Place, into: &mut Vec<Step>) {
        let prov = &self.input[i];
        if prov.len() != 1 {
            self.bailed = true;
            return;
        }
        into.extend(prov[0].iter().cloned().map(|s| place.apply(s)));
    }

    pub(crate) fn rzz(&mut self, i: usize) {
        if !self.on {
            return;
        }
        let [payload] = self.input[i].as_slice() else {
            self.bail();
            return;
        };
        let [Step::M1 { src }] = payload.as_slice() else {
            self.bail();
            return;
        };
        self.output.push(vec![vec![Step::Rzz { src: *src }]]);
    }

    pub(crate) fn diagonal_batch(&mut self, srcs: &[usize], source: &[Instruction]) {
        if !self.on {
            return;
        }
        let mut entries = Vec::new();
        for &src in srcs {
            let Instruction::Gate { gate, .. } = &source[src] else {
                unreachable!("diagonal source is a gate");
            };
            let prov = self.input[src].clone();
            match gate {
                Gate::BatchRzz(_) | Gate::BatchPhase(_) | Gate::MultiFused(_) => {
                    entries.extend(prov);
                }
                Gate::Fused2q(_) | Gate::Multi2q(_) => {
                    for payload in prov {
                        self.guard_payload_diag(&payload);
                        for part in [DiagPart::First, DiagPart::Second, DiagPart::Phase] {
                            entries.push(vec![Step::Project {
                                steps: payload.clone().into_boxed_slice(),
                                part,
                                high: None,
                                slot: None,
                            }]);
                        }
                    }
                }
                Gate::Cu(_) if gate.controlled_phase().is_none() => {
                    let [payload] = prov.as_slice() else {
                        self.bail();
                        continue;
                    };
                    self.guard_payload_diag(payload);
                    for part in [DiagPart::First, DiagPart::Phase] {
                        entries.push(vec![Step::Project {
                            steps: payload.clone().into_boxed_slice(),
                            part,
                            high: None,
                            slot: None,
                        }]);
                    }
                }
                _ => entries.extend(prov),
            }
        }
        self.output.push(entries);
    }

    pub(super) fn guard_payload_diag(&mut self, payload: &[Step]) {
        if payload
            .iter()
            .all(|s| s.is_constant(&self.constant_sources))
        {
            return;
        }
        let start = self.guard_steps.len() as u32;
        self.guard_steps.extend_from_slice(payload);
        self.guards.push(Guard::Diag4q(
            StepRange::new(start..self.guard_steps.len() as u32),
            true,
        ));
    }

    pub(crate) fn guard_phase(&mut self, src: usize) {
        if self.on
            && let Some(range) = self.resolve(&[(src, Place::Plain)])
        {
            self.guards.push(Guard::Phase2q(range));
        }
    }

    pub(crate) fn subpass(&mut self, sources: &[(u32, u32, Place)]) -> Self {
        if !self.on {
            return Self::off();
        }
        let mut child = Self::off();
        child.on = true;
        child.constant_sources.clone_from(&self.constant_sources);
        for &(i, entry, place) in sources {
            let prov = &self.input[i as usize];
            if entry == WHOLE {
                child.input.push(prov.clone());
            } else if let Some(payload) = prov.get(entry as usize) {
                child.input.push(vec![
                    payload.iter().cloned().map(|s| place.apply(s)).collect(),
                ]);
            } else {
                child.bailed = true;
                child.input.push(Vec::new());
            }
        }
        child
    }

    pub(crate) fn finish_subpass(&mut self, child: Self) {
        if !self.on {
            return;
        }
        self.bailed |= child.bailed;
        let offset = self.guard_steps.len() as u32;
        self.guard_steps.extend(child.guard_steps);
        let shift = |sr: StepRange| StepRange {
            range: sr.range.start + offset..sr.range.end + offset,
            slot: sr.slot,
        };
        self.guards
            .extend(child.guards.into_iter().map(|guard| match guard {
                Guard::Fuses1q(sr, d) => Guard::Fuses1q(shift(sr), d),
                Guard::Diag1q(sr, d) => Guard::Diag1q(shift(sr), d),
                Guard::Diag4q(sr, d) => Guard::Diag4q(shift(sr), d),
                Guard::Phase2q(sr) => Guard::Phase2q(shift(sr)),
            }));
        self.output.extend(child.input);
    }

    /// Emit an instruction whose single payload is the ordered product of the
    /// payloads of `srcs`.
    pub(crate) fn merge(&mut self, srcs: &[(usize, Place)]) {
        if !self.on {
            return;
        }
        let mut steps = Vec::new();
        for &(i, place) in srcs {
            self.placed(i, place, &mut steps);
        }
        self.output.push(vec![steps]);
    }

    /// Emit a batch instruction carrying one payload per entry, each entry the
    /// ordered product of its own source list.
    pub(crate) fn batch(&mut self, entries: &[Vec<(usize, Place)>]) {
        if !self.on {
            return;
        }
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let mut steps = Vec::new();
            for &(i, place) in entry {
                self.placed(i, place, &mut steps);
            }
            out.push(steps);
        }
        self.output.push(out);
    }

    /// Fold the product of `srcs` into the single payload of output entry `at`,
    /// applied after the factors it already holds.
    pub(crate) fn extend(&mut self, at: usize, srcs: &[(usize, Place)]) {
        if !self.on {
            return;
        }
        let mut steps = Vec::new();
        for &(i, place) in srcs {
            self.placed(i, place, &mut steps);
        }
        match self.output[at].as_mut_slice() {
            [payload] => payload.extend(steps),
            _ => self.bailed = true,
        }
    }

    /// Emit an instruction carrying one payload per entry, each the ordered product of
    /// its `(instruction, entry, place)` sources. An entry of [`WHOLE`] names the
    /// single payload of its instruction, any other index one entry of a batch.
    pub(crate) fn emit_entries(&mut self, entries: &[Vec<(u32, u32, Place)>]) {
        if !self.on {
            return;
        }
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let mut steps = Vec::new();
            for &(i, e, place) in entry {
                let prov = &self.input[i as usize];
                let payload = if e == WHOLE {
                    (prov.len() == 1).then(|| &prov[0])
                } else {
                    prov.get(e as usize)
                };
                match payload {
                    Some(payload) => steps.extend(payload.iter().cloned().map(|s| place.apply(s))),
                    None => self.bailed = true,
                }
            }
            out.push(steps);
        }
        self.output.push(out);
    }

    /// Bail unless the payload names a pair gate or a rewritten `Rzz` angle.
    pub(crate) fn require_gate_4x4(&mut self, i: usize, entry: u32) {
        if !self.on {
            return;
        }
        let prov = &self.input[i];
        let payload = if entry == WHOLE {
            prov.first().filter(|_| prov.len() == 1)
        } else {
            prov.get(entry as usize)
        };
        if !matches!(
            payload.map(Vec::as_slice),
            Some([Step::M2 { .. } | Step::Rzz { .. }])
        ) {
            self.bailed = true;
        }
    }

    /// Record the diagonality a pass read off the 1q payload of input instruction `i`.
    pub(crate) fn guard_diag_2x2(&mut self, i: usize, diagonal: bool) {
        if !self.on {
            return;
        }
        if let Some(range) = self.resolve(&[(i, Place::Plain)]) {
            self.guards.push(Guard::Diag1q(range, diagonal));
        }
    }

    /// Record the diagonality a pass read off the 2q payload of output entry `at`.
    pub(crate) fn guard_output_diag_4x4(&mut self, at: usize, diagonal: bool) {
        if !self.on {
            return;
        }
        let [payload] = self.output[at].as_slice() else {
            self.bailed = true;
            return;
        };
        if payload
            .iter()
            .all(|s| s.is_constant(&self.constant_sources))
        {
            return;
        }
        let start = self.guard_steps.len() as u32;
        self.guard_steps.extend_from_slice(payload);
        self.guards.push(Guard::Diag4q(
            StepRange::new(start..self.guard_steps.len() as u32),
            diagonal,
        ));
    }

    /// Resolve `srcs` to template steps without emitting an instruction.
    pub(super) fn resolve(&mut self, srcs: &[(usize, Place)]) -> Option<StepRange> {
        let mut all_constant = true;
        for &(i, _) in srcs {
            let prov = &self.input[i];
            if prov.len() != 1 {
                self.bailed = true;
                return None;
            }
            all_constant &= prov[0]
                .iter()
                .all(|s| s.is_constant(&self.constant_sources));
        }
        if all_constant {
            return None;
        }
        let start = self.guard_steps.len() as u32;
        for &(i, place) in srcs {
            let prov = &self.input[i];
            self.guard_steps
                .extend(prov[0].iter().cloned().map(|s| place.apply(s)));
        }
        Some(StepRange::new(start..self.guard_steps.len() as u32))
    }

    /// Record that the 1q product of `srcs` is what fusion chose to emit as a
    /// `Fused` block rather than elide or rename.
    pub(crate) fn guard_1q(&mut self, srcs: &[(usize, Place)], diagonal: bool) {
        if !self.on {
            return;
        }
        if let Some(range) = self.resolve(srcs) {
            self.guards.push(Guard::Fuses1q(range, diagonal));
        }
    }

    /// Record the diagonality a pass read off the 2q product of `srcs`.
    pub(crate) fn guard_diag_4x4(&mut self, srcs: &[(usize, Place)], diagonal: bool) {
        if !self.on {
            return;
        }
        if let Some(range) = self.resolve(srcs) {
            self.guards.push(Guard::Diag4q(range, diagonal));
        }
    }

    /// Record a source index while tracking; the untraced path allocates nothing.
    #[inline]
    pub(crate) fn note(&self, v: &mut Vec<(usize, Place)>, i: usize, place: Place) {
        if self.on {
            v.push((i, place));
        }
    }

    /// Index vectors stay empty when not tracking, so a caller pairing one with
    /// a payload vector must index it rather than zip, which would yield nothing
    /// and drop the payloads.
    #[inline]
    pub(crate) fn note_idx(&self, v: &mut Vec<usize>, i: usize) {
        if self.on {
            v.push(i);
        }
    }

    /// A fresh single-source list, empty and unallocated when not tracking.
    #[inline]
    pub(crate) fn seed(&self, i: usize, place: Place) -> Vec<(usize, Place)> {
        if self.on {
            vec![(i, place)]
        } else {
            Vec::new()
        }
    }

    #[inline]
    pub(crate) fn seed_idx(&self, i: usize) -> Vec<usize> {
        if self.on { vec![i] } else { Vec::new() }
    }

    /// Finish a pass whose output the caller kept.
    pub(crate) fn commit(&mut self) {
        if self.on {
            self.input = std::mem::take(&mut self.output);
        }
    }

    /// Finish a pass that returned its input untouched. Nothing it decided
    /// reached the output, so its guards and any bail are rolled back.
    pub(crate) fn discard(&mut self) {
        if self.on {
            self.output.clear();
            self.guards.truncate(self.marks.0);
            self.guard_steps.truncate(self.marks.1);
            self.bailed = self.marks.2;
        }
    }
}

/// Provenance of a template instruction: one payload naming itself, or none
/// when the gate carries no angle-derived data.
pub(super) fn identity_prov(index: u32, inst: &Instruction) -> Prov {
    match inst {
        // A weight-2 Pauli rotation is a pair gate and folds into a 4x4 like
        // any other. Wider ones no pass folds, so they name themselves for the
        // angle recipe alone.
        Instruction::Gate {
            gate: gate @ Gate::PauliRot(_),
            ..
        } if gate.num_qubits() > 2 => vec![vec![Step::M1 { src: index }]],
        Instruction::Gate { gate, .. } => match gate.num_qubits() {
            1 => vec![vec![Step::M1 { src: index }]],
            2 => vec![vec![Step::M2 {
                src: index,
                swapped: false,
            }]],
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}
