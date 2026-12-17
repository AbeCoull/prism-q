//! Multi-2q tile batching, Pauli-rotation batching, and diagonal batching passes.

use num_complex::Complex64;

use super::super::{Circuit, Instruction, SmallVec};
use crate::gates::{
    DiagEntry, DiagonalBatchData, Gate, MULTI_2Q_HIGH_BUDGET, Multi2qData, MultiPauliRotData,
    multi_2q_join, pauli_rot_join, pauli_rot_masks,
};

use super::super::replay::{Place, Tracer};

use super::*;

/// A run of tileable 2q gates that fits one subcube tile.
#[derive(Default)]
pub(super) struct Multi2qRun {
    pub(super) gates: Vec<(usize, usize, [[Complex64; 4]; 4])>,
    pub(super) srcs: Vec<usize>,
    pub(super) high: SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]>,
}

impl Multi2qRun {
    /// Emit the run as one `Multi2q`, or as its source instructions when it is too
    /// short to batch, and start a new run. Returns whether a `Multi2q` was emitted.
    pub(super) fn flush(
        &mut self,
        source: &[Instruction],
        output: &mut Vec<Instruction>,
        tracer: &mut Tracer,
    ) -> bool {
        self.high.clear();
        if self.gates.len() < MIN_MULTI_2Q_BATCH {
            self.gates.clear();
            for src in self.srcs.drain(..) {
                output.push(source[src].clone());
                tracer.keep(src);
            }
            return false;
        }
        let mut all_qubits: SmallVec<[usize; 4]> = SmallVec::new();
        for &(q0, q1, _) in &self.gates {
            push_unique(&mut all_qubits, q0);
            push_unique(&mut all_qubits, q1);
        }
        all_qubits.sort_unstable();
        output.push(Instruction::Gate {
            gate: Gate::Multi2q(Box::new(Multi2qData {
                gates: std::mem::take(&mut self.gates),
            })),
            targets: all_qubits,
        });
        if tracer.on {
            let entries: Vec<Vec<(usize, Place)>> = self
                .srcs
                .iter()
                .map(|&src| vec![(src, Place::Plain)])
                .collect();
            tracer.batch(&entries);
        }
        self.srcs.clear();
        true
    }
}

/// Batch consecutive tileable 2q gates (`Fused2q`, `Cx`, `Swap`) into `Multi2q` for
/// cache-tiled execution.
///
/// A run of consecutive tileable gates grows while its gates fit one
/// subcube tile: at most [`MULTI_2Q_HIGH_BUDGET`] distinct qubits at or above
/// the tile's low bits. Each run of two or more gates becomes one `Multi2q`
/// that the statevector backend applies in one pass over the state. A run of one keeps
/// its original instruction, so a lone `Cx` stays on its permutation kernel.
///
/// Returns the input unchanged when no batch forms.
pub(crate) fn fuse_multi_2q_gates<'a>(
    circuit: Cow<'a, Circuit>,
    tracer: &mut Tracer,
) -> Cow<'a, Circuit> {
    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let mut run = Multi2qRun::default();
    let mut changed = false;
    let source = &circuit.instructions;

    tracer.begin();
    for (i, inst) in source.iter().enumerate() {
        match inst {
            Instruction::Gate { gate, targets } if is_tileable_2q(inst) => {
                let q0 = targets[0];
                let q1 = targets[1];
                let joined = match multi_2q_join(&run.high, q0, q1, circuit.num_qubits) {
                    Some(joined) => joined,
                    None => {
                        changed |= run.flush(source, &mut output, tracer);
                        multi_2q_join(&[], q0, q1, circuit.num_qubits)
                            .expect("one pair fits a tile")
                    }
                };
                run.high = joined;
                run.gates.push((q0, q1, gate.matrix_4x4()));
                run.srcs.push(i);
            }
            _ => {
                changed |= run.flush(source, &mut output, tracer);
                output.push(inst.clone());
                tracer.keep(i);
            }
        }
    }
    changed |= run.flush(source, &mut output, tracer);

    if changed {
        tracer.commit();
        Cow::Owned(circuit.with_instructions(output))
    } else {
        tracer.discard();
        circuit
    }
}

/// A run of Pauli rotations whose X and Y qubits fit one subcube tile.
#[derive(Default)]
pub(super) struct PauliRotRun {
    pub(super) rotations: Vec<(usize, usize, f64)>,
    pub(super) srcs: Vec<usize>,
    pub(super) high: SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]>,
}

impl PauliRotRun {
    /// Emit the run as one `MultiPauliRot`, or as its source instruction when it
    /// holds one rotation, and start a new run. Returns whether a batch was emitted.
    pub(super) fn flush(
        &mut self,
        source: &[Instruction],
        output: &mut Vec<Instruction>,
        tracer: &mut Tracer,
    ) -> bool {
        self.high.clear();
        if self.rotations.len() < 2 {
            self.rotations.clear();
            for src in self.srcs.drain(..) {
                output.push(source[src].clone());
                tracer.keep(src);
            }
            return false;
        }
        let data = MultiPauliRotData {
            rotations: std::mem::take(&mut self.rotations),
        };
        let mut support = data.support();
        let mut targets: SmallVec<[usize; 4]> = SmallVec::new();
        while support != 0 {
            targets.push(support.trailing_zeros() as usize);
            support &= support - 1;
        }
        output.push(Instruction::Gate {
            gate: Gate::MultiPauliRot(Box::new(data)),
            targets,
        });
        if tracer.on {
            let entries: Vec<Vec<(usize, Place)>> = self
                .srcs
                .iter()
                .map(|&src| vec![(src, Place::Plain)])
                .collect();
            tracer.batch(&entries);
        }
        self.srcs.clear();
        true
    }
}

/// Batch consecutive `PauliRot` gates into `MultiPauliRot` for cache-tiled execution.
///
/// A run grows while the X and Y qubits of its strings fit one subcube tile, under
/// the budget a `Multi2q` run takes. Z letters never count against it: a Z outside
/// the tile fixes one sign per tile. Returns the input unchanged when no batch forms.
pub(super) fn fuse_pauli_rot_batches<'a>(
    circuit: Cow<'a, Circuit>,
    tracer: &mut Tracer,
) -> Cow<'a, Circuit> {
    let n = circuit.num_qubits;
    let rotations = circuit
        .instructions
        .iter()
        .filter(|inst| {
            matches!(
                inst,
                Instruction::Gate {
                    gate: Gate::PauliRot(_),
                    ..
                }
            )
        })
        .count();
    if rotations < 2 || n > usize::BITS as usize {
        return circuit;
    }

    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let mut run = PauliRotRun::default();
    let mut changed = false;
    let source = &circuit.instructions;

    tracer.begin();
    for (i, inst) in source.iter().enumerate() {
        match inst {
            Instruction::Gate {
                gate: Gate::PauliRot(data),
                targets,
            } => {
                let (xmask, zmask, _) = pauli_rot_masks(targets, &data.axes);
                let xqubits = || targets.iter().copied().filter(|&q| xmask >> q & 1 == 1);
                let joined = pauli_rot_join(&run.high, xqubits(), n).or_else(|| {
                    changed |= run.flush(source, &mut output, tracer);
                    pauli_rot_join(&[], xqubits(), n)
                });
                match joined {
                    Some(joined) => {
                        run.high = joined;
                        run.rotations.push((xmask, zmask, data.theta));
                        run.srcs.push(i);
                    }
                    None => {
                        output.push(inst.clone());
                        tracer.keep(i);
                    }
                }
            }
            _ => {
                changed |= run.flush(source, &mut output, tracer);
                output.push(inst.clone());
                tracer.keep(i);
            }
        }
    }
    changed |= run.flush(source, &mut output, tracer);

    if changed {
        tracer.commit();
        Cow::Owned(circuit.with_instructions(output))
    } else {
        tracer.discard();
        circuit
    }
}

/// A run of diagonal gates bound for one `DiagonalBatch`, with the qubit components its
/// two-qubit entries join.
pub(super) struct DiagRun {
    pub(super) entries: Vec<DiagEntry>,
    pub(super) srcs: Vec<usize>,
    pub(super) used: Vec<bool>,
    pub(super) parent: Vec<usize>,
    pub(super) sizes: Vec<usize>,
}

impl DiagRun {
    pub(super) fn new(n: usize) -> Self {
        Self {
            entries: Vec::new(),
            srcs: Vec::new(),
            used: vec![false; n],
            parent: (0..n).collect(),
            sizes: vec![0; n],
        }
    }

    pub(super) fn root(&mut self, mut q: usize) -> usize {
        while self.parent[q] != q {
            self.parent[q] = self.parent[self.parent[q]];
            q = self.parent[q];
        }
        q
    }

    pub(super) fn join(&mut self, from: usize) {
        for k in from..self.entries.len() {
            match self.entries[k] {
                DiagEntry::Phase1q { qubit, .. } => self.used[qubit] = true,
                DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                    self.used[q0] = true;
                    self.used[q1] = true;
                    let (r0, r1) = (self.root(q0), self.root(q1));
                    if r0 != r1 {
                        self.parent[r0] = r1;
                    }
                }
            }
        }
    }

    /// Whether the kernel can pack the run's components into its lookup tables. Mirrors
    /// the first-fit-decreasing packing in `fill_diagonal_batch_tables`, which otherwise
    /// falls back to evaluating every entry per amplitude.
    pub(super) fn fits(&mut self) -> bool {
        self.sizes.fill(0);
        for q in 0..self.used.len() {
            if self.used[q] {
                let r = self.root(q);
                self.sizes[r] += 1;
            }
        }
        let mut components: SmallVec<[usize; 64]> =
            self.sizes.iter().copied().filter(|&len| len > 0).collect();
        components.sort_unstable_by(|a, b| b.cmp(a));
        let mut groups = [0usize; DiagonalBatchData::MAX_GROUPS];
        components.iter().all(|&len| {
            match groups
                .iter_mut()
                .find(|used| **used + len <= DiagonalBatchData::MAX_QUBITS_PER_GROUP)
            {
                Some(group) => {
                    *group += len;
                    true
                }
                None => false,
            }
        })
    }

    /// Add instruction `src` unless the run already holds a gate and the new entries
    /// would leave it ungroupable. Returns whether it was added.
    pub(super) fn admit(&mut self, gate: &Gate, targets: &[usize], src: usize) -> bool {
        let mark = self.entries.len();
        gate.push_diag_entries(targets, &mut self.entries);
        self.join(mark);
        if !self.srcs.is_empty() && !self.fits() {
            self.entries.truncate(mark);
            self.reset_components();
            self.join(0);
            return false;
        }
        self.srcs.push(src);
        true
    }

    pub(super) fn reset_components(&mut self) {
        self.used.fill(false);
        for (q, parent) in self.parent.iter_mut().enumerate() {
            *parent = q;
        }
    }

    /// Emit the run as one `DiagonalBatch`, or as its source instruction when it holds
    /// one, and start a new run. Returns whether a batch was emitted.
    pub(super) fn flush(
        &mut self,
        source: &[Instruction],
        output: &mut Vec<Instruction>,
        t: &mut Tracer,
    ) -> bool {
        if self.srcs.is_empty() {
            return false;
        }
        let batched = self.srcs.len() >= 2;
        if batched {
            t.diagonal_batch(&self.srcs, source);
            let targets: SmallVec<[usize; 4]> =
                (0..self.used.len()).filter(|&q| self.used[q]).collect();
            output.push(Instruction::Gate {
                gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData {
                    entries: std::mem::take(&mut self.entries),
                })),
                targets,
            });
        } else {
            output.push(source[self.srcs[0]].clone());
            t.keep(self.srcs[0]);
            self.entries.clear();
        }
        self.srcs.clear();
        self.reset_components();
        batched
    }
}

/// Batch runs of diagonal gates into `DiagonalBatch` instructions.
///
/// Diagonal gates commute, so a run collapses into one LUT pass. Besides the named
/// diagonal gates, a run takes the diagonal fused and batched forms earlier passes
/// emit: a diagonal `Fused2q`, `Cu`, `Multi2q` or `MultiFused`, and every `BatchPhase`
/// and `BatchRzz`. A gate on no qubit of the run is emitted ahead of it, so the run
/// keeps growing past it. A run closes before its components outgrow the kernel tables.
pub(crate) fn fuse_diagonal_batch<'a>(input: Cow<'a, Circuit>, t: &mut Tracer) -> Cow<'a, Circuit> {
    let circuit = input.as_ref();
    let insts = &circuit.instructions;
    let diag_count = insts
        .iter()
        .filter(|i| matches!(i, Instruction::Gate { gate, .. } if gate.is_diag_batchable()))
        .count();
    if diag_count < 2 {
        return input;
    }

    let mut output: Vec<Instruction> = Vec::with_capacity(insts.len());
    let mut run = DiagRun::new(circuit.num_qubits);
    let mut changed = false;
    t.begin();

    for (i, inst) in insts.iter().enumerate() {
        if let Instruction::Gate { gate, targets } = inst {
            if gate.is_diag_batchable() {
                if !run.admit(gate, targets, i) {
                    changed |= run.flush(insts, &mut output, t);
                    run.admit(gate, targets, i);
                }
                continue;
            }
            if !run.srcs.is_empty() && targets.iter().all(|&q| !run.used[q]) {
                output.push(inst.clone());
                t.keep(i);
                continue;
            }
        }
        changed |= run.flush(insts, &mut output, t);
        output.push(inst.clone());
        t.keep(i);
    }
    changed |= run.flush(insts, &mut output, t);

    if !changed {
        t.discard();
        return input;
    }
    t.commit();
    Cow::Owned(circuit.with_instructions(output))
}
