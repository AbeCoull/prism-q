//! Reverse sweep through a folded contraction.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::{BLOCK, BLOCK_BITS, FoldPlan, FoldWorkspace, GateTables, ONE, Step, ZERO};
use super::{contract, fill_low, gate_entry, gather};

/// Every message of one contraction with its adjoint, and the gate tables of each step,
/// each kind laid end to end in step order.
#[derive(Default)]
pub(super) struct Tape {
    /// Where the message and the gate table of each step start.
    starts: Vec<(usize, usize)>,
    messages: Vec<Complex64>,
    adjoints: Vec<Complex64>,
    gates: Vec<Complex64>,
    gate_adjoint: Vec<Complex64>,
    /// Derivative of the expectation with respect to each entry of the gate tables, all zero
    /// between contractions.
    entries: Vec<[Complex64; 4]>,
}

/// Size a buffer to `len` zeros without holding more than it has ever needed.
fn reset(buffer: &mut Vec<Complex64>, len: usize) {
    buffer.clear();
    if buffer.capacity() < len {
        // Freed first, so the old and the new buffer are never held together.
        *buffer = Vec::new();
        buffer.reserve_exact(len);
    }
    buffer.resize(len, ZERO);
}

impl FoldPlan {
    /// The expectation, adding its derivatives by angle into `beta_grad` and `gamma_grad`.
    ///
    /// The sum is linear in each factor, so the adjoint of a factor is the sum with that
    /// factor left out. No step divides by a value that could be zero.
    pub(in crate::engines::chronos) fn eval_and_grad(
        &self,
        tables: &GateTables,
        weights: &[f64],
        ws: &mut FoldWorkspace,
        beta_grad: &mut [f64],
        gamma_grad: &mut [f64],
    ) -> Complex64 {
        let FoldWorkspace { low, tape, .. } = ws;
        let (mut messages, mut gates) = (0, 0);
        tape.starts.clear();
        for step in &self.steps {
            tape.starts.push((messages, gates));
            messages += 1 << step.out_bits;
            gates += step.gate_entries();
        }
        reset(&mut tape.messages, messages);
        reset(&mut tape.adjoints, messages);
        reset(&mut tape.gates, gates);
        tape.entries.resize(tables.values.len(), [ZERO; 4]);
        let starts = &tape.starts;

        for (step, &(start, gate)) in self.steps.iter().zip(starts) {
            let gates = &mut tape.gates[gate..gate + step.gate_entries()];
            step.write_gates(tables, gates);
            let (written, out) = tape.messages.split_at_mut(start);
            let inputs = step.inputs(gates, written, starts);
            contract(&inputs, &mut out[..1 << step.out_bits], low, false);
        }

        // Disconnected parts of the cone end in one scalar each.
        let ends: Vec<usize> = (self.steps.iter().zip(starts))
            .filter(|(step, _)| step.out_bits == 0)
            .map(|(_, &(start, _))| start)
            .collect();
        let total = ends.iter().fold(ONE, |p, &at| p * tape.messages[at]);
        for &at in &ends {
            let others = ends.iter().filter(|&&other| other != at);
            tape.adjoints[at] = others.fold(ONE, |p, &other| p * tape.messages[other]);
        }

        for (step, &(start, gate)) in self.steps.iter().zip(starts).rev() {
            let gates = &tape.gates[gate..gate + step.gate_entries()];
            let inputs = step.inputs(gates, &tape.messages, starts);
            fill_low(&inputs, low);
            let (earlier, this) = tape.adjoints.split_at_mut(start);
            let this = &this[..1 << step.out_bits];
            reset(&mut tape.gate_adjoint, gates.len());
            spread(&inputs, 0, this, low, &mut tape.gate_adjoint);
            for (k, read) in step.messages.iter().enumerate() {
                let target = &mut earlier[starts[read.step as usize].0..];
                spread(&inputs, k + 1, this, low, target);
            }

            for (k, &(label, position)) in step.gates.iter().enumerate() {
                let shift = step.column_shift(position);
                for (i, &adjoint) in tape.gate_adjoint.iter().enumerate() {
                    let half = if step.halve { 0.5 } else { 1.0 };
                    let mut rest = adjoint * half;
                    for (j, &(label, position)) in step.gates.iter().enumerate() {
                        if j != k {
                            let entry = gate_entry(i, step.column_shift(position));
                            rest *= tables.values[label as usize][entry];
                        }
                    }
                    tape.entries[label as usize][gate_entry(i, shift)] += rest;
                }
            }
        }
        let classes = &self.classes;
        tables.pull_back(&tape.entries, classes, weights, beta_grad, gamma_grad);
        for &(label, _) in self.steps.iter().flat_map(|step| &step.gates) {
            tape.entries[label as usize] = [ZERO; 4];
        }
        total
    }
}

impl Step {
    /// Its gate table and the messages it reads, each with the scope bits that index it.
    fn inputs<'a>(
        &self,
        gates: &'a [Complex64],
        messages: &'a [Complex64],
        starts: &[(usize, usize)],
    ) -> SmallVec<[(&'a [Complex64], u64); 4]> {
        let mut inputs = SmallVec::new();
        inputs.push((gates, self.gate_mask));
        for read in &self.messages {
            inputs.push((&messages[starts[read.step as usize].0..], read.mask));
        }
        inputs
    }
}

/// Add the adjoint of a step's output, times every input but `skip`, into the adjoint of
/// input `skip`.
fn spread(
    inputs: &[(&[Complex64], u64)],
    skip: usize,
    adjoint: &[Complex64],
    low: &[[u32; BLOCK]],
    target: &mut [Complex64],
) {
    for (b, adjoint) in adjoint.chunks(BLOCK).enumerate() {
        let base = (b as u64) << BLOCK_BITS;
        let mut pairs = [[ZERO; 2]; BLOCK];
        for (pair, &a) in pairs.iter_mut().zip(adjoint) {
            *pair = [a; 2];
        }
        for (k, (&(input, mask), low)) in inputs.iter().zip(low).enumerate() {
            if k == skip {
                continue;
            }
            let input = &input[2 * gather(base, mask)..];
            for (pair, &at) in pairs.iter_mut().zip(low).take(adjoint.len()) {
                pair[0] *= input[at as usize];
                pair[1] *= input[at as usize + 1];
            }
        }
        let target = &mut target[2 * gather(base, inputs[skip].1)..];
        for (pair, &at) in pairs.iter().zip(&low[skip]).take(adjoint.len()) {
            target[at as usize] += pair[0];
            target[at as usize + 1] += pair[1];
        }
    }
}
