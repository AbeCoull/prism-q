//! Controlled-phase batching passes: [`fuse_controlled_phases`] emits
//! [`Gate::BatchPhase`], [`batch_post_phase_1q`] re-batches trailing 1q runs.
//! The pass pipeline lives in [`crate::circuit::fusion`].

use std::borrow::Cow;
use std::collections::HashMap;

use num_complex::Complex64;

use crate::circuit::replay::{Place, Tracer};
use crate::circuit::{Circuit, Instruction, SmallVec, smallvec};
use crate::gates::{BatchPhaseData, Gate, MultiFusedData};

const MIN_BATCH_PHASES: usize = 2;

struct PhaseTrace<'a> {
    tracer: &'a mut Tracer,
    sources: HashMap<(usize, usize), Vec<(usize, Place)>>,
}

type PhaseVec = SmallVec<[(usize, Complex64); 8]>;
type TargetUserVec = SmallVec<[usize; 8]>;
type PendingPhaseVec = Vec<Option<PhaseVec>>;

fn is_controlled_phase_2q(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Gate { gate, .. }
            if gate.controlled_phase().is_some() && gate.num_qubits() == 2
    )
}

fn remove_target_user(target_users: &mut [TargetUserVec], target: usize, control: usize) {
    target_users[target].retain(|c| *c != control);
}

fn emit_phase_chain(
    control: usize,
    phases: PhaseVec,
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    trace: &mut PhaseTrace<'_>,
) {
    // Every entry is diagonal on the same control, so a chain longer than the
    // kernel group tables hold splits into consecutive batches.
    if phases.len() > BatchPhaseData::MAX_PHASES {
        for chunk in phases.chunks(BatchPhaseData::MAX_PHASES) {
            emit_phase_batch(control, PhaseVec::from_slice(chunk), output, changed, trace);
        }
        return;
    }
    emit_phase_batch(control, phases, output, changed, trace);
}

fn emit_phase_batch(
    control: usize,
    phases: PhaseVec,
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    trace: &mut PhaseTrace<'_>,
) {
    if trace.tracer.on {
        let entries: Vec<_> = phases
            .iter()
            .map(|&(target, _)| {
                trace
                    .sources
                    .remove(&(control.min(target), control.max(target)))
                    .expect("pending phase provenance")
            })
            .collect();
        if phases.len() >= MIN_BATCH_PHASES {
            trace.tracer.batch(&entries);
        } else {
            for entry in entries {
                trace.tracer.merge(&entry);
            }
        }
    }
    if phases.len() >= MIN_BATCH_PHASES {
        let mut targets: SmallVec<[usize; 4]> = SmallVec::with_capacity(1 + phases.len());
        targets.push(control);
        targets.extend(phases.iter().map(|&(target, _)| target));
        output.push(Instruction::Gate {
            gate: Gate::BatchPhase(Box::new(BatchPhaseData { phases })),
            targets,
        });
        *changed = true;
        return;
    }

    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    for (target, phase) in phases {
        output.push(Instruction::Gate {
            gate: Gate::cu([[one, zero], [zero, phase]]),
            targets: smallvec![control, target],
        });
    }
}

fn flush_phase_control(
    control: usize,
    pending: &mut [Option<PhaseVec>],
    target_users: &mut [TargetUserVec],
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    trace: &mut PhaseTrace<'_>,
) {
    if let Some([(target, _)]) = pending[control].as_deref() {
        let target = *target;
        if flush_lone_phases_on(target, pending, target_users, output, changed, trace) {
            return;
        }
    }
    let Some(phases) = pending[control].take() else {
        return;
    };
    for &(target, _) in &phases {
        remove_target_user(target_users, target, control);
    }
    emit_phase_chain(control, phases, output, changed, trace);
}

/// Emit every pending single-phase chain on `target` as one batch rooted on `target`,
/// when there are at least two. A controlled phase is symmetric in its qubits, so the
/// chains that would each emit a lone `Cu` share one pass. Returns whether it emitted.
fn flush_lone_phases_on(
    target: usize,
    pending: &mut [Option<PhaseVec>],
    target_users: &mut [TargetUserVec],
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    trace: &mut PhaseTrace<'_>,
) -> bool {
    let is_lone =
        |chain: &Option<PhaseVec>| matches!(chain.as_deref(), Some([(t, _)]) if *t == target);
    let lone = target_users[target]
        .iter()
        .filter(|&&user| is_lone(&pending[user]))
        .count();
    if lone < MIN_BATCH_PHASES {
        return false;
    }
    let mut re_rooted: PhaseVec = SmallVec::new();
    target_users[target].retain(|user| {
        if !is_lone(&pending[*user]) {
            return true;
        }
        let phases = pending[*user].take().expect("a lone chain is pending");
        re_rooted.push((*user, phases[0].1));
        false
    });
    emit_phase_chain(target, re_rooted, output, changed, trace);
    true
}

fn push_pending_phase(
    control: usize,
    target: usize,
    phase: Complex64,
    pending: &mut [Option<PhaseVec>],
    target_users: &mut [TargetUserVec],
) {
    // The kernel indexes one bit per distinct target, so a repeated pair has to
    // fold into the entry already there rather than push a second one.
    match &mut pending[control] {
        Some(v) => {
            if let Some(entry) = v.iter_mut().find(|(t, _)| *t == target) {
                entry.1 *= phase;
                return;
            }
            v.push((target, phase));
        }
        slot => *slot = Some(smallvec![(target, phase)]),
    }
    target_users[target].push(control);
}

fn flush_phase_target_conflicts(
    target: usize,
    pending: &mut [Option<PhaseVec>],
    target_users: &mut [TargetUserVec],
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    trace: &mut PhaseTrace<'_>,
) {
    let controls = std::mem::take(&mut target_users[target]);
    if controls.is_empty() {
        return;
    }

    let mut re_rooted: PhaseVec = SmallVec::new();
    for control in controls {
        let Some(phases) = pending[control].take() else {
            continue;
        };
        let mut kept: PhaseVec = SmallVec::new();
        for (phase_target, phase) in phases {
            if phase_target == target {
                re_rooted.push((control, phase));
            } else {
                kept.push((phase_target, phase));
            }
        }
        if !kept.is_empty() {
            pending[control] = Some(kept);
        }
    }

    if !re_rooted.is_empty() {
        emit_phase_chain(target, re_rooted, output, changed, trace);
    }
}

fn flush_phase_qubits_in_use(
    qs: &[usize],
    diagonal_only: bool,
    pending: &mut [Option<PhaseVec>],
    target_users: &mut [TargetUserVec],
    output: &mut Vec<Instruction>,
    changed: &mut bool,
    trace: &mut PhaseTrace<'_>,
) {
    for &q in qs {
        flush_phase_control(q, pending, target_users, output, changed, trace);
    }
    if diagonal_only {
        return;
    }
    for &q in qs {
        flush_phase_target_conflicts(q, pending, target_users, output, changed, trace);
    }
}

/// Split every `BatchPhase` back into its controlled phases, so the passes that read an
/// instruction's qubits from its targets see the phase qubits a `BatchPhase` omits.
/// Returns the input unchanged when it holds none. A traced template bails, since the
/// split gates have no recipe of their own.
pub(super) fn split_batch_phases<'a>(circuit: &'a Circuit, t: &mut Tracer) -> Cow<'a, Circuit> {
    let is_batch_phase = |inst: &Instruction| {
        matches!(
            inst,
            Instruction::Gate {
                gate: Gate::BatchPhase(_),
                ..
            }
        )
    };
    if !circuit.instructions.iter().any(is_batch_phase) {
        return Cow::Borrowed(circuit);
    }

    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    t.begin();
    for (i, inst) in circuit.instructions.iter().enumerate() {
        let Instruction::Gate {
            gate: Gate::BatchPhase(data),
            targets,
        } = inst
        else {
            output.push(inst.clone());
            t.keep(i);
            continue;
        };
        for &(target, phase) in &data.phases {
            output.push(Instruction::Gate {
                gate: Gate::cu([[one, zero], [zero, phase]]),
                targets: smallvec![targets[0], target],
            });
            t.keep(i);
        }
    }
    t.bail();
    t.commit();
    Cow::Owned(circuit.with_instructions(output))
}

/// Returns the input unchanged unless at least one `BatchPhase` is emitted.
pub fn fuse_controlled_phases<'a>(circuit: Cow<'a, Circuit>, t: &mut Tracer) -> Cow<'a, Circuit> {
    if !circuit.instructions.iter().any(is_controlled_phase_2q) {
        return circuit;
    }

    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let n = circuit.num_qubits;
    let mut pending: PendingPhaseVec = (0..n).map(|_| None).collect();
    let mut target_users: Vec<TargetUserVec> = (0..n).map(|_| SmallVec::new()).collect();
    let mut changed = false;
    t.begin();
    let mut trace = PhaseTrace {
        tracer: t,
        sources: HashMap::new(),
    };

    for (i, inst) in circuit.instructions.iter().enumerate() {
        match inst {
            Instruction::Gate { gate, targets } => {
                if let Some(phase) = gate.controlled_phase()
                    && gate.num_qubits() == 2
                {
                    let control = targets[0];
                    let target = targets[1];
                    trace.tracer.guard_phase(i);
                    // Incoming cphase on target, its action depends on
                    // the current diagonal-frame phase of `target`, so
                    // any pending control chain on `target` must flush first.
                    flush_phase_qubits_in_use(
                        std::slice::from_ref(&target),
                        true,
                        &mut pending,
                        &mut target_users,
                        &mut output,
                        &mut changed,
                        &mut trace,
                    );
                    if trace.tracer.on {
                        trace
                            .sources
                            .entry((control.min(target), control.max(target)))
                            .or_default()
                            .push((i, Place::Plain));
                    }
                    push_pending_phase(control, target, phase, &mut pending, &mut target_users);
                    continue;
                }
                let diagonal_only = gate.num_qubits() == 1 && gate.is_diagonal_1q();
                flush_phase_qubits_in_use(
                    targets,
                    diagonal_only,
                    &mut pending,
                    &mut target_users,
                    &mut output,
                    &mut changed,
                    &mut trace,
                );
                output.push(inst.clone());
                trace.tracer.keep(i);
            }
            Instruction::Measure { qubit, .. } | Instruction::Reset { qubit } => {
                flush_phase_qubits_in_use(
                    std::slice::from_ref(qubit),
                    false,
                    &mut pending,
                    &mut target_users,
                    &mut output,
                    &mut changed,
                    &mut trace,
                );
                output.push(inst.clone());
                trace.tracer.keep(i);
            }
            Instruction::Barrier { qubits } | Instruction::Save { qubits, .. } => {
                flush_phase_qubits_in_use(
                    qubits,
                    false,
                    &mut pending,
                    &mut target_users,
                    &mut output,
                    &mut changed,
                    &mut trace,
                );
                output.push(inst.clone());
                trace.tracer.keep(i);
            }
            Instruction::Region(region) => {
                flush_phase_qubits_in_use(
                    region.qubits(),
                    false,
                    &mut pending,
                    &mut target_users,
                    &mut output,
                    &mut changed,
                    &mut trace,
                );
                output.push(inst.clone());
                trace.tracer.keep(i);
            }
            Instruction::Conditional { targets, .. } => {
                flush_phase_qubits_in_use(
                    targets,
                    false,
                    &mut pending,
                    &mut target_users,
                    &mut output,
                    &mut changed,
                    &mut trace,
                );
                output.push(inst.clone());
                trace.tracer.keep(i);
            }
        }
    }

    for q in 0..n {
        flush_phase_control(
            q,
            &mut pending,
            &mut target_users,
            &mut output,
            &mut changed,
            &mut trace,
        );
    }

    if changed {
        trace.tracer.commit();
        Cow::Owned(circuit.with_instructions(output))
    } else {
        trace.tracer.discard();
        circuit
    }
}

fn is_batchable_1q(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Gate { gate, .. } if gate.try_matrix_2x2().is_some()
    )
}

pub(crate) fn batch_post_phase_1q<'a>(
    circuit: Cow<'a, Circuit>,
    t: &mut Tracer,
) -> Cow<'a, Circuit> {
    let mut max_run = 0usize;
    let mut run = 0usize;
    for inst in &circuit.instructions {
        if is_batchable_1q(inst) {
            run += 1;
            max_run = max_run.max(run);
        } else {
            run = 0;
        }
    }
    if max_run < 2 {
        return circuit;
    }

    let mut output: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len());
    let mut pending: Vec<(usize, [[Complex64; 2]; 2])> = Vec::new();
    let mut pending_src: Vec<(usize, Place)> = Vec::new();
    t.begin();

    let flush = |pending: &mut Vec<(usize, [[Complex64; 2]; 2])>,
                 pending_src: &mut Vec<(usize, Place)>,
                 output: &mut Vec<Instruction>,
                 t: &mut Tracer| {
        if pending.len() >= 2 {
            let (data, entries) = MultiFusedData::fold_with_sources(
                std::mem::take(pending),
                if t.on { pending_src.as_slice() } else { &[] },
            );
            pending_src.clear();
            if data.gates.len() == 1 {
                let (q, mat) = data.gates[0];
                output.push(Instruction::Gate {
                    gate: Gate::Fused(Box::new(mat)),
                    targets: smallvec![q],
                });
                if t.on {
                    if entries[0].len() == 1 {
                        t.keep(entries[0][0].0);
                    } else {
                        t.merge(&entries[0]);
                    }
                }
            } else {
                let mut targets: SmallVec<[usize; 4]> =
                    data.gates.iter().map(|&(q, _)| q).collect();
                targets.sort_unstable();
                output.push(Instruction::Gate {
                    gate: Gate::MultiFused(Box::new(data)),
                    targets,
                });
                if t.on {
                    t.batch(&entries);
                }
            }
        } else {
            for (k, (q, mat)) in pending.drain(..).enumerate() {
                output.push(Instruction::Gate {
                    gate: Gate::Fused(Box::new(mat)),
                    targets: smallvec![q],
                });
                if t.on {
                    t.keep(pending_src[k].0);
                }
            }
            pending_src.clear();
        }
    };

    for (i, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { gate, targets } = inst
            && let Some(mat) = gate.try_matrix_2x2()
        {
            pending.push((targets[0], mat));
            if t.on {
                pending_src.push((i, Place::Plain));
            }
        } else {
            flush(&mut pending, &mut pending_src, &mut output, t);
            output.push(inst.clone());
            t.keep(i);
        }
    }

    flush(&mut pending, &mut pending_src, &mut output, t);
    t.commit();

    Cow::Owned(circuit.with_instructions(output))
}
