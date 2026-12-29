//! Single-shot noisy evolution, noise-slot walking, and specialized MPS and GPU paths.

use std::marker::PhantomData;

use num_complex::Complex64;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use crate::backend::Backend;
use crate::backend::mps::MpsBackend;
use crate::circuit::noise::ReadoutError;
use crate::circuit::{Circuit, Instruction};
use crate::error::Result;
use crate::gates::Gate;

use super::channels::draw_two_qubit_depolarizing;
use super::channels::{
    EventApplier, NoiseEvents, ShotMemory, apply_memory_event, apply_memory_instruction,
    apply_noise_event, apply_two_qubit_depolarizing,
};
use super::prepared::TWO_QUBIT_PAULIS;
use super::prepared::{
    MemorySpec, P1_HEADROOM, PauliOp, PreparedChannel, PreparedEvent, PreparedNoise, ShotReadout,
    apply_pauli_op, apply_readout_errors, flip_written_bit,
};

/// One shot's pass over a circuit and its noise slots, driven by
/// [`walk_noise_slots`].
pub(crate) trait SlotWalk {
    /// The classical bits, current for a guard to read.
    fn classical(&mut self) -> Result<&[bool]>;
    /// Apply an instruction other than a region, whose body the walk descends
    /// into itself.
    fn apply(&mut self, instruction: &Instruction) -> Result<()>;
    /// Fire the events of [`crate::sim::noise::NoiseModel::after_gate`] slot `slot`.
    fn fire(&mut self, slot: usize) -> Result<()>;
    /// Delimit a lookahead window starting at `start` in `list` and return its
    /// exclusive end index. Default processes the whole slice at once.
    fn prepare_window(&mut self, list: &[Instruction], _start: usize) -> Result<usize> {
        Ok(list.len())
    }
}

/// Run `circuit.instructions[from..]` in execution order under a model laying
/// out guarded slots, firing each slot after its instruction and a guarded
/// body's slots only when the body runs. See
/// [`crate::sim::noise::NoiseModel::after_gate`].
pub(crate) fn walk_noise_slots(
    circuit: &Circuit,
    from: usize,
    walk: &mut impl SlotWalk,
) -> Result<()> {
    let nested = circuit.instructions.len() + circuit.guarded_noise_slots_before(from);
    walk_slot_list(&circuit.instructions[from..], from, nested, walk)
}

fn walk_slot_list(
    list: &[Instruction],
    base: usize,
    mut nested: usize,
    walk: &mut impl SlotWalk,
) -> Result<()> {
    let mut start = 0;
    while start < list.len() {
        let end = walk.prepare_window(list, start)?;
        for (offset, instruction) in list[start..end].iter().enumerate() {
            let index = start + offset;
            match instruction {
                Instruction::Region(region) => {
                    if region.condition().evaluate(walk.classical()?) {
                        walk_region_body(region, nested, walk)?;
                    }
                    nested += region.noise_slots();
                }
                Instruction::Conditional { condition, .. } => {
                    let taken = condition.evaluate(walk.classical()?);
                    walk.apply(instruction)?;
                    if taken {
                        walk.fire(nested)?;
                    }
                    nested += 1;
                }
                _ => walk.apply(instruction)?,
            }
            walk.fire(base + index)?;
        }
        start = end;
    }
    Ok(())
}

#[inline(never)]
fn walk_region_body(
    region: &crate::circuit::GuardedRegion,
    base: usize,
    walk: &mut impl SlotWalk,
) -> Result<()> {
    walk_slot_list(region.body(), base, base + region.body().len(), walk)
}

/// A trajectory over a model with guarded slots, firing each event through `A`.
struct TrajectoryWalk<'a, A> {
    backend: &'a mut dyn Backend,
    noise: &'a PreparedNoise,
    readout: &'a [Option<ReadoutError>],
    rng: &'a mut ChaCha8Rng,
    events: PhantomData<A>,
}

impl<A: EventApplier> SlotWalk for TrajectoryWalk<'_, A> {
    fn classical(&mut self) -> Result<&[bool]> {
        self.backend.sync_deferred_measurements()?;
        Ok(self.backend.classical_results())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        self.backend.apply(instruction)?;
        flip_written_bit(self.backend, instruction, self.readout, self.rng)
    }

    fn fire(&mut self, slot: usize) -> Result<()> {
        for event in self.noise.laid_out_slot(slot) {
            A::apply(self.backend, event, self.rng)?;
        }
        Ok(())
    }

    fn prepare_window(&mut self, list: &[Instruction], start: usize) -> Result<usize> {
        self.backend.prepare_window(list, start)
    }
}

/// [`TrajectoryWalk`] on the per-shot memory path.
struct MemoryWalk<'a> {
    backend: &'a mut dyn Backend,
    noise: &'a PreparedNoise,
    memory: &'a mut ShotMemory,
    readout: &'a [Option<ReadoutError>],
    rng: &'a mut ChaCha8Rng,
}

impl SlotWalk for MemoryWalk<'_> {
    fn classical(&mut self) -> Result<&[bool]> {
        Ok(self.backend.classical_results())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        apply_memory_instruction(self.backend, instruction, self.memory, self.rng)?;
        flip_written_bit(self.backend, instruction, self.readout, self.rng)
    }

    fn fire(&mut self, slot: usize) -> Result<()> {
        for event in self.noise.laid_out_slot(slot) {
            apply_memory_event(self.backend, event, self.memory, self.rng)?;
        }
        Ok(())
    }

    fn prepare_window(&mut self, list: &[Instruction], start: usize) -> Result<usize> {
        self.backend.prepare_window(list, start)
    }
}

/// [`run_trajectory_shot`] for a model with per-shot memory, also returning
/// which qubits leaked at any point of the shot (empty without leakage).
fn run_memory_shot(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    readout: &ShotReadout,
    spec: MemorySpec,
    rng: &mut ChaCha8Rng,
) -> Result<(Vec<bool>, Vec<bool>)> {
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    let mut memory = ShotMemory::new(circuit.num_qubits, spec, rng);
    evolve_with_memory(backend, circuit, noise, &mut memory, &readout.at_write, rng)?;
    let mut results = backend.classical_results().to_vec();
    apply_readout_errors(&mut results, &readout.record, rng);
    Ok((results, memory.ever_leaked))
}

/// [`evolve_noisy`] from the first instruction on the memory path, reading and
/// updating the leak flags and drift `memory` holds for the rest of the shot, and
/// flipping each measured bit at its `readout` rate as the measurement writes it.
pub(crate) fn evolve_with_memory(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    memory: &mut ShotMemory,
    readout: &[Option<ReadoutError>],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if readout.is_empty() && noise.num_slots() == circuit.instructions.len() {
        let mut start = 0;
        while start < circuit.instructions.len() {
            let end = backend.prepare_window(&circuit.instructions, start)?;
            for (instr, events) in circuit.instructions[start..end]
                .iter()
                .zip(noise.slots_from(start))
            {
                apply_memory_instruction(backend, instr, memory, rng)?;
                for event in events {
                    apply_memory_event(backend, event, memory, rng)?;
                }
            }
            start = end;
        }
        return Ok(());
    }
    let mut walk = MemoryWalk {
        backend,
        noise,
        memory,
        readout,
        rng,
    };
    walk_noise_slots(circuit, 0, &mut walk)
}

/// One trajectory on the path `memory` selects: its record, and the qubits it
/// leaked when the model carries leakage.
pub(super) fn run_shot(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    readout: &ShotReadout,
    memory: Option<MemorySpec>,
    fused_clean: Option<&Circuit>,
    rng: &mut ChaCha8Rng,
) -> Result<(Vec<bool>, Vec<bool>)> {
    match memory {
        None => Ok((
            run_trajectory_shot_with_clean(backend, circuit, noise, readout, fused_clean, rng)?,
            Vec::new(),
        )),
        Some(spec) => run_memory_shot(backend, circuit, noise, readout, spec, rng),
    }
}

/// `readout` comes from [`ShotReadout::new`] for this `circuit`.
#[cfg(test)]
pub(crate) fn run_trajectory_shot(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    readout: &ShotReadout,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<bool>> {
    run_trajectory_shot_with_clean(backend, circuit, noise, readout, None, rng)
}

fn run_trajectory_shot_with_clean(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    readout: &ShotReadout,
    fused_clean: Option<&Circuit>,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<bool>> {
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    evolve_noisy_with_clean(
        backend,
        circuit,
        noise,
        0,
        &readout.at_write,
        fused_clean,
        rng,
    )?;
    let mut results = backend.classical_results().to_vec();
    apply_readout_errors(&mut results, &readout.record, rng);
    Ok(results)
}

/// Run a trajectory from instruction `from` on a `backend` holding its state
/// before `from`, with `rng` advanced past the events before it, and return its
/// record.
pub(super) fn finish_trajectory(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    readout: &ShotReadout,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<bool>> {
    evolve_noisy(backend, circuit, noise, from, &readout.at_write, rng)?;
    let mut results = backend.classical_results().to_vec();
    apply_readout_errors(&mut results, &readout.record, rng);
    Ok(results)
}

/// Fuse a unitary host statevector circuit once before a trajectory loop so
/// clean shots reuse the fused stream without fusing on every shot.
pub(super) fn pre_fuse_clean(backend: &dyn Backend, circuit: &Circuit) -> Option<Circuit> {
    let crate::backend::BackendRef::Statevector(sv) = backend.backend_ref() else {
        return None;
    };
    if circuit.num_qubits < crate::circuit::fusion::MIN_QUBITS_FOR_FUSION
        || sv.is_gpu_configured()
        || !circuit
            .instructions
            .iter()
            .all(|inst| matches!(inst, Instruction::Gate { .. } | Instruction::Barrier { .. }))
    {
        return None;
    }
    let expanded = crate::backend::expand_for_backend(backend, circuit);
    Some(crate::backend::fuse_for_backend(backend, &expanded).into_owned())
}

/// Apply `circuit.instructions[from..]` to the state `backend` holds, firing each
/// slot of `noise` after its instruction and flipping each measured bit at its
/// `readout` rate as the measurement writes it. `noise` holds no per-shot memory
/// channel.
///
/// Measurement outcomes stay on the device between the reads that need them: a
/// conditional or region guard, a readout flip, a branch decided on the host, and the
/// end of the run.
pub(crate) fn evolve_noisy(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    readout: &[Option<ReadoutError>],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    evolve_noisy_with_clean(backend, circuit, noise, from, readout, None, rng)
}

pub(super) fn evolve_noisy_with_clean(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    readout: &[Option<ReadoutError>],
    fused_clean: Option<&Circuit>,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    backend.begin_deferred_measurements(measurement_count(&circuit.instructions[from..]))?;
    #[cfg(feature = "gpu")]
    if readout.is_empty()
        && noise.num_slots() == circuit.instructions.len()
        && backend.placement() == crate::metadata::Placement::Device
        && matches!(
            backend.backend_ref(),
            crate::backend::BackendRef::Statevector(_)
        )
    {
        let evolved = evolve_noisy_gpu_tiled(backend, circuit, noise, from, rng);
        return evolved.and(backend.end_deferred_measurements());
    }
    if readout.is_empty()
        && noise.num_slots() == circuit.instructions.len()
        && (fused_clean.is_some() || circuit.num_qubits >= HOST_TRAJ_REFUSE_MIN_QUBITS)
        && backend.placement() == crate::metadata::Placement::Host
        && matches!(
            backend.backend_ref(),
            crate::backend::BackendRef::Statevector(_)
        )
    {
        let evolved = evolve_noisy_host_fused(backend, circuit, noise, from, fused_clean, rng);
        return evolved.and(backend.end_deferred_measurements());
    }
    if readout.is_empty()
        && noise.num_slots() == circuit.instructions.len()
        && let Some(mps) = backend.as_mps_mut()
    {
        let evolved = evolve_noisy_mps(mps, circuit, noise, from, rng);
        return evolved.and(backend.end_deferred_measurements());
    }
    let evolved = evolve_noisy_eager::<NoiseEvents>(backend, circuit, noise, from, readout, rng);
    evolved.and(backend.end_deferred_measurements())
}

fn is_mps_1q_unitary(instr: &Instruction) -> bool {
    matches!(
        instr,
        Instruction::Gate {
            gate: Gate::Id
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::T
                | Gate::Tdg
                | Gate::SX
                | Gate::SXdg
                | Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rz(_)
                | Gate::P(_)
                | Gate::Fused(_),
            ..
        }
    )
}

fn slot_is_1q_pauli_only(events: &[PreparedEvent]) -> bool {
    events.iter().all(|e| {
        matches!(
            e.channel,
            PreparedChannel::Identity | PreparedChannel::Pauli(_)
        )
    })
}

fn next_center_destination(
    mps: &MpsBackend,
    instructions: &[Instruction],
    from: usize,
) -> Option<usize> {
    for instr in &instructions[from..] {
        match instr {
            Instruction::Barrier { .. } => continue,
            Instruction::Gate { targets, .. } if targets.len() == 2 => {
                let s0 = mps.site_for_qubit(targets[0]);
                let s1 = mps.site_for_qubit(targets[1]);
                let left = s0.min(s1);
                return Some(match mps.center_site() {
                    Some(c) if c > left => left + 1,
                    _ => left,
                });
            }
            Instruction::Measure { qubit, .. } | Instruction::Reset { qubit } => {
                return Some(mps.site_for_qubit(*qubit));
            }
            _ => return None,
        }
    }
    None
}

fn evolve_noisy_mps(
    mps: &mut MpsBackend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let instructions = &circuit.instructions;
    let mut pending_sites: Vec<usize> = Vec::new();
    let mut idx = from;
    while idx < instructions.len() {
        if mps.uses_projective_depolarizing()
            && is_mps_1q_unitary(&instructions[idx])
            && slot_is_1q_pauli_only(noise.slot(idx))
        {
            let mut end = idx + 1;
            while end < instructions.len()
                && is_mps_1q_unitary(&instructions[end])
                && slot_is_1q_pauli_only(noise.slot(end))
            {
                end += 1;
            }
            pending_sites.clear();
            for (instr, events) in instructions[idx..end].iter().zip(noise.slots_from(idx)) {
                mps.apply(instr)?;
                for event in events {
                    if let PreparedChannel::Pauli(thresholds) = &event.channel {
                        let qubit = event.qubits[0];
                        if let Some((q_reset, rx, ry, rz)) = thresholds.depolarizing_parts() {
                            let r: f64 = rand::RngExt::random(rng);
                            if r < q_reset {
                                pending_sites.push(mps.site_for_qubit(qubit));
                            } else if r < q_reset + rx {
                                apply_pauli_op(mps, qubit, PauliOp::X)?;
                            } else if r < q_reset + rx + ry {
                                apply_pauli_op(mps, qubit, PauliOp::Y)?;
                            } else if r < q_reset + rx + ry + rz {
                                apply_pauli_op(mps, qubit, PauliOp::Z)?;
                            }
                        } else if let Some(op) = thresholds.draw(rng) {
                            apply_pauli_op(mps, qubit, op)?;
                        }
                    }
                }
            }
            if !pending_sites.is_empty() {
                let next_site = next_center_destination(mps, instructions, end);
                mps.flush_pending_depolarizing_1q(&mut pending_sites, next_site, rng)?;
            }
            idx = end;
            continue;
        }

        mps.apply(&instructions[idx])?;
        let events = noise.slot(idx);
        if mps.uses_projective_depolarizing() && !events.is_empty() {
            if events.len() >= 2 && slot_is_1q_pauli_only(events) {
                pending_sites.clear();
                for event in events {
                    if let PreparedChannel::Pauli(thresholds) = &event.channel {
                        let qubit = event.qubits[0];
                        if let Some((q_reset, rx, ry, rz)) = thresholds.depolarizing_parts() {
                            let r: f64 = rand::RngExt::random(rng);
                            if r < q_reset {
                                pending_sites.push(mps.site_for_qubit(qubit));
                            } else if r < q_reset + rx {
                                apply_pauli_op(mps, qubit, PauliOp::X)?;
                            } else if r < q_reset + rx + ry {
                                apply_pauli_op(mps, qubit, PauliOp::Y)?;
                            } else if r < q_reset + rx + ry + rz {
                                apply_pauli_op(mps, qubit, PauliOp::Z)?;
                            }
                        } else if let Some(op) = thresholds.draw(rng) {
                            apply_pauli_op(mps, qubit, op)?;
                        }
                    }
                }
                if !pending_sites.is_empty() {
                    let next_site = next_center_destination(mps, instructions, idx + 1);
                    mps.flush_pending_depolarizing_1q(&mut pending_sites, next_site, rng)?;
                }
            } else {
                for event in events {
                    if let PreparedChannel::PauliPair { p, branch_width } = &event.channel {
                        let [q0, q1] = event.qubits;
                        let next_site = next_center_destination(mps, instructions, idx + 1);
                        if let Some(res) =
                            mps.try_depolarizing_2q_toward(q0, q1, *p, next_site, rng)
                        {
                            res?;
                        } else {
                            apply_two_qubit_depolarizing(mps, [q0, q1], *p, *branch_width, rng)?;
                        }
                    } else {
                        apply_noise_event(mps, event, rng)?;
                    }
                }
            }
        } else {
            for event in events {
                apply_noise_event(mps, event, rng)?;
            }
        }
        idx += 1;
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn evolve_noisy_gpu_tiled(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let mut span: Vec<Instruction> = Vec::new();
    let flush = |backend: &mut dyn Backend, span: &mut Vec<Instruction>| -> Result<()> {
        if span.is_empty() {
            return Ok(());
        }
        let res = if span.len() == 1 {
            backend.apply(&span[0])
        } else {
            backend.apply_instructions(span)
        };
        span.clear();
        res
    };
    let push_pauli = |span: &mut Vec<Instruction>, qubit: usize, op: PauliOp| {
        let gate = match op {
            PauliOp::X => Gate::X,
            PauliOp::Y => Gate::Y,
            PauliOp::Z => Gate::Z,
            PauliOp::I => return,
        };
        span.push(Instruction::Gate {
            gate,
            targets: smallvec![qubit],
        });
    };

    for (instr, events) in circuit.instructions[from..]
        .iter()
        .zip(noise.slots_from(from))
    {
        match instr {
            Instruction::Gate { .. } => span.push(instr.clone()),
            Instruction::Barrier { .. } => {}
            _ => {
                flush(backend, &mut span)?;
                backend.apply(instr)?;
            }
        }
        for event in events {
            match &event.channel {
                PreparedChannel::Identity => {}
                PreparedChannel::Pauli(thresholds) => {
                    if let Some(op) = thresholds.draw(rng) {
                        push_pauli(&mut span, event.qubits[0], op);
                    }
                }
                PreparedChannel::PauliPair { p, branch_width } => {
                    if let Some(idx) = draw_two_qubit_depolarizing(*p, *branch_width, rng) {
                        let (p0, p1) = TWO_QUBIT_PAULIS[idx];
                        push_pauli(&mut span, event.qubits[0], p0);
                        push_pauli(&mut span, event.qubits[1], p1);
                    }
                }
                PreparedChannel::Unitary1q(mat) => {
                    span.push(Instruction::Gate {
                        gate: Gate::Fused(mat.clone()),
                        targets: smallvec![event.qubits[0]],
                    });
                }
                _ => {
                    flush(backend, &mut span)?;
                    apply_noise_event(backend, event, rng)?;
                }
            }
        }
    }
    flush(backend, &mut span)
}

/// Minimum register width at which modified spans run host fusion again.
const HOST_TRAJ_REFUSE_MIN_QUBITS: usize = 14;

/// No-jump weight at which a span flushes before its raw amplitudes near the subnormal
/// range.
const MIN_FOLDED_WEIGHT: f64 = 1e-64;

/// Buffer unitary gates and sampled Pauli or single-qubit coherent faults into contiguous
/// spans on a host `StatevectorBackend`. Clean runs replay `fused_clean`, and modified
/// spans fuse at or above [`HOST_TRAJ_REFUSE_MIN_QUBITS`].
///
/// There a damping draw too high to jump for any `P(1)` joins the span as the raw
/// `diag(1, keep)`, and the flush normalizes once. Any other damping draw flushes and
/// reads its `P(1)`.
fn evolve_noisy_host_fused(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    fused_clean: Option<&Circuit>,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let total_len = circuit.instructions.len();
    let mut span: Vec<Instruction> = Vec::new();
    let mut span_start = from;
    let mut span_modified = false;
    let mut folded_weight = 1.0f64;
    let folds = circuit.num_qubits >= HOST_TRAJ_REFUSE_MIN_QUBITS;

    let flush_span = |backend: &mut dyn Backend,
                      span: &mut Vec<Instruction>,
                      start: usize,
                      end: usize,
                      modified: bool|
     -> Result<()> {
        if span.is_empty() {
            return Ok(());
        }
        if !modified
            && from == 0
            && start == 0
            && end == total_len
            && let Some(clean) = fused_clean
        {
            span.clear();
            return backend.apply_instructions(&clean.instructions);
        }
        if circuit.num_qubits >= HOST_TRAJ_REFUSE_MIN_QUBITS && span.len() >= 4 {
            let sub = circuit.with_instructions(std::mem::take(span));
            let expanded = crate::backend::expand_for_backend(backend, &sub);
            let fused = crate::backend::fuse_for_backend(backend, &expanded);
            return backend.apply_instructions(&fused.instructions);
        }
        let mut res = Ok(());
        for inst in span.iter() {
            if let Err(err) = backend.apply(inst) {
                res = Err(err);
                break;
            }
        }
        span.clear();
        res
    };
    let flush = |backend: &mut dyn Backend,
                 span: &mut Vec<Instruction>,
                 start: usize,
                 end: usize,
                 modified: bool,
                 folded_weight: &mut f64|
     -> Result<()> {
        flush_span(backend, span, start, end, modified)?;
        if std::mem::replace(folded_weight, 1.0) < 1.0 {
            backend.renormalize();
        }
        Ok(())
    };

    let push_pauli = |span: &mut Vec<Instruction>, qubit: usize, op: PauliOp| -> bool {
        let gate = match op {
            PauliOp::X => Gate::X,
            PauliOp::Y => Gate::Y,
            PauliOp::Z => Gate::Z,
            PauliOp::I => return false,
        };
        span.push(Instruction::Gate {
            gate,
            targets: smallvec![qubit],
        });
        true
    };

    let is_span_event = |e: &PreparedEvent| {
        matches!(
            e.channel,
            PreparedChannel::Identity
                | PreparedChannel::Pauli(_)
                | PreparedChannel::PauliPair { .. }
                | PreparedChannel::Unitary1q(_)
        ) || (folds && e.channel.no_jump().is_some())
    };

    for (offset, (instr, events)) in circuit.instructions[from..]
        .iter()
        .zip(noise.slots_from(from))
        .enumerate()
    {
        let idx = from + offset;
        if span.is_empty() && !events.iter().all(is_span_event) {
            backend.apply(instr)?;
            for event in events {
                apply_noise_event(backend, event, rng)?;
            }
            span_start = idx + 1;
            span_modified = false;
            continue;
        }
        match instr {
            Instruction::Gate { .. } | Instruction::Barrier { .. } => span.push(instr.clone()),
            _ => {
                flush(
                    backend,
                    &mut span,
                    span_start,
                    idx,
                    span_modified,
                    &mut folded_weight,
                )?;
                backend.apply(instr)?;
                span_start = idx + 1;
                span_modified = false;
            }
        }
        for event in events {
            match &event.channel {
                PreparedChannel::Identity => {}
                PreparedChannel::Pauli(thresholds) => {
                    if let Some(op) = thresholds.draw(rng)
                        && push_pauli(&mut span, event.qubits[0], op)
                    {
                        span_modified = true;
                    }
                }
                PreparedChannel::PauliPair { p, branch_width } => {
                    if let Some(pair_idx) = draw_two_qubit_depolarizing(*p, *branch_width, rng) {
                        let (p0, p1) = TWO_QUBIT_PAULIS[pair_idx];
                        let a = push_pauli(&mut span, event.qubits[0], p0);
                        let b = push_pauli(&mut span, event.qubits[1], p1);
                        if a || b {
                            span_modified = true;
                        }
                    }
                }
                PreparedChannel::Unitary1q(mat) => {
                    span.push(Instruction::Gate {
                        gate: Gate::Fused(mat.clone()),
                        targets: smallvec![event.qubits[0]],
                    });
                    span_modified = true;
                }
                channel => {
                    if folds && let Some(damping) = channel.no_jump() {
                        let mut ahead = rng.clone();
                        let draw: f64 = rand::RngExt::random(&mut ahead);
                        if draw >= damping.gamma * (1.0 + P1_HEADROOM) {
                            *rng = ahead;
                            span.push(no_jump_gate(event.qubits[0], damping.keep));
                            span_modified = true;
                            folded_weight *= damping.keep * damping.keep;
                            if folded_weight >= MIN_FOLDED_WEIGHT {
                                continue;
                            }
                            flush(
                                backend,
                                &mut span,
                                span_start,
                                idx + 1,
                                true,
                                &mut folded_weight,
                            )?;
                            span_start = idx + 1;
                            span_modified = false;
                            continue;
                        }
                    }
                    flush(
                        backend,
                        &mut span,
                        span_start,
                        idx + 1,
                        span_modified,
                        &mut folded_weight,
                    )?;
                    apply_noise_event(backend, event, rng)?;
                    span_start = idx + 1;
                    span_modified = false;
                }
            }
        }
    }
    flush(
        backend,
        &mut span,
        span_start,
        total_len,
        span_modified,
        &mut folded_weight,
    )
}

fn no_jump_gate(qubit: usize, keep: f64) -> Instruction {
    let zero = Complex64::new(0.0, 0.0);
    Instruction::Gate {
        gate: Gate::Fused(Box::new([
            [Complex64::new(1.0, 0.0), zero],
            [zero, Complex64::new(keep, 0.0)],
        ])),
        targets: smallvec![qubit],
    }
}

/// Measurements and resets in `instructions`, guarded bodies included.
fn measurement_count(instructions: &[Instruction]) -> usize {
    instructions
        .iter()
        .map(|instruction| match instruction {
            Instruction::Measure { .. } | Instruction::Reset { .. } => 1,
            Instruction::Region(region) => measurement_count(region.body()),
            _ => 0,
        })
        .sum()
}

/// [`evolve_noisy`] with each outcome read back as its measurement lands.
pub(super) fn evolve_noisy_eager<A: EventApplier>(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &PreparedNoise,
    from: usize,
    readout: &[Option<ReadoutError>],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if readout.is_empty() && noise.num_slots() == circuit.instructions.len() {
        let mut start = from;
        while start < circuit.instructions.len() {
            let end = backend.prepare_window(&circuit.instructions, start)?;
            for (instr, events) in circuit.instructions[start..end]
                .iter()
                .zip(noise.slots_from(start))
            {
                backend.apply(instr)?;
                for event in events {
                    A::apply(backend, event, rng)?;
                }
            }
            start = end;
        }
        return Ok(());
    }
    let mut walk = TrajectoryWalk::<A> {
        backend,
        noise,
        readout,
        rng,
        events: PhantomData,
    };
    walk_noise_slots(circuit, from, &mut walk)
}

/// Apply `instruction` to the state `backend` holds and fire the events of
/// `noise` slot `slot` after it, on the memory path when the shot keeps `memory`.
pub(crate) fn apply_and_fire(
    backend: &mut dyn Backend,
    instruction: &Instruction,
    noise: &PreparedNoise,
    slot: usize,
    memory: Option<&mut ShotMemory>,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    match memory {
        Some(memory) => {
            apply_memory_instruction(backend, instruction, memory, rng)?;
            for event in noise.slot(slot) {
                apply_memory_event(backend, event, memory, rng)?;
            }
        }
        None => {
            backend.apply(instruction)?;
            for event in noise.slot(slot) {
                apply_noise_event(backend, event, rng)?;
            }
        }
    }
    Ok(())
}
