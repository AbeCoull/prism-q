//! Predicated Clifford tableau transposed across 64 shots.
//!
//! Packs 64 independent shots into each `u64` word in a qubit-major layout so
//! conditional gates, guarded regions, and dynamic control flow run
//! branchlessly with exact RNG parity against [`StabilizerBackend`].
//!
//! [`StabilizerBackend`]: crate::backend::stabilizer::StabilizerBackend

use std::cell::RefCell;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::circuit::dynamic::{Action, ClassicalValue, DynamicProgram, Terminator};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::metadata::{ResolvedBackend, RunMetadata};
use crate::rng::mix_seed;

use super::shots::ShotsResult;

/// Upper qubit bound where the 64-shot qubit-major working set stays within L3 cache.
pub(crate) const MAX_QUBITS: usize = 256;

/// Minimum shot count needed to amortize 64-lane SIMD execution over single-shot tableaux.
pub(crate) const MIN_SHOTS: usize = 16;

/// Target aggregate working set across concurrent Rayon workers to avoid L3 thrashing.
#[cfg(feature = "parallel")]
const L3_TARGET_BYTES: usize = 16 * 1024 * 1024;

/// Bytes held by one 64-shot tableau workspace at `num_qubits`.
pub(crate) fn working_set_bytes(num_qubits: usize) -> usize {
    let stride = (2 * num_qubits).next_multiple_of(4);
    (2 * num_qubits * stride + stride + 2 * num_qubits + 3 * stride) * size_of::<u64>()
}

fn memory_budget_bytes(limits: &ResolvedLimits) -> u128 {
    if limits.statevector_qubits.value >= 124 {
        u128::MAX
    } else {
        16u128 << limits.statevector_qubits.value
    }
}

fn is_supported_gate(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
    )
}

fn instructions_supported(instructions: &[Instruction]) -> bool {
    instructions.iter().all(|inst| match inst {
        Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
            is_supported_gate(gate)
        }
        Instruction::Measure { .. } | Instruction::Reset { .. } | Instruction::Barrier { .. } => {
            true
        }
        Instruction::Region(region) => instructions_supported(region.body()),
        Instruction::Save { .. } => false,
    })
}

/// Whether `circuit` qualifies for batched 64-shot predicated tableau execution.
pub(crate) fn circuit_eligible(
    circuit: &Circuit,
    num_shots: usize,
    limits: &ResolvedLimits,
) -> bool {
    (1..=MAX_QUBITS).contains(&circuit.num_qubits)
        && num_shots >= MIN_SHOTS
        && (working_set_bytes(circuit.num_qubits) as u128) <= memory_budget_bytes(limits)
        && instructions_supported(&circuit.instructions)
}

/// Whether `program` with fused `block_instructions` qualifies for batched 64-shot execution.
pub(crate) fn program_eligible(
    program: &DynamicProgram,
    block_instructions: &[&[Instruction]],
    num_shots: usize,
    limits: &ResolvedLimits,
) -> bool {
    let n = program.num_qubits();
    (1..=MAX_QUBITS).contains(&n)
        && num_shots >= MIN_SHOTS
        && (working_set_bytes(n) as u128) <= memory_budget_bytes(limits)
        && program.blocks().iter().all(|block| {
            block
                .actions
                .iter()
                .all(|action| !matches!(action, Action::Rotation { .. }))
        })
        && block_instructions
            .iter()
            .all(|instructions| instructions_supported(instructions))
}

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;
mod eval;
mod tableau;

pub(super) use eval::eval_classical_condition;
use eval::{eval_expr_truthy_mask, try_eval_bool_expr, unpack_lane_cbits};
use tableau::HyperTableau64;
#[cfg(any(kani, test))]
pub(super) use tableau::two_slices_mut;

thread_local! {
    static SCRATCH: RefCell<HyperTableau64> = RefCell::new(HyperTableau64::empty());
}

fn exec_instructions(
    ht: &mut HyperTableau64,
    instructions: &[Instruction],
    active: u64,
    cbits: &mut [u64],
    rngs: &mut [ChaCha8Rng],
) {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets } => ht.apply_gate(gate, targets, active),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                let m = eval_classical_condition(condition, cbits, active);
                if m != 0 {
                    ht.apply_gate(gate, targets, m);
                }
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let m = ht.pred_measure(*qubit, active, rngs);
                cbits[*classical_bit] = (cbits[*classical_bit] & !active) | m;
            }
            Instruction::Reset { qubit } => {
                let m = ht.pred_measure(*qubit, active, rngs);
                if m != 0 {
                    ht.apply_x(*qubit, m);
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Region(region) => {
                let m = eval_classical_condition(region.condition(), cbits, active);
                if m != 0 {
                    exec_instructions(ht, region.body(), m, cbits, rngs);
                }
            }
            Instruction::Save { .. } => unreachable!("save points filtered out by eligibility"),
        }
    }
}

fn unpack_wave_shots(cbits: &[u64], wave_len: usize, num_bits: usize) -> Vec<Vec<bool>> {
    let mut out = Vec::with_capacity(wave_len);
    for lane in 0..wave_len {
        let bit = 1u64 << lane;
        let mut shot = Vec::with_capacity(num_bits);
        for &word in cbits.iter().take(num_bits) {
            shot.push((word & bit) != 0);
        }
        out.push(shot);
    }
    out
}

fn wave_rngs(seed: u64, wave_start: usize, wave_len: usize) -> Vec<ChaCha8Rng> {
    (0..wave_len)
        .map(|lane| ChaCha8Rng::seed_from_u64(mix_seed(seed, wave_start + lane)))
        .collect()
}

fn run_circuit_wave(
    ht: &mut HyperTableau64,
    circuit: &Circuit,
    seed: u64,
    wave_start: usize,
    wave_len: usize,
) -> Vec<Vec<bool>> {
    ht.resize_and_reset(circuit.num_qubits);
    let wave_mask = if wave_len == 64 {
        u64::MAX
    } else {
        (1u64 << wave_len) - 1
    };
    let mut cbits = vec![0u64; circuit.num_classical_bits];
    let mut rngs = wave_rngs(seed, wave_start, wave_len);
    exec_instructions(ht, &circuit.instructions, wave_mask, &mut cbits, &mut rngs);
    unpack_wave_shots(&cbits, wave_len, circuit.num_classical_bits)
}

fn step_limit_error(program: &DynamicProgram, at: usize, max_steps: u64) -> PrismError {
    PrismError::StepLimit {
        region: match &program.blocks()[at].loop_name {
            Some(name) => format!("loop `{name}`"),
            None => format!("block {at}"),
        },
        max_steps,
    }
}

struct ProgramContext<'a> {
    program: &'a DynamicProgram,
    block_instructions: &'a [&'a [Instruction]],
    initial_vars: &'a [ClassicalValue],
    max_steps: u64,
    seed: u64,
}

fn run_program_wave(
    ht: &mut HyperTableau64,
    ctx: &ProgramContext<'_>,
    wave_start: usize,
    wave_len: usize,
) -> Result<Vec<Vec<bool>>> {
    let program = ctx.program;
    let n = program.num_qubits();
    let num_held_bits = program.num_held_bits();
    let blocks = program.blocks();
    let variables = program.variables();
    ht.resize_and_reset(n);
    let wave_mask = if wave_len == 64 {
        u64::MAX
    } else {
        (1u64 << wave_len) - 1
    };
    let mut cbits = vec![0u64; num_held_bits];
    let mut shot_cbits = vec![false; num_held_bits];
    let mut vars: Vec<Vec<ClassicalValue>> = if ctx.initial_vars.is_empty() {
        Vec::new()
    } else {
        vec![ctx.initial_vars.to_vec(); wave_len]
    };
    let mut rngs = wave_rngs(ctx.seed, wave_start, wave_len);
    let mut block_mask = vec![0u64; blocks.len()];
    let mut steps = [0u64; 64];
    block_mask[0] = wave_mask;

    while let Some(at) = block_mask.iter().position(|&mask| mask != 0) {
        let active = block_mask[at];
        block_mask[at] = 0;

        let mut rem = active;
        while rem != 0 {
            let lane = rem.trailing_zeros() as usize;
            if steps[lane] == ctx.max_steps {
                return Err(step_limit_error(program, at, ctx.max_steps));
            }
            steps[lane] += 1;
            rem &= rem - 1;
        }

        let instructions = ctx.block_instructions[at];
        if !instructions.is_empty() {
            exec_instructions(ht, instructions, active, &mut cbits, &mut rngs);
        }

        let block = &blocks[at];
        for action in &block.actions {
            match action {
                Action::Assign { var, value } => {
                    let mut rem = active;
                    while rem != 0 {
                        let lane = rem.trailing_zeros() as usize;
                        unpack_lane_cbits(&cbits, lane, &mut shot_cbits);
                        let evaluated = value.eval(&shot_cbits, &vars[lane])?;
                        vars[lane][var.index()] = variables[var.index()].ty.store(evaluated);
                        rem &= rem - 1;
                    }
                }
                Action::WriteBits { bits, value } => {
                    if bits.len() == 1
                        && let Some(mask) = try_eval_bool_expr(value, active, &cbits)
                    {
                        cbits[bits[0]] = (cbits[bits[0]] & !active) | mask;
                    } else {
                        let mut rem = active;
                        while rem != 0 {
                            let lane = rem.trailing_zeros() as usize;
                            let lane_bit = 1u64 << lane;
                            unpack_lane_cbits(&cbits, lane, &mut shot_cbits);
                            let lane_vars = vars.get(lane).map_or(&[][..], Vec::as_slice);
                            let word = value.eval(&shot_cbits, lane_vars)?.to_int();
                            for (bit_pos, &bit_idx) in bits.iter().enumerate() {
                                if (word >> bit_pos) & 1 == 1 {
                                    cbits[bit_idx] |= lane_bit;
                                } else {
                                    cbits[bit_idx] &= !lane_bit;
                                }
                            }
                            rem &= rem - 1;
                        }
                    }
                }
                Action::Rotation { .. } => {
                    unreachable!("runtime rotations filtered out by eligibility")
                }
            }
        }

        match &block.terminator {
            Terminator::Jump(target) => {
                block_mask[target.index()] |= active;
            }
            Terminator::Branch {
                condition,
                then,
                otherwise,
            } => {
                let taken =
                    eval_expr_truthy_mask(condition, active, &cbits, &vars, &mut shot_cbits)?;
                let not_taken = active & !taken;
                if taken != 0 {
                    block_mask[then.index()] |= taken;
                }
                if not_taken != 0 {
                    block_mask[otherwise.index()] |= not_taken;
                }
            }
            Terminator::End => {}
        }
    }

    Ok(unpack_wave_shots(&cbits, wave_len, num_held_bits))
}

#[cfg(feature = "parallel")]
fn worker_chunk_count(num_qubits: usize, num_waves: usize, limits: &ResolvedLimits) -> usize {
    let budget = memory_budget_bytes(limits).min(L3_TARGET_BYTES as u128);
    let per_worker = working_set_bytes(num_qubits).max(1) as u128;
    let mem_cap = (budget / per_worker).clamp(1, usize::MAX as u128) as usize;
    mem_cap
        .min(rayon::current_num_threads())
        .min(num_waves)
        .max(1)
}

fn run_waves<F>(
    num_qubits: usize,
    num_shots: usize,
    limits: &ResolvedLimits,
    run_wave: F,
) -> Result<Vec<Vec<bool>>>
where
    F: Fn(&mut HyperTableau64, usize, usize) -> Result<Vec<Vec<bool>>> + Sync,
{
    let num_waves = num_shots.div_ceil(64);
    #[cfg(feature = "parallel")]
    {
        let n_chunks = worker_chunk_count(num_qubits, num_waves, limits);
        if n_chunks > 1 {
            use rayon::prelude::*;
            let waves_per_chunk = num_waves.div_ceil(n_chunks);
            let active_chunks = num_waves.div_ceil(waves_per_chunk);
            let chunk_results: Vec<Result<Vec<Vec<bool>>>> = (0..active_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_wave = chunk_idx * waves_per_chunk;
                    let end_wave = ((chunk_idx + 1) * waves_per_chunk).min(num_waves);
                    SCRATCH.with(|cell| {
                        let mut ht = cell.borrow_mut();
                        let mut out = Vec::with_capacity((end_wave - start_wave) * 64);
                        for w in start_wave..end_wave {
                            let wave_start = w * 64;
                            let wave_len = (num_shots - wave_start).min(64);
                            out.extend(run_wave(&mut ht, wave_start, wave_len)?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            let mut shots = Vec::with_capacity(num_shots);
            for chunk in chunk_results {
                shots.extend(chunk?);
            }
            return Ok(shots);
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (num_qubits, limits);

    SCRATCH.with(|cell| {
        let mut ht = cell.borrow_mut();
        let mut shots = Vec::with_capacity(num_shots);
        for w in 0..num_waves {
            let wave_start = w * 64;
            let wave_len = (num_shots - wave_start).min(64);
            shots.extend(run_wave(&mut ht, wave_start, wave_len)?);
        }
        Ok(shots)
    })
}

/// Run `num_shots` of a static Clifford circuit in 64-shot waves with exact RNG parity.
pub(crate) fn run_circuit_shots(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let shots = run_waves(circuit.num_qubits, num_shots, limits, |ht, start, len| {
        Ok(run_circuit_wave(ht, circuit, seed, start, len))
    })?;
    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits)
        .with_metadata(RunMetadata::exact(ResolvedBackend::Stabilizer)))
}

/// Run `num_shots` of a Clifford `DynamicProgram` in 64-shot waves with exact RNG parity.
pub(crate) fn run_program_shots(
    program: &DynamicProgram,
    block_instructions: &[&[Instruction]],
    initial_vars: &[ClassicalValue],
    max_steps: u64,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let ctx = ProgramContext {
        program,
        block_instructions,
        initial_vars,
        max_steps,
        seed,
    };
    let shots = run_waves(program.num_qubits(), num_shots, limits, |ht, start, len| {
        run_program_wave(ht, &ctx, start, len)
    })?;
    Ok(ShotsResult::from_shots(shots, program.num_held_bits())
        .with_metadata(RunMetadata::exact(ResolvedBackend::Stabilizer)))
}

#[cfg(test)]
mod tests;
