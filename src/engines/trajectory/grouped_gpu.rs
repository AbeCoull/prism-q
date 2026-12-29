//! GPU-resident execution for Pauli-grouped noisy trajectories, including lockstep
//! `gridDim.y = B` tail batching via [`crate::gpu::GpuBatchedState`].

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Instruction};
use crate::engines::shots::ShotsResult;
use crate::error::Result;
use crate::gates::Gate;

use super::super::prepared::{PauliOp, apply_readout_errors, written_readout};
use super::{GpuGroupRun, collect_groups, fused_noiseless, group_records, run_pauli_groups};

/// Run Pauli grouped noisy shots on a GPU statevector backend using a device
/// checkpoint, tiled group evolution, lockstep tail batching at `11 <= n <= 18`,
/// and sorted sampling on the device.
pub(crate) fn run_gpu_statevector_groups(run: GpuGroupRun<'_>) -> Result<ShotsResult> {
    let GpuGroupRun {
        groups,
        circuit,
        noise,
        seed,
        context,
        soft,
        route,
        limits,
    } = run;
    let mut backend = if soft {
        StatevectorBackend::with_limits(seed, limits).with_gpu_auto(context.clone())
    } else {
        StatevectorBackend::with_limits(seed, limits).with_gpu(context.clone())
    };
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    if !backend.is_gpu_resident() {
        return run_pauli_groups(groups, circuit, noise, seed, None, route, limits);
    }

    let meas_map = circuit.measurement_map();
    let readout = written_readout(circuit, &noise.readout);
    let has_readout = readout.iter().any(Option::is_some);
    let context_batched = context.clone();
    let checkpointed = context
        .fits_statevector_with_scratch(circuit.num_qubits)
        .unwrap_or(false);
    let mut checkpoint = if checkpointed {
        let mut cp = StatevectorBackend::with_limits(seed, limits).with_gpu(context);
        cp.init(circuit.num_qubits, circuit.num_classical_bits)?;
        Some(cp)
    } else {
        None
    };

    let mut order: Vec<usize> = (0..groups.num_groups()).collect();
    order.sort_by_key(|&group| groups.starts[group]);

    let mut at = 0usize;
    let mut ordinal = 0usize;
    let mut group_stream: Vec<Instruction> = Vec::new();
    let mut runs = Vec::with_capacity(order.len());
    let mut error_free_fused: Option<Circuit> = None;
    let mut batched_buf: Option<crate::gpu::GpuBatchedState> = None;
    let sample_group = |backend: &mut StatevectorBackend, group: usize| -> Result<Vec<Vec<bool>>> {
        let members = groups.members(group);
        if backend.walks_on_device(members.len()) {
            let mut draws: Vec<(f64, usize)> = members
                .iter()
                .enumerate()
                .map(|(k, &shot)| {
                    let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                    (rand::RngExt::random::<f64>(&mut rng), k)
                })
                .collect();
            draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let sorted: Vec<f64> = draws.iter().map(|&(u, _)| u).collect();
            if let Some(indices) = backend.sample_sorted_on_device(&sorted)? {
                let mut outcomes = vec![0usize; members.len()];
                for (&(_, k), &idx) in draws.iter().zip(&indices) {
                    outcomes[k] = idx as usize;
                }
                return Ok(members
                    .iter()
                    .zip(&outcomes)
                    .map(|(&shot, &basis)| {
                        let mut bits = vec![false; circuit.num_classical_bits];
                        for &(qubit, cbit) in &meas_map {
                            bits[cbit] = (basis >> qubit) & 1 == 1;
                        }
                        if has_readout {
                            let mut rng =
                                ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                            let _: f64 = rand::RngExt::random(&mut rng);
                            apply_readout_errors(&mut bits, &readout, &mut rng);
                        }
                        bits
                    })
                    .collect());
            }
        }
        let probs = backend.probabilities()?;
        Ok(group_records(
            groups, group, circuit, &meas_map, &readout, seed, probs,
        ))
    };

    const MAX_GPU_BATCH: usize = 32;
    let mut idx_in_order = 0usize;
    while idx_in_order < order.len() {
        let group = order[idx_in_order];
        if (11..=18).contains(&circuit.num_qubits)
            && let Some(cp) = checkpoint.as_mut()
            && groups.patterns[group].len() == 1
        {
            let start = groups.starts[group];
            let mut batch_end = idx_in_order + 1;
            while batch_end < order.len()
                && batch_end - idx_in_order < MAX_GPU_BATCH
                && groups.starts[order[batch_end]] == start
                && groups.patterns[order[batch_end]].len() == 1
            {
                batch_end += 1;
            }
            let batch_len = batch_end - idx_in_order;
            let tail_range = (start + 1)..groups.prefix;
            if batch_len >= 2
                && tail_range.len() >= 2
                && circuit.instructions[tail_range.clone()]
                    .iter()
                    .all(|i| matches!(i, Instruction::Gate { .. } | Instruction::Barrier { .. }))
            {
                let fused_tail = fused_noiseless(&backend, circuit, tail_range);
                let mut window = crate::gpu::tiles::Window::default();
                let mut tileable = true;
                for inst in &fused_tail.instructions {
                    match inst {
                        Instruction::Gate { gate, targets } => {
                            if window.push(gate, targets, circuit.num_qubits).is_err() {
                                tileable = false;
                                break;
                            }
                        }
                        Instruction::Barrier { .. } => {}
                        _ => {
                            tileable = false;
                            break;
                        }
                    }
                }
                if tileable {
                    let batch_bytes = batch_len
                        * (1usize << circuit.num_qubits)
                        * crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE;
                    let fits_vram = context_batched
                        .device()
                        .vram_available()
                        .is_ok_and(|avail| avail >= batch_bytes * 2);
                    if fits_vram {
                        let needs_alloc = batched_buf
                            .as_ref()
                            .is_none_or(|b| b.batch_count() != batch_len);
                        if needs_alloc {
                            batched_buf = crate::gpu::GpuBatchedState::alloc_zeros(
                                context_batched.clone(),
                                circuit.num_qubits,
                                batch_len,
                            )
                            .ok();
                        }
                        if let Some(batched) = batched_buf.as_mut() {
                            if start > at {
                                let span = &circuit.instructions[at..start];
                                if span.len() == 1 {
                                    cp.apply(&span[0])?;
                                } else {
                                    cp.apply_instructions(span)?;
                                }
                                for events in &noise.after_gate[at..start] {
                                    ordinal += events.len();
                                }
                                at = start;
                            }
                            for (slot, &g) in order[idx_in_order..batch_end].iter().enumerate() {
                                backend.copy_gpu_state_from(cp)?;
                                group_stream.clear();
                                group_stream.push(circuit.instructions[start].clone());
                                let insertion = &groups.patterns[g][0];
                                let mut ord = ordinal;
                                for event in &noise.after_gate[start] {
                                    if insertion.event == ord {
                                        for (&qubit, &letter) in
                                            event.qubits.iter().zip(&insertion.letters)
                                        {
                                            let gate = match letter {
                                                PauliOp::X => Gate::X,
                                                PauliOp::Y => Gate::Y,
                                                PauliOp::Z => Gate::Z,
                                                PauliOp::I => continue,
                                            };
                                            group_stream.push(Instruction::Gate {
                                                gate,
                                                targets: smallvec![qubit],
                                            });
                                        }
                                    }
                                    ord += 1;
                                }
                                backend.apply_instructions(&group_stream)?;
                                batched.copy_slot_from_state(
                                    slot,
                                    backend.gpu_state().expect("gpu resident"),
                                )?;
                            }
                            if batched.apply_window(&mut window)? {
                                for (slot, &g) in order[idx_in_order..batch_end].iter().enumerate()
                                {
                                    batched.copy_slot_to_state(
                                        slot,
                                        backend.gpu_state_mut().expect("gpu resident"),
                                    )?;
                                    let records = sample_group(&mut backend, g)?;
                                    runs.push((
                                        g,
                                        records,
                                        crate::backend::backend_metadata(&backend),
                                    ));
                                }
                                idx_in_order = batch_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        if groups.patterns[group].is_empty() {
            if idx_in_order > 0 {
                backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
            }
            let fused = error_free_fused
                .get_or_insert_with(|| fused_noiseless(&backend, circuit, 0..groups.prefix));
            backend.apply_instructions(&fused.instructions)?;
        } else {
            let (from, start_ord) = if let Some(cp) = checkpoint.as_mut() {
                let start = groups.starts[group];
                if start > at {
                    let span = &circuit.instructions[at..start];
                    if span.len() == 1 {
                        cp.apply(&span[0])?;
                    } else {
                        cp.apply_instructions(span)?;
                    }
                    for events in &noise.after_gate[at..start] {
                        ordinal += events.len();
                    }
                    at = start;
                }
                backend.copy_gpu_state_from(cp)?;
                (start, ordinal)
            } else {
                if idx_in_order > 0 {
                    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
                }
                (0, 0)
            };

            group_stream.clear();
            let mut insertions = groups.patterns[group].iter().peekable();
            let mut ord = start_ord;
            for (instruction, events) in circuit.instructions[from..groups.prefix]
                .iter()
                .zip(&noise.after_gate[from..])
            {
                group_stream.push(instruction.clone());
                for event in events {
                    if let Some(insertion) = insertions.next_if(|ins| ins.event == ord) {
                        for (&qubit, &letter) in event.qubits.iter().zip(&insertion.letters) {
                            let gate = match letter {
                                PauliOp::X => Gate::X,
                                PauliOp::Y => Gate::Y,
                                PauliOp::Z => Gate::Z,
                                PauliOp::I => continue,
                            };
                            group_stream.push(Instruction::Gate {
                                gate,
                                targets: smallvec![qubit],
                            });
                        }
                    }
                    ord += 1;
                }
            }
            if group_stream.len() == 1 {
                backend.apply(&group_stream[0])?;
            } else if !group_stream.is_empty() {
                backend.apply_instructions(&group_stream)?;
            }
        }

        let records = sample_group(&mut backend, group)?;
        runs.push((group, records, crate::backend::backend_metadata(&backend)));
        idx_in_order += 1;
    }

    collect_groups(groups, circuit, route, runs)
}
