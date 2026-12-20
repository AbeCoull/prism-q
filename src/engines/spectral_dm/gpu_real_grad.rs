//! Real-symmetric reverse-mode noisy adjoint gradient on the GPU (`8 B/amp`).

use std::sync::Arc;

use crate::circuit::parameter::Parameters;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::generator_masks;
use crate::engines::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::error::Result;
use crate::gpu::kernels::spectral::SpectralScratch;
use crate::gpu::kernels::spectral_real::{
    accum_gen_grad_real_device, build_lambda_and_value_real_device, launch_real_pack_1q,
    launch_real_pack_2q, launch_real_unpack_1q, launch_real_unpack_2q, recomb_real_device,
};
use crate::gpu::{GpuBuffer, GpuContext};
use crate::observable::{PauliObservable, pauli_masks};

use super::gpu::{ensure_sector_buf, lock_scratch};
use super::gpu_real::{
    GpuRealCheckpoint, GpuRealSpectralState, gate_is_strictly_real_for_gradient,
    require_real_ket_slab_bytes, try_apply_real_gate_to_buffer,
};
use super::linalg_real::{RecordedRealCompression, dephase_kraus_1q, dephase_kraus_2q};
use super::{
    ChannelKraus, CompressionKind, SpectralDmGradient, SpectralDmOptions, SpectralDmReport,
    resolve_channel_kraus,
};

struct RealLambdaBuf {
    buf: GpuBuffer<f64>,
    rank: usize,
    cap_rank: usize,
}

impl RealLambdaBuf {
    fn ensure_capacity(
        &mut self,
        ctx: &GpuContext,
        num_qubits: usize,
        needed: usize,
        max_rank: usize,
    ) -> Result<()> {
        if needed <= self.cap_rank {
            return Ok(());
        }
        let target_cap = needed.next_power_of_two().min(max_rank.max(needed));
        require_real_ket_slab_bytes(
            ctx,
            num_qubits,
            target_cap,
            format!("grow lambda ({num_qubits} qubits, rank={target_cap})"),
        )?;
        let dim = 1usize << num_qubits;
        self.buf = GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim * target_cap)?;
        self.cap_rank = target_cap;
        Ok(())
    }
}

fn replay_compression_forward_real(
    phi: &mut GpuRealSpectralState,
    rec: &RecordedRealCompression,
    max_rank: usize,
) -> Result<()> {
    let n = phi.num_qubits;
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (n - 1);
            let k = 2 * rec.r_in;
            let cols = 2 * rec.r_out;
            phi.ensure_ket_capacity(rec.r_out, max_rank)?;
            let mut scratch = lock_scratch(&phi.scratch);
            ensure_sector_buf(&phi.ctx, &mut scratch.s_buf, half * k, "replay_1q")?;
            ensure_sector_buf(&phi.ctx, &mut scratch.out_buf, half * cols, "replay_1q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_real_pack_1q(&phi.ctx, &phi.kets, s_buf, n, rec.r_in, q)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_real_device(
                &phi.ctx,
                &s_owned,
                &rec.c_mat,
                half,
                k,
                cols,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_real_unpack_1q(&phi.ctx, out_buf, &mut phi.kets, n, rec.r_out, q)?;
            phi.rank = rec.r_out;
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (n - 2);
            let k = 4 * rec.r_in;
            let cols = 4 * rec.r_out;
            phi.ensure_ket_capacity(rec.r_out, max_rank)?;
            let mut scratch = lock_scratch(&phi.scratch);
            ensure_sector_buf(&phi.ctx, &mut scratch.s_buf, quarter * k, "replay_2q")?;
            ensure_sector_buf(&phi.ctx, &mut scratch.out_buf, quarter * cols, "replay_2q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_real_pack_2q(&phi.ctx, &phi.kets, s_buf, n, rec.r_in, q0, q1)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_real_device(
                &phi.ctx,
                &s_owned,
                &rec.c_mat,
                quarter,
                k,
                cols,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_real_unpack_2q(&phi.ctx, out_buf, &mut phi.kets, n, rec.r_out, q0, q1)?;
            phi.rank = rec.r_out;
        }
    }
    Ok(())
}

fn backprop_compression_real(
    ctx: &GpuContext,
    lambda: &mut RealLambdaBuf,
    n: usize,
    rec: &RecordedRealCompression,
    max_rank: usize,
    scratch: &mut SpectralScratch,
) -> Result<()> {
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (n - 1);
            let k = 2 * rec.r_out;
            let cols = 2 * rec.r_in;
            ensure_sector_buf(ctx, &mut scratch.s_buf, half * k, "backprop_1q")?;
            ensure_sector_buf(ctx, &mut scratch.out_buf, half * cols, "backprop_1q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_real_pack_1q(ctx, &lambda.buf, s_buf, n, rec.r_out, q)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_real_device(ctx, &s_owned, &rec.c_mat, half, k, cols, true, scratch);
            scratch.s_buf = Some(s_owned);
            res?;
            lambda.ensure_capacity(ctx, n, rec.r_in, max_rank)?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_real_unpack_1q(ctx, out_buf, &mut lambda.buf, n, rec.r_in, q)?;
            lambda.rank = rec.r_in;
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (n - 2);
            let k = 4 * rec.r_out;
            let cols = 4 * rec.r_in;
            ensure_sector_buf(ctx, &mut scratch.s_buf, quarter * k, "backprop_2q")?;
            ensure_sector_buf(ctx, &mut scratch.out_buf, quarter * cols, "backprop_2q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_real_pack_2q(ctx, &lambda.buf, s_buf, n, rec.r_out, q0, q1)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res =
                recomb_real_device(ctx, &s_owned, &rec.c_mat, quarter, k, cols, true, scratch);
            scratch.s_buf = Some(s_owned);
            res?;
            lambda.ensure_capacity(ctx, n, rec.r_in, max_rank)?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_real_unpack_2q(ctx, out_buf, &mut lambda.buf, n, rec.r_in, q0, q1)?;
            lambda.rank = rec.r_in;
        }
    }
    Ok(())
}

fn step_backward_gate_real(
    phi: &mut GpuRealSpectralState,
    lambda: &mut RealLambdaBuf,
    inst: &Instruction,
    links: &[(usize, f64)],
    invert: bool,
    gradient: &mut [f64],
) -> Result<()> {
    if let Instruction::Gate { gate, targets } = inst {
        if !links.is_empty()
            && let Some(kind) = gate.pauli_generator()
        {
            let (xm, zm, ny) = generator_masks(kind, targets);
            let sum_im = {
                let mut scratch = lock_scratch(&phi.scratch);
                accum_gen_grad_real_device(
                    &phi.ctx,
                    &phi.kets,
                    &lambda.buf,
                    phi.num_qubits,
                    phi.rank,
                    xm,
                    zm,
                    ny,
                    &mut scratch,
                )?
            };
            for &(slot, scale) in links {
                gradient[slot] += scale * sum_im;
            }
        }
        if invert {
            let inv_g = gate.inverse();
            let mut scratch = lock_scratch(&phi.scratch);
            let ok_phi = try_apply_real_gate_to_buffer(
                &phi.ctx,
                &mut phi.kets,
                &mut scratch,
                phi.num_qubits,
                phi.rank,
                &inv_g,
                targets,
                false,
            )?;
            let ok_lam = try_apply_real_gate_to_buffer(
                &phi.ctx,
                &mut lambda.buf,
                &mut scratch,
                phi.num_qubits,
                lambda.rank,
                &inv_g,
                targets,
                false,
            )?;
            debug_assert!(ok_phi && ok_lam);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_channel_recorded_real(
    phi: &mut GpuRealSpectralState,
    targets: &[usize],
    channel: &NoiseChannel,
    options: SpectralDmOptions,
    tape: &mut Vec<RecordedRealCompression>,
    discarded_trace: &mut f64,
    max_rank_seen: &mut usize,
    compression_steps: &mut usize,
) -> Result<()> {
    let (r_new, dropped, compressed) =
        match resolve_channel_kraus(targets, channel, phi.num_qubits)? {
            ChannelKraus::Identity => return Ok(()),
            ChannelKraus::OneQ(q, ops) => {
                let real_ops =
                    dephase_kraus_1q(&ops).expect("pre-checked real-eligible 1q Kraus channel");
                phi.apply_1q_kraus_real(q, &real_ops, options, Some(tape))?
            }
            ChannelKraus::TwoQ(q0, q1, ops) => {
                let real_ops =
                    dephase_kraus_2q(&ops).expect("pre-checked real-eligible 2q Kraus channel");
                phi.apply_2q_kraus_real(q0, q1, &real_ops, options, Some(tape))?
            }
        };
    *discarded_trace += dropped;
    *max_rank_seen = (*max_rank_seen).max(r_new);
    if compressed {
        *compression_steps += 1;
    }
    Ok(())
}

fn is_real_gradient_eligible(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
) -> Result<bool> {
    let n = circuit.num_qubits;
    for inst in &circuit.instructions {
        if let Instruction::Gate { gate, targets } = inst
            && !gate_is_strictly_real_for_gradient(gate, targets)
        {
            return Ok(false);
        }
    }
    for link in params.links() {
        if let Some(Instruction::Gate { gate, targets }) =
            circuit.instructions.get(link.instruction)
            && let Some(kind) = gate.pauli_generator()
        {
            let (_, _, ny) = generator_masks(kind, targets);
            if (ny & 1) == 0 {
                return Ok(false);
            }
        }
    }
    let (_, traceless) = hamiltonian.split_identity();
    for (_, terms) in traceless.terms() {
        let (_, _, ny) = pauli_masks(terms, n)?;
        if (ny & 1) != 0 {
            return Ok(false);
        }
    }
    if let Some(model) = noise {
        for events in &model.after_gate {
            for ev in events {
                match resolve_channel_kraus(&ev.qubits, &ev.channel, n)? {
                    ChannelKraus::Identity => {}
                    ChannelKraus::OneQ(_, ops) => {
                        if dephase_kraus_1q(&ops).is_none() {
                            return Ok(false);
                        }
                    }
                    ChannelKraus::TwoQ(_, _, ops) => {
                        if dephase_kraus_2q(&ops).is_none() {
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

pub(super) fn try_run_spectral_dm_gradient_gpu_real(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
    ctx: Arc<GpuContext>,
) -> Result<Option<SpectralDmGradient>> {
    if !is_real_gradient_eligible(circuit, noise, hamiltonian, params)? {
        return Ok(None);
    }

    let n = circuit.num_qubits;
    let num_inst = circuit.instructions.len();
    let mut links_by_inst: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_inst];
    for link in params.links() {
        links_by_inst[link.instruction].push((link.slot, link.scale));
    }

    let nonunitary_insts: Vec<usize> = (0..num_inst)
        .filter(|&i| {
            matches!(circuit.instructions[i], Instruction::Reset { .. })
                || noise
                    .and_then(|m| m.after_gate.get(i))
                    .is_some_and(|evs| !evs.is_empty())
        })
        .collect();
    let stride = (nonunitary_insts.len() as f64).sqrt().ceil().max(1.0) as usize;

    let mut phi = GpuRealSpectralState::new(Arc::clone(&ctx), n, options)?;
    let mut discarded_trace = 0.0f64;
    let mut max_rank_seen = 1usize;
    let mut compression_steps = 0usize;

    let mut tape: Vec<RecordedRealCompression> = Vec::new();
    let mut tape_range: Vec<(usize, usize)> = Vec::with_capacity(num_inst);
    let mut checkpoints: Vec<(usize, GpuRealCheckpoint)> = Vec::new();
    let mut dev_pool: Vec<GpuBuffer<f64>> = Vec::new();
    let mut nonunitary_seen = 0usize;

    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let events: &[NoiseEvent] = noise
            .and_then(|m| m.after_gate.get(idx))
            .map_or(&[], Vec::as_slice);
        let is_nonunitary = matches!(inst, Instruction::Reset { .. }) || !events.is_empty();
        if is_nonunitary {
            if nonunitary_seen.is_multiple_of(stride) {
                checkpoints.push((idx, phi.snapshot_checkpoint(&mut dev_pool)?));
            }
            nonunitary_seen += 1;
        }

        let t_start = tape.len();
        match inst {
            Instruction::Gate { gate, targets } => {
                let ok = phi.try_apply_gate_unchecked(gate, targets, false)?;
                debug_assert!(ok);
                for ev in events {
                    apply_channel_recorded_real(
                        &mut phi,
                        &ev.qubits,
                        &ev.channel,
                        options,
                        &mut tape,
                        &mut discarded_trace,
                        &mut max_rank_seen,
                        &mut compression_steps,
                    )?;
                }
            }
            Instruction::Reset { qubit } => {
                let reset_kraus = [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]];
                let (r_new, dropped, compressed) =
                    phi.apply_1q_kraus_real(*qubit, &reset_kraus, options, Some(&mut tape))?;
                discarded_trace += dropped;
                max_rank_seen = max_rank_seen.max(r_new);
                if compressed {
                    compression_steps += 1;
                }
                for ev in events {
                    apply_channel_recorded_real(
                        &mut phi,
                        &ev.qubits,
                        &ev.channel,
                        options,
                        &mut tape,
                        &mut discarded_trace,
                        &mut max_rank_seen,
                        &mut compression_steps,
                    )?;
                }
            }
            Instruction::Barrier { .. } => {
                for ev in events {
                    apply_channel_recorded_real(
                        &mut phi,
                        &ev.qubits,
                        &ev.channel,
                        options,
                        &mut tape,
                        &mut discarded_trace,
                        &mut max_rank_seen,
                        &mut compression_steps,
                    )?;
                }
            }
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => unreachable!("validated above"),
        }
        tape_range.push((t_start, tape.len()));
    }

    let report = SpectralDmReport {
        rank: phi.rank(),
        max_rank_seen,
        trace: phi.trace()?,
        purity: phi.purity()?,
        discarded_trace,
        compression_steps,
    };

    let (id_offset, traceless) = hamiltonian.split_identity();
    let masked: Vec<(f64, usize, usize, u32)> = traceless
        .terms()
        .iter()
        .map(|(coeff, terms)| {
            let (xm, zm, ny) = pauli_masks(terms, n)?;
            Ok((*coeff, xm, zm, ny))
        })
        .collect::<Result<_>>()?;

    let dim = 1usize << n;
    let init_cap = phi.rank().max(1);
    require_real_ket_slab_bytes(
        &ctx,
        n,
        init_cap,
        format!("init lambda ({n} qubits, rank={init_cap})"),
    )?;
    let mut lambda = RealLambdaBuf {
        buf: GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim * init_cap)?,
        rank: phi.rank(),
        cap_rank: init_cap,
    };
    let traceless_value = {
        let mut scratch = lock_scratch(&phi.scratch);
        build_lambda_and_value_real_device(
            &ctx,
            &phi.kets,
            &mut lambda.buf,
            n,
            phi.rank(),
            &masked,
            &mut scratch,
        )?
    };
    let value = id_offset * report.trace + traceless_value;

    let mut gradient = vec![0.0f64; params.num_slots()];
    let earliest = match params.links().iter().map(|l| l.instruction).min() {
        Some(e) => e,
        None => {
            return Ok(Some(SpectralDmGradient {
                value,
                gradient,
                report,
            }));
        }
    };

    let last_nonunitary = nonunitary_insts.last().copied();
    if checkpoints.is_empty() || last_nonunitary.is_some_and(|last_nu| earliest > last_nu) {
        for idx in (earliest..num_inst).rev() {
            step_backward_gate_real(
                &mut phi,
                &mut lambda,
                &circuit.instructions[idx],
                &links_by_inst[idx],
                idx > earliest,
                &mut gradient,
            )?;
        }
        return Ok(Some(SpectralDmGradient {
            value,
            gradient,
            report,
        }));
    }

    let num_segs = checkpoints.len();
    let mut seg_starts: Vec<usize> = checkpoints.iter().map(|&(i, _)| i).collect();
    seg_starts.push(num_inst);
    let first_cp_idx = checkpoints[0].0;

    for seg in (0..num_segs).rev() {
        let s_start = seg_starts[seg];
        let s_end = seg_starts[seg + 1];
        if s_end <= earliest {
            break;
        }

        if seg > 0 || earliest >= first_cp_idx {
            let (_, cp_snap) = checkpoints.pop().expect("checkpoint exists for segment");
            phi.restore_checkpoint_owned(cp_snap, options.max_rank, &mut dev_pool)?;
        } else {
            phi.restore_checkpoint_ref(&checkpoints[0].1, options.max_rank)?;
        }

        let mut post_gate_snaps: Vec<(usize, GpuRealCheckpoint)> = Vec::new();
        for (idx, inst) in circuit.instructions[s_start..s_end].iter().enumerate() {
            let abs_idx = s_start + idx;
            let (t0, t1) = tape_range[abs_idx];
            if let Instruction::Gate { gate, targets } = inst {
                let ok = phi.try_apply_gate_unchecked(gate, targets, false)?;
                debug_assert!(ok);
            }
            if t0 < t1 {
                post_gate_snaps.push((abs_idx, phi.snapshot_checkpoint(&mut dev_pool)?));
                for rec in &tape[t0..t1] {
                    replay_compression_forward_real(&mut phi, rec, options.max_rank)?;
                }
            }
        }

        let stop = s_start.max(earliest);
        for abs_idx in (stop..s_end).rev() {
            let (t0, t1) = tape_range[abs_idx];
            if t0 < t1 {
                {
                    let mut scratch = lock_scratch(&phi.scratch);
                    for rec in tape[t0..t1].iter().rev() {
                        backprop_compression_real(
                            &ctx,
                            &mut lambda,
                            n,
                            rec,
                            options.max_rank,
                            &mut scratch,
                        )?;
                    }
                }
                let (snap_idx, snap) = post_gate_snaps
                    .pop()
                    .expect("non-unitary snapshot recorded during replay");
                debug_assert_eq!(snap_idx, abs_idx);
                phi.restore_checkpoint_owned(snap, options.max_rank, &mut dev_pool)?;
            }

            step_backward_gate_real(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            )?;
        }
    }

    if earliest < first_cp_idx {
        let (_, cp0) = checkpoints.pop().expect("checkpoint 0 retained for prefix");
        phi.restore_checkpoint_owned(cp0, options.max_rank, &mut dev_pool)?;
        for abs_idx in (earliest..first_cp_idx).rev() {
            step_backward_gate_real(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            )?;
        }
    }

    Ok(Some(SpectralDmGradient {
        value,
        gradient,
        report,
    }))
}
