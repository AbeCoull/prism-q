//! CUDA GPU adjoint gradients: complex wave adjoint on `StatevectorBackend` and
//! 11-qubit real adjoint tiling on `RealStatevectorBackend`.

use std::collections::VecDeque;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::Arc;

use crate::backend::real_statevector::{RealStatevectorBackend, mat2_to_real, mat4_to_real};
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{Backend, expand_for_backend, fuse_for_backend};
use crate::circuit::parameter::{ParamLink, Parameters};
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{
    ExpectationGradient, Footprint, adjoint_is_real_eligible, expectation_gradient_within,
    group_real_terms_by_xmask, group_terms_by_xmask, inverse_instruction, kept_subcircuit,
    plan_sweep, reduce_adjoint_observable, validate_adjoint_circuit,
};
use crate::engines::unified_pauli::PauliTerm;
use crate::error::Result;
use crate::gates::Gate;
use crate::gpu::kernels::adjoint as ak;
use crate::gpu::{GpuBuffer, GpuContext};
use crate::limits::ResolvedLimits;

const ADJOINT_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
const RADJ_MAX_TILE_GRADS: usize = 64;

/// Device VRAM required for two adjoint statevectors (`phi` and `lambda`) plus
/// reduction and tile-partial scratch. Returns `None` on `usize` overflow.
pub(crate) fn adjoint_gpu_required_bytes(num_qubits: usize, real: bool) -> Option<usize> {
    let shift_guard = if real {
        usize::BITS as usize - 4
    } else {
        usize::BITS as usize - 5
    };
    if num_qubits >= shift_guard {
        return None;
    }
    let bytes_per_amp = if real { 16usize } else { 32usize };
    (1usize << num_qubits)
        .checked_mul(bytes_per_amp)
        .and_then(|b| b.checked_add(ADJOINT_SCRATCH_BYTES))
}

/// Compute `<H>` and its exact gradient on a CUDA device, selecting the 11-qubit
/// co-tiled real adjoint engine when the kept circuit and Hamiltonian are real, and
/// the wave-based complex GPU adjoint engine otherwise.
///
/// When `soft` is true (`AutoGpu`), widths below `gpu::min_qubits()` or larger than
/// free VRAM fall back to the CPU adjoint engine. When `soft` is false
/// (`StatevectorGpu`), widths below `gpu::min_qubits()` still fall back to host while
/// an oversized VRAM request returns `PrismError::ResourceLimit`.
pub(crate) fn expectation_gradient_with_gpu(
    ctx: &Arc<GpuContext>,
    soft: bool,
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationGradient> {
    validate_adjoint_circuit(circuit, params, limits)?;
    let n = circuit.num_qubits;

    if n < crate::gpu::min_qubits() {
        return expectation_gradient_within(circuit, hamiltonian, params, seed, limits, None);
    }

    let real = adjoint_is_real_eligible(circuit, hamiltonian);
    let needed = adjoint_gpu_required_bytes(n, real);

    if soft {
        let fits = match (needed, ctx.vram_available()) {
            (Some(req), Ok(free)) => req <= free,
            _ => false,
        };
        if !fits {
            return expectation_gradient_within(circuit, hamiltonian, params, seed, limits, None);
        }
    } else {
        ctx.require_device_bytes(
            if real {
                "real-statevector-gpu"
            } else {
                "statevector-gpu"
            },
            format!("the {n}-qubit adjoint state pair on the device"),
            needed,
        )?;
    }

    let (masked, in_cone, kept) = reduce_adjoint_observable(circuit, hamiltonian)?;

    if real {
        expectation_gradient_real_gpu(ctx, circuit, &masked, &in_cone, &kept, params, seed, limits)
    } else {
        expectation_gradient_complex_gpu(
            ctx, circuit, &masked, &in_cone, &kept, params, seed, limits,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn expectation_gradient_complex_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationGradient> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;

    let mut phi = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    phi.init(n, circuit.num_classical_bits)?;
    let forward = kept_subcircuit(circuit, kept);
    let expanded = expand_for_backend(&phi, &forward);
    let fused = fuse_for_backend(&phi, &expanded);
    phi.apply_instructions(&fused.instructions)?;

    let mut lambda = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;

    let value = build_complex_lambda_gpu(ctx, &phi, &mut lambda, dim, masked)?;

    let mut gradient = vec![0.0; params.num_slots()];
    let mut links: Vec<ParamLink> = params
        .links()
        .iter()
        .filter(|l| in_cone[l.instruction])
        .copied()
        .collect();
    links.sort_by_key(|l| l.instruction);

    let Some(earliest) = links.first().map(|l| l.instruction) else {
        return Ok(ExpectationGradient { value, gradient });
    };

    let sweep = &kept[kept.partition_point(|&i| i < earliest)..];
    let mut first_link = Vec::with_capacity(sweep.len() + 1);
    let mut cursor = 0;
    for &i in sweep {
        first_link.push(cursor);
        while cursor < links.len() && links[cursor].instruction == i {
            cursor += 1;
        }
    }
    first_link.push(cursor);

    let trainable: Vec<bool> = first_link.windows(2).map(|w| w[0] < w[1]).collect();
    let footprints: Vec<Footprint> = sweep
        .iter()
        .map(|&i| {
            let Instruction::Gate { gate, targets } = &circuit.instructions[i] else {
                unreachable!("the light cone keeps gate instructions only")
            };
            Footprint::of(gate, targets)
        })
        .collect();
    let plan = plan_sweep(&footprints, &trainable, n);

    let mut masks: Vec<(usize, usize, u32)> = Vec::new();
    let (mut evaluated, mut inverted) = (0, 0);
    for step in 0..=plan.last_step {
        let evaluate = evaluated..plan.evaluate.partition_point(|&(t, _)| t <= step);
        evaluated = evaluate.end;
        if !evaluate.is_empty() {
            masks.clear();
            masks.extend(plan.evaluate[evaluate.clone()].iter().map(|&(_, s)| {
                let f = &footprints[s];
                (f.xmask, f.zmask, f.num_y)
            }));
            let lam_buf = lambda.gpu_buffer().expect("lambda lives on GPU");
            let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
            let im_values =
                ak::launch_complex_pauli_sandwiches_im(ctx, lam_buf, phi_buf, dim, &masks)?;
            for (&(_, s), &im_val) in plan.evaluate[evaluate].iter().zip(&im_values) {
                for link in &links[first_link[s]..first_link[s + 1]] {
                    gradient[link.slot] += link.scale * im_val;
                }
            }
        }

        let invert = inverted..plan.invert.partition_point(|&(t, _)| t <= step);
        inverted = invert.end;
        if !invert.is_empty() {
            let stretch = circuit.with_instructions(
                plan.invert[invert]
                    .iter()
                    .map(|&(_, s)| inverse_instruction(&circuit.instructions[sweep[s]]))
                    .collect(),
            );
            let expanded = expand_for_backend(&phi, &stretch);
            let fused = fuse_for_backend(&phi, &expanded);
            phi.apply_instructions(&fused.instructions)?;
            lambda.apply_instructions(&fused.instructions)?;
        }
    }

    Ok(ExpectationGradient { value, gradient })
}

fn build_complex_lambda_gpu(
    ctx: &GpuContext,
    phi: &StatevectorBackend,
    lambda: &mut StatevectorBackend,
    dim: usize,
    masked: &[(f64, usize, usize, u32)],
) -> Result<f64> {
    let groups = group_terms_by_xmask(masked);
    if groups.is_empty() {
        return Ok(0.0);
    }
    let mut group_xmasks = Vec::with_capacity(groups.len());
    let mut group_offsets = Vec::with_capacity(groups.len() + 1);
    let mut term_zmasks = Vec::new();
    let mut term_re = Vec::new();
    let mut term_im = Vec::new();
    group_offsets.push(0u32);
    for g in &groups {
        group_xmasks.push(g.xmask as u64);
        for &(zmask, factor) in &g.terms {
            term_zmasks.push(zmask as u64);
            term_re.push(factor.re);
            term_im.push(factor.im);
        }
        group_offsets.push(term_zmasks.len() as u32);
    }
    let dev = ctx.device();
    let d_gx = GpuBuffer::from_host(dev, &group_xmasks)?;
    let d_go = GpuBuffer::from_host(dev, &group_offsets)?;
    let d_tz = GpuBuffer::from_host(dev, &term_zmasks)?;
    let d_tr = GpuBuffer::from_host(dev, &term_re)?;
    let d_ti = GpuBuffer::from_host(dev, &term_im)?;
    let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
    let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
    ak::launch_complex_build_lambda_and_value(
        ctx,
        phi_buf,
        lam_buf,
        dim,
        &d_gx,
        &d_go,
        &d_tz,
        &d_tr,
        &d_ti,
        groups.len(),
    )
}

fn build_real_lambda_gpu(
    ctx: &GpuContext,
    phi: &RealStatevectorBackend,
    lambda: &mut RealStatevectorBackend,
    dim: usize,
    masked: &[(f64, usize, usize, u32)],
) -> Result<f64> {
    let groups = group_real_terms_by_xmask(masked);
    if groups.is_empty() {
        return Ok(0.0);
    }
    let mut group_xmasks = Vec::with_capacity(groups.len());
    let mut group_offsets = Vec::with_capacity(groups.len() + 1);
    let mut term_zmasks = Vec::new();
    let mut term_re = Vec::new();
    group_offsets.push(0u32);
    for g in &groups {
        group_xmasks.push(g.xmask as u64);
        for &(zmask, factor) in &g.terms {
            term_zmasks.push(zmask as u64);
            term_re.push(factor);
        }
        group_offsets.push(term_zmasks.len() as u32);
    }
    let dev = ctx.device();
    let d_gx = GpuBuffer::from_host(dev, &group_xmasks)?;
    let d_go = GpuBuffer::from_host(dev, &group_offsets)?;
    let d_tz = GpuBuffer::from_host(dev, &term_zmasks)?;
    let d_tr = GpuBuffer::from_host(dev, &term_re)?;
    let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
    let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
    ak::launch_real_build_lambda_and_value(
        ctx,
        phi_buf,
        lam_buf,
        dim,
        &d_gx,
        &d_go,
        &d_tz,
        &d_tr,
        groups.len(),
    )
}

enum RealTileStep {
    Tile {
        ops: Box<ak::RealAdjTileOps>,
        tile_q: usize,
        op_indices: Vec<u32>,
    },
    Global {
        sweep_idx: usize,
        trainable: bool,
    },
}

#[derive(Clone, Copy)]
enum TileableRealOp {
    Id,
    Mat1([f64; 4]),
    RyGrad { theta: f64 },
    Cx,
    Cz,
    Swap,
    Dense2q([f64; 16]),
}

fn classify_real_tile_op(gate: &Gate, trainable: bool) -> Option<TileableRealOp> {
    if trainable {
        return match *gate {
            Gate::Ry(theta) => Some(TileableRealOp::RyGrad { theta }),
            Gate::Id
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
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => None,
        };
    }
    match gate {
        Gate::Id => Some(TileableRealOp::Id),
        Gate::H => Some(TileableRealOp::Mat1([
            FRAC_1_SQRT_2,
            FRAC_1_SQRT_2,
            FRAC_1_SQRT_2,
            -FRAC_1_SQRT_2,
        ])),
        Gate::X => Some(TileableRealOp::Mat1([0.0, 1.0, 1.0, 0.0])),
        Gate::Z => Some(TileableRealOp::Mat1([1.0, 0.0, 0.0, -1.0])),
        Gate::Ry(theta) => {
            let (s, c) = (-theta * 0.5).sin_cos();
            Some(TileableRealOp::Mat1([c, -s, s, c]))
        }
        Gate::Cx => Some(TileableRealOp::Cx),
        Gate::Cz => Some(TileableRealOp::Cz),
        Gate::Swap => Some(TileableRealOp::Swap),
        Gate::Fused(m) => {
            let rm = mat2_to_real(m)?;
            // Inverse of real orthogonal 2x2 is its transpose.
            Some(TileableRealOp::Mat1([
                rm[0][0], rm[1][0], rm[0][1], rm[1][1],
            ]))
        }
        Gate::Fused2q(m) => {
            let rm = mat4_to_real(m)?;
            let mut inv = [0.0f64; 16];
            for r in 0..4 {
                for c in 0..4 {
                    inv[r * 4 + c] = rm[c][r];
                }
            }
            Some(TileableRealOp::Dense2q(inv))
        }
        Gate::Cu(m) => {
            let rm = mat2_to_real(m)?;
            // Inverse of real controlled U (control=q0, target=q1) is diag(I, rm^T).
            let mut inv = [0.0f64; 16];
            inv[0] = 1.0;
            inv[5] = 1.0;
            inv[10] = rm[0][0];
            inv[11] = rm[1][0];
            inv[14] = rm[0][1];
            inv[15] = rm[1][1];
            Some(TileableRealOp::Dense2q(inv))
        }
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => None,
    }
}

fn op_coef_count(op: TileableRealOp) -> usize {
    match op {
        TileableRealOp::Id | TileableRealOp::Cx | TileableRealOp::Cz | TileableRealOp::Swap => 0,
        TileableRealOp::RyGrad { .. } => 2,
        TileableRealOp::Mat1(_) => 4,
        TileableRealOp::Dense2q(_) => 16,
    }
}

/// Partition the reverse sweep into 11-qubit co-tiles (respecting qubit-chain DAG
/// dependencies) with global fallback steps for wide or multi-controlled real gates.
fn plan_real_reverse_tiles(
    circuit: &Circuit,
    sweep: &[usize],
    trainable: &[bool],
    num_qubits: usize,
) -> Vec<RealTileStep> {
    let len = sweep.len();
    let tile_q = num_qubits.min(ak::RADJ_TILE_Q);

    let mut targets_of: Vec<&[usize]> = Vec::with_capacity(len);
    let mut tile_ops: Vec<Option<TileableRealOp>> = Vec::with_capacity(len);
    let mut queues: Vec<VecDeque<usize>> = vec![VecDeque::new(); num_qubits];

    for (s, &inst_idx) in sweep.iter().enumerate() {
        let Instruction::Gate { gate, targets } = &circuit.instructions[inst_idx] else {
            unreachable!("the light cone keeps gate instructions only")
        };
        targets_of.push(targets.as_slice());
        tile_ops.push(classify_real_tile_op(gate, trainable[s]));
    }
    // Reverse order: highest index sits at the front of each qubit's queue.
    for s in (0..len).rev() {
        for &q in targets_of[s] {
            queues[q].push_back(s);
        }
    }

    let mut scheduled = vec![false; len];
    let mut remaining = len;
    let mut remaining_trainable = trainable.iter().filter(|&&t| t).count();
    let mut steps = Vec::new();

    let is_ready = |s: usize, queues: &[VecDeque<usize>], targets_of: &[&[usize]]| -> bool {
        targets_of[s].iter().all(|&q| queues[q].front() == Some(&s))
    };

    let mut ready_candidates: Vec<usize> = Vec::new();
    let refresh_ready = |queues: &[VecDeque<usize>], scheduled: &[bool], out: &mut Vec<usize>| {
        out.clear();
        for q_deque in queues {
            if let Some(&s) = q_deque.front()
                && !scheduled[s]
                && is_ready(s, queues, &targets_of)
                && !out.contains(&s)
            {
                out.push(s);
            }
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
    };

    while remaining > 0 {
        if remaining_trainable == 0 {
            break;
        }
        refresh_ready(&queues, &scheduled, &mut ready_candidates);

        // Drain any ready Id gates immediately.
        let mut drained_id = false;
        for &s in &ready_candidates {
            if matches!(tile_ops[s], Some(TileableRealOp::Id)) {
                scheduled[s] = true;
                remaining -= 1;
                for &q in targets_of[s] {
                    queues[q].pop_front();
                }
                drained_id = true;
            }
        }
        if drained_id {
            continue;
        }

        // Find highest-index ready tileable op; if none, execute one ready global op.
        let Some(&seed_op) = ready_candidates.iter().find(|&&s| tile_ops[s].is_some()) else {
            let s = ready_candidates[0];
            scheduled[s] = true;
            remaining -= 1;
            if trainable[s] {
                remaining_trainable -= 1;
            }
            for &q in targets_of[s] {
                queues[q].pop_front();
            }
            steps.push(RealTileStep::Global {
                sweep_idx: s,
                trainable: trainable[s],
            });
            continue;
        };

        let mut tile_mask = 0u64;
        for &q in targets_of[seed_op] {
            tile_mask |= 1u64 << q;
        }

        let mut packed_s: Vec<(usize, TileableRealOp, bool)> = Vec::new();
        let mut coef_used = 0usize;
        let mut grad_used = 0usize;

        loop {
            if remaining_trainable == 0 || packed_s.len() >= ak::RADJ_MAX_OPS {
                break;
            }
            refresh_ready(&queues, &scheduled, &mut ready_candidates);

            // Pick best ready tileable op: prioritize 0 added qubits, then fewest added qubits.
            let mut best: Option<(usize, u32)> = None;
            for &s in &ready_candidates {
                let Some(top) = tile_ops[s] else { continue };
                if matches!(top, TileableRealOp::Id) {
                    best = Some((s, 0));
                    break;
                }
                let need_coefs = op_coef_count(top);
                if coef_used + need_coefs > ak::RADJ_MAX_COEFS {
                    continue;
                }
                if matches!(top, TileableRealOp::RyGrad { .. }) && grad_used >= RADJ_MAX_TILE_GRADS
                {
                    continue;
                }
                let mut op_mask = 0u64;
                for &q in targets_of[s] {
                    op_mask |= 1u64 << q;
                }
                let added = (op_mask & !tile_mask).count_ones();
                if tile_mask.count_ones() + added > tile_q as u32 {
                    continue;
                }
                if best.is_none_or(|(_, best_added)| added < best_added) {
                    best = Some((s, added));
                    if added == 0 {
                        break;
                    }
                }
            }

            let Some((chosen, _)) = best else {
                break;
            };
            let top = tile_ops[chosen].expect("chosen op is tileable");
            scheduled[chosen] = true;
            remaining -= 1;
            for &q in targets_of[chosen] {
                queues[q].pop_front();
                tile_mask |= 1u64 << q;
            }
            if matches!(top, TileableRealOp::Id) {
                continue;
            }
            let grad_only = if matches!(top, TileableRealOp::RyGrad { .. }) {
                remaining_trainable -= 1;
                grad_used += 1;
                remaining_trainable == 0
            } else {
                false
            };
            coef_used += if grad_only { 0 } else { op_coef_count(top) };
            packed_s.push((chosen, top, grad_only));
        }

        // Pad tile_mask to `tile_q` qubits with lowest unused qubits for memory coalescing.
        for q in 0..num_qubits {
            if (tile_mask.count_ones() as usize) >= tile_q {
                break;
            }
            tile_mask |= 1u64 << q;
        }

        let mut ops = Box::new(ak::RealAdjTileOps::default());
        let mut q_to_local = [0u8; 64];
        let mut local_idx = 0usize;
        for (q, slot) in q_to_local.iter_mut().enumerate().take(num_qubits) {
            if ((tile_mask >> q) & 1) != 0 {
                ops.q[local_idx] = q as u8;
                *slot = local_idx as u8;
                local_idx += 1;
            }
        }
        debug_assert_eq!(local_idx, tile_q);
        ops.low_contig = i32::from((0..tile_q).all(|b| ops.q[b] as usize == b));

        let mut op_indices: Vec<u32> = Vec::with_capacity(grad_used);
        let mut ci = 0usize;
        let mut oi = 0usize;
        for (s, top, grad_only) in packed_s {
            let tgts = targets_of[s];
            match top {
                TileableRealOp::Id => {}
                TileableRealOp::Mat1(m) => {
                    let tq = u32::from(q_to_local[tgts[0]]);
                    ops.c[ci..ci + 4].copy_from_slice(&m);
                    ops.op[oi] = ak::RADJ_MAT1 | (tq << 4) | ((ci as u32) << 16);
                    ci += 4;
                    oi += 1;
                }
                TileableRealOp::RyGrad { theta } => {
                    let tq = u32::from(q_to_local[tgts[0]]);
                    let g_slot = op_indices.len() as u32;
                    op_indices.push(s as u32);
                    if grad_only {
                        ops.op[oi] = ak::RADJ_RY_GRAD_ONLY | (tq << 4) | (g_slot << 8);
                    } else {
                        let (sn, cs) = (-theta * 0.5).sin_cos();
                        ops.c[ci] = cs;
                        ops.c[ci + 1] = sn;
                        ops.op[oi] =
                            ak::RADJ_RY_GRAD | (tq << 4) | (g_slot << 8) | ((ci as u32) << 16);
                        ci += 2;
                    }
                    oi += 1;
                }
                TileableRealOp::Cx => {
                    let c = u32::from(q_to_local[tgts[0]]);
                    let t = u32::from(q_to_local[tgts[1]]);
                    ops.op[oi] = ak::RADJ_CX | (c << 4) | (t << 8);
                    oi += 1;
                }
                TileableRealOp::Cz => {
                    let q0 = u32::from(q_to_local[tgts[0]]);
                    let q1 = u32::from(q_to_local[tgts[1]]);
                    ops.op[oi] = ak::RADJ_CZ | (q0 << 4) | (q1 << 8);
                    oi += 1;
                }
                TileableRealOp::Swap => {
                    let q0 = u32::from(q_to_local[tgts[0]]);
                    let q1 = u32::from(q_to_local[tgts[1]]);
                    ops.op[oi] = ak::RADJ_SWAP | (q0 << 4) | (q1 << 8);
                    oi += 1;
                }
                TileableRealOp::Dense2q(m) => {
                    let q0 = u32::from(q_to_local[tgts[0]]);
                    let q1 = u32::from(q_to_local[tgts[1]]);
                    ops.c[ci..ci + 16].copy_from_slice(&m);
                    ops.op[oi] = ak::RADJ_DENSE2Q | (q0 << 4) | (q1 << 8) | ((ci as u32) << 16);
                    ci += 16;
                    oi += 1;
                }
            }
        }
        ops.num_ops = oi as i32;
        if oi > 0 {
            steps.push(RealTileStep::Tile {
                ops,
                tile_q,
                op_indices,
            });
        }
    }

    steps
}

#[allow(clippy::too_many_arguments)]
fn expectation_gradient_real_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationGradient> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;

    let mut phi = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    phi.init(n, circuit.num_classical_bits)?;
    let forward = kept_subcircuit(circuit, kept);
    let expanded = expand_for_backend(&phi, &forward);
    let fused = fuse_for_backend(&phi, &expanded);
    phi.apply_instructions(&fused.instructions)?;

    let mut lambda = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;

    let value = build_real_lambda_gpu(ctx, &phi, &mut lambda, dim, masked)?;

    let mut gradient = vec![0.0; params.num_slots()];
    let mut links: Vec<ParamLink> = params
        .links()
        .iter()
        .filter(|l| in_cone[l.instruction])
        .copied()
        .collect();
    links.sort_by_key(|l| l.instruction);

    let Some(earliest) = links.first().map(|l| l.instruction) else {
        return Ok(ExpectationGradient { value, gradient });
    };

    let sweep = &kept[kept.partition_point(|&i| i < earliest)..];
    let mut first_link = Vec::with_capacity(sweep.len() + 1);
    let mut cursor = 0;
    for &i in sweep {
        first_link.push(cursor);
        while cursor < links.len() && links[cursor].instruction == i {
            cursor += 1;
        }
    }
    first_link.push(cursor);

    let trainable: Vec<bool> = first_link.windows(2).map(|w| w[0] < w[1]).collect();
    let steps = plan_real_reverse_tiles(circuit, sweep, &trainable, n);

    let dev = ctx.device();
    let max_warps = ak::RADJ_MAX_PERSISTENT_BLOCKS * 8;
    let mut d_grad_partials = GpuBuffer::<f64>::alloc_zeros(dev, max_warps * RADJ_MAX_TILE_GRADS)?;
    let mut d_grad_out = GpuBuffer::<f64>::alloc_zeros(dev, sweep.len().max(1))?;
    let mut d_op_indices = GpuBuffer::<u32>::alloc_zeros(dev, RADJ_MAX_TILE_GRADS)?;
    let mut host_global_im: Vec<(usize, f64)> = Vec::new();
    let mut any_tile_grads = false;

    for step in &steps {
        match step {
            RealTileStep::Tile {
                ops,
                tile_q,
                op_indices,
            } => {
                if !op_indices.is_empty() {
                    d_op_indices.copy_prefix_from_host(dev, op_indices)?;
                    any_tile_grads = true;
                }
                let phi_buf = phi.gpu_buffer_mut().expect("phi lives on GPU");
                let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                ak::launch_real_adjoint_reverse_tile(
                    ctx,
                    phi_buf,
                    lam_buf,
                    n,
                    *tile_q,
                    op_indices.len(),
                    ops,
                    &mut d_grad_partials,
                    &d_op_indices,
                    &mut d_grad_out,
                )?;
            }
            RealTileStep::Global {
                sweep_idx,
                trainable: is_tr,
            } => {
                let s = *sweep_idx;
                let inst = &circuit.instructions[sweep[s]];
                if *is_tr {
                    let Instruction::Gate { gate, targets } = inst else {
                        unreachable!("the light cone keeps gate instructions only")
                    };
                    let f = Footprint::of(gate, targets);
                    let lam_buf = lambda.gpu_buffer().expect("lambda lives on GPU");
                    let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                    let vals = ak::launch_real_pauli_sandwiches_im(
                        ctx,
                        lam_buf,
                        phi_buf,
                        dim,
                        &[(f.xmask, f.zmask, f.num_y)],
                    )?;
                    host_global_im.push((s, vals[0]));
                }
                let inv = inverse_instruction(inst);
                let inv_slice = [inv];
                phi.apply_instructions(&inv_slice)?;
                lambda.apply_instructions(&inv_slice)?;
            }
        }
    }

    if any_tile_grads {
        let mut raw_im = vec![0.0f64; sweep.len()];
        d_grad_out.copy_prefix_to_host(dev, &mut raw_im)?;
        for (s, &im_val) in raw_im.iter().enumerate() {
            if trainable[s] {
                for link in &links[first_link[s]..first_link[s + 1]] {
                    gradient[link.slot] += link.scale * im_val;
                }
            }
        }
    }
    for (s, im_val) in host_global_im {
        for link in &links[first_link[s]..first_link[s + 1]] {
            gradient[link.slot] += link.scale * im_val;
        }
    }

    Ok(ExpectationGradient { value, gradient })
}
