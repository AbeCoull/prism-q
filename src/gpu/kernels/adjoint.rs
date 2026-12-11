//! Kernel launchers for GPU complex and real adjoint gradients.

use cudarc::driver::{DeviceRepr, PushKernelArg, ValidAsZeroBits};

use crate::error::Result;
use crate::gpu::{GpuBuffer, GpuContext};

use super::{launch_counted, linear_cfg, require_u32, stream_and_fn};

pub(crate) const KERNEL_SOURCE: &str = include_str!("adjoint.cu");

pub(crate) const ADJ_SANDWICH_BATCH: usize = 8;
pub(crate) const RADJ_TILE_Q: usize = 11;
pub(crate) const RADJ_MAX_OPS: usize = 128;
pub(crate) const RADJ_MAX_COEFS: usize = 256;
pub(crate) const RADJ_MAX_PERSISTENT_BLOCKS: usize = 256;

pub(crate) const RADJ_MAT1: u32 = 0;
pub(crate) const RADJ_RY_GRAD: u32 = 1;
pub(crate) const RADJ_CX: u32 = 2;
pub(crate) const RADJ_CZ: u32 = 3;
pub(crate) const RADJ_SWAP: u32 = 4;
pub(crate) const RADJ_DENSE2Q: u32 = 5;
pub(crate) const RADJ_RY_GRAD_ONLY: u32 = 6;

const BLOCK_SIZE: u32 = 256;
const REDUCE_BLOCKS_CAP: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AdjMaskBatch {
    pub(crate) xmasks: [u64; ADJ_SANDWICH_BATCH],
    pub(crate) zmasks: [u64; ADJ_SANDWICH_BATCH],
    pub(crate) num_y: [u32; ADJ_SANDWICH_BATCH],
    pub(crate) count: u32,
    pub(crate) pad: u32,
}

impl Default for AdjMaskBatch {
    fn default() -> Self {
        Self {
            xmasks: [0; ADJ_SANDWICH_BATCH],
            zmasks: [0; ADJ_SANDWICH_BATCH],
            num_y: [0; ADJ_SANDWICH_BATCH],
            count: 0,
            pad: 0,
        }
    }
}

// SAFETY: `AdjMaskBatch` is `#[repr(C)]` with plain integer fields and explicit padding.
unsafe impl DeviceRepr for AdjMaskBatch {}
// SAFETY: zeroed bytes are valid for all fields.
unsafe impl ValidAsZeroBits for AdjMaskBatch {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RealAdjTileOps {
    pub(crate) c: [f64; RADJ_MAX_COEFS],
    pub(crate) op: [u32; RADJ_MAX_OPS],
    pub(crate) q: [u8; 16],
    pub(crate) num_ops: i32,
    pub(crate) low_contig: i32,
}

impl Default for RealAdjTileOps {
    fn default() -> Self {
        Self {
            c: [0.0; RADJ_MAX_COEFS],
            op: [0; RADJ_MAX_OPS],
            q: [0; 16],
            num_ops: 0,
            low_contig: 0,
        }
    }
}

// SAFETY: `RealAdjTileOps` is `#[repr(C)]` with plain `f64`, `u32`, `u8`, and `i32` fields.
unsafe impl DeviceRepr for RealAdjTileOps {}
// SAFETY: zeroed bytes are valid for all fields.
unsafe impl ValidAsZeroBits for RealAdjTileOps {}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_complex_build_lambda_and_value(
    ctx: &GpuContext,
    phi: &GpuBuffer<f64>,
    lambda: &mut GpuBuffer<f64>,
    dim: usize,
    group_xmasks: &GpuBuffer<u64>,
    group_offsets: &GpuBuffer<u32>,
    term_zmasks: &GpuBuffer<u64>,
    term_re: &GpuBuffer<f64>,
    term_im: &GpuBuffer<f64>,
    num_groups: usize,
) -> Result<f64> {
    let blocks = dim
        .div_ceil(BLOCK_SIZE as usize)
        .clamp(1, REDUCE_BLOCKS_CAP);
    let mut partials = GpuBuffer::<f64>::alloc_zeros(ctx.device(), blocks)?;
    let (stream, func) = stream_and_fn(ctx, "adjoint_complex_build_lambda_and_value")?;
    let dim_u64 = dim as u64;
    let ng_u32 = require_u32(
        "adjoint_complex_build_lambda_and_value",
        "num_groups",
        num_groups,
    )?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(phi.raw())
        .arg(lambda.raw_mut())
        .arg(&dim_u64)
        .arg(group_xmasks.raw())
        .arg(group_offsets.raw())
        .arg(term_zmasks.raw())
        .arg(term_re.raw())
        .arg(term_im.raw())
        .arg(&ng_u32)
        .arg(partials.raw_mut());
    let cfg = linear_cfg(BLOCK_SIZE, blocks as u32);
    // SAFETY: arguments match `adjoint_complex_build_lambda_and_value` in `adjoint.cu`.
    unsafe {
        launch_counted(
            builder,
            cfg,
            "adjoint_complex_build_lambda_and_value",
            ctx.device(),
            1,
        )
    }?;
    let mut host = vec![0.0f64; blocks];
    partials.copy_to_host(ctx.device(), &mut host)?;
    Ok(host.into_iter().sum())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_real_build_lambda_and_value(
    ctx: &GpuContext,
    phi: &GpuBuffer<f64>,
    lambda: &mut GpuBuffer<f64>,
    dim: usize,
    group_xmasks: &GpuBuffer<u64>,
    group_offsets: &GpuBuffer<u32>,
    term_zmasks: &GpuBuffer<u64>,
    term_re: &GpuBuffer<f64>,
    num_groups: usize,
) -> Result<f64> {
    let blocks = dim
        .div_ceil(BLOCK_SIZE as usize)
        .clamp(1, REDUCE_BLOCKS_CAP);
    let mut partials = GpuBuffer::<f64>::alloc_zeros(ctx.device(), blocks)?;
    let (stream, func) = stream_and_fn(ctx, "adjoint_real_build_lambda_and_value")?;
    let dim_u64 = dim as u64;
    let ng_u32 = require_u32(
        "adjoint_real_build_lambda_and_value",
        "num_groups",
        num_groups,
    )?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(phi.raw())
        .arg(lambda.raw_mut())
        .arg(&dim_u64)
        .arg(group_xmasks.raw())
        .arg(group_offsets.raw())
        .arg(term_zmasks.raw())
        .arg(term_re.raw())
        .arg(&ng_u32)
        .arg(partials.raw_mut());
    let cfg = linear_cfg(BLOCK_SIZE, blocks as u32);
    // SAFETY: arguments match `adjoint_real_build_lambda_and_value` in `adjoint.cu`.
    unsafe {
        launch_counted(
            builder,
            cfg,
            "adjoint_real_build_lambda_and_value",
            ctx.device(),
            1,
        )
    }?;
    let mut host = vec![0.0f64; blocks];
    partials.copy_to_host(ctx.device(), &mut host)?;
    Ok(host.into_iter().sum())
}

pub(crate) fn launch_complex_pauli_sandwiches_im(
    ctx: &GpuContext,
    lambda: &GpuBuffer<f64>,
    phi: &GpuBuffer<f64>,
    dim: usize,
    masks: &[(usize, usize, u32)],
) -> Result<Vec<f64>> {
    launch_sandwiches_im_inner(
        ctx,
        "adjoint_complex_pauli_sandwiches_im",
        lambda,
        phi,
        dim,
        masks,
    )
}

pub(crate) fn launch_real_pauli_sandwiches_im(
    ctx: &GpuContext,
    lambda: &GpuBuffer<f64>,
    phi: &GpuBuffer<f64>,
    dim: usize,
    masks: &[(usize, usize, u32)],
) -> Result<Vec<f64>> {
    launch_sandwiches_im_inner(
        ctx,
        "adjoint_real_pauli_sandwiches_im",
        lambda,
        phi,
        dim,
        masks,
    )
}

fn launch_sandwiches_im_inner(
    ctx: &GpuContext,
    kernel_name: &'static str,
    lambda: &GpuBuffer<f64>,
    phi: &GpuBuffer<f64>,
    dim: usize,
    masks: &[(usize, usize, u32)],
) -> Result<Vec<f64>> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    let blocks = dim
        .div_ceil(BLOCK_SIZE as usize)
        .clamp(1, REDUCE_BLOCKS_CAP);
    let mut partials = GpuBuffer::<f64>::alloc_zeros(ctx.device(), blocks * ADJ_SANDWICH_BATCH)?;
    let mut host = vec![0.0f64; blocks * ADJ_SANDWICH_BATCH];
    let mut out = Vec::with_capacity(masks.len());
    let dim_u64 = dim as u64;

    for chunk in masks.chunks(ADJ_SANDWICH_BATCH) {
        let mut batch = AdjMaskBatch {
            count: chunk.len() as u32,
            ..Default::default()
        };
        for (i, &(xm, zm, ny)) in chunk.iter().enumerate() {
            batch.xmasks[i] = xm as u64;
            batch.zmasks[i] = zm as u64;
            batch.num_y[i] = ny;
        }
        let (stream, func) = stream_and_fn(ctx, kernel_name)?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(lambda.raw())
            .arg(phi.raw())
            .arg(&dim_u64)
            .arg(&batch)
            .arg(partials.raw_mut());
        let cfg = linear_cfg(BLOCK_SIZE, blocks as u32);
        // SAFETY: arguments match `adjoint_{complex,real}_pauli_sandwiches_im` in `adjoint.cu`.
        unsafe { launch_counted(builder, cfg, kernel_name, ctx.device(), 1) }?;

        let count = chunk.len();
        partials.copy_prefix_to_host(ctx.device(), &mut host[..blocks * count])?;
        for m in 0..count {
            let mut sum = 0.0;
            for b in 0..blocks {
                sum += host[b * count + m];
            }
            out.push(sum);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_real_adjoint_reverse_tile(
    ctx: &GpuContext,
    phi: &mut GpuBuffer<f64>,
    lam: &mut GpuBuffer<f64>,
    num_qubits: usize,
    tile_q: usize,
    tile_grads: usize,
    ops: &RealAdjTileOps,
    d_grad_partials: &mut GpuBuffer<f64>,
    d_op_indices: &GpuBuffer<u32>,
    d_grad_out: &mut GpuBuffer<f64>,
) -> Result<()> {
    let num_tiles = 1u64 << (num_qubits - tile_q);
    let grid_blocks = (num_tiles as usize).clamp(1, RADJ_MAX_PERSISTENT_BLOCKS) as u32;
    let tile_q_u32 = tile_q as u32;
    let tile_grads_u32 = require_u32("real_adjoint_reverse_tile", "tile_grads", tile_grads)?;

    {
        let (stream, func) = stream_and_fn(ctx, "real_adjoint_reverse_tile")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(phi.raw_mut())
            .arg(lam.raw_mut())
            .arg(&num_tiles)
            .arg(&tile_q_u32)
            .arg(&tile_grads_u32)
            .arg(ops)
            .arg(d_grad_partials.raw_mut());
        let cfg = linear_cfg(BLOCK_SIZE, grid_blocks);
        // SAFETY: arguments match `real_adjoint_reverse_tile` in `adjoint.cu`, and
        // `d_grad_partials` has capacity >= `grid_blocks * 8 * tile_grads`.
        unsafe { launch_counted(builder, cfg, "real_adjoint_reverse_tile", ctx.device(), 1) }?;
    }

    if tile_grads > 0 {
        let num_warps = grid_blocks * 8;
        let (stream, func) = stream_and_fn(ctx, "adjoint_reduce_partials_to_slots")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(d_grad_partials.raw())
            .arg(&num_warps)
            .arg(&tile_grads_u32)
            .arg(d_op_indices.raw())
            .arg(d_grad_out.raw_mut());
        let cfg = linear_cfg(BLOCK_SIZE, tile_grads_u32);
        // SAFETY: arguments match `adjoint_reduce_partials_to_slots` in `adjoint.cu`.
        unsafe {
            launch_counted(
                builder,
                cfg,
                "adjoint_reduce_partials_to_slots",
                ctx.device(),
                0,
            )
        }?;
    }
    Ok(())
}
