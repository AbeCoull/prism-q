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
const TILED_OP_TILE_MASK: u64 = 1023;
const REAL_TILED_OP_TILE_MASK: u64 = 2047;
const TILED_OP_MAX_BLOCKS: usize = 1024;
const TILED_OP_DIRECT_MAX_ZLO: u32 = 16;

pub(crate) const MIN_GPU_TILED_DIM: usize = 1024;
pub(crate) const MIN_GPU_REAL_TILED_DIM: usize = 2048;
pub(crate) const MIN_GPU_TILED_TERMS: usize = 64;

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

/// Evaluate `H|phi>` (optionally written to `lambda`) and return unnormalized
/// `(sum |phi|^2, Re <phi|H phi>, sum |H phi|^2)` using a 1024-amplitude SMEM
/// high-bit-tiled Walsh-Hadamard kernel.
pub(crate) fn launch_complex_tiled_operator(
    ctx: &GpuContext,
    phi: &GpuBuffer<f64>,
    lambda: Option<&mut GpuBuffer<f64>>,
    dim: usize,
    raw_terms: &[(u64, u64, f64, f64)],
) -> Result<(f64, f64, f64)> {
    debug_assert!(dim >= MIN_GPU_TILED_DIM && dim.is_power_of_two());

    let mut flat: Vec<(u64, u32, u32, u64, f64, f64)> = Vec::with_capacity(raw_terms.len());
    for &(xmask, zmask, re, im) in raw_terms {
        flat.push((
            xmask & !TILED_OP_TILE_MASK,
            (xmask & TILED_OP_TILE_MASK) as u32,
            (zmask & TILED_OP_TILE_MASK) as u32,
            zmask & !TILED_OP_TILE_MASK,
            re,
            im,
        ));
    }
    flat.sort_unstable_by_key(|&(x_hi, x_lo, z_lo, z_hi, _, _)| (x_hi, x_lo, z_lo, z_hi));

    let mut bucket_xhi = Vec::new();
    let mut bucket_sub_offsets = vec![0u32];
    let mut sub_xlo = Vec::new();
    let mut sub_mode = Vec::new();
    let mut sub_zlo_offsets = vec![0u32];
    let mut zlo_vals = Vec::new();
    let mut zlo_term_offsets = vec![0u32];
    let mut term_zhi = Vec::with_capacity(flat.len());
    let mut term_re = Vec::with_capacity(flat.len());
    let mut term_im = Vec::with_capacity(flat.len());

    let mut i = 0;
    while i < flat.len() {
        let x_hi = flat[i].0;
        let sub_start = sub_xlo.len();
        while i < flat.len() && flat[i].0 == x_hi {
            let x_lo = flat[i].1;
            let zlo_start = zlo_vals.len();
            while i < flat.len() && flat[i].0 == x_hi && flat[i].1 == x_lo {
                let z_lo = flat[i].2;
                let term_start = term_zhi.len();
                while i < flat.len() && flat[i].0 == x_hi && flat[i].1 == x_lo && flat[i].2 == z_lo
                {
                    let z_hi = flat[i].3;
                    let mut acc_re = flat[i].4;
                    let mut acc_im = flat[i].5;
                    i += 1;
                    while i < flat.len()
                        && flat[i].0 == x_hi
                        && flat[i].1 == x_lo
                        && flat[i].2 == z_lo
                        && flat[i].3 == z_hi
                    {
                        acc_re += flat[i].4;
                        acc_im += flat[i].5;
                        i += 1;
                    }
                    if acc_re != 0.0 || acc_im != 0.0 {
                        term_zhi.push(z_hi);
                        term_re.push(acc_re);
                        term_im.push(acc_im);
                    }
                }
                if term_zhi.len() > term_start {
                    zlo_vals.push(z_lo);
                    zlo_term_offsets.push(require_u32(
                        "adjoint_complex_tiled_operator",
                        "term_offset",
                        term_zhi.len(),
                    )?);
                }
            }
            if zlo_vals.len() > zlo_start {
                let n_zlo = (zlo_vals.len() - zlo_start) as u32;
                sub_xlo.push(x_lo);
                sub_mode.push(u32::from(n_zlo > TILED_OP_DIRECT_MAX_ZLO));
                sub_zlo_offsets.push(require_u32(
                    "adjoint_complex_tiled_operator",
                    "zlo_offset",
                    zlo_vals.len(),
                )?);
            }
        }
        if sub_xlo.len() > sub_start {
            bucket_xhi.push(x_hi);
            bucket_sub_offsets.push(require_u32(
                "adjoint_complex_tiled_operator",
                "sub_offset",
                sub_xlo.len(),
            )?);
        }
    }

    if bucket_xhi.is_empty() {
        return Ok((0.0, 0.0, 0.0));
    }

    let dev = ctx.device();
    let d_bucket_xhi = GpuBuffer::from_host(dev, &bucket_xhi)?;
    let d_bucket_sub_offsets = GpuBuffer::from_host(dev, &bucket_sub_offsets)?;
    let d_sub_xlo = GpuBuffer::from_host(dev, &sub_xlo)?;
    let d_sub_mode = GpuBuffer::from_host(dev, &sub_mode)?;
    let d_sub_zlo_offsets = GpuBuffer::from_host(dev, &sub_zlo_offsets)?;
    let d_zlo_vals = GpuBuffer::from_host(dev, &zlo_vals)?;
    let d_zlo_term_offsets = GpuBuffer::from_host(dev, &zlo_term_offsets)?;
    let d_term_zhi = GpuBuffer::from_host(dev, &term_zhi)?;
    let d_term_re = GpuBuffer::from_host(dev, &term_re)?;
    let d_term_im = GpuBuffer::from_host(dev, &term_im)?;

    let num_tiles = dim >> 10;
    let blocks = num_tiles.clamp(1, TILED_OP_MAX_BLOCKS);
    let mut partials = GpuBuffer::<f64>::alloc_zeros(dev, 3 * blocks)?;
    let (stream, func) = stream_and_fn(ctx, "adjoint_complex_tiled_operator")?;
    let dim_u64 = dim as u64;
    let num_buckets = require_u32(
        "adjoint_complex_tiled_operator",
        "num_buckets",
        bucket_xhi.len(),
    )?;
    let write_lambda: i32 = i32::from(lambda.is_some());

    let mut builder = stream.launch_builder(&func);
    builder.arg(phi.raw());
    match lambda {
        Some(lam) => {
            builder.arg(lam.raw_mut());
        }
        None => {
            builder.arg(phi.raw());
        }
    }
    builder
        .arg(&dim_u64)
        .arg(d_bucket_xhi.raw())
        .arg(d_bucket_sub_offsets.raw())
        .arg(&num_buckets)
        .arg(d_sub_xlo.raw())
        .arg(d_sub_mode.raw())
        .arg(d_sub_zlo_offsets.raw())
        .arg(d_zlo_vals.raw())
        .arg(d_zlo_term_offsets.raw())
        .arg(d_term_zhi.raw())
        .arg(d_term_re.raw())
        .arg(d_term_im.raw())
        .arg(&write_lambda)
        .arg(partials.raw_mut());
    let cfg = linear_cfg(BLOCK_SIZE, blocks as u32);
    // SAFETY: signature matches `adjoint_complex_tiled_operator` in `adjoint.cu`.
    // `phi` holds `dim` complex amplitudes (`dim >= 1024`, power of two), every CSR
    // offset array bounds its target buffer, `lambda` is only written when
    // `write_lambda != 0`, and `partials` holds three f64s per launched block.
    unsafe { launch_counted(builder, cfg, "adjoint_complex_tiled_operator", dev, 1) }?;

    let mut host = vec![0.0f64; 3 * blocks];
    partials.copy_to_host(dev, &mut host)?;
    let (s0, s1, s2) = host
        .as_chunks::<3>()
        .0
        .iter()
        .fold((0.0, 0.0, 0.0), |acc, p| {
            (acc.0 + p[0], acc.1 + p[1], acc.2 + p[2])
        });
    Ok((s0, s1, s2))
}

/// Evaluate real `H|phi>` (optionally written to `lambda`) and return unnormalized
/// `(sum phi^2, <phi|H phi>, sum (H phi)^2)` using a 2048-amplitude (`L = 11`, 32 KiB SMEM)
/// high-bit-tiled real Walsh-Hadamard kernel.
pub(crate) fn launch_real_tiled_operator(
    ctx: &GpuContext,
    phi: &GpuBuffer<f64>,
    lambda: Option<&mut GpuBuffer<f64>>,
    dim: usize,
    raw_terms: &[(u64, u64, f64)],
) -> Result<(f64, f64, f64)> {
    debug_assert!(dim >= MIN_GPU_REAL_TILED_DIM && dim.is_power_of_two());

    let mut flat: Vec<(u64, u32, u32, u64, f64)> = Vec::with_capacity(raw_terms.len());
    for &(xmask, zmask, re) in raw_terms {
        if re == 0.0 {
            continue;
        }
        flat.push((
            xmask & !REAL_TILED_OP_TILE_MASK,
            (xmask & REAL_TILED_OP_TILE_MASK) as u32,
            (zmask & REAL_TILED_OP_TILE_MASK) as u32,
            zmask & !REAL_TILED_OP_TILE_MASK,
            re,
        ));
    }
    flat.sort_unstable_by_key(|&(x_hi, x_lo, z_lo, z_hi, _)| (x_hi, x_lo, z_lo, z_hi));

    let mut bucket_xhi = Vec::new();
    let mut bucket_sub_offsets = vec![0u32];
    let mut sub_xlo = Vec::new();
    let mut sub_mode = Vec::new();
    let mut sub_zlo_offsets = vec![0u32];
    let mut zlo_vals = Vec::new();
    let mut zlo_term_offsets = vec![0u32];
    let mut term_zhi = Vec::with_capacity(flat.len());
    let mut term_re = Vec::with_capacity(flat.len());

    let mut i = 0;
    while i < flat.len() {
        let x_hi = flat[i].0;
        let sub_start = sub_xlo.len();
        while i < flat.len() && flat[i].0 == x_hi {
            let x_lo = flat[i].1;
            let zlo_start = zlo_vals.len();
            while i < flat.len() && flat[i].0 == x_hi && flat[i].1 == x_lo {
                let z_lo = flat[i].2;
                let term_start = term_zhi.len();
                while i < flat.len() && flat[i].0 == x_hi && flat[i].1 == x_lo && flat[i].2 == z_lo
                {
                    let z_hi = flat[i].3;
                    let mut acc_re = flat[i].4;
                    i += 1;
                    while i < flat.len()
                        && flat[i].0 == x_hi
                        && flat[i].1 == x_lo
                        && flat[i].2 == z_lo
                        && flat[i].3 == z_hi
                    {
                        acc_re += flat[i].4;
                        i += 1;
                    }
                    if acc_re != 0.0 {
                        term_zhi.push(z_hi);
                        term_re.push(acc_re);
                    }
                }
                if term_zhi.len() > term_start {
                    zlo_vals.push(z_lo);
                    zlo_term_offsets.push(require_u32(
                        "adjoint_real_tiled_operator",
                        "term_offset",
                        term_zhi.len(),
                    )?);
                }
            }
            if zlo_vals.len() > zlo_start {
                let n_zlo = (zlo_vals.len() - zlo_start) as u32;
                sub_xlo.push(x_lo);
                sub_mode.push(u32::from(n_zlo > TILED_OP_DIRECT_MAX_ZLO));
                sub_zlo_offsets.push(require_u32(
                    "adjoint_real_tiled_operator",
                    "zlo_offset",
                    zlo_vals.len(),
                )?);
            }
        }
        if sub_xlo.len() > sub_start {
            bucket_xhi.push(x_hi);
            bucket_sub_offsets.push(require_u32(
                "adjoint_real_tiled_operator",
                "sub_offset",
                sub_xlo.len(),
            )?);
        }
    }

    if bucket_xhi.is_empty() {
        if let Some(lam) = lambda {
            lam.zero(ctx.device())?;
        }
        return Ok((0.0, 0.0, 0.0));
    }

    let dev = ctx.device();
    let d_bucket_xhi = GpuBuffer::from_host(dev, &bucket_xhi)?;
    let d_bucket_sub_offsets = GpuBuffer::from_host(dev, &bucket_sub_offsets)?;
    let d_sub_xlo = GpuBuffer::from_host(dev, &sub_xlo)?;
    let d_sub_mode = GpuBuffer::from_host(dev, &sub_mode)?;
    let d_sub_zlo_offsets = GpuBuffer::from_host(dev, &sub_zlo_offsets)?;
    let d_zlo_vals = GpuBuffer::from_host(dev, &zlo_vals)?;
    let d_zlo_term_offsets = GpuBuffer::from_host(dev, &zlo_term_offsets)?;
    let d_term_zhi = GpuBuffer::from_host(dev, &term_zhi)?;
    let d_term_re = GpuBuffer::from_host(dev, &term_re)?;

    let num_tiles = dim >> 11;
    let blocks = num_tiles.clamp(1, TILED_OP_MAX_BLOCKS);
    let mut partials = GpuBuffer::<f64>::alloc_zeros(dev, 3 * blocks)?;
    let (stream, func) = stream_and_fn(ctx, "adjoint_real_tiled_operator")?;
    let dim_u64 = dim as u64;
    let num_buckets = require_u32(
        "adjoint_real_tiled_operator",
        "num_buckets",
        bucket_xhi.len(),
    )?;
    let write_lambda: i32 = i32::from(lambda.is_some());

    let mut builder = stream.launch_builder(&func);
    builder.arg(phi.raw());
    match lambda {
        Some(lam) => {
            builder.arg(lam.raw_mut());
        }
        None => {
            builder.arg(phi.raw());
        }
    }
    builder
        .arg(&dim_u64)
        .arg(d_bucket_xhi.raw())
        .arg(d_bucket_sub_offsets.raw())
        .arg(&num_buckets)
        .arg(d_sub_xlo.raw())
        .arg(d_sub_mode.raw())
        .arg(d_sub_zlo_offsets.raw())
        .arg(d_zlo_vals.raw())
        .arg(d_zlo_term_offsets.raw())
        .arg(d_term_zhi.raw())
        .arg(d_term_re.raw())
        .arg(&write_lambda)
        .arg(partials.raw_mut());
    let cfg = linear_cfg(BLOCK_SIZE, blocks as u32);
    // SAFETY: signature matches `adjoint_real_tiled_operator` in `adjoint.cu`.
    // `phi` holds `dim` real amplitudes (`dim >= 2048`, power of two), every CSR
    // offset array bounds its target buffer, `lambda` is only written when
    // `write_lambda != 0`, and `partials` holds three f64s per launched block.
    unsafe { launch_counted(builder, cfg, "adjoint_real_tiled_operator", dev, 1) }?;

    let mut host = vec![0.0f64; 3 * blocks];
    partials.copy_to_host(dev, &mut host)?;
    let (s0, s1, s2) = host
        .as_chunks::<3>()
        .0
        .iter()
        .fold((0.0, 0.0, 0.0), |acc, p| {
            (acc.0 + p[0], acc.1 + p[1], acc.2 + p[2])
        });
    Ok((s0, s1, s2))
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
