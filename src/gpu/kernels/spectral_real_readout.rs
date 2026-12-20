//! Readout and reverse-mode adjoint gradient launchers for real-symmetric GPU `SpectralDm`.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::memory::GpuBuffer;

use super::spectral::SpectralScratch;
use super::{
    ensure_capacity, grid_for, grid_y_tiles, launch_counted, linear_cfg, require_i32, require_u32,
    stream_and_fn,
};

const BLOCK_SIZE: u32 = 256;

pub(crate) fn trace_real_device(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    scratch: &mut SpectralScratch,
) -> Result<f64> {
    let device = ctx.device();
    let total_amps = (1u64 << num_qubits) * (rank as u64);
    let blocks = total_amps.div_ceil(BLOCK_SIZE as u64).clamp(1, 1024) as u32;
    let partials = ensure_capacity(&mut scratch.partials, device, blocks as usize)?;
    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_trace_partials")?;
        let cfg = linear_cfg(BLOCK_SIZE, blocks);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw())
            .arg(&total_amps)
            .arg(partials.raw_mut());
        // SAFETY: `kets` holds `total_amps` f64s and `partials` holds `blocks` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_real_trace_partials", device, 1) }?;
    }
    scratch.host_f64.resize(blocks as usize, 0.0);
    partials.copy_prefix_to_host(device, &mut scratch.host_f64[..blocks as usize])?;
    Ok(scratch.host_f64[..blocks as usize].iter().sum())
}

pub(crate) fn probabilities_real_device(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    scratch: &mut SpectralScratch,
    out: &mut [f64],
) -> Result<()> {
    let device = ctx.device();
    let dim = 1usize << num_qubits;
    let dim_u64 = dim as u64;
    let r_i = require_i32("spectral_real_probabilities", "rank", rank)?;
    let probs_buf = ensure_capacity(&mut scratch.probs, device, dim)?;
    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_probabilities")?;
        let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim_u64, BLOCK_SIZE));
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw())
            .arg(&dim_u64)
            .arg(&r_i)
            .arg(probs_buf.raw_mut());
        // SAFETY: `kets` holds `dim * rank` f64s and `probs_buf` holds `dim` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_real_probabilities", device, 1) }?;
    }
    probs_buf.copy_prefix_to_host(device, &mut out[..dim])
}

pub(crate) fn pauli_expectations_real_device(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    masks: &[(usize, usize, u32)],
    scratch: &mut SpectralScratch,
) -> Result<Vec<f64>> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    let device = ctx.device();
    let dim = 1u64 << num_qubits;
    let r_i = require_i32("spectral_real_pauli_partials", "rank", rank)?;
    let num_masks = masks.len();
    let num_masks_i = require_i32("spectral_real_pauli_partials", "num_masks", num_masks)?;
    let num_masks_u32 = require_u32("spectral_real_pauli_partials", "num_masks", num_masks)?;

    let mut xm_host = Vec::with_capacity(num_masks);
    let mut zm_host = Vec::with_capacity(num_masks);
    let mut ny_host = Vec::with_capacity(num_masks);
    for &(xm, zm, ny) in masks {
        xm_host.push(xm as u64);
        zm_host.push(zm as u64);
        ny_host.push(ny as i32);
    }

    let blocks_per_mask = dim.div_ceil(BLOCK_SIZE as u64).clamp(1, 256) as u32;
    let total_partials = num_masks * (blocks_per_mask as usize);
    let _ = ensure_capacity(&mut scratch.masks_x, device, num_masks)?;
    let _ = ensure_capacity(&mut scratch.masks_z, device, num_masks)?;
    let _ = ensure_capacity(&mut scratch.masks_y, device, num_masks)?;
    let _ = ensure_capacity(&mut scratch.partials, device, total_partials)?;
    scratch
        .masks_x
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &xm_host)?;
    scratch
        .masks_z
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &zm_host)?;
    scratch
        .masks_y
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &ny_host)?;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_pauli_partials")?;
        let mx = scratch.masks_x.as_ref().unwrap();
        let mz = scratch.masks_z.as_ref().unwrap();
        let my = scratch.masks_y.as_ref().unwrap();
        let partials = scratch.partials.as_mut().unwrap();
        for (y_off, y_cnt) in grid_y_tiles(num_masks_u32) {
            let cfg = LaunchConfig {
                grid_dim: (blocks_per_mask, y_cnt, 1),
                block_dim: (BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(kets.raw())
                .arg(&dim)
                .arg(&r_i)
                .arg(mx.raw())
                .arg(mz.raw())
                .arg(my.raw())
                .arg(&num_masks_i)
                .arg(&blocks_per_mask)
                .arg(partials.raw_mut())
                .arg(&y_off);
            // SAFETY: mask arrays have `num_masks` entries and `partials` holds `total_partials` f64s.
            unsafe { launch_counted(builder, cfg, "spectral_real_pauli_partials", device, 1) }?;
        }
    }

    scratch.host_f64.resize(total_partials, 0.0);
    scratch
        .partials
        .as_ref()
        .unwrap()
        .copy_prefix_to_host(device, &mut scratch.host_f64[..total_partials])?;
    let bpm = blocks_per_mask as usize;
    Ok((0..num_masks)
        .map(|m| scratch.host_f64[m * bpm..(m + 1) * bpm].iter().sum())
        .collect())
}

pub(crate) fn build_lambda_and_value_real_device(
    ctx: &GpuContext,
    phi: &GpuBuffer<f64>,
    lambda: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    terms: &[(f64, usize, usize, u32)],
    scratch: &mut SpectralScratch,
) -> Result<f64> {
    let device = ctx.device();
    let dim = 1usize << num_qubits;
    if terms.is_empty() {
        lambda.zero_prefix(device, dim * rank)?;
        return Ok(0.0);
    }
    let num_terms = terms.len();
    let mut coeffs = Vec::with_capacity(num_terms);
    let mut xm = Vec::with_capacity(num_terms);
    let mut zm = Vec::with_capacity(num_terms);
    let mut ny = Vec::with_capacity(num_terms);
    for &(c, x, z, y) in terms {
        debug_assert_eq!(y & 1, 0);
        coeffs.push(c);
        xm.push(x as u64);
        zm.push(z as u64);
        ny.push(y as i32);
    }

    let dim_u64 = dim as u64;
    let r_i = require_i32("spectral_real_build_lambda_and_value", "rank", rank)?;
    let n_terms_i = require_i32(
        "spectral_real_build_lambda_and_value",
        "num_terms",
        num_terms,
    )?;
    let blocks = dim_u64.div_ceil(BLOCK_SIZE as u64).clamp(1, 1024) as u32;

    let _ = ensure_capacity(&mut scratch.coeffs, device, num_terms)?;
    let _ = ensure_capacity(&mut scratch.masks_x, device, num_terms)?;
    let _ = ensure_capacity(&mut scratch.masks_z, device, num_terms)?;
    let _ = ensure_capacity(&mut scratch.masks_y, device, num_terms)?;
    let _ = ensure_capacity(&mut scratch.partials, device, blocks as usize)?;
    scratch
        .coeffs
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &coeffs)?;
    scratch
        .masks_x
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &xm)?;
    scratch
        .masks_z
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &zm)?;
    scratch
        .masks_y
        .as_mut()
        .unwrap()
        .copy_prefix_from_host(device, &ny)?;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_build_lambda_and_value")?;
        let c_buf = scratch.coeffs.as_ref().unwrap();
        let mx = scratch.masks_x.as_ref().unwrap();
        let mz = scratch.masks_z.as_ref().unwrap();
        let my = scratch.masks_y.as_ref().unwrap();
        let partials = scratch.partials.as_mut().unwrap();
        let cfg = linear_cfg(BLOCK_SIZE, blocks);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(phi.raw())
            .arg(lambda.raw_mut())
            .arg(&dim_u64)
            .arg(&r_i)
            .arg(c_buf.raw())
            .arg(mx.raw())
            .arg(mz.raw())
            .arg(my.raw())
            .arg(&n_terms_i)
            .arg(partials.raw_mut());
        // SAFETY: `phi` and `lambda` hold `dim * rank` f64s and are disjoint; term arrays match `num_terms`.
        unsafe {
            launch_counted(
                builder,
                cfg,
                "spectral_real_build_lambda_and_value",
                device,
                1,
            )
        }?;
    }

    scratch.host_f64.resize(blocks as usize, 0.0);
    scratch
        .partials
        .as_ref()
        .unwrap()
        .copy_prefix_to_host(device, &mut scratch.host_f64[..blocks as usize])?;
    Ok(scratch.host_f64[..blocks as usize].iter().sum())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_gen_grad_real_device(
    ctx: &GpuContext,
    phi: &GpuBuffer<f64>,
    lambda: &GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    xmask: usize,
    zmask: usize,
    num_y: u32,
    scratch: &mut SpectralScratch,
) -> Result<f64> {
    debug_assert_eq!(num_y & 1, 1);
    let device = ctx.device();
    let dim = 1u64 << num_qubits;
    let r_i = require_i32("spectral_real_accum_gen_grad", "rank", rank)?;
    let xm = xmask as u64;
    let zm = zmask as u64;
    let ny = num_y as i32;
    let blocks = dim.div_ceil(BLOCK_SIZE as u64).clamp(1, 1024) as u32;
    let partials = ensure_capacity(&mut scratch.partials, device, blocks as usize)?;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_accum_gen_grad")?;
        let cfg = linear_cfg(BLOCK_SIZE, blocks);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(phi.raw())
            .arg(lambda.raw())
            .arg(&dim)
            .arg(&r_i)
            .arg(&xm)
            .arg(&zm)
            .arg(&ny)
            .arg(partials.raw_mut());
        // SAFETY: `phi` and `lambda` hold `dim * rank` f64s and `partials` holds `blocks` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_real_accum_gen_grad", device, 1) }?;
    }

    scratch.host_f64.resize(blocks as usize, 0.0);
    partials.copy_prefix_to_host(device, &mut scratch.host_f64[..blocks as usize])?;
    Ok(scratch.host_f64[..blocks as usize].iter().sum())
}
