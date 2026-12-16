//! CUDA kernel launchers for the real Pauli-transfer matrix (PTM) density-matrix engine.

use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};

use crate::backend::ptm_density_matrix::ops::PtmOp;
use crate::backend::ptm_density_matrix::tile::{PTM_GPU_MAX_OPS, PtmTile};
use crate::error::Result;

use super::super::GpuContext;
use super::super::memory::GpuBuffer;
use super::{
    ensure_capacity, ensure_exact, ensure_scratch, grid_for, launch_counted, linear_cfg,
    require_i32, require_u32, stream_and_fn,
};

const BLOCK_SIZE: u32 = 256;

const PTM_OP_DIAG1: u32 = 0;
const PTM_OP_MAT1: u32 = 1;
const PTM_OP_CX: u32 = 2;
const PTM_OP_CZ: u32 = 3;
const PTM_OP_SWAP: u32 = 4;
const PTM_OP_DEPOL2: u32 = 5;
const PTM_OP_RZZ: u32 = 6;
const PTM_OP_MAT2: u32 = 7;

pub(crate) const KERNEL_SOURCE: &str = include_str!("ptm.cu");

/// Tile metadata and packed bytecode passed by value; mirrors `struct PtmTileMeta` in `ptm.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PtmTileMetaArg {
    tile_q: [u8; 8],
    outer_q: [u8; 24],
    k: i32,
    num_outer: i32,
    num_ops: i32,
    ops: [u32; PTM_GPU_MAX_OPS],
}

// SAFETY: plain `repr(C)` arrays and i32/u32 fields matching `struct PtmTileMeta` in `ptm.cu`.
unsafe impl cudarc::driver::DeviceRepr for PtmTileMetaArg {}

const _: () = {
    assert!(PTM_GPU_MAX_OPS == 64);
    assert!(std::mem::size_of::<PtmTileMetaArg>() == 300);
};

#[inline]
fn pack_op(kind: u32, qa: usize, qb: usize, coef_off: usize) -> u32 {
    debug_assert!(qa < 16 && qb < 16 && coef_off < (1 << 20));
    kind | ((qa as u32) << 4) | ((qb as u32) << 8) | ((coef_off as u32) << 12)
}

/// Zero `buffer` (`4^n` f64s) and write `2^{-n/2}` on the `2^n` `{I, Z}^n` entries.
pub(crate) fn init_zero(ctx: &GpuContext, buffer: &mut GpuBuffer<f64>, n: usize) -> Result<()> {
    let device = ctx.device();
    buffer.zero(device)?;
    let dim: u64 = 1u64 << n;
    let n_i = n as i32;
    let val = 2.0_f64.powf(-0.5 * n as f64);
    let (stream, func) = stream_and_fn(ctx, "ptm_init_zero")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder.arg(buffer.raw_mut()).arg(&n_i).arg(&val);
    // SAFETY: signature matches `ptm_init_zero`; every `ptm_iz_index(z, n)` stays
    // below `4^n`, and `z` covers `0..2^n` disjointly.
    unsafe { launch_counted(builder, cfg, "ptm_init_zero", device, 1) }
}

/// Purity `Tr(rho^2) = sum c_P^2` over the device `4^n` real buffer.
pub(crate) fn norm_sqr(ctx: &GpuContext, buffer: &GpuBuffer<f64>, n: usize) -> Result<f64> {
    let len: u64 = 1u64 << (2 * n);
    let elems_per_block = 2u64 * u64::from(BLOCK_SIZE);
    let blocks_usize = usize::try_from(len.div_ceil(elems_per_block).max(1)).unwrap_or(usize::MAX);
    let num_blocks = require_i32("ptm_norm_sqr", "blocks", blocks_usize)? as u32;
    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("ptm_norm_sqr")?;
    let stage2 = device.function("measure_prob_one_finalize")?;
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partials = ensure_capacity(&mut scratch.measure_partials, device, num_blocks as usize)?;
    let shared_bytes = BLOCK_SIZE * std::mem::size_of::<f64>() as u32;
    {
        let cfg = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: shared_bytes,
        };
        let mut builder = stream.launch_builder(&stage1);
        builder.arg(buffer.raw()).arg(&len).arg(partials.raw_mut());
        // SAFETY: signature matches `ptm_norm_sqr`; `num_blocks` blocks cover `len`
        // and `partials` holds one f64 per block.
        unsafe { launch_counted(builder, cfg, "ptm_norm_sqr", device, 0) }?;
    }
    let result = ensure_capacity(&mut scratch.measure_result, device, 1)?;
    {
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: shared_bytes,
        };
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&num_blocks)
            .arg(result.raw_mut());
        // SAFETY: signature matches `measure_prob_one_finalize`; both buffers are held
        // by the scratch guard.
        unsafe { launch_counted(builder, cfg, "measure_prob_one_finalize", device, 0) }?;
    }
    let mut host = [0.0_f64];
    scratch
        .measure_result
        .as_ref()
        .unwrap()
        .copy_prefix_to_host(device, &mut host)?;
    Ok(host[0])
}

/// Extract the `2^n` `{I, Z}^n` entries from the device PTM buffer.
pub(crate) fn extract_iz(ctx: &GpuContext, buffer: &GpuBuffer<f64>, n: usize) -> Result<Vec<f64>> {
    let dim = 1usize << n;
    let n_i = n as i32;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "ptm_extract_iz")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim as u64, BLOCK_SIZE));
    let mut scratch = ctx.launcher_scratch();
    let out = ensure_exact(&mut scratch.dm_diag, device, dim)?;
    let mut builder = stream.launch_builder(&func);
    builder.arg(buffer.raw()).arg(&n_i).arg(out.raw_mut());
    // SAFETY: signature matches `ptm_extract_iz`; `out` holds `2^n` f64s and every
    // read stays inside `4^n`.
    unsafe { launch_counted(builder, cfg, "ptm_extract_iz", device, 0) }?;
    let mut host = vec![0.0_f64; dim];
    out.copy_to_host(device, &mut host)?;
    Ok(host)
}

/// Gather `indices.len()` raw PTM coordinates from the device buffer in O(1) per observable.
pub(crate) fn gather_indices(
    ctx: &GpuContext,
    buffer: &GpuBuffer<f64>,
    indices: &[u64],
) -> Result<Vec<f64>> {
    if indices.is_empty() {
        return Ok(Vec::new());
    }
    let count = require_u32("ptm_gather_indices", "count", indices.len())?;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "ptm_gather_indices")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(u64::from(count), BLOCK_SIZE));
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    ensure_scratch(&mut scratch.u64_a, device, indices)?;
    let out = ensure_exact(&mut scratch.dm_diag, device, indices.len())?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(buffer.raw())
        .arg(scratch.u64_a.as_ref().unwrap().raw())
        .arg(&count)
        .arg(out.raw_mut());
    // SAFETY: signature matches `ptm_gather_indices`; every index is below `4^n`
    // and both scratch buffers remain live under the scratch lock.
    unsafe { launch_counted(builder, cfg, "ptm_gather_indices", device, 0) }?;
    let mut host = vec![0.0_f64; indices.len()];
    out.copy_to_host(device, &mut host)?;
    Ok(host)
}

/// Execute planned PTM tiles (`k <= 6` qubits each) on the device `4^n` real buffer.
pub(crate) fn execute_tiles(
    ctx: &GpuContext,
    buffer: &mut GpuBuffer<f64>,
    n: usize,
    ops: &[PtmOp],
    tiles: &[PtmTile],
) -> Result<()> {
    if tiles.is_empty() {
        return Ok(());
    }
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "ptm_apply_tile_6q")?;

    let mut all_coefs: Vec<f64> = Vec::with_capacity(tiles.len() * 256);
    let mut tile_plans: Vec<(PtmTileMetaArg, usize, u32)> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let k = tile.qubits.len();
        debug_assert!((1..=6).contains(&k) && n <= 24);
        let mut map = [usize::MAX; 32];
        let mut meta = PtmTileMetaArg {
            tile_q: [0u8; 8],
            outer_q: [0u8; 24],
            k: k as i32,
            num_outer: (n - k) as i32,
            num_ops: tile.op_indices.len() as i32,
            ops: [0u32; PTM_GPU_MAX_OPS],
        };
        for (local, &g) in tile.qubits.iter().enumerate() {
            map[g] = local;
            meta.tile_q[local] = g as u8;
        }
        let mut o_idx = 0usize;
        for (g, &slot) in map.iter().enumerate().take(n) {
            if slot == usize::MAX {
                meta.outer_q[o_idx] = g as u8;
                o_idx += 1;
            }
        }
        let coef_base = all_coefs.len();
        for (slot, &op_idx) in tile.op_indices.iter().enumerate() {
            let coff = all_coefs.len() - coef_base;
            meta.ops[slot] = match &ops[op_idx] {
                PtmOp::Diag1 { q, d } => {
                    all_coefs.extend_from_slice(d);
                    pack_op(PTM_OP_DIAG1, map[*q], 0, coff)
                }
                PtmOp::Mat1 { q, m } => {
                    for row in m {
                        all_coefs.extend_from_slice(row);
                    }
                    pack_op(PTM_OP_MAT1, map[*q], 0, coff)
                }
                PtmOp::Cx { control, target } => pack_op(PTM_OP_CX, map[*control], map[*target], 0),
                PtmOp::Cz { a, b } => pack_op(PTM_OP_CZ, map[*a], map[*b], 0),
                PtmOp::Swap { a, b } => pack_op(PTM_OP_SWAP, map[*a], map[*b], 0),
                PtmOp::Depol2 { a, b, alpha } => {
                    all_coefs.push(*alpha);
                    pack_op(PTM_OP_DEPOL2, map[*a], map[*b], coff)
                }
                PtmOp::Rzz { a, b, c, s } => {
                    all_coefs.push(*c);
                    all_coefs.push(*s);
                    pack_op(PTM_OP_RZZ, map[*a], map[*b], coff)
                }
                PtmOp::Mat2 { a, b, m } => {
                    for row in m.iter() {
                        all_coefs.extend_from_slice(row);
                    }
                    pack_op(PTM_OP_MAT2, map[*a], map[*b], coff)
                }
            };
        }
        let num_tiles = require_i32("ptm_apply_tile_6q", "tiles", 1usize << (2 * (n - k)))? as u32;
        tile_plans.push((meta, coef_base, num_tiles));
    }

    all_coefs.push(0.0);
    let mut scratch = ctx.launcher_scratch();
    let coef_buf = ensure_scratch(&mut scratch.f64_a, device, &all_coefs)?;
    let (coef_dev_base, _guard) = coef_buf.raw().device_ptr(stream);

    for (meta, coef_base, num_tiles) in &tile_plans {
        let coef_ptr = coef_dev_base + (*coef_base * std::mem::size_of::<f64>()) as u64;
        let cfg = linear_cfg(BLOCK_SIZE, *num_tiles);
        let mut builder = stream.launch_builder(&func);
        builder.arg(buffer.raw_mut()).arg(meta).arg(&coef_ptr);
        // SAFETY: signature matches `ptm_apply_tile_6q`; `tile_q` and `outer_q`
        // partition `0..n` disjointly, so each CTA owns a disjoint `4^k` subcube
        // inside `buffer` (`4^n` f64s), and `coef_ptr` points into the live
        // `coef_buf` holding every offset this tile references.
        unsafe { launch_counted(builder, cfg, "ptm_apply_tile_6q", device, 1) }?;
        device.count_tile();
    }
    Ok(())
}
