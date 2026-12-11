//! Kernel launchers for the GPU Pauli propagation (`PauliPath` / `SPD`) engine.

use cudarc::driver::{DeviceRepr, PushKernelArg, ValidAsZeroBits};

use crate::error::Result;
use crate::gpu::{GpuBuffer, GpuContext};

use super::{launch_counted, linear_cfg, require_u32, stream_and_fn};

pub(crate) const KERNEL_SOURCE: &str = include_str!("pauli_path.cu");

const BLOCK_SIZE: u32 = 256;

/// Packed Clifford or diagonal noise op matching `struct PpCliffordOp` in `pauli_path.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PpCliffordOp {
    pub(crate) kind: u32,
    pub(crate) q0: u32,
    pub(crate) q1: u32,
    pub(crate) pad: u32,
    pub(crate) p0: f64,
    pub(crate) p1: f64,
    pub(crate) p2: f64,
}

// SAFETY: `PpCliffordOp` is `#[repr(C)]` with plain `u32` and `f64` fields and explicit padding.
unsafe impl DeviceRepr for PpCliffordOp {}
// SAFETY: zeroed bit pattern is valid for `u32` and `f64`.
unsafe impl ValidAsZeroBits for PpCliffordOp {}

const _: () = assert!(std::mem::size_of::<PpCliffordOp>() == 40);

/// Ping-pong SoA Pauli term arrays on the device.
pub(crate) struct PpTermArrays {
    pub(crate) x0: GpuBuffer<u64>,
    pub(crate) x1: GpuBuffer<u64>,
    pub(crate) z0: GpuBuffer<u64>,
    pub(crate) z1: GpuBuffer<u64>,
    pub(crate) c: GpuBuffer<f64>,
}

/// Parameters for one Pauli rotation step.
#[derive(Clone, Copy)]
pub(crate) struct PpRotParams {
    pub(crate) rot_kind: u32,
    pub(crate) q0: u32,
    pub(crate) q1: u32,
    pub(crate) gx0: u64,
    pub(crate) gx1: u64,
    pub(crate) gz0: u64,
    pub(crate) gz1: u64,
    pub(crate) g_num_y: u32,
    pub(crate) sin_t: f64,
    pub(crate) cos_t: f64,
}

/// Parameters for one A* forward reachability filter pass.
#[derive(Clone, Copy)]
pub(crate) struct PpAstarParams {
    pub(crate) fz0: u64,
    pub(crate) fz1: u64,
    pub(crate) fx0: u64,
    pub(crate) fx1: u64,
    pub(crate) fy0: u64,
    pub(crate) fy1: u64,
    pub(crate) bz0: u64,
    pub(crate) bz1: u64,
    pub(crate) bx0: u64,
    pub(crate) bx1: u64,
    pub(crate) by0: u64,
    pub(crate) by1: u64,
    pub(crate) bad_budget: u32,
    pub(crate) flags: u32,
}

pub(crate) fn fill_i32_neg1(ctx: &GpuContext, buf: &mut GpuBuffer<i32>, len: usize) -> Result<()> {
    let n = require_u32("pp_fill_i32_neg1", "len", len)?;
    let blocks = (len / 4).div_ceil(BLOCK_SIZE as usize).clamp(1, 2048) as u32;
    let (stream, func) = stream_and_fn(ctx, "pp_fill_i32_neg1")?;
    let mut b = stream.launch_builder(&func);
    b.arg(buf.raw_mut()).arg(&n);
    // SAFETY: `buf` holds at least `len` i32 elements; every thread writes indices `< n`.
    unsafe {
        launch_counted(
            b,
            linear_cfg(BLOCK_SIZE, blocks),
            "pp_fill_i32_neg1",
            ctx.device(),
            0,
        )
    }
}

pub(crate) fn apply_clifford_noise_batch(
    ctx: &GpuContext,
    terms: &mut PpTermArrays,
    n: usize,
    wide: bool,
    d_ops: &GpuBuffer<PpCliffordOp>,
    num_ops: usize,
) -> Result<()> {
    if n == 0 || num_ops == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_clifford_noise_n128"
    } else {
        "pp_clifford_noise_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let ops_u32 = require_u32(name, "num_ops", num_ops)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(terms.x0.raw_mut())
        .arg(terms.x1.raw_mut())
        .arg(terms.z0.raw_mut())
        .arg(terms.z1.raw_mut())
        .arg(terms.c.raw_mut())
        .arg(&n_u32)
        .arg(d_ops.raw())
        .arg(&ops_u32);
    // SAFETY: signature matches `name`; `terms` holds >= `n` elements and `d_ops` holds >= `num_ops` (<= 256).
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 1) }
}

pub(crate) fn hash_insert_anticommuting(
    ctx: &GpuContext,
    terms: &PpTermArrays,
    n: usize,
    wide: bool,
    rot: &PpRotParams,
    ht_idx: &mut GpuBuffer<i32>,
    ht_mask: u32,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_hash_insert_n128"
    } else {
        "pp_hash_insert_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(terms.x0.raw())
        .arg(terms.x1.raw())
        .arg(terms.z0.raw())
        .arg(terms.z1.raw())
        .arg(&n_u32)
        .arg(&rot.rot_kind)
        .arg(&rot.q0)
        .arg(&rot.q1)
        .arg(&rot.gx0)
        .arg(&rot.gx1)
        .arg(&rot.gz0)
        .arg(&rot.gz1)
        .arg(ht_idx.raw_mut())
        .arg(&ht_mask);
    // SAFETY: `terms` holds >= `n` unique keys; `ht_idx` has power-of-two length `ht_mask + 1 > n`.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 0) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rot_probe_and_emit(
    ctx: &GpuContext,
    terms: &mut PpTermArrays,
    out_c: &mut GpuBuffer<f64>,
    n: usize,
    wide: bool,
    rot: &PpRotParams,
    ht_idx: &GpuBuffer<i32>,
    ht_mask: u32,
    d_count: &mut GpuBuffer<u32>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_rot_probe_emit_n128"
    } else {
        "pp_rot_probe_emit_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(terms.x0.raw_mut())
        .arg(terms.x1.raw_mut())
        .arg(terms.z0.raw_mut())
        .arg(terms.z1.raw_mut())
        .arg(terms.c.raw())
        .arg(out_c.raw_mut())
        .arg(&n_u32)
        .arg(&rot.rot_kind)
        .arg(&rot.q0)
        .arg(&rot.q1)
        .arg(&rot.gx0)
        .arg(&rot.gx1)
        .arg(&rot.gz0)
        .arg(&rot.gz1)
        .arg(&rot.g_num_y)
        .arg(&rot.sin_t)
        .arg(&rot.cos_t)
        .arg(ht_idx.raw())
        .arg(&ht_mask)
        .arg(d_count.raw_mut());
    // SAFETY: `terms` and `out_c` hold >= `2 * n` entries; `d_count` starts at `n` and increments
    // at most once per thread in `0..n`, so every appended index stays below `2 * n`.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 1) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nonunital_p1(
    ctx: &GpuContext,
    terms: &PpTermArrays,
    out_c: &mut GpuBuffer<f64>,
    n: usize,
    wide: bool,
    q: u32,
    lx: f64,
    ly: f64,
    lz: f64,
    ht_idx: &mut GpuBuffer<i32>,
    ht_mask: u32,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_nonunital_p1_n128"
    } else {
        "pp_nonunital_p1_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(terms.x0.raw())
        .arg(terms.x1.raw())
        .arg(terms.z0.raw())
        .arg(terms.z1.raw())
        .arg(terms.c.raw())
        .arg(out_c.raw_mut())
        .arg(&n_u32)
        .arg(&q)
        .arg(&lx)
        .arg(&ly)
        .arg(&lz)
        .arg(ht_idx.raw_mut())
        .arg(&ht_mask);
    // SAFETY: `terms` and `out_c` hold >= `n` elements; `ht_idx` has power-of-two length > `n`.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 0) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn nonunital_p2(
    ctx: &GpuContext,
    terms: &mut PpTermArrays,
    out_c: &mut GpuBuffer<f64>,
    n: usize,
    wide: bool,
    q: u32,
    z_shift: f64,
    ht_idx: &GpuBuffer<i32>,
    ht_mask: u32,
    d_count: &mut GpuBuffer<u32>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_nonunital_p2_n128"
    } else {
        "pp_nonunital_p2_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(terms.x0.raw_mut())
        .arg(terms.x1.raw_mut())
        .arg(terms.z0.raw_mut())
        .arg(terms.z1.raw_mut())
        .arg(terms.c.raw())
        .arg(out_c.raw_mut())
        .arg(&n_u32)
        .arg(&q)
        .arg(&z_shift)
        .arg(ht_idx.raw())
        .arg(&ht_mask)
        .arg(d_count.raw_mut());
    // SAFETY: `terms` and `out_c` hold >= `2 * n` entries; `Z_q -> I_q` maps each Z-term to a
    // unique I-term so updates to existing `out_c[found]` are disjoint across threads.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 1) }
}

pub(crate) fn astar_filter(
    ctx: &GpuContext,
    src: &PpTermArrays,
    dst: &mut PpTermArrays,
    n: usize,
    wide: bool,
    params: &PpAstarParams,
    d_out_count: &mut GpuBuffer<u32>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_astar_filter_n128"
    } else {
        "pp_astar_filter_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(src.x0.raw())
        .arg(src.x1.raw())
        .arg(src.z0.raw())
        .arg(src.z1.raw())
        .arg(src.c.raw())
        .arg(dst.x0.raw_mut())
        .arg(dst.x1.raw_mut())
        .arg(dst.z0.raw_mut())
        .arg(dst.z1.raw_mut())
        .arg(dst.c.raw_mut())
        .arg(&n_u32)
        .arg(&params.fz0)
        .arg(&params.fz1)
        .arg(&params.fx0)
        .arg(&params.fx1)
        .arg(&params.fy0)
        .arg(&params.fy1)
        .arg(&params.bz0)
        .arg(&params.bz1)
        .arg(&params.bx0)
        .arg(&params.bx1)
        .arg(&params.by0)
        .arg(&params.by1)
        .arg(&params.bad_budget)
        .arg(&params.flags)
        .arg(d_out_count.raw_mut());
    // SAFETY: `src` and `dst` hold >= `n` elements; `d_out_count` starts at 0 and stays <= `n`.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 1) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_top_b(
    ctx: &GpuContext,
    src: &PpTermArrays,
    dst: &mut PpTermArrays,
    n: usize,
    budget: usize,
    wide: bool,
    d_hist1: &mut GpuBuffer<u32>,
    d_hist2: &mut GpuBuffer<u32>,
    d_b1_cut: &mut GpuBuffer<u32>,
    d_rem1: &mut GpuBuffer<u32>,
    d_b2_cut: &mut GpuBuffer<u32>,
    d_rem2: &mut GpuBuffer<i32>,
    d_out_count: &mut GpuBuffer<u32>,
    d_l1_disc: &mut GpuBuffer<f64>,
    d_l2_disc: &mut GpuBuffer<f64>,
) -> Result<()> {
    let n_u32 = require_u32("pp_prune_top_b", "n", n)?;
    let quota = require_u32("pp_prune_top_b", "budget", budget)?;
    let hist_blocks = n_u32.div_ceil(BLOCK_SIZE).clamp(1, 512);
    let comp_blocks = n_u32.div_ceil(BLOCK_SIZE);

    d_hist1.zero(ctx.device())?;
    {
        let (stream, func) = stream_and_fn(ctx, "pp_hist_s1")?;
        let mut b = stream.launch_builder(&func);
        b.arg(src.c.raw()).arg(&n_u32).arg(d_hist1.raw_mut());
        // SAFETY: `src.c` holds >= `n` f64s and `d_hist1` holds 1024 u32 bins.
        unsafe {
            launch_counted(
                b,
                linear_cfg(BLOCK_SIZE, hist_blocks),
                "pp_hist_s1",
                ctx.device(),
                0,
            )
        }?;
    }
    {
        let (stream, func) = stream_and_fn(ctx, "pp_find_cut_s1")?;
        let mut b = stream.launch_builder(&func);
        b.arg(d_hist1.raw())
            .arg(&quota)
            .arg(d_b1_cut.raw_mut())
            .arg(d_rem1.raw_mut())
            .arg(d_hist2.raw_mut());
        // SAFETY: single block scans 1024 bins of `d_hist1` and zeroes 1024 bins of `d_hist2`.
        unsafe {
            launch_counted(
                b,
                linear_cfg(BLOCK_SIZE, 1),
                "pp_find_cut_s1",
                ctx.device(),
                0,
            )
        }?;
    }
    {
        let (stream, func) = stream_and_fn(ctx, "pp_hist_s2")?;
        let mut b = stream.launch_builder(&func);
        b.arg(src.c.raw())
            .arg(&n_u32)
            .arg(d_b1_cut.raw())
            .arg(d_hist2.raw_mut());
        // SAFETY: `src.c` holds >= `n` f64s and `d_hist2` holds 1024 u32 bins.
        unsafe {
            launch_counted(
                b,
                linear_cfg(BLOCK_SIZE, hist_blocks),
                "pp_hist_s2",
                ctx.device(),
                0,
            )
        }?;
    }
    {
        let (stream, func) = stream_and_fn(ctx, "pp_find_cut_s2")?;
        let mut b = stream.launch_builder(&func);
        b.arg(d_hist2.raw())
            .arg(d_rem1.raw())
            .arg(d_b2_cut.raw_mut())
            .arg(d_rem2.raw_mut())
            .arg(d_out_count.raw_mut());
        // SAFETY: single warp scans 1024 bins of `d_hist2` and initializes scalar cutoffs.
        unsafe { launch_counted(b, linear_cfg(32, 1), "pp_find_cut_s2", ctx.device(), 0) }?;
    }

    let name = if wide {
        "pp_prune_top_b_n128"
    } else {
        "pp_prune_top_b_n64"
    };
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(src.x0.raw())
        .arg(src.x1.raw())
        .arg(src.z0.raw())
        .arg(src.z1.raw())
        .arg(src.c.raw())
        .arg(dst.x0.raw_mut())
        .arg(dst.x1.raw_mut())
        .arg(dst.z0.raw_mut())
        .arg(dst.z1.raw_mut())
        .arg(dst.c.raw_mut())
        .arg(&n_u32)
        .arg(d_b1_cut.raw())
        .arg(d_b2_cut.raw())
        .arg(d_rem2.raw_mut())
        .arg(d_out_count.raw_mut())
        .arg(d_l1_disc.raw_mut())
        .arg(d_l2_disc.raw_mut());
    // SAFETY: `src` holds >= `n` elements and `dst` holds >= `budget` elements; the cutoff
    // guarantees at most `budget` terms are written to `dst`.
    unsafe {
        launch_counted(
            b,
            linear_cfg(BLOCK_SIZE, comp_blocks),
            name,
            ctx.device(),
            1,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_epsilon(
    ctx: &GpuContext,
    src: &PpTermArrays,
    dst: &mut PpTermArrays,
    n: usize,
    eps_sq: f64,
    wide: bool,
    d_out_count: &mut GpuBuffer<u32>,
    d_l1_disc: &mut GpuBuffer<f64>,
    d_l2_disc: &mut GpuBuffer<f64>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_prune_eps_n128"
    } else {
        "pp_prune_eps_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(src.x0.raw())
        .arg(src.x1.raw())
        .arg(src.z0.raw())
        .arg(src.z1.raw())
        .arg(src.c.raw())
        .arg(dst.x0.raw_mut())
        .arg(dst.x1.raw_mut())
        .arg(dst.z0.raw_mut())
        .arg(dst.z1.raw_mut())
        .arg(dst.c.raw_mut())
        .arg(&n_u32)
        .arg(&eps_sq)
        .arg(d_out_count.raw_mut())
        .arg(d_l1_disc.raw_mut())
        .arg(d_l2_disc.raw_mut());
    // SAFETY: `src` and `dst` hold >= `n` elements; `d_out_count` starts at 0 and stays <= `n`.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 1) }
}

pub(crate) fn expect_z_sum(
    ctx: &GpuContext,
    terms: &PpTermArrays,
    n: usize,
    wide: bool,
    d_out: &mut GpuBuffer<f64>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let name = if wide {
        "pp_expect_z_n128"
    } else {
        "pp_expect_z_n64"
    };
    let n_u32 = require_u32(name, "n", n)?;
    let blocks = n_u32.div_ceil(BLOCK_SIZE).clamp(1, 512);
    let (stream, func) = stream_and_fn(ctx, name)?;
    let mut b = stream.launch_builder(&func);
    b.arg(terms.x0.raw())
        .arg(terms.x1.raw())
        .arg(terms.c.raw())
        .arg(&n_u32)
        .arg(d_out.raw_mut());
    // SAFETY: `terms` holds >= `n` elements and `d_out` holds 1 zero-initialized f64.
    unsafe { launch_counted(b, linear_cfg(BLOCK_SIZE, blocks), name, ctx.device(), 1) }
}
