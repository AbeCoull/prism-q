//! Launchers for real-symmetric GPU spectral density-matrix kernels (`8 B/amp`).

use cudarc::driver::{DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PushKernelArg};

use crate::error::{PrismError, Result};
use crate::gpu::GpuContext;
use crate::gpu::cublas::CublasOp;
use crate::gpu::memory::GpuBuffer;

use super::common::{build_unitary_meta, launch_set_initial_state_common};
use super::spectral::SpectralScratch;
use super::{
    ensure_capacity, grid_for, grid_y_tiles, launch_counted, linear_cfg, require_i32, require_u32,
    stream_and_fn,
};

pub(crate) const KERNEL_SOURCE: &str = include_str!("spectral_real.cu");

const BLOCK_SIZE: u32 = 256;
const OZAKI_15_MOD_COUNT: usize = 15;
const OZAKI_16_MOD_COUNT: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct SpectralRealMat4x4Arg {
    v: [f64; 16],
}

// SAFETY: plain `repr(C)` f64 array matching `struct SpectralRealMat4x4` in `spectral_real.cu`.
unsafe impl DeviceRepr for SpectralRealMat4x4Arg {}

fn pack_4x4_real(mat: &[[f64; 4]; 4]) -> SpectralRealMat4x4Arg {
    let mut arg = SpectralRealMat4x4Arg { v: [0.0; 16] };
    for (r, row) in mat.iter().enumerate() {
        arg.v[r * 4..r * 4 + 4].copy_from_slice(row);
    }
    arg
}

fn is_subnormal_f64(x: f64) -> bool {
    let bits = x.to_bits();
    ((bits >> 52) & 0x7FF) == 0 && (bits & 0x000F_FFFF_FFFF_FFFF) != 0
}

fn biased_exp_f64(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7FF) as i32
}

/// Check whether column-major `K x N` real `c_eff` is safe for Ozaki-II INT8 block scaling.
fn c_eff_real_is_ozaki_safe(c_eff: &[f64], k: usize, n: usize) -> bool {
    for col in 0..n {
        let mut e_max = 0i32;
        let mut has_sub = false;
        let base = col * k;
        for row in 0..k {
            let v = c_eff[base + row];
            if !v.is_finite() || v * v > 4.0 {
                return false;
            }
            if is_subnormal_f64(v) {
                has_sub = true;
            }
            let ex = biased_exp_f64(v);
            if ex > e_max {
                e_max = ex;
            }
        }
        if has_sub && e_max <= 53 {
            return false;
        }
    }
    true
}

// ---------- Initialization, promotion, and batched real unitary launchers ----------

pub(crate) fn launch_real_set_initial_state(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
) -> Result<()> {
    launch_set_initial_state_common(ctx, kets.raw_mut(), "spectral_real_set_initial_state")
}

pub(crate) fn launch_real_to_complex(
    ctx: &GpuContext,
    src: &GpuBuffer<f64>,
    dst: &mut GpuBuffer<f64>,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let count_u64 = count as u64;
    let (stream, func) = stream_and_fn(ctx, "spectral_real_to_complex")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(count_u64, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder.arg(src.raw()).arg(dst.raw_mut()).arg(&count_u64);
    // SAFETY: `src` holds at least `count` f64s and `dst` holds at least `2 * count` f64s.
    unsafe { launch_counted(builder, cfg, "spectral_real_to_complex", ctx.device(), 1) }
}

pub(crate) fn launch_real_apply_1q(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
    u: &[[f64; 2]; 2],
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_real_apply_1q", "qubit", qubit)?;
    let rank_u32 = require_u32("spectral_real_apply_1q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_real_apply_1q")?;
    let gx = grid_for(half, BLOCK_SIZE);
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&half)
            .arg(&q)
            .arg(&u00)
            .arg(&u01)
            .arg(&u10)
            .arg(&u11)
            .arg(&y_off);
        // SAFETY: `kets` holds `dim * rank` f64s and `y_off + blockIdx.y < rank`.
        unsafe { launch_counted(builder, cfg, "spectral_real_apply_1q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_real_apply_diag_1q(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
    d0: f64,
    d1: f64,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_real_apply_diag_1q", "qubit", qubit)?;
    let rank_u32 = require_u32("spectral_real_apply_diag_1q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_real_apply_diag_1q")?;
    let gx = grid_for(half, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&half)
            .arg(&q)
            .arg(&d0)
            .arg(&d1)
            .arg(&y_off);
        // SAFETY: `kets` holds `dim * rank` f64s and `y_off + blockIdx.y < rank`.
        unsafe { launch_counted(builder, cfg, "spectral_real_apply_diag_1q", ctx.device(), 1) }?;
    }
    Ok(())
}

fn launch_real_pair_op(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    first: usize,
    second: usize,
    name: &'static str,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let a = require_i32(name, "q0", first)?;
    let b = require_i32(name, "q1", second)?;
    let rank_u32 = require_u32(name, "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, name)?;
    let gx = grid_for(quarter, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&quarter)
            .arg(&a)
            .arg(&b)
            .arg(&y_off);
        // SAFETY: `first != second < num_qubits`, `kets` holds `dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, name, ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_real_apply_cx(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    ctrl: usize,
    tgt: usize,
) -> Result<()> {
    launch_real_pair_op(
        ctx,
        kets,
        num_qubits,
        rank,
        ctrl,
        tgt,
        "spectral_real_apply_cx",
    )
}

pub(crate) fn launch_real_apply_cz(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    launch_real_pair_op(
        ctx,
        kets,
        num_qubits,
        rank,
        q0.min(q1),
        q0.max(q1),
        "spectral_real_apply_cz",
    )
}

pub(crate) fn launch_real_apply_swap(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    launch_real_pair_op(
        ctx,
        kets,
        num_qubits,
        rank,
        q0.min(q1),
        q0.max(q1),
        "spectral_real_apply_swap",
    )
}

pub(crate) fn launch_real_apply_2q(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
    mat: &[[f64; 4]; 4],
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let q0_i = require_i32("spectral_real_apply_2q", "q0", q0)?;
    let q1_i = require_i32("spectral_real_apply_2q", "q1", q1)?;
    let rank_u32 = require_u32("spectral_real_apply_2q", "rank", rank)?;
    let mat_arg = pack_4x4_real(mat);
    let (stream, func) = stream_and_fn(ctx, "spectral_real_apply_2q")?;
    let gx = grid_for(quarter, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&quarter)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&mat_arg)
            .arg(&y_off);
        // SAFETY: `q0 != q1 < num_qubits`, `kets` holds `dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_real_apply_2q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_real_apply_mcu(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    controls: &[usize],
    target: usize,
    u: &[[f64; 2]; 2],
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let tgt_i = require_i32("spectral_real_apply_mcu", "target", target)?;
    let rank_u32 = require_u32("spectral_real_apply_mcu", "rank", rank)?;
    let mut ctrl_mask = 0u64;
    for &c in controls {
        ctrl_mask |= 1u64 << c;
    }
    let (u00, u01, u10, u11) = (u[0][0], u[0][1], u[1][0], u[1][1]);
    let (stream, func) = stream_and_fn(ctx, "spectral_real_apply_mcu")?;
    let gx = grid_for(half, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&half)
            .arg(&tgt_i)
            .arg(&ctrl_mask)
            .arg(&u00)
            .arg(&u01)
            .arg(&u10)
            .arg(&u11)
            .arg(&y_off);
        // SAFETY: `kets` holds `dim * rank` f64s and `target < num_qubits`.
        unsafe { launch_counted(builder, cfg, "spectral_real_apply_mcu", ctx.device(), 1) }?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_real_apply_pauli_rot(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    xmask: usize,
    zmask: usize,
    num_y: u32,
    theta: f64,
) -> Result<()> {
    debug_assert_eq!(num_y & 1, 1);
    debug_assert_ne!(xmask, 0);
    let dim = 1u64 << num_qubits;
    let count = dim >> 1;
    let pivot = xmask.trailing_zeros() as i32;
    let xm = xmask as u64;
    let zm = zmask as u64;
    let ny = num_y as i32;
    let (s, c) = (0.5 * theta).sin_cos();
    let rank_u32 = require_u32("spectral_real_apply_pauli_rot", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_real_apply_pauli_rot")?;
    let gx = grid_for(count, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&count)
            .arg(&pivot)
            .arg(&xm)
            .arg(&zm)
            .arg(&ny)
            .arg(&c)
            .arg(&s)
            .arg(&y_off);
        // SAFETY: `kets` holds `dim * rank` f64s and `xmask`/`zmask` mask bits below `num_qubits`.
        unsafe {
            launch_counted(
                builder,
                cfg,
                "spectral_real_apply_pauli_rot",
                ctx.device(),
                1,
            )
        }?;
    }
    Ok(())
}

pub(crate) fn launch_real_apply_unitary_nq(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    scratch: &mut SpectralScratch,
    num_qubits: usize,
    rank: usize,
    targets: &[usize],
    matrix: &[f64],
) -> Result<()> {
    let k = targets.len();
    if k == 0 || k > 4 {
        return Err(PrismError::BackendUnsupported {
            backend: "spectral_dm-gpu".into(),
            operation: format!("{k}-qubit dense unitary on GPU spectral density matrix"),
        });
    }
    let meta = build_unitary_meta(num_qubits, targets, matrix.len())?;
    let device = ctx.device();
    let mat_buf = ensure_capacity(&mut scratch.unitary_mat, device, matrix.len())?;
    mat_buf.copy_prefix_from_host(device, matrix)?;

    let dim = 1u64 << num_qubits;
    let groups = dim >> k;
    let rank_u32 = require_u32("spectral_real_apply_unitary_nq", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_real_apply_unitary_nq")?;
    let gx = grid_for(groups, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&groups)
            .arg(&meta)
            .arg(mat_buf.raw())
            .arg(&y_off);
        // SAFETY: `meta.k == k <= 4`, `mat_buf` holds `4^k` f64s, and `kets` holds `dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_real_apply_unitary_nq", device, 1) }?;
    }
    Ok(())
}

// ---------- Real sector pack and unpack launchers ----------

fn launch_real_sector_1q(
    ctx: &GpuContext,
    src: &GpuBuffer<f64>,
    dst: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
    name: &'static str,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32(name, "qubit", qubit)?;
    let r = require_i32(name, "rank", rank)?;
    let rank_u32 = require_u32(name, "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, name)?;
    let gx = grid_for(half, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(src.raw())
            .arg(dst.raw_mut())
            .arg(&dim)
            .arg(&half)
            .arg(&q)
            .arg(&r)
            .arg(&y_off);
        // SAFETY: `src` and `dst` hold `dim * rank` f64s and are disjoint allocations.
        unsafe { launch_counted(builder, cfg, name, ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_real_pack_1q(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    s_buf: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
) -> Result<()> {
    launch_real_sector_1q(
        ctx,
        kets,
        s_buf,
        num_qubits,
        rank,
        qubit,
        "spectral_real_pack_1q",
    )
}

pub(crate) fn launch_real_unpack_1q(
    ctx: &GpuContext,
    out_buf: &GpuBuffer<f64>,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
) -> Result<()> {
    launch_real_sector_1q(
        ctx,
        out_buf,
        kets,
        num_qubits,
        rank,
        qubit,
        "spectral_real_unpack_1q",
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_real_sector_2q(
    ctx: &GpuContext,
    src: &GpuBuffer<f64>,
    dst: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
    name: &'static str,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let q0_i = require_i32(name, "q0", q0)?;
    let q1_i = require_i32(name, "q1", q1)?;
    let r = require_i32(name, "rank", rank)?;
    let rank_u32 = require_u32(name, "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, name)?;
    let gx = grid_for(quarter, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(src.raw())
            .arg(dst.raw_mut())
            .arg(&dim)
            .arg(&quarter)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&r)
            .arg(&y_off);
        // SAFETY: `q0 != q1 < num_qubits`, buffers hold `dim * rank` f64s and are disjoint.
        unsafe { launch_counted(builder, cfg, name, ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_real_pack_2q(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    s_buf: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    launch_real_sector_2q(
        ctx,
        kets,
        s_buf,
        num_qubits,
        rank,
        q0,
        q1,
        "spectral_real_pack_2q",
    )
}

pub(crate) fn launch_real_unpack_2q(
    ctx: &GpuContext,
    out_buf: &GpuBuffer<f64>,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    launch_real_sector_2q(
        ctx,
        out_buf,
        kets,
        num_qubits,
        rank,
        q0,
        q1,
        "spectral_real_unpack_2q",
    )
}

// ---------- Real Symmetric Gram: 1M INT8 16m -> cuBLAS DGEMM -> FP64 kernel ----------

/// Compute column-major real symmetric Gram matrix `A = S^T * S` (`cols x cols`) into `a_host`.
pub(crate) fn gram_real_device(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    rows: usize,
    cols: usize,
    scratch: &mut SpectralScratch,
    a_host: &mut Vec<f64>,
) -> Result<()> {
    let device = ctx.device();
    let a_len = cols * cols;
    let _ = ensure_capacity(&mut scratch.a_buf, device, a_len)?;
    a_host.resize(a_len, 0.0);

    let use_g16 = device.supports_ozaki_int8()
        && crate::gpu::cublas_available()
        && rows >= 4096
        && rows.is_multiple_of(4)
        && cols >= 8;

    let mut done = false;
    let mut copied = false;
    if use_g16 {
        done = match try_gram_real_g16_1m(ctx, s_buf, rows, cols, scratch) {
            Ok(v) => v,
            Err(PrismError::ResourceLimit(_)) => false,
            Err(e) => return Err(e),
        };
        if done {
            let a_buf = scratch.a_buf.as_ref().expect("a_buf allocated above");
            a_buf.copy_prefix_to_host(device, &mut a_host[..a_len])?;
            if a_host[0].is_finite() {
                copied = true;
            } else {
                done = false;
            }
        }
    }

    if !done && rows >= 32 && cols >= 4 {
        let a_buf = scratch.a_buf.as_mut().expect("a_buf allocated above");
        let stream = device.stream()?;
        let (s_ptr, _s_guard) = s_buf.raw().device_ptr(stream);
        let (a_ptr, _a_guard) = a_buf.raw_mut().device_ptr_mut(stream);
        let m_i = require_i32("gram_dgemm", "cols", cols)?;
        let k_i = require_i32("gram_dgemm", "rows", rows)?;
        // SAFETY: `s_buf` holds `(rows x cols)` and `a_buf` holds `(cols x cols)` column-major
        // `f64`, disjoint allocations on this context's stream.
        done = unsafe {
            ctx.try_dgemm_device(
                CublasOp::Transpose,
                CublasOp::None,
                m_i,
                m_i,
                k_i,
                1.0,
                s_ptr,
                k_i,
                s_ptr,
                k_i,
                0.0,
                a_ptr,
                m_i,
            )?
        };
    }

    if !done {
        let a_buf = scratch.a_buf.as_mut().expect("a_buf allocated above");
        let (stream, func) = stream_and_fn(ctx, "spectral_real_gram_fp64")?;
        let rows_u64 = rows as u64;
        let cols_i = require_i32("spectral_real_gram_fp64", "cols", cols)?;
        let cols_u32 = require_u32("spectral_real_gram_fp64", "cols", cols)?;
        for (y_off, y_cnt) in grid_y_tiles(cols_u32) {
            let cfg = LaunchConfig {
                grid_dim: (cols_u32, y_cnt, 1),
                block_dim: (BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(s_buf.raw())
                .arg(&rows_u64)
                .arg(&cols_i)
                .arg(a_buf.raw_mut())
                .arg(&y_off);
            // SAFETY: grid tiles cover `(cols, cols)` output entries; buffers hold required sizes.
            unsafe { launch_counted(builder, cfg, "spectral_real_gram_fp64", device, 1) }?;
        }
    }

    if !copied {
        let a_buf = scratch.a_buf.as_ref().expect("a_buf allocated above");
        a_buf.copy_prefix_to_host(device, &mut a_host[..a_len])?;
    }
    for c in 0..cols {
        for r in (c + 1)..cols {
            let avg = 0.5 * (a_host[c * cols + r] + a_host[r * cols + c]);
            a_host[c * cols + r] = avg;
            a_host[r * cols + c] = avg;
        }
    }
    Ok(())
}

fn try_gram_real_g16_1m(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    rows: usize,
    cols: usize,
    scratch: &mut SpectralScratch,
) -> Result<bool> {
    let device = ctx.device();
    let cols_pad = cols.next_multiple_of(4);
    let k_chunk_max = if cols_pad > 256 {
        16384usize
    } else if cols_pad > 128 {
        32768usize
    } else {
        65536usize
    };
    let k_max = rows.min(k_chunk_max);
    let slice_s_max = k_max * cols_pad;
    let slice_c = cols_pad * cols_pad;

    let _ = ensure_capacity(
        &mut scratch.g16_s_int8,
        device,
        OZAKI_16_MOD_COUNT * slice_s_max,
    )?;
    let _ = ensure_capacity(
        &mut scratch.g16_out_s32,
        device,
        OZAKI_16_MOD_COUNT * slice_c,
    )?;
    let _ = ensure_capacity(&mut scratch.g16_exps_a, device, cols_pad)?;
    let bad_flag = ensure_capacity(&mut scratch.bad_flag, device, 1)?;
    bad_flag.zero_prefix(device, 1)?;

    let cols_i = require_i32("g16_real_gram", "cols", cols)?;
    let cols_pad_i = require_i32("g16_real_gram", "cols_pad", cols_pad)?;
    let cols_pad_u32 = require_u32("g16_real_gram", "cols_pad", cols_pad)?;
    let rows_u64 = rows as u64;

    let mut row_off = 0usize;
    let mut chunk_idx = 0usize;
    while row_off < rows {
        let k_chunk = (rows - row_off).min(k_chunk_max);
        let row_off_u64 = row_off as u64;
        let k_chunk_u64 = k_chunk as u64;
        let k_chunk_i = require_i32("g16_real_gram", "k_chunk", k_chunk)?;

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_real_g16_col_exps")?;
            let cfg = linear_cfg(BLOCK_SIZE, cols_pad_u32);
            let exps = scratch.g16_exps_a.as_mut().unwrap();
            let bad = scratch.bad_flag.as_mut().unwrap();
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(s_buf.raw())
                .arg(&rows_u64)
                .arg(&row_off_u64)
                .arg(&k_chunk_u64)
                .arg(&cols_i)
                .arg(&cols_pad_i)
                .arg(exps.raw_mut())
                .arg(bad.raw_mut());
            // SAFETY: `exps` holds `cols_pad` ints and `bad` holds 1 u32; `row_off + k_chunk <= rows`.
            unsafe { launch_counted(builder, cfg, "spectral_real_g16_col_exps", device, 1) }?;
        }

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_real_g16_pack")?;
            let gx = grid_for(k_chunk_u64, BLOCK_SIZE);
            let exps = scratch.g16_exps_a.as_ref().unwrap();
            let s_int8 = scratch.g16_s_int8.as_mut().unwrap();
            for (y_off, y_cnt) in grid_y_tiles(cols_pad_u32) {
                let cfg = LaunchConfig {
                    grid_dim: (gx, y_cnt, 1),
                    block_dim: (BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut builder = stream.launch_builder(&func);
                builder
                    .arg(s_buf.raw())
                    .arg(&rows_u64)
                    .arg(&row_off_u64)
                    .arg(&k_chunk_u64)
                    .arg(&cols_i)
                    .arg(&cols_pad_i)
                    .arg(exps.raw())
                    .arg(s_int8.raw_mut())
                    .arg(&y_off);
                // SAFETY: `s_int8` holds `16 * k_chunk * cols_pad` signed bytes.
                unsafe { launch_counted(builder, cfg, "spectral_real_g16_pack", device, 1) }?;
            }
        }

        let slice_s = (k_chunk * cols_pad) as i64;
        let slice_c_i64 = slice_c as i64;
        {
            let stream = device.stream()?;
            let s_int8 = scratch.g16_s_int8.as_ref().unwrap();
            let out_s32 = scratch.g16_out_s32.as_mut().unwrap();
            let (s_ptr, _g1) = s_int8.raw().device_ptr(stream);
            let (o_ptr, _g2) = out_s32.raw_mut().device_ptr_mut(stream);
            // SAFETY: `s_int8` covers 16 slices of `(k_chunk x cols_pad)` i8s, `out_s32` covers
            // 16 slices of `(cols_pad x cols_pad)` i32s, disjoint allocations.
            let ok = unsafe {
                ctx.try_igemm_strided_batched(
                    CublasOp::Transpose,
                    CublasOp::None,
                    cols_pad_i,
                    cols_pad_i,
                    k_chunk_i,
                    s_ptr,
                    k_chunk_i,
                    slice_s,
                    s_ptr,
                    k_chunk_i,
                    slice_s,
                    o_ptr,
                    cols_pad_i,
                    slice_c_i64,
                    OZAKI_16_MOD_COUNT as i32,
                )?
            };
            if !ok {
                return Ok(false);
            }
        }

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_real_g16_crt_sym")?;
            let out_s32 = scratch.g16_out_s32.as_ref().unwrap();
            let exps = scratch.g16_exps_a.as_ref().unwrap();
            let bad = scratch.bad_flag.as_ref().unwrap();
            let a_buf = scratch.a_buf.as_mut().unwrap();
            let accum = i32::from(chunk_idx > 0);
            let total = (cols * cols) as u64;
            let cfg = linear_cfg(BLOCK_SIZE, grid_for(total, BLOCK_SIZE));
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(out_s32.raw())
                .arg(&cols_i)
                .arg(&cols_pad_i)
                .arg(exps.raw())
                .arg(bad.raw())
                .arg(a_buf.raw_mut())
                .arg(&accum);
            // SAFETY: `out_s32` holds `16 * cols_pad * cols_pad` i32s, `bad` holds 1 u32,
            // and `a_buf` holds `cols * cols` f64s.
            unsafe { launch_counted(builder, cfg, "spectral_real_g16_crt_sym", device, 0) }?;
        }

        row_off += k_chunk;
        chunk_idx += 1;
    }

    Ok(true)
}

// ---------- Hybrid 1M Ozaki-II Real Recomb: S_out = S * op(C) ----------

/// Compute column-major real `S_out (M x N) = S (M x K) * C_eff (K x N)` on the device.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recomb_real_device(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    c_mat: &[f64],
    m: usize,
    k: usize,
    n: usize,
    transpose_c: bool,
    scratch: &mut SpectralScratch,
) -> Result<()> {
    let device = ctx.device();
    let c_len = k * n;
    let c_slice: &[f64] = if transpose_c {
        scratch.host_f64.resize(c_len, 0.0);
        for col in 0..n {
            for row in 0..k {
                scratch.host_f64[col * k + row] = c_mat[row * n + col];
            }
        }
        &scratch.host_f64[..c_len]
    } else {
        &c_mat[..c_len]
    };

    let c_buf = ensure_capacity(&mut scratch.c_buf, device, c_len)?;
    c_buf.copy_prefix_from_host(device, c_slice)?;
    let _ = ensure_capacity(&mut scratch.out_buf, device, m * n)?;

    let ozaki_ok = device.supports_ozaki_int8()
        && m >= 4096
        && m.is_multiple_of(4)
        && c_eff_real_is_ozaki_safe(c_slice, k, n);

    let mut done = false;
    if ozaki_ok && (16..128).contains(&k) && n >= 16 {
        done = match try_recomb_real_oz15(ctx, s_buf, m, k, n, scratch) {
            Ok(v) => v,
            Err(PrismError::ResourceLimit(_)) => false,
            Err(e) => return Err(e),
        };
    } else if ozaki_ok && (128..=512).contains(&k) && n >= 64 && crate::gpu::cublas_available() {
        done = match try_recomb_real_oz16_tiled(ctx, s_buf, m, k, n, scratch) {
            Ok(v) => v,
            Err(PrismError::ResourceLimit(_)) => false,
            Err(e) => return Err(e),
        };
    }

    if !done && m >= 32 && k >= 4 && n >= 4 {
        let c_buf = scratch.c_buf.as_ref().expect("c_buf uploaded above");
        let out_buf = scratch.out_buf.as_mut().expect("out_buf allocated above");
        let stream = device.stream()?;
        let (s_ptr, _g1) = s_buf.raw().device_ptr(stream);
        let (c_ptr, _g2) = c_buf.raw().device_ptr(stream);
        let (o_ptr, _g3) = out_buf.raw_mut().device_ptr_mut(stream);
        let m_i = require_i32("recomb_dgemm", "m", m)?;
        let n_i = require_i32("recomb_dgemm", "n", n)?;
        let k_i = require_i32("recomb_dgemm", "k", k)?;
        // SAFETY: `s_buf` (`m x k`), `c_buf` (`k x n`), and `out_buf` (`m x n`) are column-major
        // `f64` allocations, with `out_buf` disjoint from both inputs.
        done = unsafe {
            ctx.try_dgemm_device(
                CublasOp::None,
                CublasOp::None,
                m_i,
                n_i,
                k_i,
                1.0,
                s_ptr,
                m_i,
                c_ptr,
                k_i,
                0.0,
                o_ptr,
                m_i,
            )?
        };
    }

    if !done {
        let c_buf = scratch.c_buf.as_ref().expect("c_buf uploaded above");
        let out_buf = scratch.out_buf.as_mut().expect("out_buf allocated above");
        let (stream, func) = stream_and_fn(ctx, "spectral_real_recomb_fp64")?;
        let m_u64 = m as u64;
        let k_i = require_i32("spectral_real_recomb_fp64", "k", k)?;
        let n_i = require_i32("spectral_real_recomb_fp64", "n", n)?;
        let n_u32 = require_u32("spectral_real_recomb_fp64", "n", n)?;
        let gx = grid_for(m_u64, BLOCK_SIZE);
        for (y_off, y_cnt) in grid_y_tiles(n_u32) {
            let cfg = LaunchConfig {
                grid_dim: (gx, y_cnt, 1),
                block_dim: (BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(s_buf.raw())
                .arg(c_buf.raw())
                .arg(&m_u64)
                .arg(&k_i)
                .arg(&n_i)
                .arg(out_buf.raw_mut())
                .arg(&y_off);
            // SAFETY: grid tiles cover `m x n` outputs and all buffers cover their declared shapes.
            unsafe { launch_counted(builder, cfg, "spectral_real_recomb_fp64", device, 1) }?;
        }
    }
    Ok(())
}

fn try_recomb_real_oz15(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    m: usize,
    k: usize,
    n: usize,
    scratch: &mut SpectralScratch,
) -> Result<bool> {
    let device = ctx.device();
    let k_pad = k.next_multiple_of(32);
    let n_pad = n.next_multiple_of(16);
    debug_assert!(k_pad <= 128);
    let k_blocks = k_pad / 32;
    let n_tiles = n_pad / 16;
    let table_words = OZAKI_15_MOD_COUNT * n_tiles * k_blocks * 4 * 32;

    let _ = ensure_capacity(&mut scratch.oz15_a_u32, device, table_words)?;
    let _ = ensure_capacity(&mut scratch.oz15_exp, device, n_pad)?;

    let k_i = require_i32("spectral_real_oz15", "k", k)?;
    let n_i = require_i32("spectral_real_oz15", "n", n)?;
    let k_pad_i = require_i32("spectral_real_oz15", "k_pad", k_pad)?;
    let n_pad_i = require_i32("spectral_real_oz15", "n_pad", n_pad)?;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_oz15_pack_c_1m")?;
        let c_buf = scratch.c_buf.as_ref().unwrap();
        let a_u32 = scratch.oz15_a_u32.as_mut().unwrap();
        let exp_c = scratch.oz15_exp.as_mut().unwrap();
        let cfg = linear_cfg(BLOCK_SIZE, 1);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(c_buf.raw())
            .arg(&k_i)
            .arg(&n_i)
            .arg(&k_pad_i)
            .arg(&n_pad_i)
            .arg(a_u32.raw_mut())
            .arg(exp_c.raw_mut());
        // SAFETY: `a_u32` holds `table_words` u32s and `exp_c` holds `n_pad` i32s.
        unsafe { launch_counted(builder, cfg, "spectral_real_oz15_pack_c_1m", device, 0) }?;
    }

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_oz15_recomb_1m")?;
        let c_buf = scratch.c_buf.as_ref().unwrap();
        let a_u32 = scratch.oz15_a_u32.as_ref().unwrap();
        let exp_c = scratch.oz15_exp.as_ref().unwrap();
        let out_buf = scratch.out_buf.as_mut().unwrap();
        let m_u64 = m as u64;
        let blocks = m_u64.div_ceil(32).clamp(1, 4096) as u32;
        let cfg = linear_cfg(128, blocks);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(s_buf.raw())
            .arg(out_buf.raw_mut())
            .arg(&m_u64)
            .arg(&k_i)
            .arg(&n_i)
            .arg(&k_pad_i)
            .arg(&n_pad_i)
            .arg(a_u32.raw())
            .arg(exp_c.raw())
            .arg(c_buf.raw());
        // SAFETY: `k_pad <= 128`, `s_buf` holds `m*k`, `out_buf` holds `m*n`, `a_u32` and
        // `exp_c` match `k_pad` and `n_pad`.
        unsafe { launch_counted(builder, cfg, "spectral_real_oz15_recomb_1m", device, 1) }?;
    }

    Ok(true)
}

fn try_recomb_real_oz16_tiled(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    m: usize,
    k: usize,
    n: usize,
    scratch: &mut SpectralScratch,
) -> Result<bool> {
    let device = ctx.device();
    let k_pad = k.next_multiple_of(4);
    let n_pad = n.next_multiple_of(4);
    let bytes_per_row = OZAKI_16_MOD_COUNT * (k_pad + 4 * n_pad);
    let m_chunk_max = (((48usize << 20) / bytes_per_row.max(1)).clamp(256, 32768)) & !31;
    let m_max = m.min(m_chunk_max);

    let _ = ensure_capacity(
        &mut scratch.g16_c_int8,
        device,
        OZAKI_16_MOD_COUNT * k_pad * n_pad,
    )?;
    let _ = ensure_capacity(
        &mut scratch.g16_s_int8,
        device,
        OZAKI_16_MOD_COUNT * k_pad * m_max,
    )?;
    let _ = ensure_capacity(
        &mut scratch.g16_out_s32,
        device,
        OZAKI_16_MOD_COUNT * n_pad * m_max,
    )?;
    let _ = ensure_capacity(&mut scratch.g16_exps_a, device, m_max)?;
    let _ = ensure_capacity(&mut scratch.g16_exps_b, device, n_pad)?;

    let k_i = require_i32("oz16_real_recomb", "k", k)?;
    let n_i = require_i32("oz16_real_recomb", "n", n)?;
    let k_pad_i = require_i32("oz16_real_recomb", "k_pad", k_pad)?;
    let n_pad_i = require_i32("oz16_real_recomb", "n_pad", n_pad)?;
    let n_pad_u32 = require_u32("oz16_real_recomb", "n_pad", n_pad)?;
    let m_u64 = m as u64;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_real_oz16_pack_c_1m")?;
        let c_buf = scratch.c_buf.as_ref().unwrap();
        let c_int8 = scratch.g16_c_int8.as_mut().unwrap();
        let c_exps = scratch.g16_exps_b.as_mut().unwrap();
        let cfg = linear_cfg(BLOCK_SIZE, n_pad_u32);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(c_buf.raw())
            .arg(&k_i)
            .arg(&n_i)
            .arg(&k_pad_i)
            .arg(&n_pad_i)
            .arg(c_int8.raw_mut())
            .arg(c_exps.raw_mut());
        // SAFETY: `c_int8` holds `16 * k_pad * n_pad` signed bytes and `c_exps` holds `n_pad` i32s.
        unsafe { launch_counted(builder, cfg, "spectral_real_oz16_pack_c_1m", device, 0) }?;
    }

    let stride_c = (k_pad * n_pad) as i64;
    let mut m_off = 0usize;
    while m_off < m {
        let m_chunk = (m - m_off).min(m_chunk_max);
        let m_off_u64 = m_off as u64;
        let m_chunk_i = require_i32("oz16_real_recomb", "m_chunk", m_chunk)?;

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_real_oz16_pack_s_chunk_1m")?;
            let s_int8 = scratch.g16_s_int8.as_mut().unwrap();
            let row_exps = scratch.g16_exps_a.as_mut().unwrap();
            let cfg = LaunchConfig {
                grid_dim: (m_chunk.div_ceil(32) as u32, 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(s_buf.raw())
                .arg(&m_u64)
                .arg(&m_off_u64)
                .arg(&m_chunk_i)
                .arg(&k_i)
                .arg(&k_pad_i)
                .arg(s_int8.raw_mut())
                .arg(row_exps.raw_mut());
            // SAFETY: `s_int8` holds `16 * k_pad * m_chunk` bytes; `row_exps` holds `m_chunk` i32s.
            unsafe {
                launch_counted(
                    builder,
                    cfg,
                    "spectral_real_oz16_pack_s_chunk_1m",
                    device,
                    1,
                )
            }?;
        }

        {
            let stream = device.stream()?;
            let c_int8 = scratch.g16_c_int8.as_ref().unwrap();
            let s_int8 = scratch.g16_s_int8.as_ref().unwrap();
            let out_s32 = scratch.g16_out_s32.as_mut().unwrap();
            let (c_ptr, _g1) = c_int8.raw().device_ptr(stream);
            let (s_ptr, _g2) = s_int8.raw().device_ptr(stream);
            let (o_ptr, _g3) = out_s32.raw_mut().device_ptr_mut(stream);
            let stride_s = (k_pad * m_chunk) as i64;
            let stride_o = (n_pad * m_chunk) as i64;
            // SAFETY: all 16 slices lie within `c_int8`, `s_int8`, and `out_s32`; `out_s32` is disjoint.
            let ok = unsafe {
                ctx.try_igemm_strided_batched(
                    CublasOp::Transpose,
                    CublasOp::None,
                    n_pad_i,
                    m_chunk_i,
                    k_pad_i,
                    c_ptr,
                    k_pad_i,
                    stride_c,
                    s_ptr,
                    k_pad_i,
                    stride_s,
                    o_ptr,
                    n_pad_i,
                    stride_o,
                    OZAKI_16_MOD_COUNT as i32,
                )?
            };
            if !ok {
                return Ok(false);
            }
        }

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_real_oz16_crt_recomb_chunk")?;
            let out_s32 = scratch.g16_out_s32.as_ref().unwrap();
            let c_buf = scratch.c_buf.as_ref().unwrap();
            let row_exps = scratch.g16_exps_a.as_ref().unwrap();
            let c_exps = scratch.g16_exps_b.as_ref().unwrap();
            let out_buf = scratch.out_buf.as_mut().unwrap();
            let cfg = LaunchConfig {
                grid_dim: (m_chunk.div_ceil(32) as u32, n.div_ceil(32) as u32, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(out_s32.raw())
                .arg(s_buf.raw())
                .arg(c_buf.raw())
                .arg(&m_u64)
                .arg(&m_off_u64)
                .arg(&m_chunk_i)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&n_pad_i)
                .arg(row_exps.raw())
                .arg(c_exps.raw())
                .arg(out_buf.raw_mut());
            // SAFETY: `out_s32` holds `16 * n_pad * m_chunk` i32s, `s_buf` holds `m * k` f64s,
            // `c_buf` holds `k * n` f64s, and `out_buf` holds `m * n` f64s.
            unsafe {
                launch_counted(
                    builder,
                    cfg,
                    "spectral_real_oz16_crt_recomb_chunk",
                    device,
                    1,
                )
            }?;
        }

        m_off += m_chunk;
    }

    Ok(true)
}

pub(crate) use super::spectral_real_readout::{
    accum_gen_grad_real_device, build_lambda_and_value_real_device, pauli_expectations_real_device,
    probabilities_real_device, trace_real_device,
};
