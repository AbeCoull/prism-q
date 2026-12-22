//! Launchers and reusable scratch buffers for GPU spectral density-matrix kernels.

use cudarc::driver::{DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::{PrismError, Result};
use crate::gpu::cublas::CublasOp;
use crate::gpu::memory::GpuBuffer;
use crate::gpu::{GpuContext, complex_as_interleaved};

use super::common::{build_unitary_meta, launch_set_initial_state_common};
use super::{
    ensure_capacity, grid_for, grid_y_tiles, launch_counted, linear_cfg, require_i32, require_u32,
    stream_and_fn,
};

pub(crate) const KERNEL_SOURCE: &str = include_str!("spectral.cu");

const BLOCK_SIZE: u32 = 256;
const OZAKI_15_MOD_COUNT: usize = 15;
const OZAKI_16_MOD_COUNT: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct SpectralMat4x4Arg {
    v: [f64; 48],
}

// SAFETY: plain `repr(C)` f64 array matching `struct SpectralMat4x4` in `spectral.cu`.
unsafe impl DeviceRepr for SpectralMat4x4Arg {}

/// Reusable device and host scratch buffers shared by GPU spectral evolution and adjoint passes.
#[derive(Default)]
pub(crate) struct SpectralScratch {
    pub(crate) s_buf: Option<GpuBuffer<f64>>,
    pub(crate) out_buf: Option<GpuBuffer<f64>>,
    pub(crate) a_buf: Option<GpuBuffer<f64>>,
    pub(crate) c_buf: Option<GpuBuffer<f64>>,
    pub(crate) g16_s_int8: Option<GpuBuffer<i8>>,
    pub(crate) g16_c_int8: Option<GpuBuffer<i8>>,
    pub(crate) g16_out_s32: Option<GpuBuffer<i32>>,
    pub(crate) g16_exps_a: Option<GpuBuffer<i32>>,
    pub(crate) g16_exps_b: Option<GpuBuffer<i32>>,
    pub(crate) bad_flag: Option<GpuBuffer<u32>>,
    pub(crate) oz15_a_u32: Option<GpuBuffer<u32>>,
    pub(crate) oz15_exp: Option<GpuBuffer<i32>>,
    pub(crate) partials: Option<GpuBuffer<f64>>,
    pub(crate) probs: Option<GpuBuffer<f64>>,
    pub(crate) masks_x: Option<GpuBuffer<u64>>,
    pub(crate) masks_z: Option<GpuBuffer<u64>>,
    pub(crate) masks_y: Option<GpuBuffer<i32>>,
    pub(crate) coeffs: Option<GpuBuffer<f64>>,
    pub(crate) unitary_mat: Option<GpuBuffer<f64>>,
    pub(crate) host_c_eff: Vec<Complex64>,
    pub(crate) host_f64: Vec<f64>,
}

fn pack_4x4_gauss(mat: &[[Complex64; 4]; 4]) -> SpectralMat4x4Arg {
    let mut arg = SpectralMat4x4Arg { v: [0.0; 48] };
    for (r, row) in mat.iter().enumerate() {
        for (c, &z) in row.iter().enumerate() {
            let off = (r * 4 + c) * 3;
            arg.v[off] = z.re;
            arg.v[off + 1] = z.im - z.re;
            arg.v[off + 2] = z.re + z.im;
        }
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

/// Check whether column-major `K x N` `c_eff` is safe for Ozaki-II INT8 block scaling:
/// every entry finite and contractive (`|z|^2 <= 4`), with no active subnormals within
/// 53 bits of a column maximum.
fn c_eff_is_ozaki_safe(c_eff: &[Complex64], k: usize, n: usize) -> bool {
    for col in 0..n {
        let mut e_max = 0i32;
        let mut has_sub = false;
        let base = col * k;
        for row in 0..k {
            let z = c_eff[base + row];
            if !z.re.is_finite() || !z.im.is_finite() || z.norm_sqr() > 4.0 {
                return false;
            }
            if is_subnormal_f64(z.re) || is_subnormal_f64(z.im) {
                has_sub = true;
            }
            let ex = biased_exp_f64(z.re);
            let ey = biased_exp_f64(z.im);
            let em = ex.max(ey);
            if em > e_max {
                e_max = em;
            }
        }
        if has_sub && e_max <= 53 {
            return false;
        }
    }
    true
}

// ---------- Initialization and batched unitary gate launchers ----------

pub(crate) fn launch_set_initial_state(ctx: &GpuContext, kets: &mut GpuBuffer<f64>) -> Result<()> {
    launch_set_initial_state_common(ctx, kets.raw_mut(), "spectral_set_initial_state")
}

pub(crate) fn launch_apply_1q(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
    u: &[[Complex64; 2]; 2],
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_apply_1q", "qubit", qubit)?;
    let rank_u32 = require_u32("spectral_apply_1q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_1q")?;
    let gx = grid_for(half, BLOCK_SIZE);
    let (u00r, u00i) = (u[0][0].re, u[0][0].im);
    let (u01r, u01i) = (u[0][1].re, u[0][1].im);
    let (u10r, u10i) = (u[1][0].re, u[1][0].im);
    let (u11r, u11i) = (u[1][1].re, u[1][1].im);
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
            .arg(&u00r)
            .arg(&u00i)
            .arg(&u01r)
            .arg(&u01i)
            .arg(&u10r)
            .arg(&u10i)
            .arg(&u11r)
            .arg(&u11i)
            .arg(&y_off);
        // SAFETY: `kets` holds `2 * dim * rank` f64s and `y_off + blockIdx.y < rank`.
        unsafe { launch_counted(builder, cfg, "spectral_apply_1q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_diag_1q(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
    d0: Complex64,
    d1: Complex64,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_apply_diag_1q", "qubit", qubit)?;
    let rank_u32 = require_u32("spectral_apply_diag_1q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_diag_1q")?;
    let gx = grid_for(half, BLOCK_SIZE);
    let (d0r, d0i, d1r, d1i) = (d0.re, d0.im, d1.re, d1.im);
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
            .arg(&d0r)
            .arg(&d0i)
            .arg(&d1r)
            .arg(&d1i)
            .arg(&y_off);
        // SAFETY: `kets` holds `2 * dim * rank` f64s and `y_off + blockIdx.y < rank`.
        unsafe { launch_counted(builder, cfg, "spectral_apply_diag_1q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_ry(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
    theta: f64,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_apply_ry", "qubit", qubit)?;
    let rank_u32 = require_u32("spectral_apply_ry", "rank", rank)?;
    let (s, c) = (0.5 * theta).sin_cos();
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_ry")?;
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
            .arg(&c)
            .arg(&s)
            .arg(&y_off);
        // SAFETY: `kets` holds `2 * dim * rank` f64s and `y_off + blockIdx.y < rank`.
        unsafe { launch_counted(builder, cfg, "spectral_apply_ry", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_cx(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    ctrl: usize,
    tgt: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let ctrl_i = require_i32("spectral_apply_cx", "ctrl", ctrl)?;
    let tgt_i = require_i32("spectral_apply_cx", "tgt", tgt)?;
    let rank_u32 = require_u32("spectral_apply_cx", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_cx")?;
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
            .arg(&ctrl_i)
            .arg(&tgt_i)
            .arg(&y_off);
        // SAFETY: `ctrl != tgt < num_qubits`, `kets` holds `2 * dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_cx", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_cz(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let lo = require_i32("spectral_apply_cz", "lo", q0.min(q1))?;
    let hi = require_i32("spectral_apply_cz", "hi", q0.max(q1))?;
    let rank_u32 = require_u32("spectral_apply_cz", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_cz")?;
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
            .arg(&lo)
            .arg(&hi)
            .arg(&y_off);
        // SAFETY: `lo < hi < num_qubits`, `kets` holds `2 * dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_cz", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_swap(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let lo = require_i32("spectral_apply_swap", "lo", q0.min(q1))?;
    let hi = require_i32("spectral_apply_swap", "hi", q0.max(q1))?;
    let rank_u32 = require_u32("spectral_apply_swap", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_swap")?;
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
            .arg(&lo)
            .arg(&hi)
            .arg(&y_off);
        // SAFETY: `lo < hi < num_qubits`, `kets` holds `2 * dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_swap", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_rzz(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
    theta: f64,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let q0_i = require_i32("spectral_apply_rzz", "q0", q0)?;
    let q1_i = require_i32("spectral_apply_rzz", "q1", q1)?;
    let rank_u32 = require_u32("spectral_apply_rzz", "rank", rank)?;
    let (s, c) = (0.5 * theta).sin_cos();
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_rzz")?;
    let gx = grid_for(dim, BLOCK_SIZE);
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
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&c)
            .arg(&s)
            .arg(&y_off);
        // SAFETY: `kets` holds `2 * dim * rank` f64s and `y_off + blockIdx.y < rank`.
        unsafe { launch_counted(builder, cfg, "spectral_apply_rzz", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_2q(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
    mat: &[[Complex64; 4]; 4],
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let q0_i = require_i32("spectral_apply_2q", "q0", q0)?;
    let q1_i = require_i32("spectral_apply_2q", "q1", q1)?;
    let rank_u32 = require_u32("spectral_apply_2q", "rank", rank)?;
    let mat_arg = pack_4x4_gauss(mat);
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_2q")?;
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
        // SAFETY: `q0 != q1 < num_qubits`, `kets` holds `2 * dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_2q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_mcu(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    controls: &[usize],
    target: usize,
    u: &[[Complex64; 2]; 2],
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let tgt = require_i32("spectral_apply_mcu", "target", target)?;
    let mut ctrl_mask = 0u64;
    for &c in controls {
        ctrl_mask |= 1u64 << c;
    }
    let rank_u32 = require_u32("spectral_apply_mcu", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_mcu")?;
    let gx = grid_for(half, BLOCK_SIZE);
    let (u00r, u00i) = (u[0][0].re, u[0][0].im);
    let (u01r, u01i) = (u[0][1].re, u[0][1].im);
    let (u10r, u10i) = (u[1][0].re, u[1][0].im);
    let (u11r, u11i) = (u[1][1].re, u[1][1].im);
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
            .arg(&tgt)
            .arg(&ctrl_mask)
            .arg(&u00r)
            .arg(&u00i)
            .arg(&u01r)
            .arg(&u01i)
            .arg(&u10r)
            .arg(&u10i)
            .arg(&u11r)
            .arg(&u11i)
            .arg(&y_off);
        // SAFETY: `target` and `controls` are distinct and `< num_qubits`; `kets` has `2 * dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_mcu", ctx.device(), 1) }?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_apply_pauli_rot(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    xmask: usize,
    zmask: usize,
    num_y: u32,
    theta: f64,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let (pivot, count) = if xmask == 0 {
        (-1i32, dim)
    } else {
        (xmask.trailing_zeros() as i32, dim >> 1)
    };
    let xm = xmask as u64;
    let zm = zmask as u64;
    let ny = num_y as i32;
    let (s, c) = (0.5 * theta).sin_cos();
    let rank_u32 = require_u32("spectral_apply_pauli_rot", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_pauli_rot")?;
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
        // SAFETY: `xmask`, `zmask` stay within `num_qubits`; `kets` holds `2 * dim * rank` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_pauli_rot", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_apply_unitary_nq(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    scratch: &mut SpectralScratch,
    num_qubits: usize,
    rank: usize,
    targets: &[usize],
    matrix: &[Complex64],
) -> Result<()> {
    let meta = build_unitary_meta(num_qubits, targets, matrix.len())?;
    let dim = 1u64 << num_qubits;
    let groups = dim >> targets.len();

    let device = ctx.device();
    let mat_interleaved = complex_as_interleaved(matrix);
    let u_buf = ensure_capacity(&mut scratch.unitary_mat, device, mat_interleaved.len())?;
    u_buf.copy_prefix_from_host(device, mat_interleaved)?;

    let rank_u32 = require_u32("spectral_apply_unitary_nq", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_apply_unitary_nq")?;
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
            .arg(u_buf.raw())
            .arg(&y_off);
        // SAFETY: `meta.offsets[0..2^k]` stay below `dim`; `u_buf` holds `2 * 4^k` f64s.
        unsafe { launch_counted(builder, cfg, "spectral_apply_unitary_nq", device, 1) }?;
    }
    Ok(())
}

// ---------- Sector pack and unpack launchers ----------

pub(crate) fn launch_pack_1q(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    s_buf: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_pack_1q", "qubit", qubit)?;
    let r = require_i32("spectral_pack_1q", "rank", rank)?;
    let rank_u32 = require_u32("spectral_pack_1q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_pack_1q")?;
    let gx = grid_for(half, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw())
            .arg(s_buf.raw_mut())
            .arg(&dim)
            .arg(&half)
            .arg(&q)
            .arg(&r)
            .arg(&y_off);
        // SAFETY: `kets` and `s_buf` hold at least `2 * dim * rank` f64s and are disjoint.
        unsafe { launch_counted(builder, cfg, "spectral_pack_1q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_unpack_1q(
    ctx: &GpuContext,
    out_buf: &GpuBuffer<f64>,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    qubit: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let half = dim >> 1;
    let q = require_i32("spectral_unpack_1q", "qubit", qubit)?;
    let r = require_i32("spectral_unpack_1q", "rank", rank)?;
    let rank_u32 = require_u32("spectral_unpack_1q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_unpack_1q")?;
    let gx = grid_for(half, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(out_buf.raw())
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&half)
            .arg(&q)
            .arg(&r)
            .arg(&y_off);
        // SAFETY: `out_buf` and `kets` hold at least `2 * dim * rank` f64s and are disjoint.
        unsafe { launch_counted(builder, cfg, "spectral_unpack_1q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_pack_2q(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    s_buf: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let q0_i = require_i32("spectral_pack_2q", "q0", q0)?;
    let q1_i = require_i32("spectral_pack_2q", "q1", q1)?;
    let r = require_i32("spectral_pack_2q", "rank", rank)?;
    let rank_u32 = require_u32("spectral_pack_2q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_pack_2q")?;
    let gx = grid_for(quarter, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(kets.raw())
            .arg(s_buf.raw_mut())
            .arg(&dim)
            .arg(&quarter)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&r)
            .arg(&y_off);
        // SAFETY: `q0 != q1 < num_qubits`, buffers hold `2 * dim * rank` f64s and are disjoint.
        unsafe { launch_counted(builder, cfg, "spectral_pack_2q", ctx.device(), 1) }?;
    }
    Ok(())
}

pub(crate) fn launch_unpack_2q(
    ctx: &GpuContext,
    out_buf: &GpuBuffer<f64>,
    kets: &mut GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    q0: usize,
    q1: usize,
) -> Result<()> {
    let dim = 1u64 << num_qubits;
    let quarter = dim >> 2;
    let q0_i = require_i32("spectral_unpack_2q", "q0", q0)?;
    let q1_i = require_i32("spectral_unpack_2q", "q1", q1)?;
    let r = require_i32("spectral_unpack_2q", "rank", rank)?;
    let rank_u32 = require_u32("spectral_unpack_2q", "rank", rank)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_unpack_2q")?;
    let gx = grid_for(quarter, BLOCK_SIZE);
    for (y_off, y_cnt) in grid_y_tiles(rank_u32) {
        let cfg = LaunchConfig {
            grid_dim: (gx, y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(out_buf.raw())
            .arg(kets.raw_mut())
            .arg(&dim)
            .arg(&quarter)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&r)
            .arg(&y_off);
        // SAFETY: `q0 != q1 < num_qubits`, buffers hold `2 * dim * rank` f64s and are disjoint.
        unsafe { launch_counted(builder, cfg, "spectral_unpack_2q", ctx.device(), 1) }?;
    }
    Ok(())
}

// ---------- Hermitian Gram: batched INT8 16m (R, I) -> cuBLAS ZGEMM -> FP64 kernel ----------

/// Compute column-major Hermitian Gram matrix `A = S^H * S` (`cols x cols`) into `a_host`.
pub(crate) fn gram_hermitian_device(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    rows: usize,
    cols: usize,
    scratch: &mut SpectralScratch,
    a_host: &mut Vec<Complex64>,
) -> Result<()> {
    let device = ctx.device();
    let a_len = cols * cols;
    let _ = ensure_capacity(&mut scratch.a_buf, device, 2 * a_len)?;
    scratch.host_f64.resize(2 * a_len, 0.0);

    let use_g16 = device.supports_ozaki_int8()
        && crate::gpu::cublas_available()
        && rows >= 4096
        && rows.is_multiple_of(4)
        && cols >= 8;

    let mut done = false;
    let mut copied = false;
    if use_g16 {
        done = match try_gram_g16_2slice(ctx, s_buf, rows, cols, scratch) {
            Ok(v) => v,
            Err(PrismError::ResourceLimit(_)) => false,
            Err(e) => return Err(e),
        };
        if done {
            // `spectral_g16_crt_herm` writes NaN into `A_out[0].x` whenever any column chunk
            // trips `bad_flag`, avoiding a separate `bad_flag` readback on the common path.
            let a_buf = scratch.a_buf.as_ref().expect("a_buf allocated above");
            a_buf.copy_prefix_to_host(device, &mut scratch.host_f64[..2 * a_len])?;
            if scratch.host_f64[0].is_finite() {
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
        let m_i = require_i32("gram_zgemm", "cols", cols)?;
        let k_i = require_i32("gram_zgemm", "rows", rows)?;
        // SAFETY: `s_buf` holds `(rows x cols)` and `a_buf` holds `(cols x cols)` column-major
        // `Complex64`, disjoint allocations on this context's stream.
        done = unsafe {
            ctx.try_zgemm_device(
                CublasOp::ConjTranspose,
                CublasOp::None,
                m_i,
                m_i,
                k_i,
                Complex64::new(1.0, 0.0),
                s_ptr,
                k_i,
                s_ptr,
                k_i,
                Complex64::new(0.0, 0.0),
                a_ptr,
                m_i,
            )?
        };
        drop(_s_guard);
        drop(_a_guard);
    }

    if !done {
        let a_buf = scratch.a_buf.as_mut().expect("a_buf allocated above");
        let (stream, func) = stream_and_fn(ctx, "spectral_gram_fp64")?;
        let rows_u64 = rows as u64;
        let cols_i = require_i32("spectral_gram_fp64", "cols", cols)?;
        let cols_u32 = require_u32("spectral_gram_fp64", "cols", cols)?;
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
            unsafe { launch_counted(builder, cfg, "spectral_gram_fp64", device, 1) }?;
        }
    }

    if !copied {
        let a_buf = scratch.a_buf.as_ref().expect("a_buf allocated above");
        a_buf.copy_prefix_to_host(device, &mut scratch.host_f64[..2 * a_len])?;
    }
    a_host.resize(a_len, Complex64::new(0.0, 0.0));
    for (dst, pair) in a_host
        .iter_mut()
        .zip(scratch.host_f64[..2 * a_len].as_chunks::<2>().0)
    {
        *dst = Complex64::new(pair[0], pair[1]);
    }
    // Enforce exact Hermitian symmetry `A = 0.5 * (A + A^H)` with real diagonal.
    for c in 0..cols {
        a_host[c * cols + c].im = 0.0;
        for r in (c + 1)..cols {
            let v1 = a_host[c * cols + r];
            let v2 = a_host[r * cols + c];
            let avg = Complex64::new(0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im));
            a_host[c * cols + r] = avg;
            a_host[r * cols + c] = avg.conj();
        }
    }
    Ok(())
}

/// Row granularity of the INT8 Gram slices. cuBLAS answers `NOT_SUPPORTED` for some column
/// counts above 32 when the shared dimension is not a multiple of 16.
const G16_ROW_ALIGN: usize = 16;

/// Rows per INT8 Gram chunk for `cols` columns; the exact CRT range covers any of them.
fn gram_g16_chunk_rows(cols: usize) -> usize {
    match cols.next_multiple_of(4) {
        257.. => 8192,
        129..=256 => 16384,
        _ => 32768,
    }
}

/// Size the INT8 Gram scratch for chunks of `rows` rows, clear `bad_flag`, and return the
/// longest chunk a caller may pass to [`gram_g16_chunk_residues`].
pub(super) fn reserve_gram_g16(
    ctx: &GpuContext,
    rows: usize,
    cols: usize,
    scratch: &mut SpectralScratch,
) -> Result<usize> {
    let device = ctx.device();
    let cols_pad = cols.next_multiple_of(4);
    let k_chunk_max = gram_g16_chunk_rows(cols);
    let slice_s_max = rows.min(k_chunk_max).next_multiple_of(G16_ROW_ALIGN) * cols_pad;
    let slice_c = cols_pad * cols_pad;
    let _ = ensure_capacity(
        &mut scratch.g16_s_int8,
        device,
        2 * OZAKI_16_MOD_COUNT * slice_s_max,
    )?;
    let _ = ensure_capacity(
        &mut scratch.g16_out_s32,
        device,
        3 * OZAKI_16_MOD_COUNT * slice_c,
    )?;
    let _ = ensure_capacity(&mut scratch.g16_exps_a, device, cols_pad)?;
    ensure_capacity(&mut scratch.bad_flag, device, 1)?.zero_prefix(device, 1)?;
    Ok(k_chunk_max)
}

/// Leave the `R^T R`, `I^T I`, and `R^T I` residues of rows `row_off..row_off + k_chunk` in
/// `scratch.g16_out_s32` and their block exponents in `scratch.g16_exps_a`. Returns
/// `Ok(false)` when cuBLAS declines the batch.
///
/// # Safety
///
/// `s_buf_ptr` must address `rows x cols` column-major `Complex64` values live on this
/// context's stream, `row_off + k_chunk <= rows`, and [`reserve_gram_g16`] must have sized
/// `scratch` for at least `k_chunk` rows of `cols`.
pub(super) unsafe fn gram_g16_chunk_residues(
    ctx: &GpuContext,
    s_buf_ptr: u64,
    rows: usize,
    row_off: usize,
    k_chunk: usize,
    cols: usize,
    scratch: &mut SpectralScratch,
) -> Result<bool> {
    let device = ctx.device();
    let cols_pad = cols.next_multiple_of(4);
    let cols_i = require_i32("g16_gram", "cols", cols)?;
    let cols_pad_i = require_i32("g16_gram", "cols_pad", cols_pad)?;
    let cols_pad_u32 = require_u32("g16_gram", "cols_pad", cols_pad)?;
    let rows_u64 = rows as u64;
    let row_off_u64 = row_off as u64;
    let k_chunk_u64 = k_chunk as u64;
    let k_pad = k_chunk.next_multiple_of(G16_ROW_ALIGN);
    let k_pad_u64 = k_pad as u64;
    let k_pad_i = require_i32("g16_gram", "k_pad", k_pad)?;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_g16_col_exps")?;
        let cfg = linear_cfg(BLOCK_SIZE, cols_pad_u32);
        let exps = scratch.g16_exps_a.as_mut().unwrap();
        let bad = scratch.bad_flag.as_mut().unwrap();
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(&s_buf_ptr)
            .arg(&rows_u64)
            .arg(&row_off_u64)
            .arg(&k_chunk_u64)
            .arg(&cols_i)
            .arg(&cols_pad_i)
            .arg(exps.raw_mut())
            .arg(bad.raw_mut());
        // SAFETY: `exps` holds `cols_pad` ints and `bad` holds 1 u32; `row_off + k_chunk <= rows`.
        unsafe { launch_counted(builder, cfg, "spectral_g16_col_exps", device, 1) }?;
    }

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_g16_pack_ri")?;
        let gx = grid_for(k_pad_u64, BLOCK_SIZE);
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
                .arg(&s_buf_ptr)
                .arg(&rows_u64)
                .arg(&row_off_u64)
                .arg(&k_chunk_u64)
                .arg(&k_pad_u64)
                .arg(&cols_i)
                .arg(&cols_pad_i)
                .arg(exps.raw())
                .arg(s_int8.raw_mut())
                .arg(&y_off);
            // SAFETY: `s_int8` holds `32 * k_pad * cols_pad` signed bytes.
            unsafe { launch_counted(builder, cfg, "spectral_g16_pack_ri", device, 1) }?;
        }
    }

    let slice_s = (k_pad * cols_pad) as i64;
    let slice_c = cols_pad * cols_pad;
    let slice_c_i64 = slice_c as i64;
    {
        let stream = device.stream()?;
        let s_int8 = scratch.g16_s_int8.as_ref().unwrap();
        let out_s32 = scratch.g16_out_s32.as_mut().unwrap();
        let (s_ptr, _g1) = s_int8.raw().device_ptr(stream);
        let (o_ptr, _g2) = out_s32.raw_mut().device_ptr_mut(stream);

        // Batch 0..16 = R^T R, batch 16..32 = I^T I.
        // SAFETY: `s_int8` covers 32 slices of `(k_pad x cols_pad)` i8s, `out_s32` covers
        // 48 slices of `(cols_pad x cols_pad)` i32s, disjoint allocations.
        let ok1 = unsafe {
            ctx.try_igemm_strided_batched(
                CublasOp::Transpose,
                CublasOp::None,
                cols_pad_i,
                cols_pad_i,
                k_pad_i,
                s_ptr,
                k_pad_i,
                slice_s,
                s_ptr,
                k_pad_i,
                slice_s,
                o_ptr,
                cols_pad_i,
                slice_c_i64,
                (2 * OZAKI_16_MOD_COUNT) as i32,
            )?
        };
        if !ok1 {
            return Ok(false);
        }
        // Batch 32..48 = R^T I.
        let i_ptr = s_ptr + (OZAKI_16_MOD_COUNT as u64) * (slice_s as u64);
        let o_ri_ptr = o_ptr + ((2 * OZAKI_16_MOD_COUNT) as u64) * (slice_c as u64) * 4;
        // SAFETY: offsets lie strictly inside `s_int8` (`16..32`) and `out_s32` (`32..48`).
        let ok2 = unsafe {
            ctx.try_igemm_strided_batched(
                CublasOp::Transpose,
                CublasOp::None,
                cols_pad_i,
                cols_pad_i,
                k_pad_i,
                s_ptr,
                k_pad_i,
                slice_s,
                i_ptr,
                k_pad_i,
                slice_s,
                o_ri_ptr,
                cols_pad_i,
                slice_c_i64,
                OZAKI_16_MOD_COUNT as i32,
            )?
        };
        if !ok2 {
            return Ok(false);
        }
    }
    Ok(true)
}

fn try_gram_g16_2slice(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    rows: usize,
    cols: usize,
    scratch: &mut SpectralScratch,
) -> Result<bool> {
    let device = ctx.device();
    let cols_pad = cols.next_multiple_of(4);
    let slice_c = cols_pad * cols_pad;
    let k_chunk_max = reserve_gram_g16(ctx, rows, cols, scratch)?;
    let cols_i = require_i32("g16_gram", "cols", cols)?;
    let cols_pad_i = require_i32("g16_gram", "cols_pad", cols_pad)?;

    let (s_ptr, _s_guard) = s_buf.raw().device_ptr(device.stream()?);
    let mut row_off = 0usize;
    let mut chunk_idx = 0usize;
    while row_off < rows {
        let k_chunk = (rows - row_off).min(k_chunk_max);
        // SAFETY: `s_ptr` covers `rows x cols` `Complex64` held live by `_s_guard`, and
        // `row_off + k_chunk <= rows`; `reserve_gram_g16` sized the scratch for `k_chunk_max`.
        if !unsafe { gram_g16_chunk_residues(ctx, s_ptr, rows, row_off, k_chunk, cols, scratch) }? {
            return Ok(false);
        }

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_g16_crt_herm")?;
            let out_s32 = scratch.g16_out_s32.as_ref().unwrap();
            let exps = scratch.g16_exps_a.as_ref().unwrap();
            let bad = scratch.bad_flag.as_ref().unwrap();
            let a_buf = scratch.a_buf.as_mut().unwrap();
            let (o_ptr, _go) = out_s32.raw().device_ptr(stream);
            let c_rr = o_ptr;
            let c_ii = o_ptr + (OZAKI_16_MOD_COUNT as u64) * (slice_c as u64) * 4;
            let c_ri = o_ptr + ((2 * OZAKI_16_MOD_COUNT) as u64) * (slice_c as u64) * 4;
            let accum = i32::from(chunk_idx > 0);
            let total = (cols * cols) as u64;
            let cfg = linear_cfg(BLOCK_SIZE, grid_for(total, BLOCK_SIZE));
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(&c_rr)
                .arg(&c_ii)
                .arg(&c_ri)
                .arg(&cols_i)
                .arg(&cols_pad_i)
                .arg(exps.raw())
                .arg(bad.raw())
                .arg(a_buf.raw_mut())
                .arg(&accum);
            // SAFETY: `c_rr`, `c_ii`, `c_ri` point into `out_s32` held live by `_go`; `bad` holds
            // 1 u32; `a_buf` holds `2 * cols * cols` f64s.
            unsafe { launch_counted(builder, cfg, "spectral_g16_crt_herm", device, 0) }?;
        }

        row_off += k_chunk;
        chunk_idx += 1;
    }

    Ok(true)
}

// ---------- Hybrid Ozaki-II Recomb: S_out = S * op(C) ----------

/// Compute column-major `S_out (M x N) = S (M x K) * C_eff (K x N)` on the device.
///
/// When `conj_transpose_c` is true, `c_mat` has shape `(N x K)` column-major and
/// `C_eff = c_mat^H`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recomb_device(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    c_mat: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
    conj_transpose_c: bool,
    scratch: &mut SpectralScratch,
) -> Result<()> {
    let device = ctx.device();
    let c_len = k * n;
    let c_slice: &[Complex64] = if conj_transpose_c {
        scratch.host_c_eff.resize(c_len, Complex64::new(0.0, 0.0));
        // c_mat is column-major (n x k); C_eff = c_mat^H is column-major (k x n).
        for col in 0..n {
            for row in 0..k {
                scratch.host_c_eff[col * k + row] = c_mat[row * n + col].conj();
            }
        }
        &scratch.host_c_eff[..c_len]
    } else {
        &c_mat[..c_len]
    };

    let c_interleaved = complex_as_interleaved(c_slice);
    let c_buf = ensure_capacity(&mut scratch.c_buf, device, c_interleaved.len())?;
    c_buf.copy_prefix_from_host(device, c_interleaved)?;
    let _ = ensure_capacity(&mut scratch.out_buf, device, 2 * m * n)?;

    let ozaki_ok = device.supports_ozaki_int8()
        && m >= 4096
        && m.is_multiple_of(4)
        && c_eff_is_ozaki_safe(c_slice, k, n);

    let mut done = false;
    if ozaki_ok && (16..128).contains(&k) && n >= 16 {
        done = match try_recomb_oz15(ctx, s_buf, m, k, n, scratch) {
            Ok(v) => v,
            Err(PrismError::ResourceLimit(_)) => false,
            Err(e) => return Err(e),
        };
    } else if ozaki_ok && (128..=512).contains(&k) && n >= 64 && crate::gpu::cublas_available() {
        done = match try_recomb_oz16_tiled(ctx, s_buf, m, k, n, scratch) {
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
        let m_i = require_i32("recomb_zgemm", "m", m)?;
        let n_i = require_i32("recomb_zgemm", "n", n)?;
        let k_i = require_i32("recomb_zgemm", "k", k)?;
        // SAFETY: `s_buf` (`m x k`), `c_buf` (`k x n`), and `out_buf` (`m x n`) are column-major
        // `Complex64` allocations, with `out_buf` disjoint from both inputs.
        done = unsafe {
            ctx.try_zgemm_device(
                CublasOp::None,
                CublasOp::None,
                m_i,
                n_i,
                k_i,
                Complex64::new(1.0, 0.0),
                s_ptr,
                m_i,
                c_ptr,
                k_i,
                Complex64::new(0.0, 0.0),
                o_ptr,
                m_i,
            )?
        };
    }

    if !done {
        let c_buf = scratch.c_buf.as_ref().expect("c_buf uploaded above");
        let out_buf = scratch.out_buf.as_mut().expect("out_buf allocated above");
        let (stream, func) = stream_and_fn(ctx, "spectral_recomb_fp64")?;
        let m_u64 = m as u64;
        let k_i = require_i32("spectral_recomb_fp64", "k", k)?;
        let n_i = require_i32("spectral_recomb_fp64", "n", n)?;
        let n_u32 = require_u32("spectral_recomb_fp64", "n", n)?;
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
            unsafe { launch_counted(builder, cfg, "spectral_recomb_fp64", device, 1) }?;
        }
    }
    Ok(())
}

fn try_recomb_oz15(
    ctx: &GpuContext,
    s_buf: &GpuBuffer<f64>,
    m: usize,
    k: usize,
    n: usize,
    scratch: &mut SpectralScratch,
) -> Result<bool> {
    pack_recomb_oz15(ctx, k, n, scratch)?;
    let stream = ctx.device().stream()?;
    let mut out_buf = scratch.out_buf.take().expect("out_buf allocated by caller");
    let res = {
        let (s_ptr, _g1) = s_buf.raw().device_ptr(stream);
        let (o_ptr, _g2) = out_buf.raw_mut().device_ptr_mut(stream);
        // SAFETY: `s_buf` holds `2*m*k` f64s, `out_buf` holds `2*m*n`, and
        // `pack_recomb_oz15` packed this `k x n` matrix.
        unsafe { launch_recomb_oz15(ctx, s_ptr, o_ptr, m, k, n, scratch) }
    };
    scratch.out_buf = Some(out_buf);
    res?;
    Ok(true)
}

/// Pack the `k x n` matrix in `scratch.c_buf` into the residue tables that
/// [`launch_recomb_oz15`] reads; `k` must not exceed 128.
pub(super) fn pack_recomb_oz15(
    ctx: &GpuContext,
    k: usize,
    n: usize,
    scratch: &mut SpectralScratch,
) -> Result<()> {
    let device = ctx.device();
    let k_pad = k.next_multiple_of(32);
    let n_pad = n.next_multiple_of(16);
    debug_assert!(k_pad <= 128);
    let table_words = OZAKI_15_MOD_COUNT * (n_pad / 16) * (k_pad / 32) * 3 * 4 * 32;

    let _ = ensure_capacity(&mut scratch.oz15_a_u32, device, table_words)?;
    let _ = ensure_capacity(&mut scratch.oz15_exp, device, n_pad)?;

    let k_i = require_i32("spectral_oz15", "k", k)?;
    let n_i = require_i32("spectral_oz15", "n", n)?;
    let k_pad_i = require_i32("spectral_oz15", "k_pad", k_pad)?;
    let n_pad_i = require_i32("spectral_oz15", "n_pad", n_pad)?;

    let (stream, func) = stream_and_fn(ctx, "spectral_oz15_pack_c_3m")?;
    let c_buf = scratch.c_buf.as_ref().unwrap();
    let a_u32 = scratch.oz15_a_u32.as_mut().unwrap();
    let exp_c = scratch.oz15_exp.as_mut().unwrap();
    // Single CTA computes `exp_c` once in shared phase before packing all `A` tiles.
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
    unsafe { launch_counted(builder, cfg, "spectral_oz15_pack_c_3m", device, 0) }
}

/// Launch `S_out (m x n) = S (m x k) * C` against the tables from [`pack_recomb_oz15`].
///
/// # Safety
///
/// `s_ptr` and `o_ptr` must address `m x k` and `m x n` column-major `Complex64` values,
/// disjoint and live on this context's stream, and [`pack_recomb_oz15`] must have packed
/// the same `k x n` matrix into `scratch`.
pub(super) unsafe fn launch_recomb_oz15(
    ctx: &GpuContext,
    s_ptr: u64,
    o_ptr: u64,
    m: usize,
    k: usize,
    n: usize,
    scratch: &SpectralScratch,
) -> Result<()> {
    let (stream, func) = stream_and_fn(ctx, "spectral_oz15_recomb_3m")?;
    let c_buf = scratch.c_buf.as_ref().unwrap();
    let a_u32 = scratch.oz15_a_u32.as_ref().unwrap();
    let exp_c = scratch.oz15_exp.as_ref().unwrap();
    let m_u64 = m as u64;
    let k_i = require_i32("spectral_oz15", "k", k)?;
    let n_i = require_i32("spectral_oz15", "n", n)?;
    let k_pad_i = require_i32("spectral_oz15", "k_pad", k.next_multiple_of(32))?;
    let n_pad_i = require_i32("spectral_oz15", "n_pad", n.next_multiple_of(16))?;
    // 4 warps = 128 threads per CTA, 8 rows per warp = 32 rows per CTA.
    let blocks = m_u64.div_ceil(32).clamp(1, 4096) as u32;
    let cfg = linear_cfg(128, blocks);
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(&s_ptr)
        .arg(&o_ptr)
        .arg(&m_u64)
        .arg(&k_i)
        .arg(&n_i)
        .arg(&k_pad_i)
        .arg(&n_pad_i)
        .arg(a_u32.raw())
        .arg(exp_c.raw())
        .arg(c_buf.raw());
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe { launch_counted(builder, cfg, "spectral_oz15_recomb_3m", ctx.device(), 1) }
}

fn try_recomb_oz16_tiled(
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
    // Keep packed `S_t_int8` + `O_s32` chunk buffers within a 48 MiB L2 cache budget.
    let bytes_per_row = 3 * OZAKI_16_MOD_COUNT * (k_pad + 4 * n_pad);
    let m_chunk_max = (((48usize << 20) / bytes_per_row.max(1)).clamp(256, 32768)) & !31;
    let m_max = m.min(m_chunk_max);

    let _ = ensure_capacity(
        &mut scratch.g16_c_int8,
        device,
        3 * OZAKI_16_MOD_COUNT * k_pad * n_pad,
    )?;
    let _ = ensure_capacity(
        &mut scratch.g16_s_int8,
        device,
        3 * OZAKI_16_MOD_COUNT * k_pad * m_max,
    )?;
    let _ = ensure_capacity(
        &mut scratch.g16_out_s32,
        device,
        3 * OZAKI_16_MOD_COUNT * n_pad * m_max,
    )?;
    let _ = ensure_capacity(&mut scratch.g16_exps_a, device, m_max)?;
    let _ = ensure_capacity(&mut scratch.g16_exps_b, device, n_pad)?;

    let k_i = require_i32("oz16_recomb", "k", k)?;
    let n_i = require_i32("oz16_recomb", "n", n)?;
    let k_pad_i = require_i32("oz16_recomb", "k_pad", k_pad)?;
    let n_pad_i = require_i32("oz16_recomb", "n_pad", n_pad)?;
    let n_pad_u32 = require_u32("oz16_recomb", "n_pad", n_pad)?;
    let m_u64 = m as u64;

    {
        let (stream, func) = stream_and_fn(ctx, "spectral_oz16_pack_c_3m")?;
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
        // SAFETY: `c_int8` holds `48 * k_pad * n_pad` signed bytes and `c_exps` holds `n_pad` i32s.
        unsafe { launch_counted(builder, cfg, "spectral_oz16_pack_c_3m", device, 0) }?;
    }

    let stride_c = (k_pad * n_pad) as i64;
    let mut m_off = 0usize;
    while m_off < m {
        let m_chunk = (m - m_off).min(m_chunk_max);
        let m_off_u64 = m_off as u64;
        let m_chunk_i = require_i32("oz16_recomb", "m_chunk", m_chunk)?;

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_oz16_pack_s_chunk_3m")?;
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
            // SAFETY: `s_int8` holds `48 * k_pad * m_chunk` bytes; `row_exps` holds `m_chunk` i32s.
            unsafe { launch_counted(builder, cfg, "spectral_oz16_pack_s_chunk_3m", device, 1) }?;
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
            // SAFETY: all 48 slices lie within `c_int8`, `s_int8`, and `out_s32`; `out_s32` is disjoint.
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
                    (3 * OZAKI_16_MOD_COUNT) as i32,
                )?
            };
            if !ok {
                return Ok(false);
            }
        }

        {
            let (stream, func) = stream_and_fn(ctx, "spectral_oz16_crt_recomb_chunk")?;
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
            // SAFETY: `out_s32` holds `48 * n_pad * m_chunk` i32s, `s_buf` holds `2 * m * k` f64s,
            // `c_buf` holds `2 * k * n` f64s, and `out_buf` holds `2 * m * n` f64s.
            unsafe { launch_counted(builder, cfg, "spectral_oz16_crt_recomb_chunk", device, 1) }?;
        }

        m_off += m_chunk;
    }

    Ok(true)
}

// ---------- Readout and adjoint gradient launchers ----------

pub(crate) fn trace_device(
    ctx: &GpuContext,
    kets: &GpuBuffer<f64>,
    num_qubits: usize,
    rank: usize,
    scratch: &mut SpectralScratch,
) -> Result<f64> {
    let device = ctx.device();
    let total_amps = (1u64 << num_qubits) * (rank as u64);
    let blocks = grid_for(total_amps, BLOCK_SIZE).min(1024);
    let partials = ensure_capacity(&mut scratch.partials, device, blocks as usize)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_trace_partials")?;
    let cfg = linear_cfg(BLOCK_SIZE, blocks);
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(kets.raw())
        .arg(&total_amps)
        .arg(partials.raw_mut());
    // SAFETY: `kets` holds `2 * total_amps` f64s and `partials` holds at least `blocks` f64s.
    unsafe { launch_counted(builder, cfg, "spectral_trace_partials", device, 1) }?;
    let mut host = [0.0f64; 1024];
    let slice = &mut host[..blocks as usize];
    partials.copy_prefix_to_host(device, slice)?;
    Ok(slice.iter().sum())
}

pub(crate) fn probabilities_device(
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
    let r_i = require_i32("spectral_probabilities", "rank", rank)?;
    let probs = ensure_capacity(&mut scratch.probs, device, dim)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_probabilities")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim_u64, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(kets.raw())
        .arg(&dim_u64)
        .arg(&r_i)
        .arg(probs.raw_mut());
    // SAFETY: `kets` holds `2 * dim * rank` f64s and `probs` holds at least `dim` f64s.
    unsafe { launch_counted(builder, cfg, "spectral_probabilities", device, 1) }?;
    probs.copy_prefix_to_host(device, &mut out[..dim])
}

pub(crate) fn pauli_expectations_device(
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
    let r_i = require_i32("spectral_pauli_partials", "rank", rank)?;
    let num_masks = masks.len();
    let blocks_per_mask = grid_for(dim, BLOCK_SIZE).min(256);

    let xm_host: Vec<u64> = masks.iter().map(|&(x, _, _)| x as u64).collect();
    let zm_host: Vec<u64> = masks.iter().map(|&(_, z, _)| z as u64).collect();
    let ny_host: Vec<i32> = masks.iter().map(|&(_, _, y)| y as i32).collect();

    let mx = ensure_capacity(&mut scratch.masks_x, device, num_masks)?;
    mx.copy_prefix_from_host(device, &xm_host)?;
    let mz = ensure_capacity(&mut scratch.masks_z, device, num_masks)?;
    mz.copy_prefix_from_host(device, &zm_host)?;
    let my = ensure_capacity(&mut scratch.masks_y, device, num_masks)?;
    my.copy_prefix_from_host(device, &ny_host)?;

    let total_partials = num_masks * (blocks_per_mask as usize);
    let _ = ensure_capacity(&mut scratch.partials, device, total_partials)?;

    let num_masks_i = require_i32("spectral_pauli_partials", "num_masks", num_masks)?;
    let num_masks_u32 = require_u32("spectral_pauli_partials", "num_masks", num_masks)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_pauli_partials")?;
    let mx_ref = scratch.masks_x.as_ref().unwrap();
    let mz_ref = scratch.masks_z.as_ref().unwrap();
    let my_ref = scratch.masks_y.as_ref().unwrap();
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
            .arg(mx_ref.raw())
            .arg(mz_ref.raw())
            .arg(my_ref.raw())
            .arg(&num_masks_i)
            .arg(&blocks_per_mask)
            .arg(partials.raw_mut())
            .arg(&y_off);
        // SAFETY: `masks_*` hold `num_masks` entries and `partials` holds `num_masks * blocks_per_mask`.
        unsafe { launch_counted(builder, cfg, "spectral_pauli_partials", device, 1) }?;
    }

    scratch.host_f64.resize(total_partials, 0.0);
    let partials = scratch.partials.as_ref().unwrap();
    partials.copy_prefix_to_host(device, &mut scratch.host_f64[..total_partials])?;
    let mut out = Vec::with_capacity(num_masks);
    for chunk in scratch.host_f64[..total_partials].chunks_exact(blocks_per_mask as usize) {
        out.push(chunk.iter().sum());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_lambda_and_value_device(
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
        lambda.zero_prefix(device, 2 * dim * rank)?;
        return Ok(0.0);
    }
    let num_terms = terms.len();
    let coeffs_host: Vec<f64> = terms.iter().map(|&(c, _, _, _)| c).collect();
    let xm_host: Vec<u64> = terms.iter().map(|&(_, x, _, _)| x as u64).collect();
    let zm_host: Vec<u64> = terms.iter().map(|&(_, _, z, _)| z as u64).collect();
    let ny_host: Vec<i32> = terms.iter().map(|&(_, _, _, y)| y as i32).collect();

    let cb = ensure_capacity(&mut scratch.coeffs, device, num_terms)?;
    cb.copy_prefix_from_host(device, &coeffs_host)?;
    let mx = ensure_capacity(&mut scratch.masks_x, device, num_terms)?;
    mx.copy_prefix_from_host(device, &xm_host)?;
    let mz = ensure_capacity(&mut scratch.masks_z, device, num_terms)?;
    mz.copy_prefix_from_host(device, &zm_host)?;
    let my = ensure_capacity(&mut scratch.masks_y, device, num_terms)?;
    my.copy_prefix_from_host(device, &ny_host)?;

    let dim_u64 = dim as u64;
    let blocks = grid_for(dim_u64, BLOCK_SIZE).min(1024);
    let partials = ensure_capacity(&mut scratch.partials, device, blocks as usize)?;
    let r_i = require_i32("spectral_build_lambda_and_value", "rank", rank)?;
    let num_terms_i = require_i32("spectral_build_lambda_and_value", "num_terms", num_terms)?;
    let (stream, func) = stream_and_fn(ctx, "spectral_build_lambda_and_value")?;
    let cfg = linear_cfg(BLOCK_SIZE, blocks);
    let cb_ref = scratch.coeffs.as_ref().unwrap();
    let mx_ref = scratch.masks_x.as_ref().unwrap();
    let mz_ref = scratch.masks_z.as_ref().unwrap();
    let my_ref = scratch.masks_y.as_ref().unwrap();
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(phi.raw())
        .arg(lambda.raw_mut())
        .arg(&dim_u64)
        .arg(&r_i)
        .arg(cb_ref.raw())
        .arg(mx_ref.raw())
        .arg(mz_ref.raw())
        .arg(my_ref.raw())
        .arg(&num_terms_i)
        .arg(partials.raw_mut());
    // SAFETY: `phi` and `lambda` are disjoint `2 * dim * rank` buffers; term arrays hold `num_terms`.
    unsafe { launch_counted(builder, cfg, "spectral_build_lambda_and_value", device, 1) }?;

    let mut host = [0.0f64; 1024];
    let slice = &mut host[..blocks as usize];
    partials.copy_prefix_to_host(device, slice)?;
    Ok(slice.iter().sum())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_gen_grad_device(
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
    let device = ctx.device();
    let dim = 1u64 << num_qubits;
    let blocks = grid_for(dim, BLOCK_SIZE).min(512);
    let partials = ensure_capacity(&mut scratch.partials, device, blocks as usize)?;
    let r_i = require_i32("spectral_accum_gen_grad", "rank", rank)?;
    let xm = xmask as u64;
    let zm = zmask as u64;
    let ny = num_y as i32;
    let (stream, func) = stream_and_fn(ctx, "spectral_accum_gen_grad")?;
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
    // SAFETY: `phi` and `lambda` hold `2 * dim * rank` f64s and `partials` holds `blocks` f64s.
    unsafe { launch_counted(builder, cfg, "spectral_accum_gen_grad", device, 1) }?;
    let mut host = [0.0f64; 512];
    let slice = &mut host[..blocks as usize];
    partials.copy_prefix_to_host(device, slice)?;
    Ok(slice.iter().sum())
}

#[cfg(test)]
mod tests {
    const G16_MOD: [u32; 16] = [
        256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191,
    ];
    const G16_INV_MS: [u32; 16] = [
        71, 133, 203, 181, 187, 147, 164, 88, 130, 123, 90, 43, 48, 43, 152, 54,
    ];
    const G16_W0: [u32; 16] = [
        0x0000_0000,
        0x0101_0101,
        0x8eac_040c,
        0xd010_5198,
        0xf390_1095,
        0x010f_ef01,
        0x09a3_e202,
        0x328a_7012,
        0xef3b_3fb8,
        0xa265_7f70,
        0x89c2_024c,
        0xad7f_64b4,
        0x2029_2a74,
        0x3fac_d51e,
        0x0153_9095,
        0x02ae_3da8,
    ];
    const G16_W1: [u32; 16] = [
        0x0000_0000,
        0x0101_0101,
        0xeecc_652f,
        0x465f_df5c,
        0x3901_0953,
        0xef01_0fef,
        0xa0ab_6179,
        0x4651_4e02,
        0x3130_11e2,
        0x7549_4dd0,
        0x3840_4978,
        0x53b7_342b,
        0xa217_27e1,
        0x4f44_df83,
        0x6f6b_70bf,
        0x22d9_2182,
    ];
    const G16_W2: [u32; 16] = [
        0x0000_0000,
        0x0101_0101,
        0x51f5_e1a4,
        0x7d73_4041,
        0x9010_953f,
        0x0fef_010f,
        0x75d3_0336,
        0x08ca_29c0,
        0xb3fb_8744,
        0xc67c_0d88,
        0x0809_2f11,
        0x3de0_7479,
        0x3b2d_066e,
        0x725a_f6e7,
        0x8f40_feac,
        0xc506_b39a,
    ];
    const G16_W3: [u32; 16] = [
        0x0100_0000,
        0x0101_0101,
        0x0103_091b,
        0x0105_197f,
        0x0109_53f3,
        0x010f_ef01,
        0x0112_358e,
        0x0119_4538,
        0x011e_2ef3,
        0x0120_b470,
        0x0125_e227,
        0x0136_98df,
        0x0149_539e,
        0x014c_ab88,
        0x0153_9094,
        0x0157_1ed3,
    ];
    // Matches `SPECTRAL_G16_M_MANT` (`0x1.24579354eab85p-1`) and `SPECTRAL_G16_M_EXP = 126`.
    const G16_M_MANT: f64 = f64::from_bits(0x3fe2_4579_354e_ab85);
    const G16_M_EXP: i32 = 126;

    fn crt128_reconstruct(x: i128) -> f64 {
        let mut sum_hi = 0u64;
        let mut sum_lo = 0u64;
        for s in 0..16 {
            let mi = i128::from(G16_MOD[s]);
            let r = x.rem_euclid(mi) as u64;
            let u = (r * u64::from(G16_INV_MS[s])) % u64::from(G16_MOD[s]);
            let p0 = u * u64::from(G16_W0[s]) + (sum_lo & 0xFFFF_FFFF);
            let p1 = u * u64::from(G16_W1[s]) + (sum_lo >> 32) + (p0 >> 32);
            sum_lo = (p1 << 32) | (p0 & 0xFFFF_FFFF);
            let p2 = u * u64::from(G16_W2[s]) + (p1 >> 32);
            sum_hi = sum_hi
                .wrapping_add((u * u64::from(G16_W3[s])) << 32)
                .wrapping_add(p2);
        }
        let neg = (sum_hi >> 63) != 0;
        let (mut hi, mut lo) = (sum_hi, sum_lo);
        if neg {
            lo = (!lo).wrapping_add(1);
            hi = (!hi).wrapping_add(u64::from(lo == 0));
        }
        if hi == 0 && lo == 0 {
            return 0.0;
        }
        let (top, shift) = if hi != 0 {
            let lz = hi.leading_zeros() as i32;
            let top = if lz == 0 {
                hi
            } else {
                (hi << lz) | (lo >> (64 - lz))
            };
            (top, 64 - lz)
        } else {
            let lz = lo.leading_zeros() as i32;
            (lo << lz, -lz)
        };
        let val = (top as f64) * G16_M_MANT;
        let exp_adj = G16_M_EXP + shift - 128;
        let signed = if neg { -val } else { val };
        signed * 2.0_f64.powi(exp_adj)
    }

    const G16_BARRETT64: [u64; 16] = [
        0x0100_0000_0000_0000,
        0x0101_0101_0101_0101,
        0x0103_091b_51f5_e1a4,
        0x0105_197f_7d73_4041,
        0x0109_53f3_9010_953f,
        0x010f_ef01_0fef_010f,
        0x0112_358e_75d3_0336,
        0x0119_4538_08ca_29c0,
        0x011e_2ef3_b3fb_8744,
        0x0120_b470_c67c_0d88,
        0x0125_e227_0809_2f11,
        0x0136_98df_3de0_7479,
        0x0149_539e_3b2d_066e,
        0x014c_ab88_725a_f6e7,
        0x0153_9094_8f40_feac,
        0x0157_1ed3_c506_b39a,
    ];
    const G16_BARRETT32: [u32; 16] = [
        0x0100_0000,
        0x0101_0101,
        0x0103_091b,
        0x0105_197f,
        0x0109_53f3,
        0x010f_ef01,
        0x0112_358e,
        0x0119_4538,
        0x011e_2ef3,
        0x0120_b470,
        0x0125_e227,
        0x0136_98df,
        0x0149_539e,
        0x014c_ab88,
        0x0153_9094,
        0x0157_1ed3,
    ];

    #[test]
    fn g16_crt128_constants_round_trip() {
        for s in 0..16 {
            let m = u128::from(G16_MOD[s]);
            assert_eq!(G16_BARRETT64[s], ((1u128 << 64) / m) as u64);
            assert_eq!(
                G16_BARRETT32[s],
                ((1u64 << 32) / u64::from(G16_MOD[s])) as u32
            );
            // Verify Barrett reduction matches exact modulo across extreme signed 40-bit inputs.
            for &c_val in &[
                0i64,
                1,
                -1,
                i64::from(G16_MOD[s]),
                -i64::from(G16_MOD[s]),
                1i64 << 35,
                -(1i64 << 35),
                (1i64 << 38) - 1,
                -((1i64 << 38) - 1),
            ] {
                let neg = c_val < 0;
                let ac = c_val.unsigned_abs();
                let q = ((u128::from(ac) * u128::from(G16_BARRETT64[s])) >> 64) as u64;
                let mut r = (ac - q * u64::from(G16_MOD[s])) as u32;
                if r >= G16_MOD[s] {
                    r -= G16_MOD[s];
                }
                if neg && r != 0 {
                    r = G16_MOD[s] - r;
                }
                assert_eq!(r, c_val.rem_euclid(i64::from(G16_MOD[s])) as u32);
                let prod = r * G16_INV_MS[s];
                let q2 = ((u64::from(prod) * u64::from(G16_BARRETT32[s])) >> 32) as u32;
                let mut u = prod - q2 * G16_MOD[s];
                if u >= G16_MOD[s] {
                    u -= G16_MOD[s];
                }
                assert_eq!(u, prod % G16_MOD[s]);
            }
        }
        assert_eq!(crt128_reconstruct(0), 0.0);
        for x in [
            1i128,
            -1,
            1 << 52,
            -(1 << 52),
            1 << 104,
            -(1 << 104),
            (1i128 << 122) - 1,
            -((1i128 << 122) - 1),
        ] {
            let got = crt128_reconstruct(x);
            let expected = x as f64;
            let abs_err = (got - expected).abs();
            // Fixed rounding of `w_s = round(2^128 / m_s)` bounds additive integer error <= 300.
            let tol = 300.0_f64.max(expected.abs() * 1e-15);
            assert!(
                abs_err <= tol,
                "CRT128 mismatch for x={x}: got={got}, expected={expected}, abs_err={abs_err}"
            );
        }
    }
}
