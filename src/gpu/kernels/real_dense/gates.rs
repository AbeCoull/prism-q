//! Direct real statevector gate launchers.

use cudarc::driver::PushKernelArg;

use crate::error::{PrismError, Result};
use crate::gpu::GpuContext;
use crate::gpu::real_state::GpuRealState;

use super::super::{
    check_pair, check_qubit, ensure_scratch, grid_for, launch_counted, linear_cfg, stream_and_fn,
};
use super::{BLOCK_SIZE, MAX_PARAM_QUBITS, QubitListArg, RealFusedMatArg, UnitaryMetaArg};

pub(crate) fn launch_set_initial_state(ctx: &GpuContext, state: &mut GpuRealState) -> Result<()> {
    let (stream, func) = stream_and_fn(ctx, "real_set_initial_state")?;
    let mut builder = stream.launch_builder(&func);
    builder.arg(state.buffer_mut().raw_mut());
    let cfg = linear_cfg(1, 1);
    // SAFETY: signature matches; buffer has at least 1 f64 element.
    unsafe { launch_counted(builder, cfg, "real_set_initial_state", ctx.device(), 0) }
}

pub(crate) fn launch_scale_state(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    scale: f64,
) -> Result<()> {
    let dim = 1u64 << state.num_qubits();
    let (stream, func) = stream_and_fn(ctx, "real_scale_state")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&dim)
        .arg(&scale);
    // SAFETY: signature matches; grid covers `dim` amplitudes of `state`.
    unsafe { launch_counted(builder, cfg, "real_scale_state", ctx.device(), 1) }
}

pub(crate) fn launch_apply_gate_1q(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    target: usize,
    m: [[f64; 2]; 2],
) -> Result<()> {
    let n = state.num_qubits();
    check_qubit(n, target)?;
    let pair_count = 1u64 << (n - 1);
    let target_i = target as i32;
    let (stream, func) = stream_and_fn(ctx, "real_apply_gate_1q")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&target_i)
        .arg(&m[0][0])
        .arg(&m[0][1])
        .arg(&m[1][0])
        .arg(&m[1][1]);
    // SAFETY: signature matches; `pair_count = 2^(n-1)` covers disjoint pairs inside `2^n`.
    unsafe { launch_counted(builder, cfg, "real_apply_gate_1q", ctx.device(), 1) }
}

pub(crate) fn launch_apply_diagonal_1q(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    target: usize,
    d0: f64,
    d1: f64,
) -> Result<()> {
    let n = state.num_qubits();
    check_qubit(n, target)?;
    let pair_count = 1u64 << (n - 1);
    let target_i = target as i32;
    let (stream, func) = stream_and_fn(ctx, "real_apply_diagonal_1q")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&target_i)
        .arg(&d0)
        .arg(&d1);
    // SAFETY: signature matches; `pair_count = 2^(n-1)` covers disjoint pairs inside `2^n`.
    unsafe { launch_counted(builder, cfg, "real_apply_diagonal_1q", ctx.device(), 1) }
}

pub(crate) fn launch_apply_cx(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    control: usize,
    target: usize,
) -> Result<()> {
    let n = state.num_qubits();
    check_pair(n, control, target)?;
    let pair_count = 1u64 << (n - 2);
    let ctrl_i = control as i32;
    let tgt_i = target as i32;
    let (stream, func) = stream_and_fn(ctx, "real_apply_cx")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&ctrl_i)
        .arg(&tgt_i);
    // SAFETY: signature matches; `pair_count = 2^(n-2)` covers disjoint control=1 pairs inside `2^n`.
    unsafe { launch_counted(builder, cfg, "real_apply_cx", ctx.device(), 1) }
}

pub(crate) fn launch_apply_cz(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    q0: usize,
    q1: usize,
) -> Result<()> {
    let n = state.num_qubits();
    check_pair(n, q0, q1)?;
    let pair_count = 1u64 << (n - 2);
    let q0_i = q0 as i32;
    let q1_i = q1 as i32;
    let (stream, func) = stream_and_fn(ctx, "real_apply_cz")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&q0_i)
        .arg(&q1_i);
    // SAFETY: signature matches; `pair_count = 2^(n-2)` visits each `q0=q1=1` entry once inside `2^n`.
    unsafe { launch_counted(builder, cfg, "real_apply_cz", ctx.device(), 1) }
}

pub(crate) fn launch_apply_swap(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    q0: usize,
    q1: usize,
) -> Result<()> {
    let n = state.num_qubits();
    check_pair(n, q0, q1)?;
    let pair_count = 1u64 << (n - 2);
    let q0_i = q0 as i32;
    let q1_i = q1 as i32;
    let (stream, func) = stream_and_fn(ctx, "real_apply_swap")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&q0_i)
        .arg(&q1_i);
    // SAFETY: signature matches; `pair_count = 2^(n-2)` swaps disjoint `(01, 10)` pairs inside `2^n`.
    unsafe { launch_counted(builder, cfg, "real_apply_swap", ctx.device(), 1) }
}

pub(crate) fn launch_apply_fused_2q(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    q0: usize,
    q1: usize,
    m: &[[f64; 4]; 4],
) -> Result<()> {
    let n = state.num_qubits();
    check_pair(n, q0, q1)?;
    let pair_count = 1u64 << (n - 2);
    let q0_i = q0 as i32;
    let q1_i = q1 as i32;
    let mut flat = [0.0_f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            flat[4 * r + c] = m[r][c];
        }
    }
    let mat = RealFusedMatArg { v: flat };
    let (stream, func) = stream_and_fn(ctx, "real_apply_fused_2q")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&q0_i)
        .arg(&q1_i)
        .arg(&mat);
    // SAFETY: signature matches; `pair_count = 2^(n-2)` updates disjoint 4-tuples inside `2^n`.
    let res = unsafe { launch_counted(builder, cfg, "real_apply_fused_2q", ctx.device(), 1) };
    if res.is_ok() {
        ctx.device().count_dense_2q();
    }
    res
}

fn validate_mcu_qubits(
    n: usize,
    controls: &[usize],
    target: usize,
) -> Result<(QubitListArg, i32, u64, u64)> {
    check_qubit(n, target)?;
    let count = controls.len() + 1;
    if count > MAX_PARAM_QUBITS || count > n {
        return Err(PrismError::InvalidParameter {
            message: format!("mcu qubit count {count} exceeds register width {n}"),
        });
    }
    let mut list = QubitListArg {
        q: [0; MAX_PARAM_QUBITS],
    };
    let mut ctrl_mask = 0u64;
    for (idx, &c) in controls.iter().enumerate() {
        check_qubit(n, c)?;
        if c == target || (ctrl_mask & (1u64 << c)) != 0 {
            return Err(PrismError::InvalidQubit {
                index: c,
                register_size: n,
            });
        }
        ctrl_mask |= 1u64 << c;
        list.q[idx] = c as i32;
    }
    list.q[controls.len()] = target as i32;
    list.q[..count].sort_unstable();
    Ok((list, count as i32, ctrl_mask, 1u64 << target))
}

pub(crate) fn launch_apply_mcu(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    controls: &[usize],
    target: usize,
    m: [[f64; 2]; 2],
) -> Result<()> {
    let n = state.num_qubits();
    let (sorted, num_sorted, ctrl_mask, tgt_mask) = validate_mcu_qubits(n, controls, target)?;
    let iter_count = 1u64 << (n - num_sorted as usize);
    let (stream, func) = stream_and_fn(ctx, "real_apply_mcu")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(iter_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&iter_count)
        .arg(&sorted)
        .arg(&num_sorted)
        .arg(&ctrl_mask)
        .arg(&tgt_mask)
        .arg(&m[0][0])
        .arg(&m[0][1])
        .arg(&m[1][0])
        .arg(&m[1][1]);
    // SAFETY: signature matches; `sorted` holds `num_sorted <= n` distinct ascending qubits,
    // so `iter_count = 2^(n - num_sorted)` produces distinct `(i0, i1)` pairs within bounds.
    unsafe { launch_counted(builder, cfg, "real_apply_mcu", ctx.device(), 1) }
}

pub(crate) fn launch_apply_mcu_phase(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    controls: &[usize],
    target: usize,
    phase: f64,
) -> Result<()> {
    let n = state.num_qubits();
    let (sorted, num_sorted, ctrl_mask, tgt_mask) = validate_mcu_qubits(n, controls, target)?;
    let all_mask = ctrl_mask | tgt_mask;
    let iter_count = 1u64 << (n - num_sorted as usize);
    let (stream, func) = stream_and_fn(ctx, "real_apply_mcu_phase")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(iter_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&iter_count)
        .arg(&sorted)
        .arg(&num_sorted)
        .arg(&all_mask)
        .arg(&phase);
    // SAFETY: signature matches; `sorted` holds `num_sorted <= n` distinct ascending qubits,
    // so `iter_count = 2^(n - num_sorted)` visits distinct indices within bounds.
    unsafe { launch_counted(builder, cfg, "real_apply_mcu_phase", ctx.device(), 1) }
}

pub(crate) fn launch_apply_unitary_nq(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    targets: &[usize],
    mat: &[f64],
) -> Result<()> {
    let n = state.num_qubits();
    let k = targets.len();
    if k == 0 || k > 4 || k > n {
        return Err(PrismError::InvalidParameter {
            message: format!("real unitary k={k} unsupported for {n} qubits"),
        });
    }
    let mut seen = 0u64;
    let mut sorted = [0i32; 4];
    for (i, &q) in targets.iter().enumerate() {
        check_qubit(n, q)?;
        if (seen & (1u64 << q)) != 0 {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: n,
            });
        }
        seen |= 1u64 << q;
        sorted[i] = q as i32;
    }
    sorted[..k].sort_unstable();
    let sub_dim = 1usize << k;
    let expected = sub_dim * sub_dim;
    if mat.len() != expected {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "real unitary matrix length {} does not match {expected} for k={k}",
                mat.len()
            ),
        });
    }
    let mut offsets = [0u64; 16];
    for (s, slot) in offsets.iter_mut().enumerate().take(sub_dim) {
        let mut off = 0u64;
        for (bit, &q) in targets.iter().enumerate() {
            if ((s >> (k - 1 - bit)) & 1) != 0 {
                off |= 1u64 << q;
            }
        }
        *slot = off;
    }
    let meta = UnitaryMetaArg {
        offsets,
        sorted,
        k: k as i32,
        _pad: 0,
    };
    let iter_count = 1u64 << (n - k);
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "real_apply_unitary_nq")?;
    let mut scratch = ctx.launcher_scratch();
    let mat_buf = ensure_scratch(&mut scratch.f64_a, device, mat)?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(iter_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&iter_count)
        .arg(&meta)
        .arg(mat_buf.raw());
    // SAFETY: signature matches; `sorted[..k]` holds `k` distinct ascending qubits `< n`,
    // `iter_count = 2^(n-k)` covers disjoint `2^k` subspaces, and `mat_buf` holds `4^k` f64s.
    unsafe { launch_counted(builder, cfg, "real_apply_unitary_nq", device, 1) }
}

pub(crate) fn launch_apply_pauli_rot(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    xmask: u64,
    zmask: u64,
    cos_h: f64,
    coeff: f64,
) -> Result<()> {
    let n = state.num_qubits();
    if n == 0 || xmask == 0 || (n < 64 && (xmask >= (1u64 << n) || zmask >= (1u64 << n))) {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "real pauli rotation masks ({xmask:#x}, {zmask:#x}) out of range for {n} qubits"
            ),
        });
    }
    let pivot_bit = xmask.trailing_zeros() as i32;
    let pair_count = 1u64 << (n - 1);
    let (stream, func) = stream_and_fn(ctx, "real_apply_pauli_rot")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&pair_count)
        .arg(&xmask)
        .arg(&zmask)
        .arg(&pivot_bit)
        .arg(&cos_h)
        .arg(&coeff);
    // SAFETY: signature matches; `0 < xmask < 2^n` and `pivot_bit = ctz(xmask) < n`, so
    // `insert_zero_bit_u64(k, pivot_bit)` and `i0 ^ xmask` partition `0..2^n` into disjoint pairs.
    unsafe { launch_counted(builder, cfg, "real_apply_pauli_rot", ctx.device(), 1) }
}
