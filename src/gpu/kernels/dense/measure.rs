//! Measurement launchers: probabilities, reductions, collapse, and the device measure log.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::Result;
use crate::gpu::memory::GpuBuffer;
use crate::gpu::{GpuContext, GpuState};

#[cfg(test)]
use super::super::common::probabilities_through_scratch_common;
use super::super::common::{
    begin_measure_log_slot, launch_compute_probabilities_common, launch_measure_logged_core,
    measure_collapse_common, measure_prob_one_common, read_measure_log_slot,
    reduced_density_matrix_1q_common,
};
use super::super::{check_pair, ensure_capacity, launch_counted, linear_cfg};
use super::BLOCK_SIZE;

/// Per-basis-state probabilities with `pending_norm^2` applied. With `parallel`, a readback
/// of `STAGED_READBACK_MIN_BYTES` or more squares one chunk at a time straight into the
/// pinned staging slots; anything smaller squares into the state's `probs_scratch`.
pub(crate) fn launch_compute_probabilities(ctx: &GpuContext, state: &GpuState) -> Result<Vec<f64>> {
    let mut scratch = state.probs_scratch();
    launch_compute_probabilities_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        &mut scratch,
        "compute_probabilities",
        "statevector",
    )
}

#[cfg(test)]
pub(crate) fn probabilities_through_scratch(
    ctx: &GpuContext,
    state: &GpuState,
) -> Result<Vec<f64>> {
    let mut scratch = state.probs_scratch();
    probabilities_through_scratch_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        &mut scratch,
        "compute_probabilities",
        "statevector",
    )
}

/// Two-stage device reduction (per-block partials, then a single-block
/// finalize); one f64 crosses PCIe.
pub(crate) fn measure_prob_one(ctx: &GpuContext, state: &GpuState, qubit: usize) -> Result<f64> {
    measure_prob_one_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        qubit,
        "measure_prob_one",
    )
}

/// One-qubit reduced density matrix from the device state, `pending_norm²`
/// applied. Two reduction launches and a 32-byte readback replace the
/// full-state export the host fallback would need.
pub(crate) fn reduced_density_matrix_1q(
    ctx: &GpuContext,
    state: &GpuState,
    qubit: usize,
) -> Result<[[Complex64; 2]; 2]> {
    let host = reduced_density_matrix_1q_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        qubit,
        4,
        "rdm_qubit",
        "rdm_qubit_finalize",
        false,
    )?;
    let r = Complex64::new(host[2], host[3]);
    Ok([
        [Complex64::new(host[0], 0.0), r.conj()],
        [r, Complex64::new(host[1], 0.0)],
    ])
}

/// Two-qubit reduced density matrix over `(q0, q1)` in basis `t = 2*bit(q0) + bit(q1)`
/// with `pending_norm²` applied. Two reduction launches and a 128-byte readback replace
/// a full-state export.
pub(crate) fn reduced_density_matrix_2q(
    ctx: &GpuContext,
    state: &GpuState,
    q0: usize,
    q1: usize,
) -> Result<[[Complex64; 4]; 4]> {
    const MAX_RDM2Q_BLOCKS: u64 = 4096;
    let n = state.num_qubits();
    check_pair(n, q0, q1)?;
    let groups: u64 = 1u64 << (n - 2);
    let num_blocks = groups
        .div_ceil(2 * BLOCK_SIZE as u64)
        .clamp(1, MAX_RDM2Q_BLOCKS) as u32;

    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("rdm_2q")?;
    let stage2 = device.function("rdm_2q_finalize")?;
    let stage1_cfg = linear_cfg(BLOCK_SIZE, num_blocks);
    let stage2_cfg = linear_cfg(BLOCK_SIZE, 1);

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partials = ensure_capacity(
        &mut scratch.measure_partials,
        device,
        16 * num_blocks as usize,
    )?;

    let q0_i = q0 as i32;
    let q1_i = q1 as i32;
    {
        let mut builder = stream.launch_builder(&stage1);
        let state_buf = state.buffer().raw();
        builder
            .arg(state_buf)
            .arg(&groups)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(partials.raw_mut());
        // SAFETY: signature matches `rdm_2q`; `q0` and `q1` are distinct and below `n`,
        // threads grid-stride across `groups`, and `out_partials` holds `16 * num_blocks` f64s.
        unsafe { launch_counted(builder, stage1_cfg, "rdm_2q", device, 1) }?;
    }

    let result = ensure_capacity(&mut scratch.rdm2q_result, device, 16)?;
    let count_u32 = num_blocks;
    {
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&count_u32)
            .arg(result.raw_mut());
        // SAFETY: signature matches `rdm_2q_finalize`; one block strides across `count_u32`
        // sixteen-column partial blocks into a 16-element output. Both buffers are held by
        // the scratch guard.
        unsafe { launch_counted(builder, stage2_cfg, "rdm_2q_finalize", device, 0) }?;
    }

    let mut host = [0.0_f64; 16];
    scratch
        .rdm2q_result
        .as_ref()
        .unwrap()
        .copy_to_host(device, &mut host[..])?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    let mut rho = [[Complex64::new(0.0, 0.0); 4]; 4];
    for t in 0..4 {
        rho[t][t] = Complex64::new(host[t] * norm_sq, 0.0);
    }
    const PAIRS: [(usize, usize, usize); 6] = [
        (1, 0, 4),
        (2, 0, 6),
        (2, 1, 8),
        (3, 0, 10),
        (3, 1, 12),
        (3, 2, 14),
    ];
    for (r, c, off) in PAIRS {
        let entry = Complex64::new(host[off], host[off + 1]) * norm_sq;
        rho[r][c] = entry;
        rho[c][r] = entry.conj();
    }
    Ok(rho)
}

/// Subsystem qubit metadata passed by value to `rdm_nq_tile`; mirrors `struct RdmSubMeta`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RdmSubMetaArg {
    sub: [u8; 32],
    sorted: [u8; 32],
    k: i32,
}

// SAFETY: plain `repr(C)` arrays and an i32 matching `struct RdmSubMeta` in `dense.cu`.
unsafe impl cudarc::driver::DeviceRepr for RdmSubMetaArg {}

/// Reduced density matrix over `subsystem` (`k >= 3` qubits, `subsystem[0]` is LSB)
/// computed on device, with `pending_norm²` applied.
pub(crate) fn reduced_density_matrix_nq(
    ctx: &GpuContext,
    state: &GpuState,
    subsystem: &[usize],
) -> Result<Vec<Complex64>> {
    const MAX_RDM_NQ_SPLITS: u32 = 512;
    const TARGET_RDM_NQ_BLOCKS: u32 = 1024;
    const MAX_PARTIALS_F64: usize = 1 << 21; // 16 MiB
    const MAX_SCRATCH_OUT_F64: usize = 1 << 18; // 2 MiB

    let n = state.num_qubits();
    let k = subsystem.len();
    debug_assert!(k >= 3 && k <= n && k <= 32);

    let mut meta = RdmSubMetaArg {
        sub: [0u8; 32],
        sorted: [0u8; 32],
        k: k as i32,
    };
    let mut sorted_vec: [u8; 32] = [0u8; 32];
    for (i, &q) in subsystem.iter().enumerate() {
        meta.sub[i] = q as u8;
        sorted_vec[i] = q as u8;
    }
    sorted_vec[..k].sort_unstable();
    meta.sorted[..k].copy_from_slice(&sorted_vec[..k]);

    let dim = 1usize << k;
    let out_f64 = 2 * dim * dim;
    let groups: u64 = 1u64 << (n - k);
    let tiles_per_side: u32 = 1u32 << (k - 3);
    let num_tiles: u32 = tiles_per_side * (tiles_per_side + 1) / 2;
    let max_splits_work = groups.div_ceil(32).min(u64::from(MAX_RDM_NQ_SPLITS)) as u32;
    let max_splits_mem = (MAX_PARTIALS_F64 / (num_tiles as usize * 128)).max(1) as u32;
    let num_splits: u32 = if num_tiles >= MAX_RDM_NQ_SPLITS {
        1
    } else {
        (TARGET_RDM_NQ_BLOCKS / num_tiles).clamp(1, max_splits_work.min(max_splits_mem))
    };

    let device = ctx.device();
    let stream = device.stream()?;
    let tile_fn = device.function("rdm_nq_tile")?;
    let tile_cfg = LaunchConfig {
        grid_dim: (num_tiles, num_splits, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let mut temp_out: Option<GpuBuffer<f64>>;
    let out_buf: &mut GpuBuffer<f64> = if out_f64 <= MAX_SCRATCH_OUT_F64 {
        ensure_capacity(&mut scratch.f64_a, device, out_f64)?
    } else {
        temp_out = Some(GpuBuffer::alloc_zeros(device, out_f64)?);
        temp_out.as_mut().unwrap()
    };

    if num_splits == 1 {
        let mut builder = stream.launch_builder(&tile_fn);
        builder
            .arg(state.buffer().raw())
            .arg(&groups)
            .arg(&meta)
            .arg(&tiles_per_side)
            .arg(&num_tiles)
            .arg(&num_splits)
            .arg(out_buf.raw_mut());
        // SAFETY: signature matches `rdm_nq_tile`; `meta.sub[..k]` and `meta.sorted[..k]`
        // hold distinct qubits below `n`, `groups == 2^(n-k)`, and `out_buf` holds `dim*dim`
        // `double2` entries.
        unsafe { launch_counted(builder, tile_cfg, "rdm_nq_tile", device, 1) }?;
    } else {
        let partials_f64 = num_splits as usize * num_tiles as usize * 128;
        let partials = ensure_capacity(&mut scratch.measure_partials, device, partials_f64)?;
        {
            let mut builder = stream.launch_builder(&tile_fn);
            builder
                .arg(state.buffer().raw())
                .arg(&groups)
                .arg(&meta)
                .arg(&tiles_per_side)
                .arg(&num_tiles)
                .arg(&num_splits)
                .arg(partials.raw_mut());
            // SAFETY: signature matches `rdm_nq_tile`; `partials` holds `num_splits * num_tiles * 64`
            // `double2` entries.
            unsafe { launch_counted(builder, tile_cfg, "rdm_nq_tile", device, 1) }?;
        }
        let fin_fn = device.function("rdm_nq_finalize")?;
        let fin_cfg = linear_cfg(64, num_tiles);
        let mut builder = stream.launch_builder(&fin_fn);
        builder
            .arg(partials.raw())
            .arg(&tiles_per_side)
            .arg(&num_tiles)
            .arg(&num_splits)
            .arg(out_buf.raw_mut());
        // SAFETY: signature matches `rdm_nq_finalize`; both buffers are live and sized for
        // `num_splits * num_tiles * 64` partials and `dim * dim` output `double2`s.
        unsafe { launch_counted(builder, fin_cfg, "rdm_nq_finalize", device, 0) }?;
    }

    let mut host = vec![0.0_f64; out_f64];
    out_buf.copy_prefix_to_host(device, &mut host)?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    let rho = host
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| Complex64::new(c[0] * norm_sq, c[1] * norm_sq))
        .collect();
    Ok(rho)
}

/// Zeroes the losing branch only; renormalization is deferred to the caller
/// via `pending_norm`.
pub(crate) fn measure_collapse(
    ctx: &GpuContext,
    state: &mut GpuState,
    qubit: usize,
    outcome: bool,
) -> Result<()> {
    measure_collapse_common(
        ctx,
        state.num_qubits(),
        state.buffer_mut().raw_mut(),
        qubit,
        outcome,
        "measure_collapse",
    )
}

/// Start a run of measurements decided on the device: size the log for `capacity`
/// outcomes between readbacks. The first [`measure_logged`] after each readback uploads
/// the pending norm.
pub(crate) fn begin_measure_log(
    ctx: &GpuContext,
    state: &mut GpuState,
    capacity: usize,
) -> Result<()> {
    state.fold_pending_norm_if_large()?;
    begin_measure_log_slot(ctx, state.norm_in_log, &mut state.measure_log, capacity)
}

/// Measure `qubit` with the outcome decided on the device into log slot `slot`, from the
/// uniform draw `u`, and collapse; `reset` also folds the kept half onto |0>. Requires
/// [`begin_measure_log`] with a capacity above `slot`.
pub(crate) fn measure_logged(
    ctx: &GpuContext,
    state: &mut GpuState,
    qubit: usize,
    slot: usize,
    u: f64,
    reset: bool,
) -> Result<()> {
    let n = state.num_qubits();
    let pending_norm = state.pending_norm;
    let norm_in_log = state.norm_in_log;
    let log = state
        .measure_log
        .as_mut()
        .expect("measure_logged called before begin_measure_log");
    launch_measure_logged_core(
        ctx,
        n,
        pending_norm,
        norm_in_log,
        state.buffer.raw_mut(),
        log,
        qubit,
        slot,
        u,
        reset,
        "measure_prob_one",
        "measure_collapse_logged",
        "reset_fold_logged",
    )?;
    if !norm_in_log {
        state.norm_in_log = true;
    }
    Ok(())
}

/// Read back the first `slots` outcomes of the measure log as booleans and take its norm
/// as the pending norm: the one readback for a run of device measurements.
pub(crate) fn read_measure_log(
    ctx: &GpuContext,
    state: &mut GpuState,
    slots: usize,
) -> Result<Vec<bool>> {
    let log = state
        .measure_log
        .as_ref()
        .expect("read_measure_log called before begin_measure_log");
    let (norm, outcomes) = read_measure_log_slot(ctx, log, slots)?;
    state.pending_norm = norm;
    state.norm_in_log = false;
    Ok(outcomes)
}
