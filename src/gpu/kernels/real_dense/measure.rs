//! Real statevector measurement, probability, RDM, and deferred log launchers.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::real_state::GpuRealState;

pub(crate) use super::super::common::SampleWalkOutcome as RealSampleOutcome;
use super::super::common::{
    begin_measure_log_slot, launch_compute_probabilities_common, launch_measure_logged_core,
    measure_collapse_common, measure_prob_one_common, read_measure_log_slot, sample_sorted_common,
};
use super::super::{check_qubit, ensure_capacity, launch_counted, linear_cfg};
use super::BLOCK_SIZE;

pub(crate) const MEASURE_LOG_MAX_BATCH: usize = 128;

/// Basis-state probabilities with `pending_norm^2` applied. With `parallel`, a
/// readback of `STAGED_READBACK_MIN_BYTES` or more squares chunk by chunk into pinned
/// staging memory without allocating a full device probability scratch buffer.
pub(crate) fn launch_compute_probabilities(
    ctx: &GpuContext,
    state: &GpuRealState,
) -> Result<Vec<f64>> {
    let mut scratch = state.probs_scratch();
    launch_compute_probabilities_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        &mut scratch,
        "real_compute_probabilities",
        "real_statevector",
    )
}

pub(crate) fn measure_prob_one(
    ctx: &GpuContext,
    state: &GpuRealState,
    qubit: usize,
) -> Result<f64> {
    measure_prob_one_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        qubit,
        "real_measure_prob_one",
    )
}

pub(crate) fn reduced_density_matrix_1q(
    ctx: &GpuContext,
    state: &GpuRealState,
    qubit: usize,
) -> Result<[[Complex64; 2]; 2]> {
    let n = state.num_qubits();
    check_qubit(n, qubit)?;
    let pairs = 1u64 << (n - 1);
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = pairs.div_ceil(elems_per_block).max(1) as u32;

    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("real_rdm_qubit")?;
    let stage2 = device.function("real_rdm_qubit_finalize")?;
    let shared_bytes = 3 * BLOCK_SIZE * size_of::<f64>() as u32;
    let stage1_cfg = LaunchConfig {
        grid_dim: (num_blocks, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: shared_bytes,
    };
    let stage2_cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: shared_bytes,
    };

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partials = ensure_capacity(
        &mut scratch.measure_partials,
        device,
        3 * num_blocks as usize,
    )?;
    let qubit_i = qubit as i32;
    {
        let mut builder = stream.launch_builder(&stage1);
        builder
            .arg(state.buffer().raw())
            .arg(&pairs)
            .arg(&qubit_i)
            .arg(partials.raw_mut());
        // SAFETY: signature matches; `num_blocks * 2 * BLOCK_SIZE` covers `pairs` and
        // `partials` holds `3 * num_blocks` f64s.
        unsafe { launch_counted(builder, stage1_cfg, "real_rdm_qubit", device, 1) }?;
    }

    let result = ensure_capacity(&mut scratch.rdm_result, device, 4)?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    {
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&num_blocks)
            .arg(&norm_sq)
            .arg(result.raw_mut());
        // SAFETY: signature matches; reduces `3 * num_blocks` partials into four f64 slots.
        unsafe { launch_counted(builder, stage2_cfg, "real_rdm_qubit_finalize", device, 0) }?;
    }

    let mut host = [0.0_f64; 4];
    scratch
        .rdm_result
        .as_ref()
        .unwrap()
        .copy_to_host(device, &mut host)?;
    let p0 = host[0];
    let p1 = host[1];
    let r = host[2];
    Ok([
        [Complex64::new(p0, 0.0), Complex64::new(r, 0.0)],
        [Complex64::new(r, 0.0), Complex64::new(p1, 0.0)],
    ])
}

pub(crate) fn measure_collapse(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    qubit: usize,
    outcome: bool,
) -> Result<()> {
    measure_collapse_common(
        ctx,
        state.num_qubits(),
        state.buffer_mut().raw_mut(),
        qubit,
        outcome,
        "real_measure_collapse",
    )
}

pub(crate) fn begin_measure_log(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    capacity: usize,
) -> Result<()> {
    let norm_in_log = state.norm_in_log();
    begin_measure_log_slot(
        ctx,
        norm_in_log,
        state.measure_log_slot(),
        capacity.min(MEASURE_LOG_MAX_BATCH),
    )
}

pub(crate) fn measure_logged(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    qubit: usize,
    slot: usize,
    u: f64,
    reset: bool,
) -> Result<()> {
    let n = state.num_qubits();
    let norm_in_log = state.norm_in_log();
    let pending_norm = if norm_in_log {
        0.0
    } else {
        state.pending_norm()
    };
    let (buf, log) = state.buffer_and_log_mut();
    let log = log.expect("measure_logged called before begin_measure_log");
    launch_measure_logged_core(
        ctx,
        n,
        pending_norm,
        norm_in_log,
        buf.raw_mut(),
        log,
        qubit,
        slot,
        u,
        reset,
        "real_measure_prob_one",
        "real_measure_collapse_logged",
        "real_reset_fold_logged",
    )?;
    if !norm_in_log {
        state.set_norm_in_log(true);
    }
    let device = ctx.device();
    let stream = device.stream()?;
    let func = device.function("real_reset_log_norm")?;
    let log = state
        .measure_log_slot()
        .as_mut()
        .expect("measure_logged called before begin_measure_log");
    let mut builder = stream.launch_builder(&func);
    builder.arg(log.raw_mut());
    // SAFETY: signature matches; one thread reads and optionally resets `log[0]`.
    unsafe { launch_counted(builder, linear_cfg(1, 1), "real_reset_log_norm", device, 0) }
}

pub(crate) fn read_measure_log(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    slots: usize,
) -> Result<Vec<bool>> {
    let log = state
        .measure_log()
        .expect("read_measure_log called before begin_measure_log");
    let (norm, outcomes) = read_measure_log_slot(ctx, log, slots)?;
    state.set_pending_norm(norm);
    state.set_norm_in_log(false);
    Ok(outcomes)
}

/// Draw basis state indices for ascending uniforms `sorted` on the device real statevector.
pub(crate) fn sample_sorted_real(
    ctx: &GpuContext,
    state: &GpuRealState,
    sorted: &[f64],
) -> Result<RealSampleOutcome> {
    sample_sorted_common(
        ctx,
        state.num_qubits(),
        state.buffer().raw(),
        sorted,
        "real_sample_block_sums",
        "real_sample_walk",
    )
}
