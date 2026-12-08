//! Real statevector measurement, probability, RDM, and deferred log launchers.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::{PrismError, ResourceKind, Result};
use crate::gpu::real_state::GpuRealState;
use crate::gpu::{GpuBuffer, GpuContext, driver_err};
use crate::limits::LimitSource;

use super::super::{
    check_qubit, ensure_capacity, grid_for, launch_counted, linear_cfg, require_i32, stream_and_fn,
};
use super::BLOCK_SIZE;

pub(crate) const MEASURE_LOG_MAX_BATCH: usize = 128;

fn alloc_prob_host_vec(dim: usize) -> Result<Vec<f64>> {
    let mut host = Vec::new();
    host.try_reserve_exact(dim).map_err(|_| {
        PrismError::ResourceLimit(Box::new(crate::error::ResourceLimit {
            backend: "real_statevector".to_string(),
            operation: "probabilities".to_string(),
            resource: ResourceKind::Amplitudes,
            required: dim as u128,
            limit: 0,
            env_var: None,
            knob: None,
            limit_source: LimitSource::Detected,
        }))
    })?;
    host.resize(dim, 0.0);
    Ok(host)
}

/// Basis-state probabilities with `pending_norm^2` applied. With `parallel`, a
/// readback of `STAGED_READBACK_MIN_BYTES` or more squares chunk by chunk into pinned
/// staging memory without allocating a full device probability scratch buffer.
pub(crate) fn launch_compute_probabilities(
    ctx: &GpuContext,
    state: &GpuRealState,
) -> Result<Vec<f64>> {
    #[cfg(feature = "parallel")]
    if (size_of::<f64>() << state.num_qubits()) >= crate::gpu::memory::STAGED_READBACK_MIN_BYTES {
        return probabilities_through_staging(ctx, state);
    }
    probabilities_through_scratch(ctx, state)
}

#[cfg(feature = "parallel")]
fn probabilities_through_staging(ctx: &GpuContext, state: &GpuRealState) -> Result<Vec<f64>> {
    let dim = 1usize << state.num_qubits();
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "real_compute_probabilities")?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    let state_buf = state.buffer().raw();
    let mut host = alloc_prob_host_vec(dim)?;
    // SAFETY: `host` holds `dim` initialized f64s, plain data for which every byte pattern
    // is valid, and the exclusive borrow covers the byte view for its lifetime.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), dim * size_of::<f64>())
    };
    device.with_staging(|staging| {
        staging.stage(dst, |range, slot| {
            let start = (range.start / size_of::<f64>()) as u64;
            let count = (range.len() / size_of::<f64>()) as u64;
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(state_buf)
                .arg(&start)
                .arg(&count)
                .arg(&norm_sq)
                .arg(&slot.device);
            let cfg = linear_cfg(BLOCK_SIZE, grid_for(count, BLOCK_SIZE));
            // SAFETY: signature matches; grid covers `count` threads, each reading
            // `state[start + i]` (`< dim`) and writing f64 `i` into the mapped slot.
            unsafe {
                launch_counted(
                    builder,
                    cfg,
                    "real_compute_probabilities",
                    device,
                    u64::from(start == 0),
                )
            }
        })
    })?;
    device.count_drain();
    Ok(host)
}

fn probabilities_through_scratch(ctx: &GpuContext, state: &GpuRealState) -> Result<Vec<f64>> {
    let dim = 1u64 << state.num_qubits();
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "real_compute_probabilities")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim, BLOCK_SIZE));

    let mut scratch_slot = state.probs_scratch();
    if scratch_slot.as_ref().is_none_or(|b| b.len() < dim as usize) {
        *scratch_slot = Some(GpuBuffer::<f64>::alloc_zeros(device, dim as usize)?);
    }
    let scratch = scratch_slot.as_mut().unwrap();

    let norm_sq = state.pending_norm() * state.pending_norm();
    let start = 0u64;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer().raw())
        .arg(&start)
        .arg(&dim)
        .arg(&norm_sq)
        .arg(scratch.raw_mut());
    // SAFETY: signature matches; grid covers `dim`; `scratch` holds at least `dim` f64s.
    unsafe { launch_counted(builder, cfg, "real_compute_probabilities", device, 1) }?;
    let mut host = alloc_prob_host_vec(dim as usize)?;
    scratch.copy_to_host(device, &mut host)?;
    Ok(host)
}

pub(crate) fn measure_prob_one(
    ctx: &GpuContext,
    state: &GpuRealState,
    qubit: usize,
) -> Result<f64> {
    let n = state.num_qubits();
    check_qubit(n, qubit)?;
    let dim = 1u64 << n;
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = dim.div_ceil(elems_per_block).max(1) as u32;

    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("real_measure_prob_one")?;
    let stage2 = device.function("measure_prob_one_finalize")?;
    let shared_bytes = BLOCK_SIZE * size_of::<f64>() as u32;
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
    let partials = ensure_capacity(&mut scratch.measure_partials, device, num_blocks as usize)?;
    let qubit_i = qubit as i32;
    {
        let mut builder = stream.launch_builder(&stage1);
        builder
            .arg(state.buffer().raw())
            .arg(&dim)
            .arg(&qubit_i)
            .arg(partials.raw_mut());
        // SAFETY: signature matches; `num_blocks * 2 * BLOCK_SIZE` covers `dim`.
        unsafe { launch_counted(builder, stage1_cfg, "real_measure_prob_one", device, 1) }?;
    }

    let result = ensure_capacity(&mut scratch.measure_result, device, 1)?;
    {
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&num_blocks)
            .arg(result.raw_mut());
        // SAFETY: signature matches; one block reduces `num_blocks` partials into `result[0]`.
        unsafe { launch_counted(builder, stage2_cfg, "measure_prob_one_finalize", device, 0) }?;
    }

    let mut host_result = [0.0_f64];
    scratch
        .measure_result
        .as_ref()
        .unwrap()
        .copy_to_host(device, &mut host_result)?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    Ok((host_result[0] * norm_sq).clamp(0.0, 1.0))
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
    let n = state.num_qubits();
    check_qubit(n, qubit)?;
    let dim = 1u64 << n;
    let (stream, func) = stream_and_fn(ctx, "real_measure_collapse")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim, BLOCK_SIZE));
    let qubit_i = qubit as i32;
    let outcome_i = i32::from(outcome);
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&dim)
        .arg(&qubit_i)
        .arg(&outcome_i);
    // SAFETY: signature matches; grid covers `dim` amplitudes.
    unsafe { launch_counted(builder, cfg, "real_measure_collapse", ctx.device(), 1) }
}

pub(crate) fn begin_measure_log(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    capacity: usize,
) -> Result<()> {
    debug_assert!(
        !state.norm_in_log(),
        "measure log begun with outcomes unread"
    );
    let capped = capacity.min(MEASURE_LOG_MAX_BATCH);
    let slot = state.measure_log_slot();
    if slot.as_ref().is_none_or(|log| log.len() < capped + 1) {
        *slot = Some(GpuBuffer::<f64>::alloc_zeros(ctx.device(), capped + 1)?);
    }
    Ok(())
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
    check_qubit(n, qubit)?;
    let dim = 1u64 << n;
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = dim.div_ceil(elems_per_block).max(1) as u32;
    let device = ctx.device();
    let stream = device.stream()?;
    let shared_bytes = BLOCK_SIZE * size_of::<f64>() as u32;
    let qubit_i = qubit as i32;
    let slot_i = require_i32("measure_decide", "slot", slot)?;

    let uploaded_norm = !state.norm_in_log();
    if uploaded_norm {
        let pending = state.pending_norm();
        let log = state
            .measure_log_slot()
            .as_mut()
            .expect("measure_logged called before begin_measure_log");
        debug_assert!(slot < log.len() - 1, "measure log slot {slot} out of range");
        stream
            .memcpy_htod(&[pending], &mut log.raw_mut().slice_mut(0..1))
            .map_err(|e| driver_err("upload measure log norm", e))?;
        device.count_upload();
    }

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partials = ensure_capacity(&mut scratch.measure_partials, device, num_blocks as usize)?;
    {
        let func = device.function("real_measure_prob_one")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer().raw())
            .arg(&dim)
            .arg(&qubit_i)
            .arg(partials.raw_mut());
        let cfg = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: shared_bytes,
        };
        // SAFETY: signature matches; `num_blocks * 2 * BLOCK_SIZE` covers `dim`.
        unsafe { launch_counted(builder, cfg, "real_measure_prob_one", device, 1) }?;
    }
    {
        let log = state
            .measure_log_slot()
            .as_mut()
            .expect("measure_logged called before begin_measure_log");
        let func = device.function("measure_decide")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&num_blocks)
            .arg(log.raw_mut())
            .arg(&slot_i)
            .arg(&u)
            .arg(&crate::platform::NORM_CLAMP_MIN);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: shared_bytes,
        };
        // SAFETY: signature matches; reduces `num_blocks` partials and writes `log[0]` and `log[1 + slot]`.
        unsafe { launch_counted(builder, cfg, "measure_decide", device, 0) }?;
    }
    if uploaded_norm {
        state.set_norm_in_log(true);
    }
    let (name, count) = if reset {
        ("real_reset_fold_logged", dim / 2)
    } else {
        ("real_measure_collapse_logged", dim)
    };
    launch_logged_collapse(ctx, state, name, count, qubit_i, slot_i)?;
    {
        let func = device.function("real_reset_log_norm")?;
        let log = state
            .measure_log_slot()
            .as_mut()
            .expect("measure_logged called before begin_measure_log");
        let mut builder = stream.launch_builder(&func);
        builder.arg(log.raw_mut());
        // SAFETY: signature matches; one thread reads and optionally resets `log[0]`.
        unsafe { launch_counted(builder, linear_cfg(1, 1), "real_reset_log_norm", device, 0) }?;
    }
    Ok(())
}

fn launch_logged_collapse(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    name: &'static str,
    count: u64,
    qubit_i: i32,
    slot_i: i32,
) -> Result<()> {
    let device = ctx.device();
    let stream = device.stream()?;
    let func = device.function(name)?;
    let (buf, log) = state.buffer_and_log_mut();
    let log = log.expect("measure_logged called before begin_measure_log");
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(buf.raw_mut())
        .arg(&count)
        .arg(&qubit_i)
        .arg(log.raw())
        .arg(&slot_i);
    // SAFETY: signature matches; grid covers `count` elements (or pairs) inside `buf`.
    unsafe {
        launch_counted(
            builder,
            linear_cfg(BLOCK_SIZE, grid_for(count, BLOCK_SIZE)),
            name,
            device,
            1,
        )
    }
}

pub(crate) fn read_measure_log(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    slots: usize,
) -> Result<Vec<bool>> {
    let device = ctx.device();
    let log = state
        .measure_log()
        .expect("read_measure_log called before begin_measure_log");
    let mut host = vec![0.0_f64; slots + 1];
    device
        .stream()?
        .memcpy_dtoh(&log.raw().slice(0..slots + 1), &mut host)
        .map_err(|e| driver_err("measure log dtoh", e))?;
    device.count_drain();
    state.set_pending_norm(host[0]);
    state.set_norm_in_log(false);
    Ok(host[1..].iter().map(|&v| v != 0.0).collect())
}

/// Outcome of device sorted CDF sampling on a real statevector.
pub(crate) enum RealSampleOutcome {
    Samples(Vec<u32>),
    NonFiniteOrZero,
    HostFallback,
}

/// Draw basis state indices for ascending uniforms `sorted` on the device real statevector.
pub(crate) fn sample_sorted_real(
    ctx: &GpuContext,
    state: &GpuRealState,
    sorted: &[f64],
) -> Result<RealSampleOutcome> {
    use super::super::dense::{SAMPLE_BLOCK_LOG, SAMPLE_THREADS, plan_walk};
    use super::super::{ensure_exact, ensure_scratch};

    let n = state.num_qubits();
    if n > 32 || sorted.len() > (u32::MAX - SAMPLE_THREADS) as usize {
        return Ok(RealSampleOutcome::HostFallback);
    }
    if sorted.is_empty() {
        return Ok(RealSampleOutcome::Samples(Vec::new()));
    }
    let dim: u64 = 1u64 << n;
    let num_blocks = dim.div_ceil(1u64 << SAMPLE_BLOCK_LOG) as usize;
    let device = ctx.device();
    let stream = device.stream()?;
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;

    let sums_buf = ensure_exact(&mut scratch.sample_sums, device, num_blocks)?;
    {
        let func = device.function("real_sample_block_sums")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer().raw())
            .arg(&dim)
            .arg(sums_buf.raw_mut());
        let cfg = LaunchConfig {
            grid_dim: (num_blocks as u32, 1, 1),
            block_dim: (SAMPLE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: signature matches; one CTA per block of 2^SAMPLE_BLOCK_LOG amplitudes,
        // indices at or past `dim` read as zero weight, and `sums_buf` holds `num_blocks`
        // values.
        unsafe { launch_counted(builder, cfg, "real_sample_block_sums", device, 1) }?;
    }
    let mut sums = vec![0.0_f64; num_blocks];
    sums_buf.copy_to_host(device, &mut sums)?;
    let Some(plan) = plan_walk(&sums, sorted) else {
        return Ok(RealSampleOutcome::NonFiniteOrZero);
    };

    let jobs = ensure_scratch(&mut scratch.sample_jobs, device, &plan.jobs)?;
    let offsets = ensure_scratch(&mut scratch.sample_offsets, device, &plan.offsets)?;
    let out = ensure_exact(&mut scratch.sample_out, device, sorted.len())?;
    {
        let func = device.function("real_sample_walk")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer().raw())
            .arg(&dim)
            .arg(jobs.raw())
            .arg(offsets.raw())
            .arg(out.raw_mut());
        let cfg = LaunchConfig {
            grid_dim: ((plan.jobs.len() / 3) as u32, 1, 1),
            block_dim: (SAMPLE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: signature matches; one CTA per `(block, lo, hi)` triple in `jobs`,
        // every block below `num_blocks`, every `hi` at most `sorted.len()`.
        unsafe { launch_counted(builder, cfg, "real_sample_walk", device, 1) }?;
    }
    let mut indices = vec![0_u32; sorted.len()];
    out.copy_to_host(device, &mut indices)?;
    Ok(RealSampleOutcome::Samples(indices))
}
