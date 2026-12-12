//! Shared GPU launcher helpers and parameter structs for complex (`dense`) and
//! real (`real_dense`) statevector kernels.

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use crate::error::{PrismError, ResourceKind, Result};
use crate::gpu::{GpuBuffer, GpuContext, driver_err};
use crate::limits::LimitSource;

use super::dense::{
    MAX_PARAM_QUBITS, PAULI_GROUP_MASKS, SAMPLE_BLOCK_LOG, SAMPLE_THREADS, plan_walk,
};
use super::{
    LauncherScratch, check_pair, check_qubit, ensure_capacity, ensure_exact, ensure_scratch,
    grid_for, grid_y_tiles, launch_counted, linear_cfg, require_i32, require_u32, stream_and_fn,
};

pub(super) const BLOCK_SIZE: u32 = 256;

/// Sorted MCU qubit list; mirrors `struct QubitList` in `dense.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct QubitListArg {
    pub(super) q: [i32; MAX_PARAM_QUBITS],
}

// SAFETY: plain `repr(C)` array of i32 with the layout the kernel declares.
unsafe impl cudarc::driver::DeviceRepr for QubitListArg {}

/// Dense k-qubit unitary index metadata; mirrors `struct UnitaryMeta` in `dense.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct UnitaryMetaArg {
    pub(super) offsets: [u64; 16],
    pub(super) sorted: [i32; 4],
    pub(super) k: i32,
    pub(super) _pad: i32,
}

// SAFETY: plain `repr(C)` arrays of u64 and i32 matching `struct UnitaryMeta`.
unsafe impl cudarc::driver::DeviceRepr for UnitaryMetaArg {}

/// Validate MCU control and target qubits and build the sorted parameter list plus
/// control/target bit masks. Rejects out-of-range qubits, duplicates, control == target,
/// and counts exceeding `n` or [`MAX_PARAM_QUBITS`].
pub(super) fn validate_mcu_qubits(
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

/// Validate `1..=4` distinct unitary targets within `n` qubits and a `4^k`-entry matrix,
/// returning [`UnitaryMetaArg`] for `apply_unitary_nq`, `real_apply_unitary_nq`, and
/// `spectral_apply_unitary_nq`.
pub(super) fn build_unitary_meta(
    n: usize,
    targets: &[usize],
    mat_len: usize,
) -> Result<UnitaryMetaArg> {
    let k = targets.len();
    if k == 0 || k > 4 {
        return Err(PrismError::BackendUnsupported {
            backend: "gpu".to_string(),
            operation: format!("dense {k}-qubit unitary outside the 1..=4 qubit kernel range"),
        });
    }
    if k > n {
        return Err(PrismError::InvalidParameter {
            message: format!("dense {k}-qubit unitary exceeds register width {n}"),
        });
    }
    let mut seen = 0u64;
    let mut sorted = [0i32; 4];
    for (i, &q) in targets.iter().enumerate() {
        check_qubit(n, q)?;
        if (seen & (1u64 << q)) != 0 {
            return Err(PrismError::InvalidParameter {
                message: format!("duplicate target qubit {q} in dense unitary"),
            });
        }
        seen |= 1u64 << q;
        sorted[i] = q as i32;
    }
    sorted[..k].sort_unstable();
    let sub_dim = 1usize << k;
    let expected = sub_dim * sub_dim;
    if mat_len != expected {
        return Err(PrismError::InvalidParameter {
            message: format!("dense {k}-qubit unitary expects {expected} entries, got {mat_len}"),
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
    Ok(UnitaryMetaArg {
        offsets,
        sorted,
        k: k as i32,
        _pad: 0,
    })
}

/// Launch a 1-thread initial-state kernel (`set_initial_state`, `real_set_initial_state`,
/// or `spectral_set_initial_state`) on a zeroed buffer.
pub(super) fn launch_set_initial_state_common(
    ctx: &GpuContext,
    state_buf: &mut CudaSlice<f64>,
    kernel_name: &'static str,
) -> Result<()> {
    let (stream, func) = stream_and_fn(ctx, kernel_name)?;
    let cfg = linear_cfg(1, 1);
    let mut builder = stream.launch_builder(&func);
    builder.arg(state_buf);
    // SAFETY: signature matches `(ptr*)`; single thread writes element 0 inside allocated buffer.
    unsafe { launch_counted(builder, cfg, kernel_name, ctx.device(), 0) }
}

/// Launch a 2-qubit `(state, pair_count, q0, q1)` kernel (`apply_cx`/`cz`/`swap` or their
/// `real_*` counterparts).
pub(super) fn launch_2q_common(
    ctx: &GpuContext,
    num_qubits: usize,
    state_buf: &mut CudaSlice<f64>,
    kernel: &'static str,
    q0: usize,
    q1: usize,
) -> Result<()> {
    check_pair(num_qubits, q0, q1)?;
    let pair_count: u64 = 1u64 << (num_qubits - 2);
    let (stream, func) = stream_and_fn(ctx, kernel)?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(pair_count, BLOCK_SIZE));
    let q0_i = q0 as i32;
    let q1_i = q1 as i32;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state_buf)
        .arg(&pair_count)
        .arg(&q0_i)
        .arg(&q1_i);
    // SAFETY: signature matches `(state, pair_count, q0, q1)`; `pair_count = 2^(n-2)` covers disjoint tuples.
    unsafe { launch_counted(builder, cfg, kernel, ctx.device(), 1) }
}

/// Two-stage 1-qubit reduced-density-matrix reduction shared by complex (`cols = 4`,
/// host-scaled) and real (`cols = 3`, device-scaled) statevector kernels. Returns
/// `[p0, p1, r_re, r_im]` scaled by `pending_norm^2` (`r_im` is unused for real states).
#[allow(clippy::too_many_arguments)]
pub(super) fn reduced_density_matrix_1q_common(
    ctx: &GpuContext,
    num_qubits: usize,
    pending_norm: f64,
    state_buf: &CudaSlice<f64>,
    qubit: usize,
    cols: usize,
    stage1_kernel: &'static str,
    stage2_kernel: &'static str,
    pass_norm_sq_to_stage2: bool,
) -> Result<[f64; 4]> {
    check_qubit(num_qubits, qubit)?;
    let pairs: u64 = 1u64 << (num_qubits - 1);
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = pairs.div_ceil(elems_per_block).max(1) as u32;

    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function(stage1_kernel)?;
    let stage2 = device.function(stage2_kernel)?;
    let shared_bytes = (cols as u32) * BLOCK_SIZE * size_of::<f64>() as u32;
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
        cols * num_blocks as usize,
    )?;

    let qubit_i = qubit as i32;
    {
        let mut builder = stream.launch_builder(&stage1);
        builder
            .arg(state_buf)
            .arg(&pairs)
            .arg(&qubit_i)
            .arg(partials.raw_mut());
        // SAFETY: signature matches; `num_blocks * 2 * BLOCK_SIZE` covers `pairs` and
        // `partials` holds `cols * num_blocks` f64s.
        unsafe { launch_counted(builder, stage1_cfg, stage1_kernel, device, 1) }?;
    }

    let result = ensure_capacity(&mut scratch.rdm_result, device, 4)?;
    let norm_sq = pending_norm * pending_norm;
    {
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&num_blocks);
        if pass_norm_sq_to_stage2 {
            builder.arg(&norm_sq);
        }
        builder.arg(result.raw_mut());
        // SAFETY: signature matches; one block reduces `cols * num_blocks` partials into four f64s.
        unsafe { launch_counted(builder, stage2_cfg, stage2_kernel, device, 0) }?;
    }

    let mut host = [0.0_f64; 4];
    scratch
        .rdm_result
        .as_ref()
        .unwrap()
        .copy_to_host(device, &mut host)?;
    if !pass_norm_sq_to_stage2 {
        for v in &mut host {
            *v *= norm_sq;
        }
    }
    Ok(host)
}

pub(super) fn alloc_prob_host_vec(backend: &str, dim: usize) -> Result<Vec<f64>> {
    let mut host = Vec::new();
    host.try_reserve_exact(dim).map_err(|_| {
        PrismError::ResourceLimit(Box::new(crate::error::ResourceLimit {
            backend: backend.to_string(),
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

#[cfg(feature = "parallel")]
pub(super) fn probabilities_through_staging_common(
    ctx: &GpuContext,
    num_qubits: usize,
    pending_norm: f64,
    state_buf: &CudaSlice<f64>,
    kernel_name: &'static str,
    backend: &str,
) -> Result<Vec<f64>> {
    let dim = 1usize << num_qubits;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, kernel_name)?;
    let norm_sq = pending_norm * pending_norm;
    let mut host = alloc_prob_host_vec(backend, dim)?;
    // SAFETY: `host` holds `dim` initialized f64s, plain data for which every byte pattern
    // is a valid value, and the exclusive borrow covers the byte view for its lifetime.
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
            // SAFETY: signature matches; the grid covers `count` threads, each reading
            // amplitude `start + i < dim` and writing f64 `i` of the slot, which holds
            // `range.len() = 8 * count` bytes mapped into the device.
            unsafe { launch_counted(builder, cfg, kernel_name, device, u64::from(start == 0)) }
        })
    })?;
    device.count_drain();
    Ok(host)
}

pub(super) fn probabilities_through_scratch_common(
    ctx: &GpuContext,
    num_qubits: usize,
    pending_norm: f64,
    state_buf: &CudaSlice<f64>,
    scratch_slot: &mut Option<GpuBuffer<f64>>,
    kernel_name: &'static str,
    backend: &str,
) -> Result<Vec<f64>> {
    let dim = 1u64 << num_qubits;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, kernel_name)?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim, BLOCK_SIZE));

    if scratch_slot.as_ref().is_none_or(|b| b.len() < dim as usize) {
        *scratch_slot = Some(GpuBuffer::<f64>::alloc_zeros(device, dim as usize)?);
    }
    let scratch = scratch_slot.as_mut().unwrap();

    let norm_sq = pending_norm * pending_norm;
    let start = 0u64;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state_buf)
        .arg(&start)
        .arg(&dim)
        .arg(&norm_sq)
        .arg(scratch.raw_mut());
    // SAFETY: signature matches; grid covers `dim`; `scratch` holds at least `dim` f64s.
    unsafe { launch_counted(builder, cfg, kernel_name, device, 1) }?;
    let mut host = alloc_prob_host_vec(backend, dim as usize)?;
    scratch.copy_to_host(device, &mut host)?;
    Ok(host)
}

pub(super) fn launch_compute_probabilities_common(
    ctx: &GpuContext,
    num_qubits: usize,
    pending_norm: f64,
    state_buf: &CudaSlice<f64>,
    scratch_slot: &mut Option<GpuBuffer<f64>>,
    kernel_name: &'static str,
    backend: &str,
) -> Result<Vec<f64>> {
    #[cfg(feature = "parallel")]
    if (size_of::<f64>() << num_qubits) >= crate::gpu::memory::STAGED_READBACK_MIN_BYTES {
        return probabilities_through_staging_common(
            ctx,
            num_qubits,
            pending_norm,
            state_buf,
            kernel_name,
            backend,
        );
    }
    probabilities_through_scratch_common(
        ctx,
        num_qubits,
        pending_norm,
        state_buf,
        scratch_slot,
        kernel_name,
        backend,
    )
}

/// Two-stage device reduction for `P(qubit = 1)`; one `f64` crosses PCIe.
pub(super) fn measure_prob_one_common(
    ctx: &GpuContext,
    num_qubits: usize,
    pending_norm: f64,
    state_buf: &CudaSlice<f64>,
    qubit: usize,
    stage1_kernel: &'static str,
) -> Result<f64> {
    check_qubit(num_qubits, qubit)?;
    let dim = 1u64 << num_qubits;
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = dim.div_ceil(elems_per_block).max(1) as u32;

    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function(stage1_kernel)?;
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
            .arg(state_buf)
            .arg(&dim)
            .arg(&qubit_i)
            .arg(partials.raw_mut());
        // SAFETY: signature matches; `num_blocks * 2 * BLOCK_SIZE` covers `dim`.
        unsafe { launch_counted(builder, stage1_cfg, stage1_kernel, device, 1) }?;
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
    let norm_sq = pending_norm * pending_norm;
    Ok((host_result[0] * norm_sq).clamp(0.0, 1.0))
}

pub(super) fn measure_collapse_common(
    ctx: &GpuContext,
    num_qubits: usize,
    state_buf: &mut CudaSlice<f64>,
    qubit: usize,
    outcome: bool,
    kernel_name: &'static str,
) -> Result<()> {
    check_qubit(num_qubits, qubit)?;
    let dim = 1u64 << num_qubits;
    let (stream, func) = stream_and_fn(ctx, kernel_name)?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(dim, BLOCK_SIZE));
    let qubit_i = qubit as i32;
    let outcome_i = i32::from(outcome);
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state_buf)
        .arg(&dim)
        .arg(&qubit_i)
        .arg(&outcome_i);
    // SAFETY: signature matches; grid covers `dim` amplitudes.
    unsafe { launch_counted(builder, cfg, kernel_name, ctx.device(), 1) }
}

pub(super) fn begin_measure_log_slot(
    ctx: &GpuContext,
    norm_in_log: bool,
    slot: &mut Option<GpuBuffer<f64>>,
    capacity: usize,
) -> Result<()> {
    debug_assert!(!norm_in_log, "measure log begun with outcomes unread");
    let capacity = capacity.min(crate::gpu::MEASURE_LOG_MAX_BATCH);
    if slot.as_ref().is_none_or(|log| log.len() < capacity + 1) {
        *slot = Some(GpuBuffer::<f64>::alloc_zeros(ctx.device(), capacity + 1)?);
    }
    Ok(())
}

/// Multiply every `f64` element of `state_buf` by `scale` using `real_scale_state`.
/// Works for both real (`2^n` f64) and interleaved complex (`2 * 2^n` f64) state buffers.
pub(crate) fn launch_scale_f64_buffer(
    ctx: &GpuContext,
    state_buf: &mut CudaSlice<f64>,
    len: u64,
    scale: f64,
) -> Result<()> {
    let (stream, func) = stream_and_fn(ctx, "real_scale_state")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(len, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder.arg(state_buf).arg(&len).arg(&scale);
    // SAFETY: signature matches `real_scale_state`; grid covers `len` f64 elements in `state_buf`.
    unsafe { launch_counted(builder, cfg, "real_scale_state", ctx.device(), 1) }
}

/// Fold `pending_norm` into device amplitudes when it exceeds [`crate::gpu::MAX_PENDING_NORM`].
pub(crate) fn fold_pending_norm_if_large_common(
    ctx: &GpuContext,
    buf: &mut GpuBuffer<f64>,
    pending_norm: &mut f64,
) -> Result<()> {
    if *pending_norm > crate::gpu::MAX_PENDING_NORM {
        let scale = *pending_norm;
        let len = buf.len() as u64;
        launch_scale_f64_buffer(ctx, buf.raw_mut(), len, scale)?;
        *pending_norm = 1.0;
    }
    Ok(())
}

/// Launch `stage1_prob_kernel`, `measure_decide`, and the logged collapse/reset kernel
/// on `state_buf` and `log`, uploading `pending_norm` into `log[0]` if `!norm_in_log`.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_measure_logged_core(
    ctx: &GpuContext,
    num_qubits: usize,
    pending_norm: f64,
    norm_in_log: bool,
    state_buf: &mut CudaSlice<f64>,
    log: &mut GpuBuffer<f64>,
    qubit: usize,
    slot: usize,
    u: f64,
    reset: bool,
    prob_kernel: &'static str,
    collapse_kernel: &'static str,
    reset_kernel: &'static str,
) -> Result<()> {
    check_qubit(num_qubits, qubit)?;
    let dim = 1u64 << num_qubits;
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = dim.div_ceil(elems_per_block).max(1) as u32;
    let device = ctx.device();
    let stream = device.stream()?;
    let shared_bytes = BLOCK_SIZE * size_of::<f64>() as u32;
    let qubit_i = qubit as i32;
    let slot_i = require_i32("measure_decide", "slot", slot)?;

    debug_assert!(slot < log.len() - 1, "measure log slot {slot} out of range");
    if !norm_in_log {
        stream
            .memcpy_htod(&[pending_norm], &mut log.raw_mut().slice_mut(0..1))
            .map_err(|e| driver_err("upload measure log norm", e))?;
        device.count_upload();
    }

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partials = ensure_capacity(&mut scratch.measure_partials, device, num_blocks as usize)?;
    {
        let func = device.function(prob_kernel)?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(&*state_buf)
            .arg(&dim)
            .arg(&qubit_i)
            .arg(partials.raw_mut());
        let cfg = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: shared_bytes,
        };
        // SAFETY: signature matches; `num_blocks * 2 * BLOCK_SIZE` covers `dim`.
        unsafe { launch_counted(builder, cfg, prob_kernel, device, 1) }?;
    }
    {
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
        // SAFETY: signature matches; one block reduces `num_blocks` partials and writes
        // `log[0]` and `log[1 + slot]` within capacity.
        unsafe { launch_counted(builder, cfg, "measure_decide", device, 0) }?;
    }
    let (name, count) = if reset {
        (reset_kernel, dim / 2)
    } else {
        (collapse_kernel, dim)
    };
    let func = device.function(name)?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state_buf)
        .arg(&count)
        .arg(&qubit_i)
        .arg(log.raw())
        .arg(&slot_i);
    // SAFETY: signature matches; grid covers `count` elements (or pairs) inside `state_buf`.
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

pub(super) fn read_measure_log_slot(
    ctx: &GpuContext,
    log: &GpuBuffer<f64>,
    slots: usize,
) -> Result<(f64, Vec<bool>)> {
    let device = ctx.device();
    let mut host = vec![0.0_f64; slots + 1];
    device
        .stream()?
        .memcpy_dtoh(&log.raw().slice(0..slots + 1), &mut host)
        .map_err(|e| driver_err("measure log dtoh", e))?;
    device.count_drain();
    // Collapse/reset kernels already folded `log[0]` into the amplitudes when it crossed
    // `MAX_PENDING_NORM`, so the remaining deferred norm is 1.0.
    let norm = if host[0] > crate::gpu::MAX_PENDING_NORM {
        1.0
    } else {
        host[0]
    };
    let outcomes = host[1..].iter().map(|&v| v != 0.0).collect();
    Ok((norm, outcomes))
}

/// Outcome of device sorted CDF sampling.
pub(crate) enum SampleWalkOutcome {
    Samples(Vec<u32>),
    NonFiniteOrZero,
    HostFallback,
}

pub(super) fn sample_sorted_common(
    ctx: &GpuContext,
    num_qubits: usize,
    state_buf: &CudaSlice<f64>,
    sorted: &[f64],
    sums_kernel: &'static str,
    walk_kernel: &'static str,
) -> Result<SampleWalkOutcome> {
    if num_qubits > 32 || sorted.len() > (u32::MAX - SAMPLE_THREADS) as usize {
        return Ok(SampleWalkOutcome::HostFallback);
    }
    if sorted.is_empty() {
        return Ok(SampleWalkOutcome::Samples(Vec::new()));
    }
    let dim = 1u64 << num_qubits;
    let num_blocks = dim.div_ceil(1u64 << SAMPLE_BLOCK_LOG) as usize;
    let device = ctx.device();
    let stream = device.stream()?;
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;

    let sums_buf = ensure_exact(&mut scratch.sample_sums, device, num_blocks)?;
    {
        let func = device.function(sums_kernel)?;
        let mut builder = stream.launch_builder(&func);
        builder.arg(state_buf).arg(&dim).arg(sums_buf.raw_mut());
        let cfg = LaunchConfig {
            grid_dim: (num_blocks as u32, 1, 1),
            block_dim: (SAMPLE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: signature matches; one CTA per block of 2^SAMPLE_BLOCK_LOG amplitudes,
        // indices at or past `dim` read as zero weight, and `sums_buf` holds `num_blocks`
        // values.
        unsafe { launch_counted(builder, cfg, sums_kernel, device, 1) }?;
    }
    let mut sums = vec![0.0_f64; num_blocks];
    sums_buf.copy_to_host(device, &mut sums)?;
    let Some(plan) = plan_walk(&sums, sorted) else {
        return Ok(SampleWalkOutcome::NonFiniteOrZero);
    };

    let jobs = ensure_scratch(&mut scratch.sample_jobs, device, &plan.jobs)?;
    let offsets = ensure_scratch(&mut scratch.sample_offsets, device, &plan.offsets)?;
    let out = ensure_exact(&mut scratch.sample_out, device, sorted.len())?;
    {
        let func = device.function(walk_kernel)?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state_buf)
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
        unsafe { launch_counted(builder, cfg, walk_kernel, device, 1) }?;
    }
    let mut indices = vec![0_u32; sorted.len()];
    out.copy_to_host(device, &mut indices)?;
    Ok(SampleWalkOutcome::Samples(indices))
}

pub(super) fn pauli_blocks_per_mask_common(
    dim: u64,
    num_masks: usize,
    amps_per_thread: usize,
    max_blocks: u64,
    f64s_per_mask: usize,
    max_partial_bytes: usize,
) -> u32 {
    let pairs = (dim >> 1).max(1);
    let elems_per_block = (amps_per_thread * BLOCK_SIZE as usize) as u64;
    let bytes_per_block = f64s_per_mask * size_of::<f64>() * num_masks.max(1);
    let budget_blocks = (max_partial_bytes / bytes_per_block).max(1) as u64;
    pairs
        .div_ceil(elems_per_block)
        .min(max_blocks)
        .min(budget_blocks)
        .max(1) as u32
}

/// Group `(xmask, zmask)` pairs by `xmask` (up to `PAULI_GROUP_MASKS` per group),
/// upload the group/member tables into `scratch`, and launch stage 1 of Pauli expectation
/// reduction (`sv_pauli_expect` or `real_pauli_expect`). Returns `num_masks` as `u32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_pauli_expect_stage1(
    ctx: &GpuContext,
    scratch: &mut LauncherScratch,
    num_qubits: usize,
    state_buf: &CudaSlice<f64>,
    masks: &[(u64, u64)],
    blocks_per_mask: u32,
    f64s_per_mask: usize,
    kernel_name: &'static str,
) -> Result<u32> {
    let dim = 1u64 << num_qubits;
    let num_masks = require_u32(kernel_name, "masks", masks.len())?;
    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function(kernel_name)?;

    let mut order: Vec<usize> = (0..masks.len()).collect();
    order.sort_by_key(|&k| masks[k].0);
    let mut group_x = Vec::new();
    let mut group_start = Vec::new();
    for (position, &k) in order.iter().enumerate() {
        let opens = match group_start.last() {
            Some(&start) => {
                group_x.last() != Some(&masks[k].0)
                    || position - start as usize == PAULI_GROUP_MASKS
            }
            None => true,
        };
        if opens {
            group_x.push(masks[k].0);
            group_start.push(position as u64);
        }
    }
    let num_groups = require_u32(kernel_name, "groups", group_x.len())?;
    let mut groups = group_x;
    groups.extend(group_start);
    groups.push(masks.len() as u64);
    let members: Vec<u64> = order
        .iter()
        .map(|&k| masks[k].1)
        .chain(order.iter().map(|&k| k as u64))
        .collect();

    let partial_len = f64s_per_mask * masks.len() * blocks_per_mask as usize;
    ensure_capacity(&mut scratch.measure_partials, device, partial_len)?;
    ensure_scratch(&mut scratch.u64_a, device, &groups)?;
    ensure_scratch(&mut scratch.u64_b, device, &members)?;
    let partials = scratch.measure_partials.as_mut().unwrap();
    for (group_base, launch_groups) in grid_y_tiles(num_groups) {
        let cfg = LaunchConfig {
            grid_dim: (blocks_per_mask, launch_groups, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&stage1);
        builder
            .arg(state_buf)
            .arg(&dim)
            .arg(scratch.u64_a.as_ref().unwrap().raw())
            .arg(&num_groups)
            .arg(&group_base)
            .arg(scratch.u64_b.as_ref().unwrap().raw())
            .arg(&num_masks)
            .arg(partials.raw_mut());
        // SAFETY: signature matches; validated masks keep `i0, i1 < dim`, each group holds
        // at most `PAULI_GROUP_MASKS` distinct mask slots, and `partials` holds `partial_len`
        // f64s. All buffers are held by the caller's scratch guard.
        unsafe { launch_counted(builder, cfg, kernel_name, device, u64::from(launch_groups)) }?;
    }
    Ok(num_masks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_mcu_qubits_rejects_duplicates_and_oversized_counts() {
        // Duplicate controls.
        assert!(validate_mcu_qubits(4, &[0, 0], 2).is_err());
        // Control equals target.
        assert!(validate_mcu_qubits(4, &[1, 2], 2).is_err());
        // Total qubit count exceeds register width `n`.
        assert!(validate_mcu_qubits(2, &[0, 1], 1).is_err());
        // Total qubit count exceeds `MAX_PARAM_QUBITS`.
        let many: Vec<usize> = (0..MAX_PARAM_QUBITS).collect();
        assert!(validate_mcu_qubits(MAX_PARAM_QUBITS + 2, &many, MAX_PARAM_QUBITS).is_err());
        // Valid MCU sorts qubits and computes exact masks.
        let (list, count, ctrl_mask, tgt_mask) = validate_mcu_qubits(5, &[3, 1], 2).unwrap();
        assert_eq!(count, 3);
        assert_eq!(&list.q[..3], &[1, 2, 3]);
        assert_eq!(ctrl_mask, (1u64 << 1) | (1u64 << 3));
        assert_eq!(tgt_mask, 1u64 << 2);
    }

    #[test]
    fn build_unitary_meta_validates_and_builds_offsets() {
        assert!(build_unitary_meta(4, &[], 1).is_err());
        assert!(build_unitary_meta(5, &[0, 1, 2, 3, 4], 1024).is_err());
        assert!(build_unitary_meta(2, &[0, 1, 2], 64).is_err());
        assert!(build_unitary_meta(4, &[1, 1], 16).is_err());
        assert!(build_unitary_meta(4, &[0, 2], 15).is_err());
        let meta = build_unitary_meta(4, &[3, 1], 16).unwrap();
        assert_eq!(meta.k, 2);
        assert_eq!(&meta.sorted[..2], &[1, 3]);
        assert_eq!(
            &meta.offsets[..4],
            &[0, 1u64 << 1, 1u64 << 3, (1u64 << 3) | (1u64 << 1)]
        );
    }
}
