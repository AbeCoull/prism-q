//! Pauli and operator expectation reductions over the device state.

use cudarc::driver::{CudaViewMut, PushKernelArg};
use num_complex::Complex64;

use crate::error::Result;
use crate::gpu::{GpuBuffer, GpuContext, GpuState};

use super::super::common::{launch_pauli_expect_stage1, pauli_blocks_per_mask_common};
use super::super::{
    ensure_exact, ensure_scratch, finalize_pauli_sums, launch_counted, linear_cfg, require_u32,
};
use super::BLOCK_SIZE;
use super::tiles::launch_apply_multi_fused_nondiag;

/// Grid block count per mask for `sv_pauli_expect`, capped by `PAULI_MAX_BLOCKS`
/// and the `PAULI_MAX_PARTIAL_BYTES` scratch budget.
pub(super) fn pauli_blocks_per_mask(dim: u64, num_masks: usize) -> u32 {
    pauli_blocks_per_mask_common(
        dim,
        num_masks,
        PAULI_AMPS_PER_THREAD,
        PAULI_MAX_BLOCKS,
        2,
        PAULI_MAX_PARTIAL_BYTES,
    )
}

/// `sum_j conj(psi[j ^ xmask]) psi[j] (-1)^{popcount(j & zmask)}` per
/// `(xmask, zmask)` pair with `pending_norm^2` applied: the complex accumulator
/// behind `<P>` before the `i^{num_y}` factor and the norm. Two launches and a
/// `16 * masks.len()` byte readback replace a full-state export. Masks sharing an
/// `xmask` run in groups of up to [`PAULI_GROUP_MASKS`], one grid-stride pass
/// per group with bounded `measure_partials` scratch.
pub(crate) fn pauli_sums(
    ctx: &GpuContext,
    state: &GpuState,
    masks: &[(u64, u64)],
) -> Result<Vec<Complex64>> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    let dim: u64 = 1u64 << state.num_qubits();
    let blocks_per_mask = pauli_blocks_per_mask(dim, masks.len());
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let num_masks = launch_pauli_expect_stage1(
        ctx,
        scratch,
        state.num_qubits(),
        state.buffer().raw(),
        masks,
        blocks_per_mask,
        2,
        "sv_pauli_expect",
    )?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    finalize_pauli_sums(
        ctx.device(),
        scratch,
        num_masks,
        blocks_per_mask,
        BLOCK_SIZE,
        norm_sq,
    )
}

/// First two moments `(<h>, <h^2>)` of each group operator
/// `h(j) = sum_i c_i (-1)^popcount(j & z_i)`, one `(zmasks, coefficients, x_bits,
/// y_bits)` request per group, read in the basis `rotate_to_z_basis` gives for
/// `x_bits` and `y_bits`. A rotated group runs on a device copy of the state, rotated
/// by the tiled 1q passes, so the state is left as it was. `Ok(None)` when that copy
/// does not fit in device memory.
pub(crate) fn group_moments(
    ctx: &GpuContext,
    state: &GpuState,
    groups: &[(Vec<u64>, Vec<f64>, u64, u64)],
) -> Result<Option<Vec<(f64, f64)>>> {
    let mut rotated = None;
    if groups.iter().any(|&(_, _, x, y)| x | y != 0) {
        match state.duplicate() {
            Ok(copy) => rotated = Some(copy),
            Err(_) => return Ok(None),
        }
    }
    let n = state.num_qubits();
    let device = ctx.device();
    let dim: u64 = 1u64 << n;
    let grid = dim
        .div_ceil(64)
        .div_ceil(u64::from(BLOCK_SIZE / 32))
        .min(MOMENT_MAX_BLOCKS) as usize;
    let stride = 3 * grid;
    let mut fresh = true;
    for (g, (zmasks, coefficients, x_bits, y_bits)) in groups.iter().enumerate() {
        let rotation = x_bits | y_bits;
        let source = if rotation == 0 {
            state
        } else {
            let copy = rotated.as_mut().unwrap();
            if !fresh {
                copy.buffer_mut()
                    .copy_from_device(ctx.device(), state.buffer())?;
            }
            fresh = false;
            let gates: Vec<(usize, [[Complex64; 2]; 2])> = (0..n)
                .filter(|&q| rotation >> q & 1 == 1)
                .map(|q| {
                    let t = if y_bits >> q & 1 == 1 {
                        Complex64::new(0.0, -1.0)
                    } else {
                        Complex64::ONE
                    };
                    (q, [[Complex64::ONE, t], [Complex64::ONE, -t]])
                })
                .collect();
            launch_apply_multi_fused_nondiag(ctx, copy, &gates)?;
            &*copy
        };
        let mut scratch = ctx.launcher_scratch();
        let scratch = &mut *scratch;
        let result = ensure_exact(&mut scratch.moment_partials, device, stride * groups.len())?;
        let mut slice = result.raw_mut().slice_mut(g * stride..(g + 1) * stride);
        launch_group_moments(
            ctx,
            source,
            zmasks,
            coefficients,
            &mut scratch.u64_a,
            &mut scratch.f64_a,
            &mut slice,
            grid as u32,
        )?;
    }
    let mut partials = vec![0.0_f64; stride * groups.len()];
    ctx.launcher_scratch()
        .moment_partials
        .as_ref()
        .expect("moment partials sized above")
        .copy_to_host(device, &mut partials)?;
    Ok(Some(
        partials
            .chunks_exact(stride)
            .map(|group| {
                let (s0, s1, s2) = group
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .fold((0.0, 0.0, 0.0), |acc, p| {
                        (acc.0 + p[0], acc.1 + p[1], acc.2 + p[2])
                    });
                if s0 == 0.0 {
                    (0.0, 0.0)
                } else {
                    (s1 / s0, s2 / s0)
                }
            })
            .collect(),
    ))
}

/// Queue `sv_group_moments` for one group operator over `state` into `result`, three
/// partials per block; the kernel also sums `p`, so the host ratio cancels the pending
/// norm and any rotation growth. Every group of a call reads back in one copy.
#[allow(clippy::too_many_arguments)]
fn launch_group_moments(
    ctx: &GpuContext,
    state: &GpuState,
    zmasks: &[u64],
    coefficients: &[f64],
    masks_slot: &mut Option<GpuBuffer<u64>>,
    coefficients_slot: &mut Option<GpuBuffer<f64>>,
    result: &mut CudaViewMut<'_, f64>,
    grid: u32,
) -> Result<()> {
    let device = ctx.device();
    let stream = device.stream()?;
    let func = device.function("sv_group_moments")?;
    let dim: u64 = 1u64 << state.num_qubits();
    let num_terms = require_u32("sv_group_moments", "terms", zmasks.len())?;
    ensure_scratch(masks_slot, device, zmasks)?;
    ensure_scratch(coefficients_slot, device, coefficients)?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer().raw())
        .arg(&dim)
        .arg(masks_slot.as_ref().unwrap().raw())
        .arg(coefficients_slot.as_ref().unwrap().raw())
        .arg(&num_terms)
        .arg(result);
    // SAFETY: signature matches the kernel. The state holds `dim` amplitudes, the mask
    // and coefficient buffers hold at least `num_terms` entries, every read index is
    // checked against `dim`, and `result` is this group's slice of three f64s per block.
    // A later group's upload into the same mask buffers lands in stream order after this
    // kernel, and a reallocated buffer is freed in stream order.
    unsafe {
        launch_counted(
            builder,
            linear_cfg(BLOCK_SIZE, grid),
            "sv_group_moments",
            device,
            1,
        )
    }
}

/// `(<H>, <H^2>)` of the operator in `table` over the device `state` from one
/// `sv_operator_moments` pass and one readback; the kernel also sums `|psi|^2`, so the
/// ratios cancel the pending norm. `(0, 0)` for a zero state.
pub(crate) fn operator_moments(
    ctx: &GpuContext,
    state: &GpuState,
    table: &crate::observable::OperatorTable,
) -> Result<(f64, f64)> {
    let dim: u64 = 1u64 << state.num_qubits();
    if dim as usize >= super::super::adjoint::MIN_GPU_TILED_DIM
        && table.zs.len() >= super::super::adjoint::MIN_GPU_TILED_TERMS
    {
        let mut raw_terms = Vec::with_capacity(table.zs.len());
        for (g, &xmask) in table.xs.iter().enumerate() {
            for t in table.offsets[g]..table.offsets[g + 1] {
                let c = table.coefficients[t];
                raw_terms.push((xmask as u64, table.zs[t] as u64, c.re, c.im));
            }
        }
        let (s0, s1, s2) = super::super::adjoint::launch_complex_tiled_operator(
            ctx,
            state.buffer(),
            None,
            dim as usize,
            &raw_terms,
        )?;
        return Ok(if s0 == 0.0 {
            (0.0, 0.0)
        } else {
            (s1 / s0, s2 / s0)
        });
    }
    let device = ctx.device();
    let stream = device.stream()?;
    let func = device.function("sv_operator_moments")?;
    let num_groups = require_u32("sv_operator_moments", "groups", table.xs.len())?;
    let xs: Vec<u64> = table.xs.iter().map(|&x| x as u64).collect();
    let offsets = table
        .offsets
        .iter()
        .map(|&o| require_u32("sv_operator_moments", "offset", o))
        .collect::<Result<Vec<u32>>>()?;
    let zs: Vec<u64> = table.zs.iter().map(|&z| z as u64).collect();
    let coefficients: Vec<f64> = table
        .coefficients
        .iter()
        .flat_map(|c| [c.re, c.im])
        .collect();
    let xs_dev = GpuBuffer::from_host(device, &xs)?;
    let offsets_dev = GpuBuffer::from_host(device, &offsets)?;
    let zs_dev = GpuBuffer::from_host(device, &zs)?;
    let coefficients_dev = GpuBuffer::from_host(device, &coefficients)?;
    let grid = dim.div_ceil(u64::from(BLOCK_SIZE)).min(MOMENT_MAX_BLOCKS) as u32;
    let mut partials_dev = GpuBuffer::<f64>::alloc_zeros(device, 3 * grid as usize)?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer().raw())
        .arg(&dim)
        .arg(xs_dev.raw())
        .arg(offsets_dev.raw())
        .arg(&num_groups)
        .arg(zs_dev.raw())
        .arg(coefficients_dev.raw())
        .arg(partials_dev.raw_mut());
    // SAFETY: signature matches the kernel. The state holds `dim` amplitudes and every
    // read index `k ^ x` stays below `dim` because each X mask addresses only the
    // state's qubits; `offsets` holds `num_groups + 1` entries bounding `zs` and the
    // interleaved `coefficients`, and `partials` holds three f64s per block.
    unsafe {
        launch_counted(
            builder,
            linear_cfg(BLOCK_SIZE, grid),
            "sv_operator_moments",
            device,
            1,
        )
    }?;
    let mut partials = vec![0.0_f64; 3 * grid as usize];
    partials_dev.copy_to_host(device, &mut partials)?;
    let (s0, s1, s2) = partials
        .as_chunks::<3>()
        .0
        .iter()
        .fold((0.0, 0.0, 0.0), |acc, p| {
            (acc.0 + p[0], acc.1 + p[1], acc.2 + p[2])
        });
    Ok(if s0 == 0.0 {
        (0.0, 0.0)
    } else {
        (s1 / s0, s2 / s0)
    })
}

/// Grid cap for `sv_group_moments`; warps stride over the remaining 64-index blocks.
const MOMENT_MAX_BLOCKS: u64 = 1024;

/// Grid cap per mask for `sv_pauli_expect`; threads grid-stride over remaining pairs.
pub(super) const PAULI_MAX_BLOCKS: u64 = 1024;

/// Byte ceiling for `LauncherScratch::measure_partials` in `pauli_sums` (16 MiB).
pub(super) const PAULI_MAX_PARTIAL_BYTES: usize = 16 * 1024 * 1024;

/// Masks one `sv_pauli_expect` block reduces per state pass.
pub(in crate::gpu::kernels) const PAULI_GROUP_MASKS: usize = 8;

/// Target pairs per `sv_pauli_expect` thread before capping at `PAULI_MAX_BLOCKS`.
pub(super) const PAULI_AMPS_PER_THREAD: usize = 1;
