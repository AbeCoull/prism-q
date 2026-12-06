//! Real Pauli expectation reductions on the device (1 `f64` per mask).

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::real_state::GpuRealState;

use super::super::dense::PAULI_GROUP_MASKS;
use super::super::{
    ensure_capacity, ensure_exact, ensure_scratch, grid_y_tiles, launch_counted, require_u32,
};
use super::BLOCK_SIZE;

const PAULI_AMPS_PER_THREAD: usize = 8;
const PAULI_MAX_BLOCKS: u64 = 4096;
const PAULI_MAX_PARTIAL_BYTES: usize = 16 << 20;

fn pauli_blocks_per_mask(dim: u64, num_masks: usize) -> u32 {
    let pairs = (dim >> 1).max(1);
    let elems_per_block = (PAULI_AMPS_PER_THREAD * BLOCK_SIZE as usize) as u64;
    let bytes_per_block = size_of::<f64>() * num_masks.max(1);
    let budget_blocks = (PAULI_MAX_PARTIAL_BYTES / bytes_per_block).max(1) as u64;
    pairs
        .div_ceil(elems_per_block)
        .min(PAULI_MAX_BLOCKS)
        .min(budget_blocks)
        .max(1) as u32
}

/// Compute `sum_j psi[j ^ xmask] * psi[j] * (-1)^{popcount(j & zmask)}` (with
/// `pending_norm^2` applied) for each even Y `(xmask, zmask)` pair in `masks`.
pub(crate) fn pauli_sums(
    ctx: &GpuContext,
    state: &GpuRealState,
    masks: &[(u64, u64)],
) -> Result<Vec<f64>> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    let dim = 1u64 << state.num_qubits();
    let blocks_per_mask = pauli_blocks_per_mask(dim, masks.len());
    let num_masks = require_u32("real_pauli_expect", "masks", masks.len())?;
    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("real_pauli_expect")?;
    let stage2 = device.function("real_pauli_expect_finalize")?;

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
    let num_groups = require_u32("real_pauli_expect", "groups", group_x.len())?;
    let mut groups = group_x;
    groups.extend(group_start);
    groups.push(masks.len() as u64);
    let members: Vec<u64> = order
        .iter()
        .map(|&k| masks[k].1)
        .chain(order.iter().map(|&k| k as u64))
        .collect();

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partial_len = masks.len() * blocks_per_mask as usize;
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
            .arg(state.buffer().raw())
            .arg(&dim)
            .arg(scratch.u64_a.as_ref().unwrap().raw())
            .arg(&num_groups)
            .arg(&group_base)
            .arg(scratch.u64_b.as_ref().unwrap().raw())
            .arg(&num_masks)
            .arg(partials.raw_mut());
        // SAFETY: signature matches; validated masks keep `i0, i1 < dim`, each group has at
        // most `PAULI_GROUP_MASKS` distinct mask slots, and `partials` holds `partial_len` f64s.
        unsafe {
            launch_counted(
                builder,
                cfg,
                "real_pauli_expect",
                device,
                u64::from(launch_groups),
            )
        }?;
    }

    let result = ensure_exact(&mut scratch.pauli_result, device, masks.len())?;
    let norm_sq = state.pending_norm() * state.pending_norm();
    let fin_cfg = LaunchConfig {
        grid_dim: (num_masks, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: BLOCK_SIZE * size_of::<f64>() as u32,
    };
    {
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&blocks_per_mask)
            .arg(&norm_sq)
            .arg(result.raw_mut());
        // SAFETY: signature matches; one block per mask reduces `blocks_per_mask` partials into `result`.
        unsafe { launch_counted(builder, fin_cfg, "real_pauli_expect_finalize", device, 0) }?;
    }

    let mut host = vec![0.0_f64; masks.len()];
    scratch
        .pauli_result
        .as_ref()
        .unwrap()
        .copy_to_host(device, &mut host)?;
    Ok(host)
}
