//! Real Pauli expectation reductions on the device (1 `f64` per mask).

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::real_state::GpuRealState;

use super::super::common::{launch_pauli_expect_stage1, pauli_blocks_per_mask_common};
use super::super::{ensure_exact, launch_counted};
use super::BLOCK_SIZE;

const PAULI_AMPS_PER_THREAD: usize = 8;
const PAULI_MAX_BLOCKS: u64 = 4096;
const PAULI_MAX_PARTIAL_BYTES: usize = 16 << 20;

fn pauli_blocks_per_mask(dim: u64, num_masks: usize) -> u32 {
    pauli_blocks_per_mask_common(
        dim,
        num_masks,
        PAULI_AMPS_PER_THREAD,
        PAULI_MAX_BLOCKS,
        1,
        PAULI_MAX_PARTIAL_BYTES,
    )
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
    let device = ctx.device();
    let stream = device.stream()?;
    let stage2 = device.function("real_pauli_expect_finalize")?;

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let num_masks = launch_pauli_expect_stage1(
        ctx,
        scratch,
        state.num_qubits(),
        state.buffer().raw(),
        masks,
        blocks_per_mask,
        1,
        "real_pauli_expect",
    )?;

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
