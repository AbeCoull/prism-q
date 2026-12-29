//! Batched non-transposed GPU statevector buffer for lockstep `gridDim.y = B` tile execution.

use std::sync::Arc;

use crate::error::Result;

use super::{GpuBuffer, GpuContext, GpuState, tiles};

/// Non-transposed batch of `batch_count` complex `num_qubits`-qubit device statevectors
/// laid out contiguously at stride `1 << num_qubits`, evolved in lockstep via
/// `gridDim.y = batch_count` in `apply_mixed_tile`.
#[derive(Debug)]
pub(crate) struct GpuBatchedState {
    context: Arc<GpuContext>,
    buffer: GpuBuffer<f64>,
    num_qubits: usize,
    batch_count: usize,
}

impl GpuBatchedState {
    pub(crate) fn alloc_zeros(
        context: Arc<GpuContext>,
        num_qubits: usize,
        batch_count: usize,
    ) -> Result<Self> {
        if batch_count == 0 || num_qubits < 11 || num_qubits >= usize::BITS as usize - 4 {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "invalid batched GPU shape: num_qubits={num_qubits}, batch_count={batch_count}"
                ),
            });
        }
        let per_state = 2usize << num_qubits;
        let total = per_state.checked_mul(batch_count).ok_or_else(|| {
            crate::error::PrismError::InvalidParameter {
                message: format!(
                    "batched GPU allocation overflow for num_qubits={num_qubits}, batch_count={batch_count}"
                ),
            }
        })?;
        let buffer = GpuBuffer::<f64>::alloc_zeros(context.device(), total)?;
        Ok(Self {
            context,
            buffer,
            num_qubits,
            batch_count,
        })
    }

    pub(crate) fn batch_count(&self) -> usize {
        self.batch_count
    }

    pub(crate) fn copy_slot_from_state(&mut self, slot: usize, src: &GpuState) -> Result<()> {
        assert!(slot < self.batch_count && src.num_qubits() == self.num_qubits);
        let per_state = 2usize << self.num_qubits;
        self.buffer.copy_range_from_device(
            self.context.device(),
            slot * per_state,
            src.buffer(),
            0,
            per_state,
        )
    }

    pub(crate) fn copy_slot_to_state(&self, slot: usize, dst: &mut GpuState) -> Result<()> {
        assert!(slot < self.batch_count && dst.num_qubits() == self.num_qubits);
        let per_state = 2usize << self.num_qubits;
        dst.buffer_mut().copy_range_from_device(
            self.context.device(),
            0,
            &self.buffer,
            slot * per_state,
            per_state,
        )?;
        dst.set_pending_norm(1.0);
        Ok(())
    }

    /// Apply every pushed op in `window` across all `batch_count` states in lockstep.
    /// Returns `Ok(false)` without launching if any op is non-tileable.
    pub(crate) fn apply_window(&mut self, window: &mut tiles::Window<'_>) -> Result<bool> {
        window.flush_batched(
            &self.context,
            &mut self.buffer,
            self.num_qubits,
            self.batch_count,
        )
    }
}
