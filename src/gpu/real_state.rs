//! Device real statevector buffer (`2^n` `f64` amplitudes, 8 bytes per amplitude).

use std::sync::Arc;

use crate::error::Result;
use crate::gpu::kernels::real_dense;
use crate::gpu::{GpuBuffer, GpuContext};

/// `pending_norm` threshold above which the deferred normalization factor is folded
/// into device amplitudes so repeated measurement collapses do not underflow or overflow.
const MAX_PENDING_NORM: f64 = 1e32;

/// Device real statevector of `2^num_qubits` `f64` amplitudes.
#[derive(Debug)]
pub(crate) struct GpuRealState {
    context: Arc<GpuContext>,
    buffer: GpuBuffer<f64>,
    num_qubits: usize,
    pending_norm: f64,
    probs_scratch: std::cell::RefCell<Option<GpuBuffer<f64>>>,
    measure_log: Option<GpuBuffer<f64>>,
    norm_in_log: bool,
}

impl GpuRealState {
    /// Allocate a fresh `|0...0>` real state on the device bound to `context`.
    pub(crate) fn new(context: Arc<GpuContext>, num_qubits: usize) -> Result<Self> {
        if num_qubits >= usize::BITS as usize - 3 {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("num_qubits={num_qubits} overflows addressable memory"),
            });
        }
        let len = 1usize << num_qubits;
        let buffer = GpuBuffer::<f64>::alloc_zeros(context.device(), len)?;
        let mut state = Self {
            context: context.clone(),
            buffer,
            num_qubits,
            pending_norm: 1.0,
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        };
        real_dense::launch_set_initial_state(&context, &mut state)?;
        Ok(state)
    }

    /// Allocate a zero-initialized real device buffer without setting amplitude 0 to 1.
    pub(crate) fn alloc_zeros(context: Arc<GpuContext>, num_qubits: usize) -> Result<Self> {
        if num_qubits >= usize::BITS as usize - 3 {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("num_qubits={num_qubits} overflows addressable memory"),
            });
        }
        let len = 1usize << num_qubits;
        let buffer = GpuBuffer::<f64>::alloc_zeros(context.device(), len)?;
        Ok(Self {
            context,
            buffer,
            num_qubits,
            pending_norm: 1.0,
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        })
    }

    /// Reset an existing device buffer of equal width to `|0...0>` in place without
    /// freeing or reallocating device memory.
    pub(crate) fn reset_to_zero(&mut self) -> Result<()> {
        let ctx = self.context.clone();
        self.buffer.zero(ctx.device())?;
        self.pending_norm = 1.0;
        self.norm_in_log = false;
        real_dense::launch_set_initial_state(&ctx, self)
    }

    /// Allocate a device real state initialized from host amplitudes.
    pub(crate) fn from_host_amplitudes(context: Arc<GpuContext>, amps: &[f64]) -> Result<Self> {
        debug_assert!(amps.len().is_power_of_two() && amps.len() >= 2);
        let num_qubits = amps.len().trailing_zeros() as usize;
        let buffer = GpuBuffer::<f64>::from_host(context.device(), amps)?;
        Ok(Self {
            context,
            buffer,
            num_qubits,
            pending_norm: 1.0,
            probs_scratch: std::cell::RefCell::new(None),
            measure_log: None,
            norm_in_log: false,
        })
    }

    pub(crate) fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub(crate) fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    pub(crate) fn buffer(&self) -> &GpuBuffer<f64> {
        &self.buffer
    }

    pub(crate) fn buffer_mut(&mut self) -> &mut GpuBuffer<f64> {
        &mut self.buffer
    }

    pub(crate) fn pending_norm(&self) -> f64 {
        debug_assert!(
            !self.norm_in_log,
            "pending_norm read while the measure log owns the active norm"
        );
        self.pending_norm
    }

    pub(crate) fn set_pending_norm(&mut self, norm: f64) {
        self.pending_norm = norm;
    }

    pub(crate) fn scale_pending_norm(&mut self, factor: f64) {
        self.pending_norm *= factor;
    }

    pub(crate) fn probs_scratch(&self) -> std::cell::RefMut<'_, Option<GpuBuffer<f64>>> {
        self.probs_scratch.borrow_mut()
    }

    pub(crate) fn measure_log_slot(&mut self) -> &mut Option<GpuBuffer<f64>> {
        &mut self.measure_log
    }

    pub(crate) fn measure_log(&self) -> Option<&GpuBuffer<f64>> {
        self.measure_log.as_ref()
    }

    pub(crate) fn buffer_and_log_mut(
        &mut self,
    ) -> (&mut GpuBuffer<f64>, Option<&mut GpuBuffer<f64>>) {
        (&mut self.buffer, self.measure_log.as_mut())
    }

    pub(crate) fn norm_in_log(&self) -> bool {
        self.norm_in_log
    }

    pub(crate) fn set_norm_in_log(&mut self, in_log: bool) {
        self.norm_in_log = in_log;
    }

    /// Fold `pending_norm` into device amplitudes when repeated collapses push it above
    /// `MAX_PENDING_NORM`.
    pub(crate) fn fold_pending_norm_if_large(&mut self) -> Result<()> {
        if self.pending_norm > MAX_PENDING_NORM {
            let scale = self.pending_norm;
            let ctx = self.context.clone();
            real_dense::launch_scale_state(&ctx, self, scale)?;
            self.pending_norm = 1.0;
        }
        Ok(())
    }

    /// Download all `2^n` real amplitudes with `pending_norm` applied.
    pub(crate) fn download_amplitudes(&self) -> Result<Vec<f64>> {
        let len = 1usize << self.num_qubits;
        let mut out = vec![0.0_f64; len];
        self.buffer.copy_to_host(self.context.device(), &mut out)?;
        if self.pending_norm != 1.0 {
            let s = self.pending_norm;
            for v in &mut out {
                *v *= s;
            }
        }
        Ok(out)
    }
}
