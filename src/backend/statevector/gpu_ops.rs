//! GPU-resident execution and measurement paths for [`StatevectorBackend`].

use std::sync::Arc;

use num_complex::Complex64;

use super::*;
use crate::backend::Backend;
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;
use crate::gpu::{GpuContext, GpuState};

/// Reject a device statevector that cannot fit the currently free VRAM.
///
/// Guards the hard GPU path before the allocation is attempted, so an
/// over-VRAM circuit surfaces a budget error naming the request and the free
/// memory instead of the raw driver failure. A context that cannot report
/// free memory (stub device) falls through to the allocation attempt, whose
/// own error stays authoritative; so does a lost race against another process
/// allocating between this check and the allocation.
#[cfg(feature = "gpu")]
pub(super) fn check_device_budget(
    context: &GpuContext,
    num_qubits: usize,
) -> crate::error::Result<()> {
    let needed = (num_qubits < usize::BITS as usize - 4)
        .then(|| (1usize << num_qubits) * crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE);
    context.require_device_bytes(
        "statevector-gpu",
        format!("the {num_qubits}-qubit state on the device"),
        needed,
    )
}

impl StatevectorBackend {
    /// Opt into GPU acceleration using the given shared execution context.
    ///
    /// When set, [`Backend::init`] allocates a device-resident state instead of a host
    /// `Vec<Complex64>` and gate application routes through GPU kernels. A device
    /// allocation failure is propagated as an error.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu_context = Some(context);
        self
    }

    /// Opt into GPU acceleration but fall back to the host state if the device
    /// allocation fails at [`Backend::init`], instead of erroring. Used by the
    /// `Auto` GPU dispatch path, where an unfit or racing device must degrade to
    /// CPU rather than surface a failure.
    #[cfg(feature = "gpu")]
    pub fn with_gpu_auto(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu_context = Some(context);
        self.gpu_soft = true;
        self
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn init_gpu_zeros(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        let ctx = self
            .gpu_context
            .as_ref()
            .expect("init_gpu_zeros requires a GPU context")
            .clone();
        self.num_qubits = num_qubits;
        self.state.clear();
        self.classical_bits = vec![false; num_classical_bits];
        self.pending_norm = 1.0;
        self.pinned.disable();
        self.measure_defer = None;
        if let Some(existing) = self.gpu_state.as_mut()
            && existing.num_qubits() == num_qubits
        {
            existing.reset_all_zeros()?;
            return Ok(());
        }
        self.gpu_state = None;
        self.gpu_state = Some(GpuState::alloc_zeros(ctx, num_qubits)?);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_buffer(&self) -> Option<&crate::gpu::GpuBuffer<f64>> {
        self.gpu_state.as_ref().map(|g| g.buffer())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_buffer_mut(&mut self) -> Option<&mut crate::gpu::GpuBuffer<f64>> {
        self.pinned.clear();
        self.gpu_state.as_mut().map(|g| g.buffer_mut())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn apply_gpu(&mut self, instruction: &Instruction) -> Result<()> {
        debug_assert!(
            self.gpu_state.is_some(),
            "apply_gpu called without gpu_state (callers must check self.gpu_state.is_some() first)"
        );
        // Every instruction routes to a kernel once `gpu_state` is Some: an
        // explicit `with_gpu(ctx)` skips the dispatch-level crossover, which
        // `BackendKind::StatevectorGpu` applies per sub-block through
        // `gpu_min_qubits()`. Multi2q launches one kernel per subgate.
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate_gpu(gate, targets),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                if self.measure_defer.is_some() {
                    self.measure_logged_gpu(*qubit, Some(*classical_bit))
                } else {
                    self.apply_measure_gpu(*qubit, *classical_bit)
                }
            }
            Instruction::Reset { qubit } => {
                if self.measure_defer.is_some() {
                    self.measure_logged_gpu(*qubit, None)
                } else {
                    self.apply_reset_gpu(*qubit)
                }
            }
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => {
                self.sync_measure_log()?;
                Err(crate::backend::save_not_applied("Statevector", label))
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                self.sync_measure_log()?;
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate_gpu(gate, targets)
                } else {
                    Ok(())
                }
            }
            Instruction::Region(region) => {
                // A region's control flow reads classical bits between its own
                // instructions, so it runs with every readback immediate.
                self.sync_measure_log()?;
                let deferred = self.measure_defer.take();
                let result = self.apply_region(region);
                self.measure_defer = deferred;
                result
            }
        }
    }

    /// Measure (or, with no classical bit, reset) `qubit` with the outcome left in the
    /// device log; [`Self::sync_measure_log`] reads it back.
    #[cfg(feature = "gpu")]
    pub(super) fn measure_logged_gpu(
        &mut self,
        qubit: usize,
        classical_bit: Option<usize>,
    ) -> Result<()> {
        use rand::RngExt;
        let u: f64 = self.rng.random();
        if self
            .measure_defer
            .as_ref()
            .expect("measure_logged_gpu called outside a deferred run")
            .is_full()
        {
            self.sync_measure_log()?;
        }
        let slot = self
            .measure_defer
            .as_mut()
            .expect("measure_logged_gpu called outside a deferred run")
            .push(classical_bit);
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("measure_logged_gpu called without gpu_state");
        let ctx = gpu.context().clone();
        crate::gpu::kernels::dense::measure_logged(
            &ctx,
            gpu,
            qubit,
            slot,
            u,
            classical_bit.is_none(),
        )?;
        if classical_bit.is_none() {
            self.pinned.pin(qubit, false);
        } else {
            self.pinned
                .unpin(if qubit < 64 { 1u64 << qubit } else { 0 });
        }
        if self
            .measure_defer
            .as_ref()
            .is_some_and(crate::gpu::MeasureDefer::is_full)
        {
            self.sync_measure_log()?;
        }
        Ok(())
    }

    /// Read back the outcomes and norm of the measurements decided on the device since
    /// the last readback, so classical bits and `pending_norm` are current.
    #[cfg(feature = "gpu")]
    pub(super) fn sync_measure_log(&mut self) -> Result<()> {
        let Some(defer) = self.measure_defer.as_mut() else {
            return Ok(());
        };
        if defer.is_empty() {
            return Ok(());
        }
        let slots = defer.len();
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("sync_measure_log called without gpu_state");
        let ctx = gpu.context().clone();
        let outcomes = crate::gpu::kernels::dense::read_measure_log(&ctx, gpu, slots)?;
        defer.drain_into(&mut self.classical_bits, outcomes);
        gpu.fold_pending_norm_if_large()?;
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn dispatch_gate_gpu(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        if matches!(gate, Gate::Cx) && self.pinned.is_pinned_zero(targets[0]) {
            return Ok(());
        }
        self.pinned.unpin(pinned::gate_moved_mask(gate, targets));
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("dispatch_gate_gpu called without gpu_state");
        Self::dispatch_gate_on_device(gpu, gate, targets)
    }

    /// Apply one device instruction run, lowering its gates through
    /// [`crate::gpu::tiles`]; measurements, resets, conditionals, regions and saves
    /// flush the lowered window and apply in place.
    #[cfg(feature = "gpu")]
    pub(crate) fn apply_tiled_gpu(&mut self, instructions: &[Instruction]) -> Result<()> {
        let mut window = crate::gpu::tiles::Window::default();
        for instruction in instructions {
            match instruction {
                Instruction::Gate { gate, targets } => {
                    window.push(gate, targets, self.num_qubits)?
                }
                Instruction::Barrier { .. } => {}
                _ => {
                    self.flush_window(&mut window)?;
                    self.apply(instruction)?;
                }
            }
        }
        self.flush_window(&mut window)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn flush_window(
        &mut self,
        window: &mut crate::gpu::tiles::Window<'_>,
    ) -> Result<()> {
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("flush_window called without gpu_state");
        let (pm, pv) = self.pinned.raw_parts_mut();
        window.flush_pinned(gpu, pm, pv, Self::dispatch_gate_on_device)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn dispatch_gate_on_device(
        gpu: &mut GpuState,
        gate: &Gate,
        targets: &[usize],
    ) -> Result<()> {
        use crate::gpu::kernels::dense as k;

        let ctx = gpu.context().clone();

        match gate {
            Gate::Rzz(theta) => k::launch_apply_rzz(&ctx, gpu, targets[0], targets[1], *theta),
            Gate::Cx => k::launch_apply_cx(&ctx, gpu, targets[0], targets[1]),
            Gate::Cz => k::launch_apply_cz(&ctx, gpu, targets[0], targets[1]),
            Gate::Swap => k::launch_apply_swap(&ctx, gpu, targets[0], targets[1]),
            Gate::Cu(mat) => {
                if let Some(phase) = gate.controlled_phase() {
                    k::launch_apply_cu_phase(&ctx, gpu, targets[0], targets[1], phase)
                } else {
                    k::launch_apply_cu(&ctx, gpu, targets[0], targets[1], **mat)
                }
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                let controls = &targets[..num_ctrl];
                let target = targets[num_ctrl];
                if let Some(phase) = gate.controlled_phase() {
                    k::launch_apply_mcu_phase(&ctx, gpu, controls, target, phase)
                } else {
                    k::launch_apply_mcu(&ctx, gpu, controls, target, data.mat)
                }
            }
            Gate::BatchPhase(data) => {
                let control = targets[0];
                k::launch_apply_batch_phase(&ctx, gpu, control, &data.phases)
            }
            Gate::BatchRzz(data) => k::launch_apply_batch_rzz(&ctx, gpu, &data.edges),
            Gate::DiagonalBatch(data) => k::launch_apply_diagonal_batch(&ctx, gpu, &data.entries),
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => k::launch_apply_qft_block(
                &ctx,
                gpu,
                *start as usize,
                *num as usize,
                *inverse,
                *swaps,
                *big_endian,
            ),
            Gate::PauliRot(data) => {
                k::launch_apply_pauli_rot(&ctx, gpu, data.theta, targets, &data.axes)
            }
            Gate::MultiPauliRot(data) => {
                for &(xmask, zmask, theta) in data.rotations() {
                    k::launch_apply_pauli_rot_masks(&ctx, gpu, xmask as u64, zmask as u64, theta)?;
                }
                Ok(())
            }
            Gate::Unitary(data) => k::launch_apply_unitary_nq(&ctx, gpu, targets, data.matrix()),
            Gate::MultiFused(data) => {
                if data.all_diagonal {
                    k::launch_apply_multi_fused_diagonal(&ctx, gpu, &data.gates)
                } else {
                    k::launch_apply_multi_fused_nondiag(&ctx, gpu, &data.gates)
                }
            }
            Gate::Fused2q(mat) => k::launch_apply_matrix_2q(&ctx, gpu, targets[0], targets[1], mat),
            Gate::Multi2q(data) => {
                for (q0, q1, mat) in &data.gates {
                    k::launch_apply_matrix_2q(&ctx, gpu, *q0, *q1, mat)?;
                }
                Ok(())
            }
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Fused(_) => {
                let mat = gate.matrix_2x2();
                if gate.is_diagonal_1q() {
                    k::launch_apply_diagonal_1q(&ctx, gpu, targets[0], mat[0][0], mat[1][1])
                } else {
                    k::launch_apply_gate_1q(&ctx, gpu, targets[0], mat)
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    pub(super) fn apply_measure_gpu(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        use crate::gpu::kernels::dense as k;
        use rand::RngExt;

        let gpu = self
            .gpu_state
            .as_mut()
            .expect("apply_measure_gpu called without gpu_state");
        let ctx = gpu.context().clone();

        let prob_one = k::measure_prob_one(&ctx, gpu, qubit)?;
        let u: f64 = self.rng.random();
        let outcome = u < prob_one;
        self.classical_bits[classical_bit] = outcome;

        k::measure_collapse(&ctx, gpu, qubit, outcome)?;

        let inv_sqrt = crate::backend::measurement_inv_norm(outcome, prob_one);
        gpu.scale_pending_norm(inv_sqrt);
        gpu.fold_pending_norm_if_large()?;
        self.pinned.pin(qubit, outcome);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn apply_reset_gpu(&mut self, qubit: usize) -> Result<()> {
        use crate::gpu::kernels::dense as k;
        use rand::RngExt;

        let gpu = self
            .gpu_state
            .as_mut()
            .expect("apply_reset_gpu called without gpu_state");
        let ctx = gpu.context().clone();

        let prob_one = k::measure_prob_one(&ctx, gpu, qubit)?;
        let u: f64 = self.rng.random();
        let outcome = u < prob_one;

        let gpu = self
            .gpu_state
            .as_mut()
            .expect("apply_reset_gpu called without gpu_state");
        k::measure_collapse(&ctx, gpu, qubit, outcome)?;
        let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);
        gpu.scale_pending_norm(inv_norm);
        gpu.fold_pending_norm_if_large()?;

        if outcome {
            self.dispatch_gate_gpu(&Gate::X, &[qubit])?;
        }
        self.pinned.pin(qubit, false);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn apply_1q_matrix_gpu(
        &mut self,
        qubit: usize,
        matrix: &[[Complex64; 2]; 2],
    ) -> Result<()> {
        use crate::gpu::kernels::dense as k;

        let gpu = self
            .gpu_state
            .as_mut()
            .expect("apply_1q_matrix_gpu called without gpu_state");
        let ctx = gpu.context().clone();

        let is_diagonal = matrix[0][1].norm() < 1e-14 && matrix[1][0].norm() < 1e-14;
        if is_diagonal {
            k::launch_apply_diagonal_1q(&ctx, gpu, qubit, matrix[0][0], matrix[1][1])
        } else {
            let res = k::launch_apply_gate_1q(&ctx, gpu, qubit, *matrix);
            self.pinned
                .unpin(if qubit < 64 { 1u64 << qubit } else { 0 });
            res
        }
    }

    #[cfg(feature = "gpu")]
    pub(super) fn project_qubit_gpu(
        &mut self,
        qubit: usize,
        outcome: bool,
        normalize: bool,
    ) -> Result<f64> {
        use crate::gpu::kernels::dense as k;

        self.sync_measure_log()?;
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("project_qubit_gpu called without gpu_state");
        let ctx = gpu.context().clone();
        let prob_one = k::measure_prob_one(&ctx, gpu, qubit)?;
        let prob = if outcome {
            prob_one
        } else {
            (1.0 - prob_one).max(0.0)
        };
        if !prob.is_finite() || prob <= crate::backend::validate::PROJECT_ZERO_EPS {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "impossible postselection: qubit {qubit} has probability {prob:.3e} for outcome {}",
                    usize::from(outcome)
                ),
            });
        }
        k::measure_collapse(&ctx, gpu, qubit, outcome)?;
        if normalize {
            gpu.scale_pending_norm(1.0 / prob.sqrt());
            gpu.fold_pending_norm_if_large()?;
        }
        self.pinned.pin(qubit, outcome);
        Ok(prob)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn measure_qubit_gpu(&mut self, qubit: usize) -> Result<bool> {
        use crate::gpu::kernels::dense as k;
        use rand::RngExt;

        self.sync_measure_log()?;
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("measure_qubit_gpu called without gpu_state");
        let ctx = gpu.context().clone();
        let prob_one = k::measure_prob_one(&ctx, gpu, qubit)?;
        let outcome = self.rng.random::<f64>() < prob_one;
        k::measure_collapse(&ctx, gpu, qubit, outcome)?;
        gpu.scale_pending_norm(crate::backend::measurement_inv_norm(outcome, prob_one));
        gpu.fold_pending_norm_if_large()?;
        self.pinned.pin(qubit, outcome);
        Ok(outcome)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn normalize_state_gpu(&mut self) -> Result<f64> {
        use crate::gpu::kernels::dense as k;

        self.sync_measure_log()?;
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("normalize_state_gpu called without gpu_state");
        let ctx = gpu.context().clone();
        let rdm = k::reduced_density_matrix_1q(&ctx, gpu, 0)?;
        let norm_sq = rdm[0][0].re + rdm[1][1].re;
        if !norm_sq.is_finite() || norm_sq <= crate::backend::validate::PROJECT_ZERO_EPS {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("cannot normalize GPU state with squared norm {norm_sq:.3e}"),
            });
        }
        gpu.scale_pending_norm(1.0 / norm_sq.sqrt());
        gpu.fold_pending_norm_if_large()?;
        Ok(norm_sq)
    }

    /// Duplicate the active device state into a standalone device buffer (D2D, zero PCIe).
    #[cfg(feature = "gpu")]
    pub(crate) fn duplicate_gpu_buffer(
        &mut self,
        label: &str,
    ) -> Result<(Arc<GpuContext>, crate::gpu::GpuBuffer<f64>, f64)> {
        self.sync_measure_log()?;
        let gpu = self
            .gpu_state
            .as_ref()
            .expect("duplicate_gpu_buffer called without gpu_state");
        let ctx = gpu.context().clone();
        let len = gpu.buffer().len();
        let bytes = len.checked_mul(std::mem::size_of::<f64>());
        ctx.require_device_bytes(label, format!("a {len}-f64 device state copy"), bytes)?;
        let mut copy = crate::gpu::GpuBuffer::<f64>::alloc_zeros(ctx.device(), len)?;
        copy.copy_from_device(ctx.device(), gpu.buffer())?;
        Ok((ctx, copy, gpu.pending_norm()))
    }

    /// Overwrite the active device buffer in place from `src` (D2D, zero reallocation).
    #[cfg(feature = "gpu")]
    pub(crate) fn restore_gpu_buffer(
        &mut self,
        src: &crate::gpu::GpuBuffer<f64>,
        pending_norm: f64,
    ) -> Result<()> {
        self.measure_defer = None;
        self.pinned.clear();
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("restore_gpu_buffer called without gpu_state");
        let ctx = gpu.context().clone();
        gpu.buffer_mut().copy_from_device(ctx.device(), src)?;
        gpu.set_pending_norm(pending_norm);
        Ok(())
    }

    /// Construct a fresh device-resident statevector from a standalone device buffer.
    #[cfg(feature = "gpu")]
    pub(crate) fn init_from_gpu_buffer(
        &mut self,
        ctx: Arc<GpuContext>,
        src: &crate::gpu::GpuBuffer<f64>,
        num_qubits: usize,
        pending_norm: f64,
    ) -> Result<()> {
        let bytes = src.len().checked_mul(std::mem::size_of::<f64>());
        ctx.require_device_bytes(
            "Session",
            format!("a {num_qubits}-qubit device state"),
            bytes,
        )?;
        let mut gpu = GpuState::alloc_zeros(ctx.clone(), num_qubits)?;
        gpu.buffer_mut().copy_from_device(ctx.device(), src)?;
        gpu.set_pending_norm(pending_norm);
        self.num_qubits = num_qubits;
        self.state.clear();
        self.classical_bits.clear();
        self.pending_norm = 1.0;
        self.pinned.disable();
        self.measure_defer = None;
        self.gpu_context = Some(ctx);
        self.gpu_state = Some(gpu);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(super) fn gpu_memory_usage_bytes(&self) -> usize {
        self.gpu_state
            .as_ref()
            .map_or(0, |g| g.buffer().len() * std::mem::size_of::<f64>())
    }
}
