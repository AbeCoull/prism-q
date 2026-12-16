//! Full state-vector simulation backend.
//!
//! Stores the complete 2^n amplitude vector and applies gates via direct
//! index manipulation. This is the reference backend. The qubit cap is derived
//! from detected system memory at dispatch time; `PRISM_MAX_SV_QUBITS`
//! overrides it.
//!
//! # Memory layout
//!
//! State is a contiguous `Vec<Complex64>` of length 2^n, indexed by computational
//! basis state in standard binary order (qubit 0 = least significant bit).
//!
//! # Gate support
//!
//! The full gate set, including MCU, every fused or batched variant, a native
//! `Gate::QftBlock` kernel (on the CPU path for blocks starting at qubit 0, on the
//! device for any range), and native `Gate::Unitary` and `Gate::PauliRot` kernels
//! on both host and device.
//!
//! # When to prefer this backend
//!
//! - Exact amplitudes for arbitrary circuits within the memory cap.
//! - Dense entanglement, where structured backends lose their advantage.
//! - Reference results when validating other backends.
//!
//! # When NOT to use this backend
//!
//! - Qubit counts past the memory cap (dispatch picks sparse or MPS instead).
//! - Clifford-only circuits, where the stabilizer tableau is exact at any size.
//! - Non-entangling or sparse-entanglement circuits, where product or factored
//!   states are exponentially cheaper.
//!
//! # Hot-path design
//!
//! - Single-qubit gates: iterate 2^(n-1) pairs with stride 2^target.
//! - CX/CZ/SWAP: specialized routines avoid materializing a 4×4 matrix.
//! - QFT twiddle tables allocate once outside the per-amplitude loop and are
//!   bounded by cache policy.
//!
//! # Threading and SIMD
//!
//! The pair-iteration loops are embarrassingly parallel. With the `parallel`
//! feature at `PARALLEL_THRESHOLD_QUBITS` (15) and above, each kernel splits
//! across Rayon with `par_chunks_mut` / `split_at_mut`; a few hot kernels use
//! raw pointers after proving disjoint access.
//!
//! The single-qubit kernel runs through the shared `simd` module: matrix
//! entries are precomputed as broadcast pairs `[re, re]` / `[im, im]`, and
//! runtime dispatch picks AVX2+FMA (256-bit), FMA (128-bit), SSE2, or scalar.
//! Two-qubit gate and measurement loops use the SIMD bulk helpers
//! (`negate_slice`, `swap_slices`, `norm_sqr_sum`, `zero_slice`).

pub(crate) mod kernels;
pub(crate) mod schedule;
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) mod sweeps;
#[cfg(test)]
mod tests;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "gpu")]
use std::sync::Arc;

use crate::backend::{Backend, dense_statevector_len, statevector_probability_len};
use crate::backend::{reduced_density, schmidt, simd};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;
use crate::limits::{LimitKnob, ResolvedLimits};
use crate::pauli::PauliTerm;

#[cfg(feature = "gpu")]
use crate::gpu::{GpuContext, GpuState};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use super::{MIN_PAR_ELEMS, SendPtr};

/// Width from which `init` zeroes the state with the thread pool, which spreads the first
/// touch of every page of a fresh buffer: 157 ms to 63 ms at 26 qubits. At 16 qubits
/// waking the pool cost more than the fill and read +6% on a loop of fresh runs.
/// Under miri the floor and chunk drop so `tests/determinism.rs` exercises the parallel
/// zeroing path at its reduced widths.
#[cfg(all(feature = "parallel", not(miri)))]
const PARALLEL_INIT_QUBITS: usize = 20;
#[cfg(all(feature = "parallel", miri))]
const PARALLEL_INIT_QUBITS: usize = 6;

/// Amplitudes one pool task zeroes on `init`, 1 MiB.
#[cfg(all(feature = "parallel", not(miri)))]
const INIT_ZERO_CHUNK: usize = 1 << 16;
#[cfg(all(feature = "parallel", miri))]
const INIT_ZERO_CHUNK: usize = 16;

/// `pending_norm` past which a no-jump damping branch folds it into the amplitudes.
/// Each branch shrinks the `|1>` half and grows the deferred norm, so a long
/// trajectory would otherwise walk its amplitudes toward the subnormal range.
const MAX_PENDING_NORM: f64 = 1e32;

/// Partial sums for a 1q reduced density matrix: `(p0, p1, r)` over the halves of
/// one `2 * 2^qubit` block, or matching tiles of them, with `lo` holding the qubit-0
/// amplitudes.
#[inline(always)]
pub(super) fn rdm_pair_sums(lo: &[Complex64], hi: &[Complex64]) -> (f64, f64, Complex64) {
    let mut p0 = 0.0f64;
    let mut p1 = 0.0f64;
    let mut r = Complex64::new(0.0, 0.0);
    for (&a0, &a1) in lo.iter().zip(hi.iter()) {
        p0 += a0.norm_sqr();
        p1 += a1.norm_sqr();
        r += a1 * a0.conj();
    }
    (p0, p1, r)
}

/// Sum of `(p0, p1, r)` triples, the reduction [`rdm_pair_sums`] folds under.
#[inline(always)]
pub(super) fn rdm_sum_add(
    a: (f64, f64, Complex64),
    b: (f64, f64, Complex64),
) -> (f64, f64, Complex64) {
    (a.0 + b.0, a.1 + b.1, a.2 + b.2)
}

/// Reject a device statevector that cannot fit the currently free VRAM.
///
/// Guards the hard GPU path before the allocation is attempted, so an
/// over-VRAM circuit surfaces a budget error naming the request and the free
/// memory instead of the raw driver failure. A context that cannot report
/// free memory (stub device) falls through to the allocation attempt, whose
/// own error stays authoritative; so does a lost race against another process
/// allocating between this check and the allocation.
#[cfg(feature = "gpu")]
fn check_device_budget(context: &GpuContext, num_qubits: usize) -> crate::error::Result<()> {
    let needed = (num_qubits < usize::BITS as usize - 4)
        .then(|| (1usize << num_qubits) * crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE);
    context.require_device_bytes(
        "statevector-gpu",
        format!("the {num_qubits}-qubit state on the device"),
        needed,
    )
}

pub struct StatevectorBackend {
    pub(crate) num_qubits: usize,
    pub(crate) state: Vec<Complex64>,
    pub(crate) classical_bits: Vec<bool>,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) pending_norm: f64,
    pub(crate) batch_tables: kernels::BatchTableScratch,
    pub(crate) limits: ResolvedLimits,
    schedule: schedule::Schedule,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<GpuContext>>,
    #[cfg(feature = "gpu")]
    gpu_state: Option<GpuState>,
    #[cfg(feature = "gpu")]
    gpu_soft: bool,
    /// Classical bit of each measurement decided on the device since the last readback
    /// (`None` for a reset), while an instruction run defers its readbacks.
    #[cfg(feature = "gpu")]
    measure_defer: Option<crate::gpu::MeasureDefer>,
}

/// Kill switch for the native `QftBlock` FFT path and the QFT recognition that feeds it.
///
/// Set `PRISM_NO_QFT_BLOCK=1` (or `true`) to force textbook expansion for A/B runs.
#[inline]
fn qft_block_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !crate::env_knobs::bool_knob("PRISM_NO_QFT_BLOCK", false))
}

impl StatevectorBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            state: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            pending_norm: 1.0,
            batch_tables: kernels::BatchTableScratch::default(),
            limits: *limits,
            schedule: schedule::Schedule::default(),
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_state: None,
            #[cfg(feature = "gpu")]
            gpu_soft: false,
            #[cfg(feature = "gpu")]
            measure_defer: None,
        }
    }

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
        self.gpu_state.as_mut().map(|g| g.buffer_mut())
    }

    #[cfg(feature = "gpu")]
    fn apply_gpu(&mut self, instruction: &Instruction) -> Result<()> {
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
    fn measure_logged_gpu(&mut self, qubit: usize, classical_bit: Option<usize>) -> Result<()> {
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
    fn sync_measure_log(&mut self) -> Result<()> {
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
    fn dispatch_gate_gpu(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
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
    fn flush_window(&mut self, window: &mut crate::gpu::tiles::Window<'_>) -> Result<()> {
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("flush_window called without gpu_state");
        window.flush(gpu, Self::dispatch_gate_on_device)
    }

    #[cfg(feature = "gpu")]
    fn dispatch_gate_on_device(gpu: &mut GpuState, gate: &Gate, targets: &[usize]) -> Result<()> {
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
    fn apply_measure_gpu(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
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
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn apply_reset_gpu(&mut self, qubit: usize) -> Result<()> {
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
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn apply_1q_matrix_gpu(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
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
            k::launch_apply_gate_1q(&ctx, gpu, qubit, *matrix)
        }
    }

    /// Read-only access to the raw amplitude vector.
    ///
    /// After measurements, amplitudes may be un-normalized due to deferred
    /// normalization. Call [`export_statevector`](Self::export_statevector)
    /// for a properly normalized copy.
    pub fn state_vector(&self) -> &[Complex64] {
        &self.state
    }

    /// Ensure the host state buffer is sized for `num_qubits` and return it for in-place
    /// overwrite, reusing the existing allocation when the width matches.
    pub(crate) fn ensure_host_state_mut(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<&mut [Complex64]> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();
        crate::backend::check_state_allocation(
            "statevector",
            num_qubits,
            self.limits.statevector_qubits,
            LimitKnob::StatevectorQubits,
        )?;
        self.pending_norm = 1.0;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        #[cfg(feature = "gpu")]
        {
            self.gpu_state = None;
            self.measure_defer = None;
        }
        let dim = 1usize << num_qubits;
        if self.state.len() != dim {
            self.num_qubits = 0;
            self.state.clear();
            crate::backend::reserve_dense_output(
                &mut self.state,
                dim,
                "Statevector",
                "host state buffer",
            )?;
            self.state.resize(dim, Complex64::new(0.0, 0.0));
        }
        self.num_qubits = num_qubits;
        Ok(&mut self.state)
    }

    /// Copy `src` into this backend's host state buffer in place, reusing its allocation.
    pub(crate) fn load_host_state_in_place(
        &mut self,
        src: &[Complex64],
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        let dst = self.ensure_host_state_mut(num_qubits, num_classical_bits)?;
        debug_assert_eq!(dst.len(), src.len());
        #[cfg(feature = "parallel")]
        if num_qubits >= PARALLEL_INIT_QUBITS {
            dst.par_chunks_mut(INIT_ZERO_CHUNK)
                .zip(src.par_chunks(INIT_ZERO_CHUNK))
                .for_each(|(d, s)| d.copy_from_slice(s));
            return Ok(());
        }
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Borrow the underlying host amplitude slice mutably, flushing any deferred
    /// measurement norm first.
    pub(crate) fn state_vector_mut(&mut self) -> &mut [Complex64] {
        self.fold_pending_norm();
        &mut self.state
    }

    pub(crate) fn probability_scale(&self) -> f64 {
        self.pending_norm * self.pending_norm
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn pending_norm(&self) -> f64 {
        self.pending_norm
    }

    /// Overwrite this host state from a raw amplitude slice and pending norm,
    /// reusing the allocation without validation.
    #[cfg(feature = "parallel")]
    pub(crate) fn copy_from_host_slice(
        &mut self,
        src: &[Complex64],
        num_qubits: usize,
        pending_norm: f64,
    ) {
        self.num_qubits = num_qubits;
        self.pending_norm = pending_norm;
        self.state.resize(src.len(), Complex64::new(0.0, 0.0));
        self.state.copy_from_slice(src);
    }

    /// Draw a single computational-basis outcome from the host state using an
    /// early-exit linear CDF scan (zero allocation).
    pub(crate) fn sample_born_single(&self, u: f64) -> usize {
        let scale = self.pending_norm * self.pending_norm;
        let target = u.clamp(0.0, 1.0 - f64::EPSILON);
        let mut cum = 0.0;
        let last = self.state.len().saturating_sub(1);
        for (idx, amp) in self.state.iter().enumerate() {
            cum += amp.norm_sqr() * scale;
            if cum >= target {
                return idx;
            }
        }
        last
    }

    /// Apply a local Pauli measurement basis rotation layer (`X` -> `H`,
    /// `Y` -> `H Sdg`, `Z` -> identity) to the host or device state using the
    /// backend's native 1q kernels without circuit validation or fusion.
    pub(crate) fn apply_local_pauli_layer(
        &mut self,
        basis_x: &[u64],
        basis_z: &[u64],
    ) -> Result<()> {
        let n = self.num_qubits;
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let h_mat = [
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(inv_sqrt2, 0.0),
            ],
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(-inv_sqrt2, 0.0),
            ],
        ];
        // H * Sdg = (1/sqrt(2)) [[1, -i], [1, i]]
        let h_sdg_mat = [
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(0.0, -inv_sqrt2),
            ],
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(0.0, inv_sqrt2),
            ],
        ];

        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            let mut insts = Vec::with_capacity(n);
            for q in 0..n {
                let word = q / 64;
                let mask = 1u64 << (q % 64);
                match ((basis_x[word] & mask) != 0, (basis_z[word] & mask) != 0) {
                    (true, false) => insts.push(Instruction::Gate {
                        gate: Gate::H,
                        targets: smallvec::smallvec![q],
                    }),
                    (true, true) => {
                        insts.push(Instruction::Gate {
                            gate: Gate::Sdg,
                            targets: smallvec::smallvec![q],
                        });
                        insts.push(Instruction::Gate {
                            gate: Gate::H,
                            targets: smallvec::smallvec![q],
                        });
                    }
                    _ => {}
                }
            }
            if !insts.is_empty() {
                self.apply_instructions(&insts)?;
            }
            return Ok(());
        }

        // Batch 1q rotations through MultiFused when tiled 1q pays off, or apply
        // directly via SIMD 1q kernels for smaller widths.
        if n >= 8 {
            let mut gates = Vec::with_capacity(n);
            for q in 0..n {
                let word = q / 64;
                let mask = 1u64 << (q % 64);
                match ((basis_x[word] & mask) != 0, (basis_z[word] & mask) != 0) {
                    (true, false) => gates.push((q, h_mat)),
                    (true, true) => gates.push((q, h_sdg_mat)),
                    _ => {}
                }
            }
            if !gates.is_empty() {
                let multi = Gate::MultiFused(Box::new(crate::gates::MultiFusedData {
                    gates,
                    all_diagonal: false,
                }));
                self.dispatch_gate(&multi, &[]);
            }
            return Ok(());
        }

        for q in 0..n {
            let word = q / 64;
            let mask = 1u64 << (q % 64);
            match ((basis_x[word] & mask) != 0, (basis_z[word] & mask) != 0) {
                (true, false) => self.apply_1q_matrix(q, &h_mat)?,
                (true, true) => self.apply_1q_matrix(q, &h_sdg_mat)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Overwrite this backend's host state with `source`'s, reusing the amplitude
    /// buffer when it already holds enough. The RNG stays this backend's own.
    pub(crate) fn into_state(self) -> Vec<Complex64> {
        self.state
    }

    pub(crate) fn copy_state_from(&mut self, source: &Self) {
        self.num_qubits = source.num_qubits;
        self.pending_norm = source.pending_norm;
        self.classical_bits.clone_from(&source.classical_bits);
        #[cfg(feature = "parallel")]
        if self.num_qubits >= crate::backend::kernel_parallel_qubits() {
            if self.state.len() != source.state.len() {
                self.state
                    .resize(source.state.len(), Complex64::new(0.0, 0.0));
            }
            self.state
                .par_chunks_mut(MIN_PAR_ELEMS)
                .zip(source.state.par_chunks(MIN_PAR_ELEMS))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            return;
        }
        self.state.clone_from(&source.state);
    }

    /// Copy `source`'s device state into `self` with a device to device transfer,
    /// reusing `self`'s device buffer when it already matches `source`'s width.
    #[cfg(feature = "gpu")]
    pub(crate) fn copy_gpu_state_from(&mut self, source: &Self) -> Result<()> {
        let src = source
            .gpu_state
            .as_ref()
            .expect("copy_gpu_state_from called without source gpu_state");
        self.num_qubits = source.num_qubits;
        self.pending_norm = source.pending_norm;
        self.classical_bits.clone_from(&source.classical_bits);
        self.measure_defer = None;
        match self.gpu_state.as_mut() {
            Some(dst) if dst.num_qubits() == src.num_qubits() => {
                let device = src.context().device();
                dst.buffer_mut().copy_from_device(device, src.buffer())?;
                dst.set_pending_norm(src.pending_norm());
            }
            _ => {
                self.gpu_state = Some(src.duplicate()?);
            }
        }
        Ok(())
    }

    /// Probabilities of the host state, skipping the dense-output cap.
    ///
    /// For a caller whose vector is a working buffer sized by a state it
    /// already holds, where the output cap does not apply: the distributed
    /// backend builds its rank-local sampling CDF from its own slice. Anything
    /// handing the vector back to a user goes through
    /// [`probabilities`](crate::backend::Backend::probabilities).
    pub(crate) fn host_probability_vector(&self) -> Vec<f64> {
        let norm_sq = self.probability_scale();
        let mut probs = vec![0.0_f64; self.state.len()];

        #[cfg(feature = "parallel")]
        if self.num_qubits >= crate::backend::kernel_parallel_qubits() {
            let src_chunks = self.state.par_chunks(MIN_PAR_ELEMS);
            let dst_chunks = probs.par_chunks_mut(MIN_PAR_ELEMS);
            if norm_sq == 1.0 {
                src_chunks.zip(dst_chunks).for_each(|(s, d)| {
                    simd::norm_sqr_to_slice(s, d);
                });
            } else {
                src_chunks.zip(dst_chunks).for_each(|(s, d)| {
                    simd::norm_sqr_to_slice_scaled(s, d, norm_sq);
                });
            }
            return probs;
        }

        if norm_sq == 1.0 {
            simd::norm_sqr_to_slice(&self.state, &mut probs);
        } else {
            simd::norm_sqr_to_slice_scaled(&self.state, &mut probs, norm_sq);
        }
        probs
    }

    /// Whether the amplitudes live in device memory. When true, the host
    /// `state_vector()` slice is empty; read the state through
    /// [`probabilities`](crate::backend::Backend::probabilities) or
    /// [`export_statevector`](crate::backend::Backend::export_statevector).
    #[cfg(feature = "gpu")]
    pub(crate) fn is_gpu_resident(&self) -> bool {
        self.gpu_state.is_some()
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn is_gpu_resident(&self) -> bool {
        false
    }

    /// True when a CUDA context or device buffer is attached (including before `init`).
    #[cfg(feature = "gpu")]
    pub(crate) fn is_gpu_configured(&self) -> bool {
        self.gpu_context.is_some() || self.gpu_state.is_some()
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn is_gpu_configured(&self) -> bool {
        false
    }

    /// `sum_j conj(psi[j ^ xmask]) psi[j] (-1)^{popcount(j & zmask)}` per mask
    /// pair, reduced on the device; `None` when the state lives on the host.
    /// Normalization is applied, so an appended `(0, 0)` mask returns `<psi|psi>`.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_pauli_sums(&self, masks: &[(u64, u64)]) -> Option<Result<Vec<Complex64>>> {
        let gpu = self.gpu_state.as_ref()?;
        Some(crate::gpu::kernels::dense::pauli_sums(
            gpu.context(),
            gpu,
            masks,
        ))
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn gpu_pauli_sums(&self, _masks: &[(u64, u64)]) -> Option<Result<Vec<Complex64>>> {
        None
    }

    /// Group moments on a device-resident state through
    /// [`group_moments`](crate::gpu::kernels::dense::group_moments). `None` when the
    /// state lives on the host or a rotated copy does not fit on the device.
    #[cfg(feature = "gpu")]
    pub(crate) fn group_moments_on_device(
        &self,
        groups: &[(Vec<u64>, Vec<f64>, u64, u64)],
    ) -> Option<Result<Vec<(f64, f64)>>> {
        let gpu = self.gpu_state.as_ref()?;
        crate::gpu::kernels::dense::group_moments(gpu.context(), gpu, groups).transpose()
    }

    /// `(<H>, <H^2>)` of the operator in `table` over the state, on the device when it
    /// lives there, from one pass. See [`crate::backend::pauli_eval::operator_moments`].
    pub(crate) fn operator_moments(
        &self,
        table: &crate::observable::OperatorTable,
    ) -> Result<(f64, f64)> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            return crate::gpu::kernels::dense::operator_moments(gpu.context(), gpu, table);
        }
        Ok(crate::backend::pauli_eval::operator_moments(
            self.state_vector(),
            table,
        ))
    }

    /// One state index per ascending uniform, walked on the device through
    /// [`sample_sorted`](crate::gpu::kernels::dense::sample_sorted). `None` when the
    /// state lives on the host or the device declines.
    #[cfg(feature = "gpu")]
    pub(crate) fn sample_sorted_on_device(&self, sorted: &[f64]) -> Result<Option<Vec<u32>>> {
        match self.gpu_state.as_ref() {
            Some(gpu) => crate::gpu::kernels::dense::sample_sorted(gpu.context(), gpu, sorted),
            None => Ok(None),
        }
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn sample_sorted_on_device(&self, _sorted: &[f64]) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }

    /// Whether terminal sampling of `num_shots` takes the device walk: the state lives on
    /// the device and the walk passes
    /// [`walk_moves_fewer_bytes`](crate::gpu::kernels::dense::walk_moves_fewer_bytes).
    #[cfg(feature = "gpu")]
    pub(crate) fn walks_on_device(&self, num_shots: usize) -> bool {
        self.gpu_state.as_ref().is_some_and(|gpu| {
            crate::gpu::kernels::dense::walk_moves_fewer_bytes(gpu.num_qubits(), num_shots)
        })
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn walks_on_device(&self, _num_shots: usize) -> bool {
        false
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn group_moments_on_device(
        &self,
        _groups: &[(Vec<u64>, Vec<f64>, u64, u64)],
    ) -> Option<Result<Vec<(f64, f64)>>> {
        None
    }

    /// [`pauli_expectations_from_masks`](crate::backend::pauli_eval::pauli_expectations_from_masks)
    /// evaluated on a device-resident state: one reduction launch over every
    /// mask plus an appended identity mask that supplies the norm, so nothing
    /// but `16 * (masks.len() + 1)` bytes leaves the card. `None` when the
    /// state lives on the host.
    pub(crate) fn pauli_expectations_on_device(
        &self,
        masks: &[(usize, usize, u32)],
    ) -> Option<Result<Vec<f64>>> {
        if !self.is_gpu_resident() {
            return None;
        }
        let request: Vec<(u64, u64)> = masks
            .iter()
            .map(|&(xmask, zmask, _)| (xmask as u64, zmask as u64))
            .chain(std::iter::once((0, 0)))
            .collect();
        let sums = match self.gpu_pauli_sums(&request)? {
            Ok(sums) => sums,
            Err(e) => return Some(Err(e)),
        };
        let norm = sums[masks.len()].re;
        if norm == 0.0 {
            return Some(Ok(vec![0.0; masks.len()]));
        }
        Some(Ok(masks
            .iter()
            .zip(&sums)
            .map(|(&(_, _, num_y), sum)| (sum * crate::observable::i_pow(num_y)).re / norm)
            .collect()))
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_state(&self) -> Option<&GpuState> {
        self.gpu_state.as_ref()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_state_mut(&mut self) -> Option<&mut GpuState> {
        self.gpu_state.as_mut()
    }

    /// Apply a borrowed gate to either the GPU-resident state or the host state.
    #[cfg(feature = "distributed")]
    pub(crate) fn apply_gate_ref(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.dispatch_gate_gpu(gate, targets);
        }
        self.dispatch_gate(gate, targets);
        Ok(())
    }

    /// Multiply every device amplitude by `factor`.
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn gpu_scale_global(&mut self, factor: Complex64) -> Result<()> {
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("gpu_scale_global called without gpu_state");
        let ctx = gpu.context().clone();
        crate::gpu::kernels::dense::launch_apply_diagonal_1q(&ctx, gpu, 0, factor, factor)
    }

    /// Scaled probability mass of `qubit == outcome` on the device (`pending_norm^2` applied).
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn gpu_prob_outcome(&self, qubit: usize, outcome: bool) -> Result<f64> {
        let gpu = self
            .gpu_state
            .as_ref()
            .expect("gpu_prob_outcome called without gpu_state");
        let ctx = gpu.context();
        if outcome {
            crate::gpu::kernels::dense::measure_prob_one(ctx, gpu, qubit)
        } else {
            let rho = crate::gpu::kernels::dense::reduced_density_matrix_1q(ctx, gpu, qubit)?;
            Ok(rho[0][0].re)
        }
    }

    /// Total scaled norm squared of the device shard (`pending_norm^2` applied).
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn gpu_norm_sqr(&self) -> Result<f64> {
        let gpu = self
            .gpu_state
            .as_ref()
            .expect("gpu_norm_sqr called without gpu_state");
        let ctx = gpu.context();
        let rho = crate::gpu::kernels::dense::reduced_density_matrix_1q(ctx, gpu, 0)?;
        Ok(rho[0][0].re + rho[1][1].re)
    }

    /// Collapse a local qubit on the device without updating `pending_norm`.
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn gpu_collapse_local(&mut self, qubit: usize, outcome: bool) -> Result<()> {
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("gpu_collapse_local called without gpu_state");
        let ctx = gpu.context().clone();
        crate::gpu::kernels::dense::measure_collapse(&ctx, gpu, qubit, outcome)
    }

    /// Zero all amplitudes in the device buffer in place.
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn gpu_zero_state(&mut self) -> Result<()> {
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("gpu_zero_state called without gpu_state");
        let ctx = gpu.context().clone();
        gpu.buffer_mut().zero(ctx.device())
    }

    /// Scale the device state's deferred norm and fold it if large.
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn gpu_scale_pending_norm(&mut self, factor: f64) -> Result<()> {
        let gpu = self
            .gpu_state
            .as_mut()
            .expect("gpu_scale_pending_norm called without gpu_state");
        gpu.scale_pending_norm(factor);
        gpu.fold_pending_norm_if_large()
    }

    /// Temporarily move raw device amplitudes into `self.state` and detach `gpu_state`,
    /// returning the detached `GpuState` to restore via [`Self::restore_gpu_from_host`].
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn detach_gpu_to_host(&mut self) -> Result<Option<GpuState>> {
        let Some(gpu) = self.gpu_state.take() else {
            return Ok(None);
        };
        let len = 1usize << self.num_qubits;
        self.state.resize(len, Complex64::new(0.0, 0.0));
        gpu.buffer().copy_to_host(
            gpu.context().device(),
            crate::gpu::complex_as_interleaved_mut(&mut self.state),
        )?;
        self.pending_norm = gpu.pending_norm();
        Ok(Some(gpu))
    }

    /// Upload `self.state` back into `gpu`, reattach it, and clear host storage.
    #[cfg(all(feature = "gpu", feature = "distributed"))]
    pub(crate) fn restore_gpu_from_host(&mut self, mut gpu: GpuState) -> Result<()> {
        let ctx = gpu.context().clone();
        gpu.buffer_mut().copy_from_host(
            ctx.device(),
            crate::gpu::complex_as_interleaved(&self.state),
        )?;
        gpu.set_pending_norm(self.pending_norm);
        self.state.clear();
        self.gpu_state = Some(gpu);
        Ok(())
    }

    fn apply_stream(&mut self, instructions: &[Instruction]) -> crate::error::Result<()> {
        use crate::backend::Backend;
        if !self.is_gpu_resident() && schedule::enabled(self.num_qubits) {
            return self.apply_mixed_schedule(instructions);
        }
        for instruction in instructions {
            self.apply(instruction)?;
        }
        Ok(())
    }

    /// Initialize the backend from a pre-computed state vector.
    ///
    /// Accepts ownership of the amplitude vector, bypassing the default |0...0⟩
    /// initialization. The vector length must be a power of 2. Normalization is
    /// not checked: the adjoint gradient seeds its lambda register with `H|ψ⟩`,
    /// whose norm is not 1, and reads raw amplitudes. A start state coming from
    /// a user goes through
    /// [`init_from_amplitudes`](crate::backend::Backend::init_from_amplitudes),
    /// which validates first.
    pub fn init_from_state(
        &mut self,
        state: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> crate::error::Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        let dim = state.len();
        if !dim.is_power_of_two() || dim < 2 {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "state vector length must be a power of 2 and >= 2, got {}",
                    dim
                ),
            });
        }
        self.num_qubits = dim.trailing_zeros() as usize;
        self.pending_norm = 1.0;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);

        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.clone() {
            self.measure_defer = None;
            self.gpu_state = None;
            if !self.gpu_soft {
                check_device_budget(&ctx, self.num_qubits)?;
            }
            match GpuState::from_host_amplitudes(ctx, &state) {
                Ok(gpu) => {
                    self.state.clear();
                    self.gpu_state = Some(gpu);
                    return Ok(());
                }
                Err(e) if !self.gpu_soft => return Err(e),
                Err(_) => {
                    self.gpu_context = None;
                    self.gpu_state = None;
                }
            }
        }

        self.state = state;
        Ok(())
    }

    /// Apply a gate to the host state without constructing an owned
    /// [`Instruction`]. The distributed backend dispatches its local gates
    /// through this to avoid deep-cloning boxed gate payloads per application.
    #[inline(always)]
    pub(crate) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) {
        match gate {
            Gate::Rzz(theta) => self.apply_rzz(targets[0], targets[1], *theta),
            Gate::Cx => self.apply_cx(targets[0], targets[1]),
            Gate::Cz => self.apply_cz(targets[0], targets[1]),
            Gate::Swap => self.apply_swap(targets[0], targets[1]),
            Gate::Cu(mat) => {
                if let Some(phase) = gate.controlled_phase() {
                    self.apply_cu_phase(targets[0], targets[1], phase);
                } else {
                    self.apply_cu(targets[0], targets[1], **mat);
                }
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                if let Some(phase) = gate.controlled_phase() {
                    self.apply_mcu_phase(&targets[..num_ctrl], targets[num_ctrl], phase);
                } else {
                    self.apply_mcu(&targets[..num_ctrl], targets[num_ctrl], data.mat);
                }
            }
            Gate::BatchPhase(data) => {
                self.apply_batch_phase(targets[0], &data.phases);
            }
            &Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                if start == 0 {
                    self.apply_qft_block(num as usize, inverse, swaps, big_endian);
                } else {
                    self.apply_qft_block_textbook(
                        start as usize,
                        num as usize,
                        inverse,
                        swaps,
                        big_endian,
                    );
                }
            }
            Gate::BatchRzz(data) => {
                self.apply_batch_rzz(&data.edges);
            }
            Gate::DiagonalBatch(data) => {
                self.apply_diagonal_batch(&data.entries);
            }
            Gate::PauliRot(data) => {
                self.apply_pauli_rot(targets, data.theta, &data.axes);
            }
            Gate::MultiPauliRot(data) => {
                self.apply_multi_pauli_rot(&data.rotations);
            }
            Gate::Unitary(data) => {
                self.apply_unitary(targets, data.matrix());
            }
            Gate::MultiFused(data) => {
                if data.all_diagonal {
                    self.apply_multi_1q_diagonal(&data.gates);
                } else {
                    self.apply_multi_1q(&data.gates);
                }
            }
            Gate::Fused2q(mat) => {
                self.apply_fused_2q(targets[0], targets[1], mat);
            }
            Gate::Multi2q(data) => {
                self.apply_multi_2q(&data.gates);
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
                    self.apply_diagonal_gate(targets[0], mat[0][0], mat[1][1]);
                } else {
                    self.apply_single_gate(targets[0], mat);
                }
            }
        }
    }
    #[cfg(feature = "gpu")]
    fn reduced_density_matrix_gpu(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        self.sync_measure_log()?;
        let gpu = self
            .gpu_state
            .as_ref()
            .expect("gpu_state checked by caller");
        let ctx = gpu.context();
        let dim = 1usize << subsystem.len();
        let mut rho = match *subsystem {
            [q] => {
                let m = crate::gpu::kernels::dense::reduced_density_matrix_1q(ctx, gpu, q)?;
                vec![m[0][0], m[0][1], m[1][0], m[1][1]]
            }
            [q0, q1] => {
                let m = crate::gpu::kernels::dense::reduced_density_matrix_2q(ctx, gpu, q1, q0)?;
                m.into_iter().flatten().collect()
            }
            _ => crate::gpu::kernels::dense::reduced_density_matrix_nq(ctx, gpu, subsystem)?,
        };
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }
}

impl crate::backend::sealed::Sealed for StatevectorBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            initial_state: true,
            qft_block: qft_block_enabled(),
            pauli_rotation: true,
            two_qubit_kraus: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::Statevector(self)
    }

    /// Reads `p1` and scales the `|1>` half by `keep` in one pass over that half, and
    /// moves `1 / sqrt(1 - gamma p1)` into `pending_norm`.
    fn damp_no_jump(&mut self, qubit: usize, gamma: f64, keep: f64) -> Option<f64> {
        if self.is_gpu_resident() {
            return None;
        }
        debug_assert!(keep > 0.0, "a zero keep leaves no |1> half to restore");
        let p1 = self.scale_qubit_one(qubit, keep);
        let denom = 1.0 - gamma * p1;
        if denom <= crate::circuit::noise::JUMP_EPSILON {
            self.scale_qubit_one(qubit, 1.0 / keep);
        } else {
            self.pending_norm *= 1.0 / denom.sqrt();
            if self.pending_norm > MAX_PENDING_NORM {
                self.fold_pending_norm();
            }
        }
        Some(p1)
    }

    #[cfg(feature = "gpu")]
    fn damp_on_device(
        &mut self,
        qubit: usize,
        gamma: f64,
        keep: f64,
        jump_moves_population: bool,
        r: f64,
    ) -> Option<Result<()>> {
        let gpu = self.gpu_state.as_mut()?;
        let ctx = gpu.context().clone();
        Some(crate::gpu::kernels::dense::noise_damping(
            &ctx,
            gpu,
            qubit,
            gamma,
            keep,
            jump_moves_population,
            r,
        ))
    }

    #[cfg(feature = "gpu")]
    fn begin_deferred_measurements(&mut self, capacity: usize) -> Result<()> {
        let Some(gpu) = self.gpu_state.as_mut() else {
            return Ok(());
        };
        if capacity == 0 || self.measure_defer.is_some() {
            return Ok(());
        }
        let defer = crate::gpu::MeasureDefer::new(capacity);
        let ctx = gpu.context().clone();
        crate::gpu::kernels::dense::begin_measure_log(&ctx, gpu, defer.capacity())?;
        self.measure_defer = Some(defer);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn sync_deferred_measurements(&mut self) -> Result<()> {
        self.sync_measure_log()
    }

    #[cfg(feature = "gpu")]
    fn end_deferred_measurements(&mut self) -> Result<()> {
        let synced = self.sync_measure_log();
        self.measure_defer = None;
        synced
    }

    #[cfg(feature = "gpu")]
    fn thermal_on_device(
        &mut self,
        qubit: usize,
        branches: &crate::circuit::noise::ThermalBranches,
        r: f64,
    ) -> Option<Result<()>> {
        let gpu = self.gpu_state.as_mut()?;
        let ctx = gpu.context().clone();
        Some(crate::gpu::kernels::dense::noise_thermal(
            &ctx, gpu, qubit, branches, r,
        ))
    }

    /// Declines a channel past the kernel's operator cap or with an operator whose
    /// diagonal test hangs on the branch weight.
    #[cfg(feature = "gpu")]
    fn kraus_on_device(
        &mut self,
        qubit: usize,
        kraus: &[crate::circuit::noise::Kraus1q],
        rng: &mut rand_chacha::ChaCha8Rng,
    ) -> Option<Result<()>> {
        use crate::gpu::kernels::dense;
        let gpu = self.gpu_state.as_mut()?;
        if kraus.len() > dense::NOISE_MAX_KRAUS || kraus.iter().any(|k| k.diagonal.is_none()) {
            return None;
        }
        let r_unit: f64 = rand::RngExt::random(rng);
        let ctx = gpu.context().clone();
        Some(dense::noise_kraus(&ctx, gpu, qubit, kraus, r_unit))
    }

    fn reseed_for_shot(&mut self, seed: u64) -> bool {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        true
    }
}

impl Backend for StatevectorBackend {
    fn name(&self) -> &'static str {
        "statevector"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Statevector
    }

    fn placement(&self) -> crate::metadata::Placement {
        if self.is_gpu_resident() {
            crate::metadata::Placement::Device
        } else {
            crate::metadata::Placement::Host
        }
    }

    #[cfg(feature = "gpu")]
    fn fusion_profile(&self, num_qubits: usize) -> crate::circuit::fusion::FusionProfile {
        if self.gpu_context.is_some() && crate::gpu::tiles::enabled(num_qubits) {
            crate::circuit::fusion::FusionProfile::Device
        } else {
            crate::circuit::fusion::FusionProfile::Host
        }
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() && self.measure_defer.is_none() {
            let capacity = instructions
                .iter()
                .filter(|i| matches!(i, Instruction::Measure { .. } | Instruction::Reset { .. }))
                .count();
            if capacity > 0 {
                use crate::backend::sealed::Sealed;
                self.begin_deferred_measurements(capacity)?;
                let result = self.apply_instructions(instructions);
                return result.and(self.end_deferred_measurements());
            }
        }
        #[cfg(feature = "gpu")]
        if self.gpu_state.as_ref().is_some_and(|gpu| {
            crate::gpu::tiles::enabled_for_stream(gpu.num_qubits(), instructions)
        }) {
            return self.apply_tiled_gpu(instructions);
        }
        #[cfg(feature = "parallel")]
        if !self.is_gpu_resident() {
            use crate::backend::hybrid;
            let wanted = hybrid::route_wants_narrow_pool(
                crate::metadata::ResolvedBackend::Statevector,
                self.num_qubits,
            );
            return hybrid::on_narrow_pool(wanted, || self.apply_stream(instructions));
        }
        self.apply_stream(instructions)
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        self.num_qubits = num_qubits;
        self.pending_norm = 1.0;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        #[cfg(feature = "gpu")]
        {
            self.measure_defer = None;
        }

        // The device path is budgeted by VRAM, not by the host cap: the host
        // vector is never allocated while the state lives on the device.
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.clone() {
            if let Some(existing) = self.gpu_state.as_mut()
                && existing.num_qubits() == num_qubits
            {
                match existing.reset_to_zero() {
                    Ok(()) => {
                        self.state.clear();
                        return Ok(());
                    }
                    Err(e) if !self.gpu_soft => return Err(e),
                    Err(_) => {
                        self.gpu_context = None;
                        self.gpu_state = None;
                    }
                }
            } else {
                // Drop any mismatched buffer before budgeting or allocating so re-init
                // at a different width never transiently requires 2x VRAM.
                self.gpu_state = None;
                if !self.gpu_soft {
                    check_device_budget(&ctx, num_qubits)?;
                }
                match GpuState::new(ctx, num_qubits) {
                    Ok(state) => {
                        self.state.clear();
                        self.gpu_state = Some(state);
                        return Ok(());
                    }
                    Err(e) if !self.gpu_soft => return Err(e),
                    Err(_) => {
                        self.gpu_context = None;
                        self.gpu_state = None;
                    }
                }
            }
        }

        crate::backend::check_state_allocation(
            "statevector",
            num_qubits,
            self.limits.statevector_qubits,
            LimitKnob::StatevectorQubits,
        )?;

        let dim = 1usize << num_qubits;
        let zero = Complex64::new(0.0, 0.0);
        let reuse = self.state.len() == dim;
        if !reuse {
            self.state = Vec::new();
        }
        #[cfg(feature = "parallel")]
        if num_qubits >= PARALLEL_INIT_QUBITS {
            if !reuse {
                self.state = Vec::with_capacity(dim);
            }
            let base = SendPtr(self.state.as_mut_ptr());
            (0..dim / INIT_ZERO_CHUNK).into_par_iter().for_each(|c| {
                // SAFETY: the buffer has capacity for `dim` elements and each chunk index
                // addresses its own `INIT_ZERO_CHUNK` of them. A per-chunk `fill` wrote
                // through the cache and re-zeroed a 2^28 state in 342 ms against 226 ms
                // for one thread's memset; `write_bytes` keeps memset's streaming stores.
                unsafe {
                    std::ptr::write_bytes(
                        base.as_complex_ptr().add(c * INIT_ZERO_CHUNK),
                        0,
                        INIT_ZERO_CHUNK,
                    );
                }
            });
            // SAFETY: every element below `dim` was written above, and all-zero bytes are
            // the value 0 + 0i.
            unsafe { self.state.set_len(dim) };
            self.state[0] = Complex64::new(1.0, 0.0);
            return Ok(());
        }
        if reuse {
            self.state.fill(zero);
        } else {
            self.state = vec![zero; dim];
        }
        self.state[0] = Complex64::new(1.0, 0.0);
        Ok(())
    }

    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        crate::backend::validate_initial_amplitudes(&amplitudes)?;
        self.init_from_state(amplitudes, num_classical_bits)
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_gpu(instruction);
        }
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.apply_measure(*qubit, *classical_bit);
            }
            Instruction::Reset { qubit } => {
                self.apply_reset(*qubit);
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("Statevector", label));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets);
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        #[cfg(feature = "gpu")]
        self.sync_measure_log()?;
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        statevector_probability_len(self.name(), self.num_qubits, &self.limits)?;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            return gpu.probabilities();
        }
        Ok(self.host_probability_vector())
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn overlap_sq(&self, other: &dyn Backend) -> crate::error::Result<f64> {
        crate::backend::overlap::require_equal_width(self.num_qubits, other.num_qubits())?;
        if !self.is_gpu_resident() {
            if let crate::backend::BackendRef::Statevector(rhs) = other.backend_ref()
                && !rhs.is_gpu_resident()
                && rhs.state.len() == self.state.len()
            {
                #[cfg(feature = "parallel")]
                let (inner, nl, nr) = if self.num_qubits >= super::kernel_parallel_qubits() {
                    self.state
                        .par_chunks(4096)
                        .zip(rhs.state.par_chunks(4096))
                        .map(|(lc, rc)| {
                            let (mut acc, mut l, mut r) =
                                (Complex64::new(0.0, 0.0), 0.0f64, 0.0f64);
                            for (&a, &b) in lc.iter().zip(rc.iter()) {
                                acc += a.conj() * b;
                                l += a.norm_sqr();
                                r += b.norm_sqr();
                            }
                            (acc, l, r)
                        })
                        .reduce(
                            || (Complex64::new(0.0, 0.0), 0.0, 0.0),
                            |(aa, la, ra), (ab, lb, rb)| (aa + ab, la + lb, ra + rb),
                        )
                } else {
                    let (mut acc, mut l, mut r) = (Complex64::new(0.0, 0.0), 0.0f64, 0.0f64);
                    for (&a, &b) in self.state.iter().zip(rhs.state.iter()) {
                        acc += a.conj() * b;
                        l += a.norm_sqr();
                        r += b.norm_sqr();
                    }
                    (acc, l, r)
                };
                #[cfg(not(feature = "parallel"))]
                let (inner, nl, nr) = {
                    let (mut acc, mut l, mut r) = (Complex64::new(0.0, 0.0), 0.0f64, 0.0f64);
                    for (&a, &b) in self.state.iter().zip(rhs.state.iter()) {
                        acc += a.conj() * b;
                        l += a.norm_sqr();
                        r += b.norm_sqr();
                    }
                    (acc, l, r)
                };
                return Ok(crate::backend::overlap::normalized(
                    inner.norm_sqr(),
                    nl,
                    nr,
                ));
            }
            if let crate::backend::BackendRef::RealStatevector(rhs) = other.backend_ref()
                && !rhs.is_gpu_resident()
            {
                return rhs.overlap_sq(self);
            }
        }
        crate::backend::overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    fn export_statevector(&self) -> crate::error::Result<Vec<Complex64>> {
        dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            return gpu.export_statevector();
        }
        if self.pending_norm == 1.0 {
            return Ok(self.state.clone());
        }
        let s = Complex64::new(self.pending_norm, 0.0);
        Ok(self.state.iter().map(|&c| c * s).collect())
    }

    fn qubit_probability(&self, qubit: usize) -> crate::error::Result<f64> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            return crate::gpu::kernels::dense::measure_prob_one(gpu.context(), gpu, qubit);
        }
        Ok(self.qubit_probability_one(qubit))
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            return crate::gpu::kernels::dense::reduced_density_matrix_1q(
                gpu.context(),
                gpu,
                qubit,
            );
        }
        Ok(self.reduced_density_matrix_one(qubit))
    }

    fn reduced_density_matrix_2q(&mut self, q0: usize, q1: usize) -> Result<[[Complex64; 4]; 4]> {
        assert_ne!(q0, q1, "reduced_density_matrix_2q needs distinct qubits");
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            self.sync_measure_log()?;
            let gpu = self.gpu_state.as_ref().expect("gpu_state checked above");
            return crate::gpu::kernels::dense::reduced_density_matrix_2q(
                gpu.context(),
                gpu,
                q0,
                q1,
            );
        }
        Ok(self.reduced_density_matrix_two(q0, q1))
    }

    /// One pass over the amplitudes per observable group, in place.
    ///
    /// The result divides by the norm, so `pending_norm` needs no application:
    /// it scales bra and ket alike. A device-resident state reduces on the card
    /// and reads back one sum per observable.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let masks = observables
            .iter()
            .map(|observable| crate::observable::pauli_masks(observable, self.num_qubits))
            .collect::<Result<Vec<_>>>()?;
        if let Some(values) = self.pauli_expectations_on_device(&masks) {
            return values;
        }
        Ok(crate::backend::pauli_eval::pauli_expectations_from_masks(&self.state, &masks).0)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            let side = schmidt::smaller_side(subsystem, self.num_qubits);
            schmidt::check_schmidt_side(
                self.name(),
                "Schmidt values across a cut",
                side.len(),
                &self.limits,
            )?;
            let rho = self.reduced_density_matrix_gpu(&side)?;
            return Ok(schmidt::schmidt_values_from_density(&rho, 1 << side.len()));
        }
        schmidt::dense_schmidt_values(
            self.name(),
            &self.state,
            self.num_qubits,
            subsystem,
            &self.limits,
        )
    }

    /// Partial trace over the complement at `2^(n + k)` multiply-adds, scaled
    /// to trace one afterwards, which covers `pending_norm`. A device-resident
    /// state reduces on the device without exporting the full statevector.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.reduced_density_matrix_gpu(subsystem);
        }
        let mut rho =
            reduced_density::dense_reduced_density(&self.state, self.num_qubits, subsystem);
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            self.sync_measure_log()?;
            return self.apply_reset_gpu(qubit);
        }
        self.apply_reset(qubit);
        Ok(())
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_1q_matrix_gpu(qubit, matrix);
        }
        let is_diagonal = matrix[0][1].norm() < 1e-14 && matrix[1][0].norm() < 1e-14;
        if is_diagonal {
            self.apply_diagonal_gate(qubit, matrix[0][0], matrix[1][1]);
        } else {
            self.apply_single_gate(qubit, *matrix);
        }
        Ok(())
    }
}
