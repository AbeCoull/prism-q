//! CPU execution, measurement, expectation, and state helpers for [`StatevectorBackend`].

use num_complex::Complex64;

#[cfg(feature = "gpu")]
use crate::backend::reduced_density;
use crate::backend::simd;
use crate::backend::{Backend, insert_zero_bit};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;
use crate::limits::LimitKnob;

#[cfg(feature = "gpu")]
use crate::gpu::GpuState;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use super::MIN_PAR_ELEMS;

/// Width from which `init` zeroes the state with the thread pool, which spreads the first
/// touch of every page of a fresh buffer: 157 ms to 63 ms at 26 qubits. At 16 qubits
/// waking the pool cost more than the fill and read +6% on a loop of fresh runs.
/// Under miri the floor and chunk drop so `tests/determinism.rs` exercises the parallel
/// zeroing path at its reduced widths.
use super::*;

/// Amplitudes in one partial sum of [`StatevectorBackend::qubit_probability_one_ordered`].
/// Seeded shots depend on it, so it is not tied to `MIN_PAR_ELEMS`.
const PROBABILITY_TILE: usize = 4096;

impl StatevectorBackend {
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
        self.pinned.clear();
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
        self.pinned.clear();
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
        self.pinned.clear();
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
        self.pinned = source.pinned;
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
        self.pinned = source.pinned;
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
        self.pinned.clear();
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
        self.pinned.clear();
        self.gpu_state = Some(gpu);
        Ok(())
    }

    pub(super) fn apply_stream(
        &mut self,
        instructions: &[Instruction],
    ) -> crate::error::Result<()> {
        use crate::backend::Backend;
        #[cfg(target_arch = "x86_64")]
        let gauged;
        #[cfg(target_arch = "x86_64")]
        let instructions = if !self.is_gpu_resident() && gauge::enabled(self.num_qubits) {
            gauged = gauge::gauge_dense_2q(instructions, self.num_qubits);
            &*gauged
        } else {
            instructions
        };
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
        self.pinned.clear();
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
        if matches!(gate, Gate::Cx) && self.pinned.is_pinned_zero(targets[0]) {
            return;
        }
        self.pinned.unpin(pinned::gate_moved_mask(gate, targets));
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
                self.apply_unitary_data(targets, data);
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
    pub(super) fn reduced_density_matrix_gpu(
        &mut self,
        subsystem: &[usize],
    ) -> Result<Vec<Complex64>> {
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

    /// Project `qubit` onto computational basis `outcome` (`false` for `|0>`, `true`
    /// for `|1>`), returning the Born-rule probability before projection.
    ///
    /// When `normalize` is `true`, the surviving amplitudes are scaled by `1 / sqrt(p)`.
    /// When `normalize` is `false`, the state holds `P|psi>` without rescaling.
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.num_qubits()`.
    /// Returns `InvalidParameter` if the outcome has probability `<= 1e-15`, leaving
    /// the state vector unchanged.
    pub fn project_qubit(&mut self, qubit: usize, outcome: bool, normalize: bool) -> Result<f64> {
        if qubit >= self.num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            return self.project_qubit_gpu(qubit, outcome, normalize);
        }
        let prob_one = self.qubit_probability_one(qubit);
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
        if normalize {
            self.collapse_qubit(qubit, outcome, prob_one);
        } else {
            if (self.pending_norm - 1.0).abs() > 0.0 {
                self.fold_pending_norm();
            }
            kernels::for_each_half_pair(
                &mut self.state,
                self.num_qubits,
                1usize << qubit,
                1,
                |lo, hi| {
                    simd::zero_slice(if outcome { lo } else { hi });
                },
            );
            self.pinned.pin(qubit, outcome);
        }
        Ok(prob)
    }

    /// P(1) of `qubit` with the same bits at every thread count and without the `parallel`
    /// feature, for a caller whose later draws all move with the last bit.
    ///
    /// From `PARALLEL_THRESHOLD_QUBITS` up, sums over tiles of [`PROBABILITY_TILE`]
    /// amplitudes add in index order. Below it this is [`Self::qubit_probability_one`],
    /// which is serial there.
    pub(crate) fn qubit_probability_one_ordered(&self, qubit: usize) -> f64 {
        if self.num_qubits < crate::platform::PARALLEL_THRESHOLD_QUBITS {
            return self.qubit_probability_one(qubit);
        }
        #[cfg(test)]
        sweeps::tick();
        let half = 1usize << qubit;
        let in_half = half >= PROBABILITY_TILE;
        let state = self.state.as_slice();
        let amplitudes = if in_half {
            state.len() / 2
        } else {
            state.len()
        };
        let tiles = amplitudes.div_ceil(PROBABILITY_TILE);
        let tile_sum = |tile: usize| -> f64 {
            let start = tile * PROBABILITY_TILE;
            if in_half {
                let start = insert_zero_bit(start, qubit) | half;
                return simd::norm_sqr_sum(&state[start..start + PROBABILITY_TILE]);
            }
            let end = state.len().min(start + PROBABILITY_TILE);
            let mut sum = 0.0f64;
            for block in state[start..end].chunks_exact(half << 1) {
                sum += simd::norm_sqr_sum(&block[half..]);
            }
            sum
        };
        let norm_sq = self.pending_norm * self.pending_norm;
        #[cfg(feature = "parallel")]
        if self.num_qubits >= crate::backend::kernel_parallel_qubits() {
            let sums: Vec<f64> = (0..tiles).into_par_iter().map(tile_sum).collect();
            return sums.into_iter().sum::<f64>() * norm_sq;
        }
        (0..tiles).map(tile_sum).sum::<f64>() * norm_sq
    }

    /// Measure `qubit` in the computational basis using the backend's RNG, collapse
    /// the state vector in place, and return the sampled bit.
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.num_qubits()`.
    pub fn measure_qubit(&mut self, qubit: usize) -> Result<bool> {
        if qubit >= self.num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            return self.measure_qubit_gpu(qubit);
        }
        use rand::RngExt;
        let prob_one = self.qubit_probability_one(qubit);
        let outcome = self.rng.random::<f64>() < prob_one;
        self.collapse_qubit(qubit, outcome, prob_one);
        Ok(outcome)
    }

    /// Reset `qubit` to `|0>` by sampled measurement followed by conditional X.
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.num_qubits()`.
    pub fn reset_qubit(&mut self, qubit: usize) -> Result<()> {
        if qubit >= self.num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        self.reset(qubit)
    }

    /// Renormalize the state vector in place and return its squared norm before scaling.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if the squared norm is zero or non-finite, leaving
    /// the state unchanged.
    pub fn normalize_state(&mut self) -> Result<f64> {
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            return self.normalize_state_gpu();
        }
        let raw_norm_sq = crate::backend::parallel::state_norm_sqr(&self.state);
        let norm_sq = raw_norm_sq * self.pending_norm * self.pending_norm;
        if !norm_sq.is_finite() || norm_sq <= crate::backend::validate::PROJECT_ZERO_EPS {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("cannot normalize state with squared norm {norm_sq:.3e}"),
            });
        }
        self.pending_norm /= norm_sq.sqrt();
        self.fold_pending_norm();
        Ok(norm_sq)
    }

    /// Approximate state memory footprint in bytes (host or device).
    pub fn memory_usage_bytes(&self) -> usize {
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            return self.gpu_memory_usage_bytes()
                + self.classical_bits.capacity() * std::mem::size_of::<bool>();
        }
        self.state.capacity() * std::mem::size_of::<Complex64>()
            + self.classical_bits.capacity() * std::mem::size_of::<bool>()
    }

    /// Overwrite the host state buffer by applying a 1-qubit matrix directly from
    /// immutable `src` into `self.state`, fusing checkpoint restore with the first gate.
    pub(crate) fn load_host_state_with_1q(
        &mut self,
        src: &[Complex64],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        debug_assert_eq!(self.state.len(), src.len());
        self.pending_norm = 1.0;
        self.pinned.clear();
        kernels::apply_1q_out_of_place(src, &mut self.state, self.num_qubits, target, mat);
    }

    pub(crate) fn rng(&self) -> &rand_chacha::ChaCha8Rng {
        &self.rng
    }

    pub(crate) fn rng_mut(&mut self) -> &mut rand_chacha::ChaCha8Rng {
        &mut self.rng
    }

    pub(crate) fn set_rng(&mut self, rng: rand_chacha::ChaCha8Rng) {
        self.rng = rng;
    }

    pub(crate) fn ensure_folded_state(&mut self) -> &[Complex64] {
        if (self.pending_norm - 1.0).abs() > 0.0 {
            self.fold_pending_norm();
        }
        &self.state
    }

    /// Apply one stochastic trajectory step of an arbitrary-width Kraus channel
    /// `{K_m}` on `targets`, returning the index of the sampled Kraus operator.
    ///
    /// Computes exact branch probabilities `p_m = <psi| K_m^dagger K_m |psi>`
    /// without materializing candidate state vectors, samples an operator using
    /// the backend RNG, and applies `K_m / sqrt(p_m)` in place.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if `targets` or `kraus` is empty, targets contain
    /// duplicates, matrix lengths disagree with `4^k`, or total branch probability
    /// is zero. Returns `InvalidQubit` if any target exceeds `self.num_qubits`.
    pub fn apply_kraus_trajectory(
        &mut self,
        targets: &[usize],
        kraus: &[Vec<Complex64>],
    ) -> Result<usize> {
        let mut rng = self.rng.clone();
        let chosen = self.apply_kraus_trajectory_with_rng(targets, kraus, &mut rng)?;
        self.rng = rng;
        Ok(chosen)
    }

    pub(crate) fn apply_kraus_trajectory_with_rng(
        &mut self,
        targets: &[usize],
        kraus: &[Vec<Complex64>],
        rng: &mut rand_chacha::ChaCha8Rng,
    ) -> Result<usize> {
        use crate::error::PrismError;
        use rand::RngExt;

        let k = targets.len();
        let (dim, _mat_len) = crate::backend::validate::validate_kraus_call(
            "Kraus trajectory",
            targets,
            kraus,
            self.num_qubits,
        )?;
        #[cfg(feature = "gpu")]
        if self.is_gpu_resident() {
            return Err(PrismError::BackendUnsupported {
                backend: "statevector_gpu".into(),
                operation: format!("{k}-qubit Kraus trajectory"),
            });
        }

        if (self.pending_norm - 1.0).abs() > 0.0 {
            self.fold_pending_norm();
        }

        // Compute branch probabilities p_m = <psi| K_m^dagger K_m |psi> without
        // allocating any full candidate state vector.
        let offsets = kernels::unitary_offsets_vec(targets);
        let mut sorted: smallvec::SmallVec<[usize; 12]> = targets.iter().copied().collect();
        sorted.sort_unstable();
        let num_bases = self.state.len() >> k;

        let probs: Vec<f64> = if k <= 6 {
            // Single pass builds the dim x dim local reduced density matrix
            // rho_local[a, b] = sum_base psi[base + off[a]] * conj(psi[base + off[b]]).
            let rho = self.local_rdm_for_kraus(&sorted, &offsets, dim, num_bases);
            kraus
                .iter()
                .map(|op| {
                    // Tr(K^dagger K rho) = sum_{r, a, b} conj(K[r, a]) K[r, b] rho[b, a]
                    // = sum_r (K rho K^dagger)[r, r]
                    let mut p = 0.0f64;
                    for r in 0..dim {
                        let k_row = &op[r * dim..(r + 1) * dim];
                        for a in 0..dim {
                            let ka = k_row[a];
                            if ka.re == 0.0 && ka.im == 0.0 {
                                continue;
                            }
                            let mut inner = Complex64::new(0.0, 0.0);
                            let rho_row = &rho[a * dim..(a + 1) * dim];
                            for (&rv, &kb) in rho_row.iter().zip(k_row.iter()) {
                                inner += rv * kb.conj();
                            }
                            p += (ka * inner).re;
                        }
                    }
                    p.max(0.0)
                })
                .collect()
        } else {
            // Direct local norm-squared accumulation for k > 6 to keep scratch O(dim).
            let mut probs = vec![0.0f64; kraus.len()];
            let mut local = vec![Complex64::new(0.0, 0.0); dim];
            for i in 0..num_bases {
                let base = crate::backend::validate::insert_zero_bits(i, &sorted);
                for (slot, &off) in local.iter_mut().zip(offsets.iter()) {
                    *slot = self.state[base + off];
                }
                for (p_slot, op) in probs.iter_mut().zip(kraus.iter()) {
                    let mut norm_sq = 0.0;
                    for r in 0..dim {
                        let row = &op[r * dim..(r + 1) * dim];
                        let mut acc = Complex64::new(0.0, 0.0);
                        for (&c, &a) in row.iter().zip(local.iter()) {
                            acc += c * a;
                        }
                        norm_sq += acc.norm_sqr();
                    }
                    *p_slot += norm_sq;
                }
            }
            probs
        };

        let total: f64 = probs.iter().sum();
        if !total.is_finite() || total <= crate::backend::validate::PROJECT_ZERO_EPS {
            return Err(PrismError::InvalidParameter {
                message: format!("Kraus channel has zero total branch probability ({total:.3e})"),
            });
        }

        let r = rng.random::<f64>() * total;
        let mut cum = 0.0;
        let mut chosen: Option<(usize, f64)> = None;
        let mut last_positive: Option<(usize, f64)> = None;
        for (idx, &p) in probs.iter().enumerate() {
            if p > crate::backend::validate::PROJECT_ZERO_EPS {
                last_positive = Some((idx, p));
                cum += p;
                if r < cum {
                    chosen = Some((idx, p));
                    break;
                }
            }
        }
        let (idx, pk) = chosen
            .or(last_positive)
            .ok_or_else(|| PrismError::InvalidParameter {
                message: "no positive-probability Kraus branch available".into(),
            })?;

        let inv = Complex64::new(1.0 / pk.sqrt(), 0.0);
        let scaled: Vec<Complex64> = kraus[idx].iter().map(|&v| v * inv).collect();
        self.pinned.clear();
        self.apply_raw_matrix(targets, &scaled);
        Ok(idx)
    }

    fn local_rdm_for_kraus(
        &self,
        sorted: &[usize],
        offsets: &[usize],
        dim: usize,
        num_bases: usize,
    ) -> Vec<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        let mat_len = dim * dim;

        let state = &self.state;
        let accum_base = |rho: &mut [Complex64], local: &mut [Complex64], i: usize| {
            let base = crate::backend::validate::insert_zero_bits(i, sorted);
            for (slot, &off) in local.iter_mut().zip(offsets.iter()) {
                *slot = state[base + off];
            }
            for a in 0..dim {
                let va = local[a];
                if va.re == 0.0 && va.im == 0.0 {
                    continue;
                }
                let row = &mut rho[a * dim..(a + 1) * dim];
                for (slot, &vb) in row.iter_mut().zip(local.iter()) {
                    *slot += va * vb.conj();
                }
            }
        };

        #[cfg(feature = "parallel")]
        if self.num_qubits >= crate::backend::kernel_parallel_qubits() && num_bases >= 64 {
            return (0..num_bases)
                .into_par_iter()
                .fold(
                    || (vec![zero; mat_len], vec![zero; dim]),
                    |(mut rho, mut local), i| {
                        accum_base(&mut rho, &mut local, i);
                        (rho, local)
                    },
                )
                .map(|(rho, _)| rho)
                .reduce(
                    || vec![zero; mat_len],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
        }

        let mut rho = vec![zero; mat_len];
        let mut local = vec![zero; dim];
        for i in 0..num_bases {
            accum_base(&mut rho, &mut local, i);
        }
        rho
    }
}
