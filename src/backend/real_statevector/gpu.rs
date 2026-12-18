//! CUDA device execution for [`RealStatevectorBackend`].

use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::Arc;

use num_complex::Complex64;
use rand::RngExt;

use crate::backend::{Backend, NORM_CLAMP_MIN, dense_statevector_len, reserve_dense_output};
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::gates::{DiagEntry, Gate};
use crate::gpu::kernels::real_dense as rk;
use crate::gpu::real_state::GpuRealState;
use crate::gpu::real_tiles::RealWindow;
use crate::gpu::{GpuContext, MeasureDefer, REAL_STATEVECTOR_BYTES_PER_AMPLITUDE};
use crate::observable::pauli_masks;
use crate::pauli::{PauliAxis, PauliTerm};

use super::{
    REAL_EPS, RealStatevectorBackend, SPECIALIZE_EPS, c_to_real, count_y_axes, mat2_to_real,
    mat4_to_real,
};

impl RealStatevectorBackend {
    /// Attach a CUDA device context in hard mode: allocation failures return
    /// [`PrismError::ResourceLimit`] with [`ResourceKind::DeviceBytes`](crate::error::ResourceKind::DeviceBytes)
    /// rather than falling back to the host.
    pub fn with_gpu(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu_context = Some(context);
        self.gpu_soft = false;
        self
    }

    /// Attach a CUDA device context in soft mode: allocation failures during
    /// [`Backend::init`] fall back to host execution.
    pub fn with_gpu_auto(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu_context = Some(context);
        self.gpu_soft = true;
        self
    }

    pub(super) fn check_real_device_budget(
        ctx: &GpuContext,
        num_qubits: usize,
        op: &str,
    ) -> Result<()> {
        let needed = 1usize
            .checked_shl(num_qubits as u32)
            .and_then(|d| d.checked_mul(REAL_STATEVECTOR_BYTES_PER_AMPLITUDE));
        ctx.require_device_bytes(
            "real_statevector-gpu",
            format!("{op}({num_qubits})"),
            needed,
        )
    }

    /// Attempt to initialize device state; returns `Ok(true)` if resident on the device,
    /// `Ok(false)` if soft mode fell back to host, or `Err` in hard mode.
    pub(super) fn try_init_gpu(&mut self, num_qubits: usize) -> Result<bool> {
        let Some(ctx) = self.gpu_context.clone() else {
            return Ok(false);
        };
        self.measure_defer = None;
        if let Some(existing) = self.gpu_state.as_mut()
            && existing.num_qubits() == num_qubits
        {
            existing.reset_to_zero()?;
            self.amps.clear();
            return Ok(true);
        }
        // Release any prior allocation before checking VRAM so initializing again at 30q
        // does not transiently require double VRAM.
        self.gpu_state = None;
        if !self.gpu_soft
            && let Err(err) = Self::check_real_device_budget(&ctx, num_qubits, "init")
        {
            self.num_qubits = 0;
            return Err(err);
        }
        match GpuRealState::new(ctx, num_qubits) {
            Ok(state) => {
                self.gpu_state = Some(state);
                self.amps.clear();
                Ok(true)
            }
            Err(_) if self.gpu_soft => {
                self.gpu_context = None;
                self.gpu_state = None;
                self.gpu_soft = false;
                Ok(false)
            }
            Err(err) => {
                self.num_qubits = 0;
                Err(err)
            }
        }
    }

    /// Attempt to upload initial real amplitudes to the device; returns `Ok(true)` if
    /// resident on the device, `Ok(false)` if soft mode degraded to host.
    pub(super) fn try_init_from_real_gpu(&mut self, real: &[f64]) -> Result<bool> {
        let Some(ctx) = self.gpu_context.clone() else {
            return Ok(false);
        };
        let num_qubits = real.len().trailing_zeros() as usize;
        self.measure_defer = None;
        self.gpu_state = None;
        if !self.gpu_soft
            && let Err(err) =
                Self::check_real_device_budget(&ctx, num_qubits, "init_from_amplitudes")
        {
            self.num_qubits = 0;
            return Err(err);
        }
        match GpuRealState::from_host_amplitudes(ctx, real) {
            Ok(state) => {
                self.gpu_state = Some(state);
                self.amps.clear();
                Ok(true)
            }
            Err(_) if self.gpu_soft => {
                self.gpu_context = None;
                self.gpu_state = None;
                self.gpu_soft = false;
                Ok(false)
            }
            Err(err) => {
                self.num_qubits = 0;
                Err(err)
            }
        }
    }

    pub(super) fn begin_deferred_measurements_gpu(&mut self, capacity: usize) -> Result<()> {
        if capacity == 0 || self.measure_defer.is_some() {
            return Ok(());
        }
        let Some(state) = self.gpu_state.as_mut() else {
            return Ok(());
        };
        let defer = MeasureDefer::new(capacity);
        let ctx = state.context().clone();
        rk::begin_measure_log(&ctx, state, defer.capacity())?;
        self.measure_defer = Some(defer);
        Ok(())
    }

    pub(super) fn sync_measure_log(&mut self) -> Result<()> {
        let Some(defer) = self.measure_defer.as_mut() else {
            return Ok(());
        };
        if defer.is_empty() {
            return Ok(());
        }
        let slots = defer.len();
        let state = self.gpu_state.as_mut().expect("gpu state active");
        let ctx = state.context().clone();
        let outcomes = rk::read_measure_log(&ctx, state, slots)?;
        defer.drain_into(&mut self.classical_bits, outcomes);
        state.fold_pending_norm_if_large()?;
        Ok(())
    }

    pub(super) fn end_deferred_measurements_gpu(&mut self) -> Result<()> {
        let res = self.sync_measure_log();
        self.measure_defer = None;
        res
    }

    fn measure_logged_gpu(
        &mut self,
        qubit: usize,
        classical_bit: Option<usize>,
        u: f64,
    ) -> Result<()> {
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
        let state = self.gpu_state.as_mut().expect("gpu state active");
        let ctx = state.context().clone();
        rk::measure_logged(&ctx, state, qubit, slot, u, classical_bit.is_none())?;
        if self
            .measure_defer
            .as_ref()
            .is_some_and(MeasureDefer::is_full)
        {
            self.sync_measure_log()?;
        }
        Ok(())
    }

    pub(super) fn apply_measure_gpu(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        assert!(
            qubit < self.num_qubits,
            "real_statevector measure target {qubit} out of bounds for {} qubits",
            self.num_qubits
        );
        assert!(
            classical_bit < self.classical_bits.len(),
            "real_statevector measure classical bit {classical_bit} out of bounds for {} bits",
            self.classical_bits.len()
        );
        let u: f64 = self.rng.random();
        if self.measure_defer.is_some() {
            return self.measure_logged_gpu(qubit, Some(classical_bit), u);
        }
        let state = self.gpu_state.as_mut().expect("gpu state active");
        let ctx = state.context().clone();
        let p1 = rk::measure_prob_one(&ctx, state, qubit)?;
        let outcome = u < p1;
        let p_out = if outcome { p1 } else { 1.0 - p1 }.clamp(NORM_CLAMP_MIN, 1.0);
        rk::measure_collapse(&ctx, state, qubit, outcome)?;
        state.scale_pending_norm(1.0 / p_out.sqrt());
        state.fold_pending_norm_if_large()?;
        self.classical_bits[classical_bit] = outcome;
        Ok(())
    }

    pub(super) fn apply_reset_gpu(&mut self, qubit: usize) -> Result<()> {
        assert!(
            qubit < self.num_qubits,
            "real_statevector reset target {qubit} out of bounds for {} qubits",
            self.num_qubits
        );
        let u: f64 = self.rng.random();
        if self.measure_defer.is_some() {
            return self.measure_logged_gpu(qubit, None, u);
        }
        let state = self.gpu_state.as_mut().expect("gpu state active");
        let ctx = state.context().clone();
        let p1 = rk::measure_prob_one(&ctx, state, qubit)?;
        let outcome = u < p1;
        let p_out = if outcome { p1 } else { 1.0 - p1 }.clamp(NORM_CLAMP_MIN, 1.0);
        rk::measure_collapse(&ctx, state, qubit, outcome)?;
        state.scale_pending_norm(1.0 / p_out.sqrt());
        if outcome {
            rk::launch_apply_gate_1q(&ctx, state, qubit, [[0.0, 1.0], [1.0, 0.0]])?;
        }
        state.fold_pending_norm_if_large()?;
        Ok(())
    }

    pub(super) fn apply_1q_matrix_gpu(
        &mut self,
        qubit: usize,
        m: &[[Complex64; 2]; 2],
        name: &str,
    ) -> Result<()> {
        let rm = mat2_to_real(m).ok_or_else(|| self.reject_complex(name))?;
        let state = self.gpu_state.as_mut().expect("gpu state active");
        let ctx = state.context().clone();
        rk::launch_apply_gate_1q(&ctx, state, qubit, rm)
    }

    pub(super) fn dispatch_gate_gpu(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let state = self.gpu_state.as_mut().expect("gpu state active");
        dispatch_gate_on_real_device(state, gate, targets)
    }

    pub(super) fn apply_instructions_gpu(&mut self, instructions: &[Instruction]) -> Result<()> {
        let tiled = crate::gpu::tiles::enabled_for_stream(self.num_qubits, instructions);
        let meas_cap = instructions
            .iter()
            .filter(|i| matches!(i, Instruction::Measure { .. } | Instruction::Reset { .. }))
            .count();
        let own_defer = self.measure_defer.is_none() && meas_cap > 1;
        if own_defer {
            self.begin_deferred_measurements_gpu(meas_cap)?;
        }

        let res = if tiled {
            self.apply_tiled_gpu(instructions)
        } else {
            let mut r = Ok(());
            for inst in instructions {
                if let Err(err) = self.apply(inst) {
                    r = Err(err);
                    break;
                }
            }
            r
        };

        if own_defer {
            let end = self.end_deferred_measurements_gpu();
            return res.and(end);
        }
        res
    }

    fn apply_tiled_gpu(&mut self, instructions: &[Instruction]) -> Result<()> {
        let mut window = RealWindow::default();
        for inst in instructions {
            match inst {
                Instruction::Gate { gate, targets } => {
                    window.push(gate, targets, self.num_qubits)?;
                }
                Instruction::Barrier { .. } => {}
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => {
                    let state = self.gpu_state.as_mut().expect("gpu state active");
                    window.flush(state, dispatch_gate_on_real_device)?;
                    self.apply_measure_gpu(*qubit, *classical_bit)?;
                }
                Instruction::Reset { qubit } => {
                    let state = self.gpu_state.as_mut().expect("gpu state active");
                    window.flush(state, dispatch_gate_on_real_device)?;
                    self.apply_reset_gpu(*qubit)?;
                }
                Instruction::Save { label, .. } => {
                    let state = self.gpu_state.as_mut().expect("gpu state active");
                    window.flush(state, dispatch_gate_on_real_device)?;
                    self.sync_measure_log()?;
                    return Err(crate::backend::save_not_applied("RealStatevector", label));
                }
                Instruction::Conditional {
                    condition,
                    gate,
                    targets,
                } => {
                    let state = self.gpu_state.as_mut().expect("gpu state active");
                    window.flush(state, dispatch_gate_on_real_device)?;
                    self.sync_measure_log()?;
                    if condition.evaluate(&self.classical_bits) {
                        window.push(gate, targets, self.num_qubits)?;
                    }
                }
                Instruction::Region(region) => {
                    let state = self.gpu_state.as_mut().expect("gpu state active");
                    window.flush(state, dispatch_gate_on_real_device)?;
                    self.sync_measure_log()?;
                    let saved = self.measure_defer.take();
                    let r = self.apply_region(region);
                    self.measure_defer = saved;
                    r?;
                }
            }
        }
        let state = self.gpu_state.as_mut().expect("gpu state active");
        window.flush(state, dispatch_gate_on_real_device)
    }

    pub(super) fn probabilities_gpu(&self) -> Result<Vec<f64>> {
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let ctx = state.context().clone();
        rk::launch_compute_probabilities(&ctx, state)
    }

    pub(super) fn reduced_density_matrix_1q_gpu(
        &self,
        qubit: usize,
    ) -> Result<[[Complex64; 2]; 2]> {
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let ctx = state.context().clone();
        rk::reduced_density_matrix_1q(&ctx, state, qubit)
    }

    pub(super) fn qubit_probability_gpu(&self, qubit: usize) -> Result<f64> {
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let ctx = state.context().clone();
        rk::measure_prob_one(&ctx, state, qubit)
    }

    pub(super) fn pauli_expectations_gpu(
        &self,
        observables: &[Vec<PauliTerm>],
    ) -> Result<Vec<f64>> {
        // Validate every observable before filtering out odd Y terms.
        let parsed: Vec<(usize, usize, u32)> = observables
            .iter()
            .map(|obs| pauli_masks(obs, self.num_qubits))
            .collect::<Result<Vec<_>>>()?;

        let mut even_indices = Vec::with_capacity(parsed.len());
        let mut even_masks: Vec<(u64, u64)> = Vec::with_capacity(parsed.len() + 1);
        let mut even_phases = Vec::with_capacity(parsed.len());
        for (idx, &(xm, zm, num_y)) in parsed.iter().enumerate() {
            if num_y % 2 == 0 {
                even_indices.push(idx);
                even_masks.push((xm as u64, zm as u64));
                even_phases.push(if (num_y / 2).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                });
            }
        }
        if even_indices.is_empty() {
            return Ok(vec![0.0; parsed.len()]);
        }
        // Append (0, 0) identity mask to divide out norm^2 in the same reduction.
        even_masks.push((0, 0));
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let ctx = state.context().clone();
        let sums = rk::pauli_sums(&ctx, state, &even_masks)?;
        let norm_sq = *sums.last().unwrap();
        let mut out = vec![0.0; parsed.len()];
        if norm_sq == 0.0 {
            return Ok(out);
        }
        let inv_norm = 1.0 / norm_sq;
        for ((&orig_idx, &phase), &val) in
            even_indices.iter().zip(even_phases.iter()).zip(sums.iter())
        {
            out[orig_idx] = phase * val * inv_norm;
        }
        Ok(out)
    }

    pub(super) fn operator_moments_gpu(
        &self,
        table: &crate::observable::OperatorTable,
    ) -> Result<(f64, f64)> {
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let dim = 1usize << state.num_qubits();
        if dim < crate::gpu::kernels::adjoint::MIN_GPU_REAL_TILED_DIM {
            let host = state.download_amplitudes()?;
            return Ok(Self::operator_moments_host(&host, table));
        }

        let mut real_terms: Vec<(u64, u64, f64)> = Vec::with_capacity(table.zs.len());
        let mut imag_terms: Vec<(u64, u64, f64)> = Vec::new();
        for (g, &xmask) in table.xs.iter().enumerate() {
            for t in table.offsets[g]..table.offsets[g + 1] {
                let c = table.coefficients[t];
                let zm = table.zs[t] as u64;
                if c.re != 0.0 {
                    real_terms.push((xmask as u64, zm, c.re));
                }
                if c.im != 0.0 {
                    imag_terms.push((xmask as u64, zm, c.im));
                }
            }
        }
        if real_terms.is_empty() && imag_terms.is_empty() {
            return Ok((0.0, 0.0));
        }
        let ctx = state.context();
        let (s0, s1, s2_re) = if real_terms.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            crate::gpu::kernels::adjoint::launch_real_tiled_operator(
                ctx,
                state.buffer(),
                None,
                dim,
                &real_terms,
            )?
        };
        let (s0_im, _, s2_im) = if imag_terms.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            crate::gpu::kernels::adjoint::launch_real_tiled_operator(
                ctx,
                state.buffer(),
                None,
                dim,
                &imag_terms,
            )?
        };
        let norm_sq = if real_terms.is_empty() { s0_im } else { s0 };
        if norm_sq == 0.0 {
            Ok((0.0, 0.0))
        } else {
            Ok((s1 / norm_sq, (s2_re + s2_im) / norm_sq))
        }
    }

    pub(super) fn observable_expectation_gpu(
        &self,
        terms: &[(f64, Vec<PauliTerm>)],
    ) -> Result<f64> {
        let mut even_terms: Vec<(u64, u64, f64)> = Vec::with_capacity(terms.len());
        for (coeff, factors) in terms {
            let (xm, zm, ny) = pauli_masks(factors, self.num_qubits)?;
            if *coeff != 0.0 && ny.is_multiple_of(2) {
                let sign = if (ny & 3) == 2 { -1.0 } else { 1.0 };
                even_terms.push((xm as u64, zm as u64, *coeff * sign));
            }
        }
        if even_terms.is_empty() {
            return Ok(0.0);
        }
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let dim = 1usize << state.num_qubits();
        if dim >= crate::gpu::kernels::adjoint::MIN_GPU_REAL_TILED_DIM
            && even_terms.len() >= crate::gpu::kernels::adjoint::MIN_GPU_TILED_TERMS
        {
            let (s0, s1, _) = crate::gpu::kernels::adjoint::launch_real_tiled_operator(
                state.context(),
                state.buffer(),
                None,
                dim,
                &even_terms,
            )?;
            return Ok(if s0 == 0.0 { 0.0 } else { s1 / s0 });
        }
        let raw_obs: Vec<Vec<PauliTerm>> = terms.iter().map(|(_, f)| f.clone()).collect();
        let vals = self.pauli_expectations_gpu(&raw_obs)?;
        Ok(terms.iter().zip(vals).map(|((c, _), v)| c * v).sum())
    }

    pub(super) fn export_statevector_gpu(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let real = state.download_amplitudes()?;
        assert_eq!(real.len(), dim);
        let mut out = Vec::new();
        reserve_dense_output(&mut out, dim, self.name(), "statevector export")?;
        let dst = &mut out.spare_capacity_mut()[..dim];
        for (slot, &re) in dst.iter_mut().zip(real.iter()) {
            slot.write(Complex64::new(re, 0.0));
        }
        // SAFETY: `real.len() == dim` is asserted above, so every slot in `0..dim` was
        // written via `MaybeUninit::write` and `reserve_dense_output` allocated capacity
        // for at least `dim` elements.
        unsafe {
            out.set_len(dim);
        }
        Ok(out)
    }

    /// Whether terminal sampling of `num_shots` takes the device walk.
    pub(crate) fn walks_on_device(&self, num_shots: usize) -> bool {
        self.gpu_state.as_ref().is_some_and(|gpu| {
            crate::gpu::kernels::dense::walk_moves_fewer_bytes(gpu.num_qubits(), num_shots)
        })
    }

    /// Draw basis indices for ascending uniforms `sorted` on the device real statevector,
    /// returning `None` to fall back to host probabilities.
    pub(crate) fn sample_sorted_on_device(&self, sorted: &[f64]) -> Result<Option<Vec<u32>>> {
        let Some(state) = self.gpu_state.as_ref() else {
            return Ok(None);
        };
        match rk::sample_sorted_real(state.context(), state, sorted)? {
            rk::RealSampleOutcome::Samples(indices) => Ok(Some(indices)),
            rk::RealSampleOutcome::NonFiniteOrZero | rk::RealSampleOutcome::HostFallback => {
                Ok(None)
            }
        }
    }

    pub(super) fn sample_basis_states_gpu(
        &self,
        num_shots: usize,
        seed: u64,
    ) -> Result<crate::backend::BasisSamples> {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let mut samples = crate::backend::BasisSamples::new(num_shots, self.num_qubits);
        if num_shots == 0 {
            return Ok(samples);
        }
        let state = self.gpu_state.as_ref().expect("gpu state active");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut draws: Vec<(f64, usize)> = (0..num_shots)
            .map(|shot| (rng.random::<f64>(), shot))
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        if crate::gpu::kernels::dense::walk_moves_fewer_bytes(self.num_qubits, num_shots) {
            let sorted: Vec<f64> = draws.iter().map(|&(u, _)| u).collect();
            match rk::sample_sorted_real(state.context(), state, &sorted)? {
                rk::RealSampleOutcome::Samples(indices) => {
                    for (&(_, shot), idx) in draws.iter().zip(indices) {
                        samples.set_index(shot, idx as usize);
                    }
                    return Ok(samples);
                }
                rk::RealSampleOutcome::NonFiniteOrZero => return Ok(samples),
                rk::RealSampleOutcome::HostFallback => {}
            }
        }

        let probs = self.probabilities()?;
        let norm: f64 = probs.iter().sum();
        if norm <= 0.0 || !norm.is_finite() {
            return Ok(samples);
        }
        let mut acc = 0.0f64;
        let mut cursor = 0usize;
        let mut last_nonzero = 0usize;
        for (idx, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_nonzero = idx;
                acc += p;
                while cursor < draws.len() && draws[cursor].0 * norm < acc {
                    samples.set_index(draws[cursor].1, idx);
                    cursor += 1;
                }
                if cursor == draws.len() {
                    break;
                }
            }
        }
        while cursor < draws.len() {
            samples.set_index(draws[cursor].1, last_nonzero);
            cursor += 1;
        }
        Ok(samples)
    }
}

fn reject_complex_device(gate_name: &str) -> crate::error::PrismError {
    crate::error::PrismError::BackendUnsupported {
        backend: "real_statevector".to_string(),
        operation: format!(
            "gate `{gate_name}` has complex matrix entries (real statevector supports real gates only)"
        ),
    }
}

fn apply_pauli_rot_masks_gpu(
    state: &mut GpuRealState,
    xmask: usize,
    zmask: usize,
    angle: f64,
) -> Result<()> {
    if !angle.is_finite() {
        return Err(reject_complex_device("pauli_rot"));
    }
    let num_y = (xmask & zmask).count_ones() as usize;
    let cos_h = (angle / 2.0).cos();
    let sin_h = (angle / 2.0).sin();
    let ctx = state.context().clone();
    if num_y.is_multiple_of(2) {
        if sin_h.abs() > REAL_EPS {
            return Err(reject_complex_device("pauli_rot"));
        }
        if cos_h < 0.0 {
            rk::launch_scale_state(&ctx, state, -1.0)?;
        }
        return Ok(());
    }
    let coeff = if ((num_y - 1) / 2).is_multiple_of(2) {
        sin_h
    } else {
        -sin_h
    };
    rk::launch_apply_pauli_rot(&ctx, state, xmask as u64, zmask as u64, cos_h, coeff)
}

pub(super) fn dispatch_gate_on_real_device(
    state: &mut GpuRealState,
    gate: &Gate,
    targets: &[usize],
) -> Result<()> {
    let ctx = state.context().clone();
    match gate {
        Gate::Id => Ok(()),
        Gate::H => rk::launch_apply_gate_1q(
            &ctx,
            state,
            targets[0],
            [
                [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
                [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
            ],
        ),
        Gate::X => rk::launch_apply_gate_1q(&ctx, state, targets[0], [[0.0, 1.0], [1.0, 0.0]]),
        Gate::Z => rk::launch_apply_diagonal_1q(&ctx, state, targets[0], 1.0, -1.0),
        Gate::Ry(theta) => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            rk::launch_apply_gate_1q(&ctx, state, targets[0], [[c, -s], [s, c]])
        }
        Gate::Cx => rk::launch_apply_cx(&ctx, state, targets[0], targets[1]),
        Gate::Cz => rk::launch_apply_cz(&ctx, state, targets[0], targets[1]),
        Gate::Swap => rk::launch_apply_swap(&ctx, state, targets[0], targets[1]),
        Gate::Y | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::SX | Gate::SXdg => {
            Err(reject_complex_device(gate.name()))
        }
        Gate::QftBlock { .. } => Err(reject_complex_device("qft_block")),
        Gate::Rx(_) | Gate::Rz(_) | Gate::P(_) => {
            let rm = mat2_to_real(&gate.matrix_2x2())
                .ok_or_else(|| reject_complex_device(gate.name()))?;
            rk::launch_apply_gate_1q(&ctx, state, targets[0], rm)
        }
        Gate::Rzz(_) => {
            let rm =
                mat4_to_real(&gate.matrix_4x4()).ok_or_else(|| reject_complex_device("rzz"))?;
            rk::launch_apply_fused_2q(&ctx, state, targets[0], targets[1], &rm)
        }
        Gate::Cu(m) => {
            // Validate strictly real under REAL_EPS before specializing controlled phase.
            let rm = mat2_to_real(m).ok_or_else(|| reject_complex_device("cu"))?;
            if rm[0][1].abs() <= SPECIALIZE_EPS
                && rm[1][0].abs() <= SPECIALIZE_EPS
                && (rm[0][0] - 1.0).abs() <= SPECIALIZE_EPS
            {
                if (rm[1][1] + 1.0).abs() <= SPECIALIZE_EPS {
                    rk::launch_apply_cz(&ctx, state, targets[0], targets[1])
                } else {
                    rk::launch_apply_mcu_phase(&ctx, state, &targets[..1], targets[1], rm[1][1])
                }
            } else {
                rk::launch_apply_mcu(&ctx, state, &targets[..1], targets[1], rm)
            }
        }
        Gate::Mcu(data) => {
            let rm = mat2_to_real(&data.mat).ok_or_else(|| reject_complex_device("mcu"))?;
            let (&target, controls) = targets.split_last().expect("mcu has target");
            if rm[0][1].abs() <= SPECIALIZE_EPS
                && rm[1][0].abs() <= SPECIALIZE_EPS
                && (rm[0][0] - 1.0).abs() <= SPECIALIZE_EPS
            {
                rk::launch_apply_mcu_phase(&ctx, state, controls, target, rm[1][1])
            } else {
                rk::launch_apply_mcu(&ctx, state, controls, target, rm)
            }
        }
        Gate::Fused(m) => {
            let rm = mat2_to_real(m).ok_or_else(|| reject_complex_device("fused"))?;
            rk::launch_apply_gate_1q(&ctx, state, targets[0], rm)
        }
        Gate::Fused2q(m) => {
            let rm = mat4_to_real(m).ok_or_else(|| reject_complex_device("fused_2q"))?;
            rk::launch_apply_fused_2q(&ctx, state, targets[0], targets[1], &rm)
        }
        Gate::MultiFused(data) => {
            let mut real_gates = Vec::with_capacity(data.gates.len());
            for &(q, ref m) in &data.gates {
                let rm = mat2_to_real(m).ok_or_else(|| reject_complex_device("multi_fused"))?;
                real_gates.push((q, rm));
            }
            for (q, rm) in real_gates {
                rk::launch_apply_gate_1q(&ctx, state, q, rm)?;
            }
            Ok(())
        }
        Gate::Multi2q(data) => {
            let mut real_gates = Vec::with_capacity(data.gates().len());
            for &(q0, q1, ref m) in data.gates() {
                let rm = mat4_to_real(m).ok_or_else(|| reject_complex_device("multi_2q"))?;
                real_gates.push((q0, q1, rm));
            }
            for (q0, q1, rm) in real_gates {
                rk::launch_apply_fused_2q(&ctx, state, q0, q1, &rm)?;
            }
            Ok(())
        }
        Gate::Unitary(data) => {
            let mut rmat = Vec::with_capacity(data.matrix().len());
            for &z in data.matrix() {
                rmat.push(c_to_real(z).ok_or_else(|| reject_complex_device("unitary"))?);
            }
            rk::launch_apply_unitary_nq(&ctx, state, targets, &rmat)
        }
        Gate::BatchPhase(data) => {
            let ctrl = targets[0];
            let mut pairs = Vec::with_capacity(data.phases.len());
            for &(q, phase) in &data.phases {
                let r = c_to_real(phase).ok_or_else(|| reject_complex_device("batch_phase"))?;
                pairs.push((q, r));
            }
            for (q, r) in pairs {
                if (r + 1.0).abs() <= SPECIALIZE_EPS {
                    rk::launch_apply_cz(&ctx, state, ctrl, q)?;
                } else if (r - 1.0).abs() > SPECIALIZE_EPS {
                    rk::launch_apply_mcu_phase(&ctx, state, &[ctrl], q, r)?;
                }
            }
            Ok(())
        }
        Gate::BatchRzz(data) => {
            let mut real_edges = Vec::with_capacity(data.edges.len());
            for &(q0, q1, theta) in &data.edges {
                let rm = mat4_to_real(&Gate::Rzz(theta).matrix_4x4())
                    .ok_or_else(|| reject_complex_device("batch_rzz"))?;
                real_edges.push((q0, q1, rm));
            }
            for (q0, q1, rm) in real_edges {
                rk::launch_apply_fused_2q(&ctx, state, q0, q1, &rm)?;
            }
            Ok(())
        }
        Gate::DiagonalBatch(data) => {
            enum RealDiag {
                Phase1q(usize, f64, f64),
                Phase2q(usize, usize, f64),
                Parity2q(usize, usize, f64, f64),
            }
            let mut entries = Vec::with_capacity(data.entries.len());
            for entry in &data.entries {
                match *entry {
                    DiagEntry::Phase1q { qubit, d0, d1 } => {
                        let r0 =
                            c_to_real(d0).ok_or_else(|| reject_complex_device("diagonal_batch"))?;
                        let r1 =
                            c_to_real(d1).ok_or_else(|| reject_complex_device("diagonal_batch"))?;
                        entries.push(RealDiag::Phase1q(qubit, r0, r1));
                    }
                    DiagEntry::Phase2q { q0, q1, phase } => {
                        let rp = c_to_real(phase)
                            .ok_or_else(|| reject_complex_device("diagonal_batch"))?;
                        entries.push(RealDiag::Phase2q(q0, q1, rp));
                    }
                    DiagEntry::Parity2q { q0, q1, same, diff } => {
                        let rs = c_to_real(same)
                            .ok_or_else(|| reject_complex_device("diagonal_batch"))?;
                        let rd = c_to_real(diff)
                            .ok_or_else(|| reject_complex_device("diagonal_batch"))?;
                        entries.push(RealDiag::Parity2q(q0, q1, rs, rd));
                    }
                }
            }
            for entry in entries {
                match entry {
                    RealDiag::Phase1q(q, r0, r1) => {
                        rk::launch_apply_diagonal_1q(&ctx, state, q, r0, r1)?;
                    }
                    RealDiag::Phase2q(q0, q1, rp) => {
                        if (rp + 1.0).abs() <= SPECIALIZE_EPS {
                            rk::launch_apply_cz(&ctx, state, q0, q1)?;
                        } else if (rp - 1.0).abs() > SPECIALIZE_EPS {
                            rk::launch_apply_mcu_phase(&ctx, state, &[q0], q1, rp)?;
                        }
                    }
                    RealDiag::Parity2q(q0, q1, rs, rd) => {
                        let m = [
                            [rs, 0.0, 0.0, 0.0],
                            [0.0, rd, 0.0, 0.0],
                            [0.0, 0.0, rd, 0.0],
                            [0.0, 0.0, 0.0, rs],
                        ];
                        rk::launch_apply_fused_2q(&ctx, state, q0, q1, &m)?;
                    }
                }
            }
            Ok(())
        }
        Gate::PauliRot(data) => {
            let n = state.num_qubits();
            if !data.theta.is_finite()
                || (count_y_axes(&data.axes).is_multiple_of(2)
                    && (data.theta / 2.0).sin().abs() > REAL_EPS)
            {
                return Err(reject_complex_device("pauli_rot"));
            }
            let mut xmask = 0usize;
            let mut zmask = 0usize;
            for (&q, &axis) in targets.iter().zip(data.axes.iter()) {
                assert!(
                    q < n,
                    "real_statevector pauli_rot target {q} out of bounds for {n} qubits"
                );
                let bit = 1usize << q;
                match axis {
                    PauliAxis::X => xmask |= bit,
                    PauliAxis::Z => zmask |= bit,
                    PauliAxis::Y => {
                        xmask |= bit;
                        zmask |= bit;
                    }
                }
            }
            apply_pauli_rot_masks_gpu(state, xmask, zmask, data.theta)
        }
        Gate::MultiPauliRot(data) => {
            let n = state.num_qubits();
            for &(xm, zm, theta) in &data.rotations {
                let num_y = (xm & zm).count_ones() as usize;
                if !theta.is_finite()
                    || (num_y.is_multiple_of(2) && (theta / 2.0).sin().abs() > REAL_EPS)
                {
                    return Err(reject_complex_device("multi_pauli_rot"));
                }
                let mask_oob = n == 0
                    || (n < 64 && ((xm as u64) >= (1u64 << n) || (zm as u64) >= (1u64 << n)));
                if mask_oob {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "real multi_pauli_rot masks ({xm:#x}, {zm:#x}) out of range for {n} qubits"
                        ),
                    });
                }
            }
            for &(xm, zm, theta) in &data.rotations {
                apply_pauli_rot_masks_gpu(state, xm, zm, theta)?;
            }
            Ok(())
        }
    }
}
