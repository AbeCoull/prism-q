//! [`Backend`] and [`Sealed`] trait implementations for [`StatevectorBackend`].

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::{Backend, dense_statevector_len, statevector_probability_len};
use crate::backend::{reduced_density, schmidt};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::limits::LimitKnob;
use crate::pauli::PauliTerm;

#[cfg(feature = "gpu")]
use crate::gpu::GpuState;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use super::SendPtr;

/// Width from which `init` zeroes the state with the thread pool, which spreads the first
/// touch of every page of a fresh buffer: 157 ms to 63 ms at 26 qubits. At 16 qubits
/// waking the pool cost more than the fill and read +6% on a loop of fresh runs.
/// Under miri the floor and chunk drop so `tests/determinism.rs` exercises the parallel
/// zeroing path at its reduced widths.
use super::*;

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

    fn renormalize(&mut self) {
        if self.is_gpu_resident() {
            return;
        }
        #[cfg(test)]
        super::sweeps::tick();
        self.pending_norm = 1.0 / crate::backend::state_norm_sqr(&self.state).sqrt();
        if self.pending_norm > MAX_PENDING_NORM {
            self.fold_pending_norm();
        }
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
        self.pinned
            .unpin(if qubit < 64 { 1u64 << qubit } else { 0 });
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
        self.pinned
            .unpin(if qubit < 64 { 1u64 << qubit } else { 0 });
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
        self.pinned
            .unpin(if qubit < 64 { 1u64 << qubit } else { 0 });
        let gpu = self.gpu_state.as_mut()?;
        Some(dense::noise_kraus(&ctx, gpu, qubit, kraus, r_unit))
    }

    fn reseed_for_shot(&mut self, seed: u64) -> bool {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        true
    }

    fn apply_kraus_nq(
        &mut self,
        targets: &[usize],
        kraus: &[Vec<Complex64>],
        rng: &mut ChaCha8Rng,
    ) -> Option<Result<()>> {
        Some(
            self.apply_kraus_trajectory_with_rng(targets, kraus, rng)
                .map(|_| ()),
        )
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
        self.pinned = pinned::PinnedBasis::all_zero(num_qubits);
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
                let (inner, nl, nr) = if self.num_qubits >= crate::backend::kernel_parallel_qubits()
                {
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
            self.pinned
                .unpin(if qubit < 64 { 1u64 << qubit } else { 0 });
            self.apply_single_gate(qubit, *matrix);
        }
        Ok(())
    }
}
