//! [`Backend`] and [`Sealed`] trait implementations for [`RealStatevectorBackend`].

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use crate::backend::kernel_parallel_qubits;
use crate::backend::{
    Backend, check_state_allocation, dense_statevector_len, overlap, reserve_dense_output,
    statevector_probability_len,
};
use crate::circuit::Instruction;
use crate::circuit::fusion::FusionProfile;
use crate::error::{PrismError, Result};
use crate::limits::{LimitKnob, ResolvedLimits};
use crate::metadata::Placement;
use crate::observable::pauli_masks;
use crate::pauli::PauliTerm;

pub(crate) use crate::gates::c_to_real;

use super::*;

impl crate::backend::sealed::Sealed for RealStatevectorBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            initial_state: true,
            pauli_rotation: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::RealStatevector(self)
    }

    #[cfg(feature = "gpu")]
    fn begin_deferred_measurements(&mut self, capacity: usize) -> Result<()> {
        self.begin_deferred_measurements_gpu(capacity)
    }

    #[cfg(feature = "gpu")]
    fn sync_deferred_measurements(&mut self) -> Result<()> {
        self.sync_measure_log()
    }

    #[cfg(feature = "gpu")]
    fn end_deferred_measurements(&mut self) -> Result<()> {
        self.end_deferred_measurements_gpu()
    }
}

impl Backend for RealStatevectorBackend {
    fn name(&self) -> &'static str {
        "real_statevector"
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::RealStatevector
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn placement(&self) -> Placement {
        if self.is_gpu_resident() {
            Placement::Device
        } else {
            Placement::Host
        }
    }

    fn fusion_profile(&self, num_qubits: usize) -> FusionProfile {
        #[cfg(feature = "gpu")]
        if self.gpu_context.is_some() && crate::gpu::tiles::enabled(num_qubits) {
            return FusionProfile::Device;
        }
        let _ = num_qubits;
        FusionProfile::Host
    }

    fn sample_basis_states(
        &mut self,
        num_shots: usize,
        seed: u64,
    ) -> Result<crate::backend::BasisSamples> {
        let mut samples = crate::backend::BasisSamples::new(num_shots, self.num_qubits);
        if num_shots == 0 {
            return Ok(samples);
        }
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.sample_basis_states_gpu(num_shots, seed);
        }
        if self.amps.is_empty() {
            return Ok(samples);
        }
        #[cfg(feature = "parallel")]
        let norm_sq: f64 = if self.num_qubits >= kernel_parallel_qubits() {
            use rayon::prelude::*;
            let chunk_sums: Vec<f64> = self
                .amps
                .par_chunks(4096)
                .map(|chunk| chunk.iter().map(|&a| a * a).sum())
                .collect();
            chunk_sums.into_iter().sum()
        } else {
            self.amps.iter().map(|&a| a * a).sum()
        };
        #[cfg(not(feature = "parallel"))]
        let norm_sq: f64 = self.amps.iter().map(|&a| a * a).sum();
        if norm_sq <= 0.0 || !norm_sq.is_finite() {
            return Ok(samples);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut draws: Vec<(f64, usize)> = (0..num_shots)
            .map(|shot| (rng.random::<f64>() * norm_sq, shot))
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut acc = 0.0f64;
        let mut cursor = 0usize;
        let mut last_nonzero = 0usize;
        for (idx, &a) in self.amps.iter().enumerate() {
            let p = a * a;
            if p > 0.0 {
                last_nonzero = idx;
                acc += p;
                while cursor < draws.len() && draws[cursor].0 < acc {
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

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        #[cfg(feature = "gpu")]
        if self.try_init_gpu(num_qubits)? {
            self.num_qubits = num_qubits;
            crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
            return Ok(());
        }

        let mut cap = self.limits.statevector_qubits;
        cap.value = cap.value.saturating_add(1);
        check_state_allocation(self.name(), num_qubits, cap, LimitKnob::StatevectorQubits)?;

        let name = self.name();
        self.num_qubits = 0;
        kernels::init_zero_state(&mut self.amps, num_qubits, name)?;
        self.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        crate::backend::validate_initial_amplitudes(&amplitudes)?;
        let n = amplitudes.len().trailing_zeros() as usize;

        let mut real = Vec::new();
        reserve_dense_output(
            &mut real,
            amplitudes.len(),
            self.name(),
            "init_from_amplitudes",
        )?;
        for z in amplitudes {
            real.push(c_to_real(z).ok_or_else(|| PrismError::BackendUnsupported {
                backend: self.name().into(),
                operation: "initial state has nonzero imaginary amplitudes".into(),
            })?);
        }

        #[cfg(feature = "gpu")]
        if self.try_init_from_real_gpu(&real)? {
            self.num_qubits = n;
            crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
            return Ok(());
        }

        let mut cap = self.limits.statevector_qubits;
        cap.value = cap.value.saturating_add(1);
        check_state_allocation(self.name(), n, cap, LimitKnob::StatevectorQubits)?;

        self.num_qubits = n;
        self.amps = real;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            match instruction {
                Instruction::Gate { gate, targets } => self.dispatch_gate_gpu(gate, targets)?,
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => self.apply_measure_gpu(*qubit, *classical_bit)?,
                Instruction::Reset { qubit } => self.apply_reset_gpu(*qubit)?,
                Instruction::Barrier { .. } => {}
                Instruction::Save { label, .. } => {
                    self.sync_measure_log()?;
                    return Err(crate::backend::save_not_applied("RealStatevector", label));
                }
                Instruction::Conditional {
                    condition,
                    gate,
                    targets,
                } => {
                    self.sync_measure_log()?;
                    if condition.evaluate(&self.classical_bits) {
                        self.dispatch_gate_gpu(gate, targets)?;
                    }
                }
                Instruction::Region(region) => {
                    self.sync_measure_log()?;
                    let saved = self.measure_defer.take();
                    let res = self.apply_region(region);
                    self.measure_defer = saved;
                    res?;
                }
            }
            return Ok(());
        }
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets)?,
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let outcome = self.measure_qubit(*qubit);
                self.classical_bits[*classical_bit] = outcome;
            }
            Instruction::Reset { qubit } => {
                if self.measure_qubit(*qubit) {
                    kernels::apply_x_real(&mut self.amps, self.num_qubits, *qubit);
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("RealStatevector", label));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_instructions_gpu(instructions);
        }
        #[cfg(feature = "parallel")]
        {
            let narrow = crate::backend::hybrid::route_wants_narrow_pool(
                crate::metadata::ResolvedBackend::RealStatevector,
                self.num_qubits,
            );
            crate::backend::hybrid::on_narrow_pool(narrow, || self.apply_stream_cpu(instructions))
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.apply_stream_cpu(instructions)
        }
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_reset_gpu(qubit);
        }
        if self.measure_qubit(qubit) {
            kernels::apply_x_real(&mut self.amps, self.num_qubits, qubit);
        }
        Ok(())
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_1q_matrix_gpu(qubit, matrix, "apply_1q_matrix");
        }
        self.apply_1q_checked(qubit, matrix, "apply_1q_matrix")
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.reduced_density_matrix_1q_gpu(qubit);
        }
        assert!(
            qubit < self.num_qubits,
            "real_statevector reduced_density_matrix_1q target {qubit} out of bounds for {} qubits",
            self.num_qubits
        );
        let step = 1usize << qubit;
        let block = step << 1;
        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        let mut r = 0.0f64;
        for blk in self.amps.chunks_exact(block) {
            let (lo, hi) = blk.split_at(step);
            for (&a, &b) in lo.iter().zip(hi.iter()) {
                p0 += a * a;
                p1 += b * b;
                r += b * a;
            }
        }
        Ok([
            [Complex64::new(p0, 0.0), Complex64::new(r, 0.0)],
            [Complex64::new(r, 0.0), Complex64::new(p1, 0.0)],
        ])
    }

    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.qubit_probability_gpu(qubit);
        }
        Ok(self.prob_one_cpu(qubit).clamp(0.0, 1.0))
    }

    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if !self.is_gpu_resident() {
            if let crate::backend::BackendRef::RealStatevector(rhs) = other.backend_ref()
                && !rhs.is_gpu_resident()
                && rhs.num_qubits == self.num_qubits
                && rhs.amps.len() == self.amps.len()
            {
                #[cfg(feature = "parallel")]
                let (inner, nl, nr) = if self.num_qubits >= kernel_parallel_qubits() {
                    use rayon::prelude::*;
                    self.amps
                        .par_chunks(4096)
                        .zip(rhs.amps.par_chunks(4096))
                        .map(|(lc, rc)| {
                            let (mut i, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64);
                            for (&a, &b) in lc.iter().zip(rc.iter()) {
                                i += a * b;
                                l += a * a;
                                r += b * b;
                            }
                            (i, l, r)
                        })
                        .reduce(
                            || (0.0, 0.0, 0.0),
                            |(ia, la, ra), (ib, lb, rb)| (ia + ib, la + lb, ra + rb),
                        )
                } else {
                    let (mut i, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64);
                    for (&a, &b) in self.amps.iter().zip(rhs.amps.iter()) {
                        i += a * b;
                        l += a * a;
                        r += b * b;
                    }
                    (i, l, r)
                };
                #[cfg(not(feature = "parallel"))]
                let (inner, nl, nr) = {
                    let (mut i, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64);
                    for (&a, &b) in self.amps.iter().zip(rhs.amps.iter()) {
                        i += a * b;
                        l += a * a;
                        r += b * b;
                    }
                    (i, l, r)
                };
                return Ok(overlap::normalized(inner * inner, nl, nr));
            }
            if let crate::backend::BackendRef::Statevector(rhs) = other.backend_ref()
                && !rhs.is_gpu_resident()
                && rhs.num_qubits() == self.num_qubits
                && rhs.state_vector().len() == self.amps.len()
            {
                let rhs_amps = rhs.state_vector();
                #[cfg(feature = "parallel")]
                let (re, im, nl, nr) = if self.num_qubits >= kernel_parallel_qubits() {
                    use rayon::prelude::*;
                    self.amps
                        .par_chunks(4096)
                        .zip(rhs_amps.par_chunks(4096))
                        .map(|(lc, rc)| {
                            let (mut r_re, mut r_im, mut l, mut r) =
                                (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                            for (&a, &z) in lc.iter().zip(rc.iter()) {
                                r_re += a * z.re;
                                r_im += a * z.im;
                                l += a * a;
                                r += z.norm_sqr();
                            }
                            (r_re, r_im, l, r)
                        })
                        .reduce(
                            || (0.0, 0.0, 0.0, 0.0),
                            |(rea, ima, la, ra), (reb, imb, lb, rb)| {
                                (rea + reb, ima + imb, la + lb, ra + rb)
                            },
                        )
                } else {
                    let (mut r_re, mut r_im, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (&a, &z) in self.amps.iter().zip(rhs_amps.iter()) {
                        r_re += a * z.re;
                        r_im += a * z.im;
                        l += a * a;
                        r += z.norm_sqr();
                    }
                    (r_re, r_im, l, r)
                };
                #[cfg(not(feature = "parallel"))]
                let (re, im, nl, nr) = {
                    let (mut r_re, mut r_im, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (&a, &z) in self.amps.iter().zip(rhs_amps.iter()) {
                        r_re += a * z.re;
                        r_im += a * z.im;
                        l += a * a;
                        r += z.norm_sqr();
                    }
                    (r_re, r_im, l, r)
                };
                return Ok(overlap::normalized(re * re + im * im, nl, nr));
            }
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            self.sync_measure_log()?;
        }
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = statevector_probability_len(self.name(), self.num_qubits, &self.limits)?;
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.probabilities_gpu();
        }
        if self.amps.is_empty() {
            return Ok(Vec::new());
        }
        assert_eq!(
            self.amps.len(),
            dim,
            "real statevector amplitude length must match 2^num_qubits"
        );
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        let dst = &mut probs.spare_capacity_mut()[..dim];

        #[cfg(feature = "parallel")]
        if self.num_qubits >= kernel_parallel_qubits() {
            use rayon::prelude::*;
            dst.par_chunks_mut(4096)
                .zip(self.amps.par_chunks(4096))
                .for_each(|(out_chunk, amp_chunk)| {
                    for (slot, &a) in out_chunk.iter_mut().zip(amp_chunk.iter()) {
                        slot.write(a * a);
                    }
                });
        } else {
            for (slot, &a) in dst.iter_mut().zip(self.amps.iter()) {
                slot.write(a * a);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (slot, &a) in dst.iter_mut().zip(self.amps.iter()) {
            slot.write(a * a);
        }

        // SAFETY: `self.amps.len() == dim` is asserted above, so every slot in `0..dim`
        // was initialized via `MaybeUninit::write` and `reserve_dense_output` allocated
        // capacity for at least `dim` elements; avoiding `resize(dim, 0.0)` removes a
        // serial zeroing and page fault pass before parallel writes (helping reach -53.8%
        // on `auto/real_below_cap/run/hea_real/24`).
        unsafe {
            probs.set_len(dim);
        }
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        if observables.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.pauli_expectations_gpu(observables);
        }
        let parsed: Vec<(usize, usize, u32)> = observables
            .iter()
            .map(|obs| pauli_masks(obs, self.num_qubits))
            .collect::<Result<Vec<_>>>()?;

        const CHUNK: usize = 4096;
        let mut diag_indices = Vec::new();
        let mut diag_zmasks = Vec::new();
        let mut low_off_indices = Vec::new();
        let mut low_off_masks = Vec::new();
        let mut high_off_indices = Vec::new();
        let mut high_off_masks = Vec::new();
        for (idx, &(xmask, zmask, num_y)) in parsed.iter().enumerate() {
            // Odd number of Y factors yields a purely imaginary skew Hermitian
            // contribution on a real statevector, so <psi|P|psi> = 0 identically.
            if num_y % 2 == 1 {
                continue;
            }
            let phase = if (num_y / 2).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            if xmask == 0 {
                diag_indices.push((idx, phase));
                diag_zmasks.push(zmask);
            } else if xmask < CHUNK {
                low_off_indices.push((idx, phase));
                low_off_masks.push((xmask, zmask));
            } else {
                high_off_indices.push((idx, phase));
                high_off_masks.push((xmask, zmask));
            }
        }

        if diag_zmasks.is_empty() && low_off_masks.is_empty() && high_off_masks.is_empty() {
            return Ok(vec![0.0; parsed.len()]);
        }

        let amps = &self.amps;
        if amps.len() >= crate::backend::tiled_pauli::TILE_LEN
            && amps.len().is_power_of_two()
            && (diag_zmasks.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
                || low_off_masks.len() + high_off_masks.len()
                    >= crate::backend::tiled_pauli::MIN_TILED_TERMS)
        {
            let mut gen_indices =
                Vec::with_capacity(low_off_indices.len() + high_off_indices.len());
            let mut gen_masks = Vec::with_capacity(low_off_masks.len() + high_off_masks.len());
            gen_indices.extend_from_slice(&low_off_indices);
            gen_indices.extend_from_slice(&high_off_indices);
            gen_masks.extend_from_slice(&low_off_masks);
            gen_masks.extend_from_slice(&high_off_masks);
            let (z_sums, g_sums, norm_sq) =
                crate::backend::tiled_pauli::expectation_sums_real_tiled(
                    amps,
                    &diag_zmasks,
                    &gen_masks,
                );
            if norm_sq == 0.0 {
                return Ok(vec![0.0; parsed.len()]);
            }
            let inv_norm = 1.0 / norm_sq;
            let mut out = vec![0.0f64; parsed.len()];
            for (&(idx, phase), sum) in diag_indices.iter().zip(z_sums) {
                out[idx] = phase * sum * inv_norm;
            }
            for (&(idx, phase), sum) in gen_indices.iter().zip(g_sums) {
                out[idx] = phase * sum * inv_norm;
            }
            return Ok(out);
        }
        let n_diag = diag_zmasks.len();
        let n_low = low_off_masks.len();
        let n_high = high_off_masks.len();
        let eval_chunk = |base: usize,
                          slice: &[f64],
                          norm: &mut f64,
                          diag_acc: &mut [f64],
                          low_acc: &mut [f64],
                          high_acc: &mut [f64],
                          active_high: &mut Vec<(usize, usize, usize)>| {
            active_high.clear();
            for (slot, &(xmask, zmask)) in high_off_masks.iter().enumerate() {
                if base < (base ^ xmask) {
                    active_high.push((slot, xmask, zmask));
                }
            }
            if n_low == 0 && active_high.is_empty() {
                for (offset, &a) in slice.iter().enumerate() {
                    let p = a * a;
                    *norm += p;
                    let idx = base + offset;
                    for (acc, &zm) in diag_acc.iter_mut().zip(diag_zmasks.iter()) {
                        *acc += if (idx & zm).count_ones() & 1 == 1 {
                            -p
                        } else {
                            p
                        };
                    }
                }
            } else {
                for (offset, &a) in slice.iter().enumerate() {
                    let p = a * a;
                    *norm += p;
                    let idx = base + offset;
                    for (acc, &zm) in diag_acc.iter_mut().zip(diag_zmasks.iter()) {
                        *acc += if (idx & zm).count_ones() & 1 == 1 {
                            -p
                        } else {
                            p
                        };
                    }
                    for (acc, &(xmask, zmask)) in low_acc.iter_mut().zip(low_off_masks.iter()) {
                        let prod = slice[offset ^ xmask] * a;
                        *acc += if (idx & zmask).count_ones() & 1 == 1 {
                            -prod
                        } else {
                            prod
                        };
                    }
                    for &(slot, xmask, zmask) in active_high.iter() {
                        let prod = amps[idx ^ xmask] * a;
                        high_acc[slot] += if (idx & zmask).count_ones() & 1 == 1 {
                            -prod
                        } else {
                            prod
                        };
                    }
                }
            }
        };

        #[cfg(feature = "parallel")]
        let (norm_sq, diag_sums, low_sums, high_sums) =
            if self.num_qubits >= kernel_parallel_qubits() {
                use rayon::prelude::*;
                let (norm, diag, low, high, _) = amps
                    .par_chunks(CHUNK)
                    .enumerate()
                    .fold(
                        || {
                            (
                                0.0f64,
                                vec![0.0f64; n_diag],
                                vec![0.0f64; n_low],
                                vec![0.0f64; n_high],
                                Vec::with_capacity(n_high),
                            )
                        },
                        |(mut norm, mut diag_acc, mut low_acc, mut high_acc, mut active_high),
                         (ci, slice)| {
                            eval_chunk(
                                ci * CHUNK,
                                slice,
                                &mut norm,
                                &mut diag_acc,
                                &mut low_acc,
                                &mut high_acc,
                                &mut active_high,
                            );
                            (norm, diag_acc, low_acc, high_acc, active_high)
                        },
                    )
                    .reduce(
                        || {
                            (
                                0.0f64,
                                vec![0.0f64; n_diag],
                                vec![0.0f64; n_low],
                                vec![0.0f64; n_high],
                                Vec::new(),
                            )
                        },
                        |(na, mut da, mut la, mut ha, _), (nb, db, lb, hb, _)| {
                            for (a, b) in da.iter_mut().zip(db) {
                                *a += b;
                            }
                            for (a, b) in la.iter_mut().zip(lb) {
                                *a += b;
                            }
                            for (a, b) in ha.iter_mut().zip(hb) {
                                *a += b;
                            }
                            (na + nb, da, la, ha, Vec::new())
                        },
                    );
                (norm, diag, low, high)
            } else {
                let mut norm = 0.0f64;
                let mut diag_acc = vec![0.0f64; n_diag];
                let mut low_acc = vec![0.0f64; n_low];
                let mut high_acc = vec![0.0f64; n_high];
                let mut active_high = Vec::with_capacity(n_high);
                for (ci, slice) in amps.chunks(CHUNK).enumerate() {
                    eval_chunk(
                        ci * CHUNK,
                        slice,
                        &mut norm,
                        &mut diag_acc,
                        &mut low_acc,
                        &mut high_acc,
                        &mut active_high,
                    );
                }
                (norm, diag_acc, low_acc, high_acc)
            };
        #[cfg(not(feature = "parallel"))]
        let (norm_sq, diag_sums, low_sums, high_sums) = {
            let mut norm = 0.0f64;
            let mut diag_acc = vec![0.0f64; n_diag];
            let mut low_acc = vec![0.0f64; n_low];
            let mut high_acc = vec![0.0f64; n_high];
            let mut active_high = Vec::with_capacity(n_high);
            for (ci, slice) in amps.chunks(CHUNK).enumerate() {
                eval_chunk(
                    ci * CHUNK,
                    slice,
                    &mut norm,
                    &mut diag_acc,
                    &mut low_acc,
                    &mut high_acc,
                    &mut active_high,
                );
            }
            (norm, diag_acc, low_acc, high_acc)
        };

        if norm_sq == 0.0 {
            return Ok(vec![0.0; parsed.len()]);
        }
        let inv_norm = 1.0 / norm_sq;
        let mut out = vec![0.0f64; parsed.len()];
        for (&(idx, phase), sum) in diag_indices.iter().zip(diag_sums) {
            out[idx] = phase * sum * inv_norm;
        }
        for (&(idx, phase), sum) in low_off_indices.iter().zip(low_sums) {
            out[idx] = phase * sum * inv_norm;
        }
        for (&(idx, phase), sum) in high_off_indices.iter().zip(high_sums) {
            out[idx] = 2.0 * phase * sum * inv_norm;
        }
        Ok(out)
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.export_statevector_gpu();
        }
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        if self.amps.is_empty() {
            return Ok(Vec::new());
        }
        assert_eq!(
            self.amps.len(),
            dim,
            "real statevector amplitude length must match 2^num_qubits"
        );
        self.widen_amps_to_complex("statevector export")
    }
}

impl RealStatevectorBackend {
    /// `(<H>, <H^2>)` of the operator in `table` over the current real statevector from a
    /// single pass (or two real passes when `table` contains odd-Y skew-Hermitian terms).
    pub(crate) fn operator_moments(
        &self,
        table: &crate::observable::OperatorTable,
    ) -> Result<(f64, f64)> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.operator_moments_gpu(table);
        }
        Ok(Self::operator_moments_host(&self.amps, table))
    }

    /// Weighted expectation `<H>` on the current real statevector, routing large
    /// Hamiltonians through the tiled WHT operator kernel on CPU or GPU.
    pub(crate) fn observable_expectation_weighted(
        &self,
        terms: &[(f64, Vec<PauliTerm>)],
    ) -> Result<f64> {
        if terms.is_empty() {
            return Ok(0.0);
        }
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.observable_expectation_gpu(terms);
        }
        let mut even_signed: Vec<(f64, usize, usize)> = Vec::with_capacity(terms.len());
        for (coeff, factors) in terms {
            let (xm, zm, ny) = pauli_masks(factors, self.num_qubits)?;
            if *coeff != 0.0 && ny.is_multiple_of(2) {
                let sign = if (ny & 3) == 2 { -1.0 } else { 1.0 };
                even_signed.push((*coeff * sign, xm, zm));
            }
        }
        if even_signed.is_empty() {
            return Ok(0.0);
        }
        let amps = &self.amps;
        if amps.len() >= crate::backend::tiled_pauli::TILE_LEN
            && amps.len().is_power_of_two()
            && even_signed.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
        {
            let (s0, s1, _) = crate::backend::tiled_pauli::operator_moment_partials_real_tiled(
                amps,
                &even_signed,
            );
            return Ok(if s0 == 0.0 { 0.0 } else { s1 / s0 });
        }
        let raw_obs: Vec<Vec<PauliTerm>> = terms.iter().map(|(_, f)| f.clone()).collect();
        let vals = self.pauli_expectations(&raw_obs)?;
        Ok(terms.iter().zip(vals).map(|((c, _), v)| c * v).sum())
    }

    pub(super) fn operator_moments_host(
        state: &[f64],
        table: &crate::observable::OperatorTable,
    ) -> (f64, f64) {
        if state.is_empty() {
            return (0.0, 0.0);
        }
        let mut real_terms: Vec<(f64, usize, usize)> = Vec::with_capacity(table.zs.len());
        let mut imag_terms: Vec<(f64, usize, usize)> = Vec::new();
        for (g, &xmask) in table.xs.iter().enumerate() {
            for t in table.offsets[g]..table.offsets[g + 1] {
                let c = table.coefficients[t];
                let zm = table.zs[t];
                if c.re != 0.0 {
                    real_terms.push((c.re, xmask, zm));
                }
                if c.im != 0.0 {
                    imag_terms.push((c.im, xmask, zm));
                }
            }
        }
        if real_terms.is_empty() && imag_terms.is_empty() {
            return (0.0, 0.0);
        }
        let eval_half = |signed: &[(f64, usize, usize)]| -> (f64, f64, f64) {
            if signed.is_empty() {
                let s0: f64 = state.iter().map(|&a| a * a).sum();
                return (s0, 0.0, 0.0);
            }
            if state.len() >= crate::backend::tiled_pauli::TILE_LEN
                && state.len().is_power_of_two()
                && signed.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
                && signed.iter().all(|&(_, x, _)| x < state.len())
            {
                return crate::backend::tiled_pauli::operator_moment_partials_real_tiled(
                    state, signed,
                );
            }
            let accumulate = |base: usize, len: usize| -> (f64, f64, f64) {
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                for k in base..base + len {
                    let amp = state[k];
                    let mut h = 0.0;
                    for &(factor, xmask, zmask) in signed {
                        let source = k ^ xmask;
                        let sgn = if (source & zmask).count_ones() & 1 == 1 {
                            -1.0
                        } else {
                            1.0
                        };
                        h += factor * sgn * state[source];
                    }
                    s0 += amp * amp;
                    s1 += amp * h;
                    s2 += h * h;
                }
                (s0, s1, s2)
            };
            #[cfg(feature = "parallel")]
            if state.len() >= crate::platform::MIN_PAR_REDUCE_ELEMS {
                use rayon::prelude::*;
                let chunk = crate::platform::MIN_PAR_ELEMS;
                return state
                    .par_chunks(chunk)
                    .enumerate()
                    .map(|(c, block)| accumulate(c * chunk, block.len()))
                    .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
            }
            accumulate(0, state.len())
        };

        let (s0, s1, s2_re) = eval_half(&real_terms);
        let s2_im = if imag_terms.is_empty() {
            0.0
        } else {
            eval_half(&imag_terms).2
        };
        if s0 == 0.0 {
            (0.0, 0.0)
        } else {
            (s1 / s0, (s2_re + s2_im) / s0)
        }
    }
}
