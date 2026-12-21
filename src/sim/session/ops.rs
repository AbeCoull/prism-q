//! Execution, measurement, projection, reset, noise channel, and query
//! operations for [`Session`].

use std::collections::BTreeMap;

use num_complex::Complex64;
use rand::RngExt;

use super::migrate::expand_product_amplitudes;
use super::{Session, SessionState};
use crate::backend::Backend;
use crate::backend::validate::validate_distinct_qubits;
use crate::circuit::fusion::fuse_circuit;
use crate::circuit::noise::{NoiseChannel, NoiseEvent};
use crate::circuit::unitary::validate_controlled_targets;
use crate::circuit::{Circuit, GuardedRegion, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::LimitKnob;
use crate::sim::noise::{apply_noise_event_dm, kraus_1q};
use crate::sim::observable::PauliObservable;
use crate::sim::{bitstring, validate_weighted_observable};

impl Session {
    /// Apply every instruction in `circuit` to the persistent session state.
    ///
    /// Pure unitary circuits fuse through `circuit::fusion::fuse_circuit` on
    /// backends that support fused gates. Classical registers persist across
    /// calls and expand automatically if `circuit.num_classical_bits` exceeds
    /// the current register size.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if `circuit.num_qubits > self.num_qubits`,
    /// if the circuit contains a `Save` instruction, or if measurement/reset
    /// instructions run while the session is unnormalized.
    pub fn apply_circuit(&mut self, circuit: &Circuit) -> Result<()> {
        if circuit.num_qubits > self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "circuit has {} qubits, exceeding session width {}",
                    circuit.num_qubits, self.num_qubits
                ),
            });
        }
        let has_dynamic = validate_session_instructions(&circuit.instructions)?;
        if !self.normalized && has_dynamic {
            self.require_normalized("apply_circuit with measurements or resets")?;
        }
        if circuit.instructions.is_empty() {
            if circuit.num_classical_bits > self.classical_bits.len() {
                self.classical_bits
                    .resize(circuit.num_classical_bits, false);
            }
            return Ok(());
        }

        self.ensure_compatible_for_circuit(circuit)?;
        if circuit.num_classical_bits > self.classical_bits.len() {
            self.classical_bits
                .resize(circuit.num_classical_bits, false);
        }

        if !has_dynamic {
            let can_fuse =
                self.state.as_backend().supports_fused_gates() && circuit.instructions.len() >= 2;
            let fused;
            let insts: &[Instruction] = if can_fuse {
                fused = fuse_circuit(circuit, true);
                &fused.instructions
            } else {
                &circuit.instructions
            };
            // Fuse deferred checkpoint restore with a leading single-qubit gate pass.
            if self.pending_restore.is_some() {
                if let Some(Instruction::Gate { gate, targets }) = insts.first()
                    && gate.num_qubits() == 1
                    && let Some(cp) = self.pending_restore.take()
                    && let Some(src) = cp.host_sv_slice()
                    && let SessionState::Statevector(sv) = &mut self.state
                {
                    sv.load_host_state_with_1q(src, targets[0], gate.matrix_2x2());
                    if insts.len() > 1 {
                        return sv.apply_instructions(&insts[1..]);
                    }
                    return Ok(());
                }
                self.materialize_pending_restore()?;
            }
            return self.state.as_backend_mut().apply_instructions(insts);
        }

        self.materialize_pending_restore()?;
        self.apply_instruction_slice(&circuit.instructions)
    }

    fn apply_instruction_slice(&mut self, instructions: &[Instruction]) -> Result<()> {
        let mut idx = 0usize;
        while idx < instructions.len() {
            // Batch contiguous pure unitary gate runs for cache efficiency.
            let run_start = idx;
            while idx < instructions.len()
                && matches!(
                    instructions[idx],
                    Instruction::Gate { .. } | Instruction::Barrier { .. }
                )
            {
                idx += 1;
            }
            if idx > run_start {
                self.state
                    .as_backend_mut()
                    .apply_instructions(&instructions[run_start..idx])?;
                continue;
            }

            match &instructions[idx] {
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => {
                    self.measure_into(*qubit, *classical_bit)?;
                }
                Instruction::Reset { qubit } => {
                    self.reset(*qubit)?;
                }
                Instruction::Conditional {
                    condition,
                    gate,
                    targets,
                } => {
                    if condition.evaluate(&self.classical_bits) {
                        self.apply_gate(gate, targets)?;
                    }
                }
                Instruction::Region(region) => {
                    self.apply_region_dynamic(region)?;
                }
                Instruction::Save { label, .. } => {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "save point `{label}` is not supported in Session::apply_circuit; \
                             query state_vector(), probabilities(), or checkpoint() directly"
                        ),
                    });
                }
                Instruction::Gate { .. } | Instruction::Barrier { .. } => unreachable!(),
            }
            idx += 1;
        }
        Ok(())
    }

    fn apply_region_dynamic(&mut self, region: &GuardedRegion) -> Result<()> {
        if region.condition().evaluate(&self.classical_bits) {
            self.apply_instruction_slice(region.body())?;
        }
        Ok(())
    }

    /// Apply a single [`Gate`] on `targets`.
    pub fn apply_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        gate.validate_for_circuit(targets, self.num_qubits)?;
        self.ensure_compatible_for_gate(gate)?;
        if self.pending_restore.is_some() {
            if gate.num_qubits() == 1
                && let Some(cp) = self.pending_restore.take()
                && let Some(src) = cp.host_sv_slice()
                && let SessionState::Statevector(sv) = &mut self.state
            {
                sv.load_host_state_with_1q(src, targets[0], gate.matrix_2x2());
                return Ok(());
            }
            self.materialize_pending_restore()?;
        }
        let inst = Instruction::Gate {
            gate: gate.clone(),
            targets: targets.iter().copied().collect(),
        };
        self.state.as_backend_mut().apply(&inst)
    }

    /// Apply a `2^k x 2^k` row-major complex unitary matrix on `targets`
    /// (`targets[0]` = MSB).
    pub fn apply_unitary(&mut self, mat: Vec<Complex64>, targets: &[usize]) -> Result<()> {
        if targets.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "apply_unitary requires at least one target qubit".into(),
            });
        }
        validate_distinct_qubits("unitary", targets, self.num_qubits)?;
        let gate = Gate::unitary(mat, targets.len())?;
        self.apply_gate(&gate, targets)
    }

    /// Apply a `2^k x 2^k` unitary on `targets`, controlled on `controls` taking
    /// `control_values` (`true` for `|1>`, `false` for `|0>`), without building
    /// a `2^(c+k)` matrix on dense backends.
    pub fn apply_controlled_unitary(
        &mut self,
        mat: Vec<Complex64>,
        controls: &[usize],
        control_values: &[bool],
        targets: &[usize],
    ) -> Result<()> {
        let all = validate_controlled_targets(controls, control_values, targets, self.num_qubits)?;
        let base_gate = Gate::unitary(mat, targets.len())?;
        if controls.is_empty() {
            return self.apply_gate(&base_gate, targets);
        }
        if targets.len() == 1 {
            let num_controls =
                u8::try_from(controls.len()).map_err(|_| PrismError::InvalidParameter {
                    message: "controlled unitary supports at most 255 controls".into(),
                })?;
            let m2 = base_gate.matrix_2x2();
            let mcu = Gate::mcu(m2, num_controls);
            self.ensure_compatible_for_gate(&mcu)?;
            for (&c, &v) in controls.iter().zip(control_values.iter()) {
                if !v {
                    self.apply_gate(&Gate::X, &[c])?;
                }
            }
            self.apply_gate(&mcu, &all)?;
            for (&c, &v) in controls.iter().zip(control_values.iter()) {
                if !v {
                    self.apply_gate(&Gate::X, &[c])?;
                }
            }
            return Ok(());
        }

        // Direct multi-target controlled kernel on CPU Statevector and DensityMatrix.
        let base_mat = base_gate
            .dense_matrix()
            .expect("Gate::unitary always provides a dense matrix");
        let is_cpu_dense = match &self.state {
            SessionState::Statevector(_sv) => {
                #[cfg(feature = "gpu")]
                {
                    !_sv.is_gpu_resident()
                }
                #[cfg(not(feature = "gpu"))]
                {
                    true
                }
            }
            SessionState::DensityMatrix(_dm) => {
                #[cfg(feature = "gpu")]
                {
                    !_dm.is_gpu_resident()
                }
                #[cfg(not(feature = "gpu"))]
                {
                    true
                }
            }
            _ => false,
        };
        if !is_cpu_dense {
            if self.is_auto() {
                self.migrate_to_statevector()?;
            } else {
                let mut circuit = Circuit::new(self.num_qubits, 0);
                circuit.add_controlled_unitary(base_mat, controls, control_values, targets)?;
                return self.apply_circuit(&circuit);
            }
        }
        self.materialize_pending_restore()?;
        match &mut self.state {
            SessionState::Statevector(sv) => {
                sv.apply_controlled_matrix(controls, control_values, targets, &base_mat);
                Ok(())
            }
            SessionState::DensityMatrix(dm) => {
                dm.apply_controlled_matrix(controls, control_values, targets, &base_mat)
            }
            _ => unreachable!(),
        }
    }

    /// Apply a CPTP [`NoiseChannel`] to `targets` using exact mixed-state
    /// density-matrix evolution (`rho -> sum_i K_i rho K_i^dagger`).
    ///
    /// Under [`crate::BackendKind::Auto`], promotes a pure state to a density matrix
    /// (`|psi><psi|`) when within `limits.density_matrix_qubits`. Explicit
    /// pure-state sessions decline exact channels rather than silently substituting
    /// stochastic trajectory sampling; call [`Self::apply_channel_trajectory`] for
    /// explicit trajectory sampling.
    pub fn apply_channel(&mut self, channel: &NoiseChannel, targets: &[usize]) -> Result<()> {
        validate_channel_call(channel, targets, self.num_qubits)?;
        if matches!(
            channel,
            NoiseChannel::Leakage { .. }
                | NoiseChannel::Seepage { .. }
                | NoiseChannel::LeakageTransport { .. }
                | NoiseChannel::QuasiStatic { .. }
        ) {
            return Err(PrismError::BackendUnsupported {
                backend: format!("{:?}", self.backend()),
                operation: "per-shot memory noise channel in exact Session::apply_channel".into(),
            });
        }

        if !matches!(self.state, SessionState::DensityMatrix(_)) {
            if !self.is_auto() {
                return Err(PrismError::BackendUnsupported {
                    backend: format!("{:?}", self.backend()),
                    operation: "exact mixed-state apply_channel (use density_matrix backend, \
                                auto backend within density-matrix limits, or \
                                apply_channel_trajectory for stochastic sampling)"
                        .into(),
                });
            }
            self.migrate_to_density_matrix()?;
        }

        let SessionState::DensityMatrix(ref mut dm) = self.state else {
            unreachable!();
        };
        let event = NoiseEvent {
            channel: channel.clone(),
            qubits: targets.iter().copied().collect(),
        };
        apply_noise_event_dm(dm, &event);
        Ok(())
    }

    /// Apply one stochastic quantum-jump trajectory step of `channel` on `targets`,
    /// returning the index of the sampled Kraus operator.
    ///
    /// Preserves seeded reproducibility using the session's RNG stream without
    /// materializing candidate state vectors.
    pub fn apply_channel_trajectory(
        &mut self,
        channel: &NoiseChannel,
        targets: &[usize],
    ) -> Result<usize> {
        self.require_normalized("apply_channel_trajectory")?;
        validate_channel_call(channel, targets, self.num_qubits)?;
        let kraus = channel_to_flat_kraus(channel)?;

        if !matches!(self.state, SessionState::Statevector(_)) {
            if self.is_auto() {
                self.migrate_to_statevector()?;
            } else {
                return Err(PrismError::BackendUnsupported {
                    backend: format!("{:?}", self.backend()),
                    operation: "apply_channel_trajectory (requires Statevector or Auto session)"
                        .into(),
                });
            }
        }
        self.materialize_pending_restore()?;
        let SessionState::Statevector(ref mut sv) = self.state else {
            unreachable!();
        };
        sv.apply_kraus_trajectory(targets, &kraus)
    }

    /// Project `qubit` onto computational basis `outcome` (`false` for `|0>`,
    /// `true` for `|1>`), returning the outcome probability before projection.
    ///
    /// When `normalize` is `false`, the session records that the state is
    /// unnormalized; probability-dependent operations (`measure`, `sample`,
    /// `probabilities`, `expectation`, `reset`, `project`) will error until
    /// [`Self::normalize`] is called.
    ///
    /// Impossible outcomes (`p <= 1e-15`) return `InvalidParameter` without
    /// mutating the session state.
    pub fn project(&mut self, qubit: usize, outcome: bool, normalize: bool) -> Result<f64> {
        self.require_normalized("project")?;
        self.check_qubit(qubit)?;
        self.materialize_pending_restore()?;

        if !normalize && matches!(self.state, SessionState::Stabilizer(_)) && self.is_auto() {
            // Stabilizer tableaus cannot store unnormalized amplitudes for 50/50 outcomes;
            // attempt exact migration only if needed.
            let res = match &mut self.state {
                SessionState::Stabilizer(b) => b.project_qubit(qubit, outcome, false),
                _ => unreachable!(),
            };
            match res {
                Ok(p) => {
                    if (p - 1.0).abs() > 1e-12 {
                        self.normalized = false;
                    }
                    return Ok(p);
                }
                Err(PrismError::BackendUnsupported { .. }) => {
                    self.migrate_to_statevector()?;
                }
                Err(e) => return Err(e),
            }
        }

        let prob = match &mut self.state {
            SessionState::Statevector(b) => b.project_qubit(qubit, outcome, normalize)?,
            SessionState::DensityMatrix(b) => b.project_qubit(qubit, outcome, normalize)?,
            SessionState::Stabilizer(b) => b.project_qubit(qubit, outcome, normalize)?,
            SessionState::Product(b) => b.project_qubit(qubit, outcome, normalize)?,
            SessionState::Sparse(b) => b.project_qubit(qubit, outcome, normalize)?,
            SessionState::Mps(b) => b.project_qubit(qubit, outcome, normalize)?,
        };
        if !normalize {
            self.normalized = false;
        }
        Ok(prob)
    }

    /// Renormalize the session state in place and return the squared norm (for
    /// pure states) or trace (for density matrices) before normalization.
    pub fn normalize(&mut self) -> Result<f64> {
        self.materialize_pending_restore()?;
        let norm_val = match &mut self.state {
            SessionState::Statevector(b) => b.normalize_state()?,
            SessionState::DensityMatrix(b) => b.normalize_state()?,
            SessionState::Product(b) => b.normalize_state()?,
            SessionState::Sparse(b) => b.normalize_state()?,
            SessionState::Mps(b) => b.normalize_state()?,
            SessionState::Stabilizer(_) => 1.0,
        };
        self.normalized = true;
        Ok(norm_val)
    }

    /// Measure `qubit` in the computational basis with collapse, advancing the
    /// session's RNG state and returning the sampled outcome.
    pub fn measure(&mut self, qubit: usize) -> Result<bool> {
        self.require_normalized("measure")?;
        self.check_qubit(qubit)?;
        self.materialize_pending_restore()?;
        match &mut self.state {
            SessionState::Statevector(b) => b.measure_qubit(qubit),
            SessionState::DensityMatrix(b) => b.measure_qubit(qubit),
            SessionState::Stabilizer(b) => b.measure_qubit_native(qubit),
            SessionState::Product(b) => b.measure_qubit(qubit),
            SessionState::Sparse(b) => b.measure_qubit(qubit),
            SessionState::Mps(b) => b.measure_qubit_native(qubit),
        }
    }

    /// Measure `qubit` and record the outcome into `classical_bit`, expanding the
    /// session's classical register if needed.
    pub fn measure_into(&mut self, qubit: usize, classical_bit: usize) -> Result<bool> {
        let outcome = self.measure(qubit)?;
        if classical_bit >= self.classical_bits.len() {
            self.classical_bits.resize(classical_bit + 1, false);
        }
        self.classical_bits[classical_bit] = outcome;
        Ok(outcome)
    }

    /// Measure each qubit in `qubits` sequentially in order, returning the outcomes.
    pub fn measure_qubits(&mut self, qubits: &[usize]) -> Result<Vec<bool>> {
        self.require_normalized("measure_qubits")?;
        for &q in qubits {
            self.check_qubit(q)?;
        }
        let mut outcomes = Vec::with_capacity(qubits.len());
        for &q in qubits {
            outcomes.push(self.measure(q)?);
        }
        Ok(outcomes)
    }

    /// Reset `qubit` to `|0>`.
    ///
    /// On [`crate::DensityMatrixBackend`], applies the exact reset channel
    /// `rho -> |0><0| (x) Tr_q(rho)`. On pure-state backends, performs sampled
    /// measurement collapse followed by conditional `X` using the session RNG.
    pub fn reset(&mut self, qubit: usize) -> Result<()> {
        self.require_normalized("reset")?;
        self.check_qubit(qubit)?;
        self.materialize_pending_restore()?;
        self.state.as_backend_mut().reset(qubit)
    }

    /// Exact computational-basis probability distribution (`2^n` entries, `q[0]` = LSB).
    pub fn probabilities(&mut self) -> Result<Vec<f64>> {
        self.require_normalized("probabilities")?;
        if let Some(cp) = &self.pending_restore
            && let Some(src) = cp.host_sv_slice()
        {
            crate::backend::dense_statevector_len(
                "Statevector",
                "probabilities",
                self.num_qubits,
                &self.limits,
            )?;
            let mut probs = vec![0.0_f64; src.len()];
            #[cfg(feature = "parallel")]
            if self.num_qubits >= crate::backend::kernel_parallel_qubits() {
                use crate::backend::MIN_PAR_ELEMS;
                use rayon::prelude::*;
                src.par_chunks(MIN_PAR_ELEMS)
                    .zip(probs.par_chunks_mut(MIN_PAR_ELEMS))
                    .for_each(|(s, d)| crate::backend::simd::norm_sqr_to_slice(s, d));
                return Ok(probs);
            }
            crate::backend::simd::norm_sqr_to_slice(src, &mut probs);
            return Ok(probs);
        }
        self.state.as_backend_mut().probabilities()
    }

    /// Exact expectation value `<O>` (or `Tr(rho O)`) of a [`PauliObservable`].
    pub fn expectation(&mut self, observable: &PauliObservable) -> Result<f64> {
        self.require_normalized("expectation")?;
        let terms = observable.terms();
        validate_weighted_observable(terms, self.num_qubits)?;
        let mut non_id_indices = Vec::new();
        let mut non_id_strings = Vec::new();
        let mut total = 0.0f64;
        for (idx, (coeff, factors)) in terms.iter().enumerate() {
            if factors.is_empty() {
                total += *coeff;
            } else {
                non_id_indices.push(idx);
                non_id_strings.push(factors.clone());
            }
        }
        if !non_id_strings.is_empty() {
            let vals = if let Some(cp) = &self.pending_restore
                && let Some(src) = cp.host_sv_slice()
            {
                let masks = non_id_strings
                    .iter()
                    .map(|obs| crate::observable::pauli_masks(obs, self.num_qubits))
                    .collect::<Result<Vec<_>>>()?;
                crate::backend::pauli_eval::pauli_expectations_from_masks(src, &masks).0
            } else {
                self.state
                    .as_backend_mut()
                    .pauli_expectations(&non_id_strings)?
            };
            for (idx, val) in non_id_indices.into_iter().zip(vals) {
                total += terms[idx].0 * val;
            }
        }
        Ok(total)
    }

    /// Non-destructive computational-basis sampling (`shots` basis indices, `q[0]` = LSB).
    ///
    /// Advances the session's RNG stream without collapsing or mutating the quantum state.
    pub fn sample(&mut self, shots: usize) -> Result<Vec<usize>> {
        self.require_normalized("sample")?;
        if shots == 0 {
            return Ok(Vec::new());
        }
        let seed: u64 = self.state.rng_mut().random();
        if self.pending_restore.is_none() && self.state.as_backend().supports_native_sampling() {
            let samples = self
                .state
                .as_backend_mut()
                .sample_basis_states(shots, seed)?;
            let mut out = Vec::with_capacity(shots);
            for s in 0..shots {
                let mut val = 0usize;
                for q in 0..self.num_qubits.min(usize::BITS as usize) {
                    if samples.bit(s, q) {
                        val |= 1usize << q;
                    }
                }
                out.push(val);
            }
            return Ok(out);
        }

        let probs = self.probabilities()?;
        let mut cdf = Vec::with_capacity(probs.len());
        let mut acc = 0.0f64;
        for &p in &probs {
            acc += p.max(0.0);
            cdf.push(acc);
        }
        let total = acc.max(1e-15);
        let mut out = Vec::with_capacity(shots);
        let rng = self.state.rng_mut();
        for _ in 0..shots {
            let u = rng.random::<f64>() * total;
            let idx = cdf
                .partition_point(|&c| c <= u)
                .min(probs.len().saturating_sub(1));
            out.push(idx);
        }
        Ok(out)
    }

    /// Non-destructive computational-basis shot counts as LSB-first bitstrings.
    ///
    /// Advances the session's RNG stream without mutating the quantum state.
    pub fn sample_counts(&mut self, shots: usize) -> Result<BTreeMap<String, usize>> {
        self.require_normalized("sample_counts")?;
        if shots == 0 {
            return Ok(BTreeMap::new());
        }
        if self.pending_restore.is_none() && self.state.as_backend().supports_native_sampling() {
            let seed: u64 = self.state.rng_mut().random();
            let samples = self
                .state
                .as_backend_mut()
                .sample_basis_states(shots, seed)?;
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut key = String::with_capacity(self.num_qubits);
            for s in 0..shots {
                key.clear();
                for q in 0..self.num_qubits {
                    key.push(if samples.bit(s, q) { '1' } else { '0' });
                }
                if let Some(c) = counts.get_mut(&key) {
                    *c += 1;
                } else {
                    counts.insert(key.clone(), 1);
                }
            }
            return Ok(counts);
        }

        let indices = self.sample(shots)?;
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for idx in indices {
            let word = idx as u64;
            *counts
                .entry(bitstring(&[word], self.num_qubits))
                .or_insert(0) += 1;
        }
        Ok(counts)
    }

    /// Export an owned copy of the pure statevector (`2^n` amplitudes, `q[0]` = LSB).
    ///
    /// # Errors
    /// Returns `BackendUnsupported` on density-matrix sessions.
    /// Returns `ResourceLimit` if `num_qubits` exceeds `limits.export_qubits`.
    pub fn state_vector(&mut self) -> Result<Vec<Complex64>> {
        if let Some(cp) = &self.pending_restore
            && let Some(src) = cp.host_sv_slice()
        {
            crate::backend::dense_statevector_len(
                "Statevector",
                "state_vector",
                self.num_qubits,
                &self.limits,
            )?;
            return Ok(src.to_vec());
        }
        match &mut self.state {
            SessionState::DensityMatrix(_) => Err(PrismError::BackendUnsupported {
                backend: "DensityMatrix".into(),
                operation: "state_vector() on a mixed-state DensityMatrix session".into(),
            }),
            SessionState::Statevector(sv) => {
                #[cfg(feature = "gpu")]
                if sv.is_gpu_resident() {
                    return crate::backend::Backend::export_statevector(sv.as_mut());
                }
                crate::backend::dense_statevector_len(
                    "Statevector",
                    "state_vector",
                    self.num_qubits,
                    &self.limits,
                )?;
                Ok(sv.ensure_folded_state().to_vec())
            }
            SessionState::Product(prod) => {
                crate::backend::dense_statevector_len(
                    "ProductState",
                    "state_vector",
                    self.num_qubits,
                    &self.limits,
                )?;
                let dim = 1usize << self.num_qubits;
                let mut out = vec![Complex64::new(0.0, 0.0); dim];
                expand_product_amplitudes(prod, &mut out);
                Ok(out)
            }
            other => other.as_backend_mut().export_statevector(),
        }
    }

    /// Export an owned copy of the `2^n x 2^n` row-major density matrix.
    ///
    /// On a density-matrix session, returns `rho` directly. On a pure-state
    /// session, constructs `|psi><psi|` after verifying `limits.density_matrix_qubits`.
    pub fn density_matrix(&mut self) -> Result<Vec<Complex64>> {
        match &self.state {
            SessionState::DensityMatrix(dm) => dm.density_matrix(),
            _ => {
                crate::backend::check_state_allocation(
                    "density_matrix",
                    self.num_qubits,
                    self.limits.density_matrix_qubits,
                    LimitKnob::DensityMatrixQubits,
                )?;
                let psi = self.state_vector()?;
                let d = psi.len();
                let mut rho = vec![Complex64::new(0.0, 0.0); d * d];
                for r in 0..d {
                    let pr = psi[r];
                    for c in 0..d {
                        rho[r * d + c] = pr * psi[c].conj();
                    }
                }
                Ok(rho)
            }
        }
    }
}

fn validate_session_instructions(instructions: &[Instruction]) -> Result<bool> {
    let mut has_dynamic = false;
    for inst in instructions {
        match inst {
            Instruction::Save { label, .. } => {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "save point `{label}` is not supported in Session::apply_circuit"
                    ),
                });
            }
            Instruction::Measure { .. } | Instruction::Reset { .. } => {
                has_dynamic = true;
            }
            Instruction::Conditional { gate, .. } => {
                gate.validate_parameters()?;
                has_dynamic = true;
            }
            Instruction::Region(region) => {
                has_dynamic = true;
                validate_session_instructions(region.body())?;
            }
            Instruction::Gate { gate, .. } => {
                gate.validate_parameters()?;
            }
            Instruction::Barrier { .. } => {}
        }
    }
    Ok(has_dynamic)
}

fn validate_channel_call(
    channel: &NoiseChannel,
    targets: &[usize],
    num_qubits: usize,
) -> Result<()> {
    channel.validate()?;
    let expected = channel.num_qubits();
    if targets.len() != expected {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "noise channel expects {expected} target qubit(s), got {}",
                targets.len()
            ),
        });
    }
    validate_distinct_qubits("noise channel", targets, num_qubits)
}

fn channel_to_flat_kraus(channel: &NoiseChannel) -> Result<Vec<Vec<Complex64>>> {
    match channel {
        NoiseChannel::Kraus { kraus, .. } => Ok(kraus.clone()),
        NoiseChannel::Kraus2q { kraus } => Ok(kraus
            .iter()
            .map(|m| m.iter().flatten().copied().collect())
            .collect()),
        NoiseChannel::TwoQubitDepolarizing { p } => {
            let p_id = (1.0 - *p).max(0.0).sqrt();
            let p_pauli = (*p / 15.0).max(0.0).sqrt();
            let paulis_1q = [
                Gate::Id.matrix_2x2(),
                Gate::X.matrix_2x2(),
                Gate::Y.matrix_2x2(),
                Gate::Z.matrix_2x2(),
            ];
            let mut ops = Vec::with_capacity(16);
            for (i, pa) in paulis_1q.iter().enumerate() {
                for (j, pb) in paulis_1q.iter().enumerate() {
                    let scale = if i == 0 && j == 0 { p_id } else { p_pauli };
                    if scale == 0.0 {
                        continue;
                    }
                    let mut m = vec![Complex64::new(0.0, 0.0); 16];
                    for r0 in 0..2 {
                        for r1 in 0..2 {
                            for c0 in 0..2 {
                                for c1 in 0..2 {
                                    m[(r0 * 2 + r1) * 4 + (c0 * 2 + c1)] =
                                        pa[r0][c0] * pb[r1][c1] * scale;
                                }
                            }
                        }
                    }
                    ops.push(m);
                }
            }
            Ok(ops)
        }
        NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::LeakageTransport { .. }
        | NoiseChannel::QuasiStatic { .. } => Err(PrismError::BackendUnsupported {
            backend: "Statevector".into(),
            operation: "per-shot memory noise channel in apply_channel_trajectory".into(),
        }),
        other => Ok(kraus_1q(other)
            .into_iter()
            .map(|m| vec![m[0][0], m[0][1], m[1][0], m[1][1]])
            .collect()),
    }
}
