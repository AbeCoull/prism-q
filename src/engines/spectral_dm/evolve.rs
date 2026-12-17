//! Gate evolution, Kraus compression, observables, and export for [`SpectralDmState`].

use std::borrow::Cow;

use num_complex::Complex64;

#[cfg(feature = "parallel")]
use crate::backend::kernel_parallel_qubits;
use crate::backend::pauli_eval::pauli_sandwiches_from_masks;
use crate::backend::{reserve_dense_output, statevector_probability_len};
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
use crate::circuit::{Circuit, Instruction};
use crate::engines::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::engines::unified_pauli::PauliTerm;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::observable::{
    PauliObservable, pauli_masks, validate_observable, validate_observables,
    validate_weighted_observable,
};

use super::linalg::{
    build_1q_kraus_gram, build_1q_kraus_recomb, build_2q_kraus_gram, build_2q_kraus_recomb,
    colmajor_matmul, gram_hermitian_into, hermitian_evd_descending_into, pack_1q_sectors,
    pack_2q_sectors, push_single_kraus_tape, unpack_1q_sectors, unpack_2q_sectors,
};

use super::*;

impl SpectralDmState {
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn rank(&self) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.rank();
        }
        self.kets.len()
    }

    pub fn discarded_trace(&self) -> f64 {
        self.discarded_trace
    }

    pub fn trace(&self) -> f64 {
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.trace().expect("GPU spectral trace readback failed");
        }
        let mut tr = 0.0;
        for ket in &self.kets {
            tr += crate::backend::state_norm_sqr(ket.state_vector());
        }
        tr
    }

    /// Unnormalized purity `Tr(rho_tilde^2) = ||Phi^H Phi||_F^2` of the retained state.
    pub fn purity(&self) -> f64 {
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.purity().expect("GPU spectral purity readback failed");
        }
        let r = self.kets.len();
        if r == 1 {
            let tr = crate::backend::state_norm_sqr(self.kets[0].state_vector());
            return tr * tr;
        }
        let dim = 1usize << self.num_qubits;
        let mut sum = 0.0;
        for a in 0..r {
            let sa = self.kets[a].state_vector();
            let diag = crate::backend::state_norm_sqr(sa);
            sum += diag * diag;
            for b in (a + 1)..r {
                let sb = self.kets[b].state_vector();
                #[cfg(feature = "parallel")]
                let inner = if dim >= (1 << 14) {
                    use rayon::prelude::*;
                    sa.par_chunks(4096)
                        .zip(sb.par_chunks(4096))
                        .map(|(ca, cb)| {
                            ca.iter()
                                .zip(cb.iter())
                                .fold(ZERO, |acc, (&za, &zb)| acc + za.conj() * zb)
                        })
                        .reduce(|| ZERO, |x, y| x + y)
                } else {
                    sa.iter()
                        .zip(sb.iter())
                        .fold(ZERO, |acc, (&za, &zb)| acc + za.conj() * zb)
                };
                #[cfg(not(feature = "parallel"))]
                let inner = {
                    let _ = dim;
                    sa.iter()
                        .zip(sb.iter())
                        .fold(ZERO, |acc, (&za, &zb)| acc + za.conj() * zb)
                };
                sum += 2.0 * inner.norm_sqr();
            }
        }
        sum
    }

    pub fn report(&self) -> SpectralDmReport {
        SpectralDmReport {
            rank: self.rank(),
            max_rank_seen: self.max_rank_seen,
            trace: self.trace(),
            purity: self.purity(),
            discarded_trace: self.discarded_trace,
            compression_steps: self.compression_steps,
        }
    }

    /// Apply a unitary gate to every spectral eigenket.
    pub fn apply_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        gate.validate_targets(targets, self.num_qubits)?;
        self.apply_gate_unchecked(gate, targets)
    }

    pub(super) fn apply_gate_unchecked(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            return g.apply_gate_unchecked(gate, targets);
        }
        apply_gate_to_kets(&mut self.kets, self.num_qubits, gate, targets);
        Ok(())
    }

    pub(super) fn apply_unitary_stretch(&mut self, instructions: &[Instruction]) -> Result<()> {
        if instructions.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            return g.apply_unitary_stretch(instructions, self.options.fuse_unitary_runs);
        }
        let stream: Cow<'_, [Instruction]> =
            if self.options.fuse_unitary_runs && instructions.len() > 1 {
                let mut sub = Circuit::new(self.num_qubits, 0);
                sub.instructions = instructions.to_vec();
                match fuse_circuit_for_profile(&sub, true, self.num_qubits, FusionProfile::Host) {
                    Cow::Borrowed(_) => Cow::Borrowed(instructions),
                    Cow::Owned(fused) => Cow::Owned(fused.instructions),
                }
            } else {
                Cow::Borrowed(instructions)
            };

        #[cfg(feature = "parallel")]
        if self.num_qubits < kernel_parallel_qubits() && self.kets.len() > 1 {
            use rayon::prelude::*;
            let slice = stream.as_ref();
            self.kets.par_iter_mut().for_each(|ket| {
                for inst in slice {
                    if let Instruction::Gate { gate, targets } = inst {
                        ket.dispatch_gate(gate, targets);
                    }
                }
            });
            return Ok(());
        }

        for ket in &mut self.kets {
            for inst in stream.as_ref() {
                if let Instruction::Gate { gate, targets } = inst {
                    ket.dispatch_gate(gate, targets);
                }
            }
        }
        Ok(())
    }

    /// Apply a general single-qubit Kraus channel with matrix-free Gram compression.
    pub fn apply_1q_kraus(&mut self, qubit: usize, kraus: &[[[Complex64; 2]; 2]]) -> Result<()> {
        validate_target(qubit, self.num_qubits)?;
        self.apply_1q_kraus_recorded(qubit, kraus, None)
    }

    pub(super) fn apply_1q_kraus_recorded(
        &mut self,
        qubit: usize,
        kraus: &[[[Complex64; 2]; 2]],
        mut tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            let (r_new, dropped, compressed) =
                g.apply_1q_kraus_recorded(qubit, kraus, self.options, tape)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            if compressed {
                self.compression_steps += 1;
            }
            return Ok(());
        }
        validate_target(qubit, self.num_qubits)?;
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "single-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "single-qubit")?;
        if kraus.len() == 1 {
            // Single Kraus op: apply directly without eigendecomposition.
            let op = kraus[0];
            let r = self.kets.len();
            push_single_kraus_tape(&mut tape, CompressionKind::OneQubit(qubit), r, &op);
            self.apply_gate_unchecked(&Gate::Fused(Box::new(op)), &[qubit])?;
            return Ok(());
        }

        with_spectral_pool(self.num_qubits, || {
            let r = self.kets.len();
            let m = kraus.len();
            let half = 1usize << (self.num_qubits - 1);

            check_spectral_budget(self.num_qubits, r, &self.limits, "apply_1q_kraus")?;
            pack_1q_sectors(&self.kets, self.num_qubits, qubit, &mut self.scratch_s)?;
            let s_len = half * 2 * r;
            gram_hermitian_into(&self.scratch_s[..s_len], half, 2 * r, &mut self.scratch_a)?;
            let a_mat = &self.scratch_a[..(2 * r) * (2 * r)];

            let mr = m * r;
            let g_len = mr * mr;
            ensure_complex_scratch(&mut self.scratch_g, g_len, "apply_1q_kraus")?;
            build_1q_kraus_gram(a_mat, r, kraus, &mut self.scratch_g[..g_len]);

            hermitian_evd_descending_into(
                &self.scratch_g[..g_len],
                mr,
                &mut self.scratch_evals,
                &mut self.scratch_evecs,
                &mut self.scratch_order,
            )?;
            let (r_new, dropped) = select_retained_rank(&self.scratch_evals[..mr], self.options);
            check_spectral_budget(self.num_qubits, r_new, &self.limits, "apply_1q_kraus")?;

            // Column-major (2r x 2r_new) effective operator matrix C.
            let rows_c = 2 * r;
            let cols_c = 2 * r_new;
            let c_len = rows_c * cols_c;
            ensure_complex_scratch(&mut self.scratch_c, c_len, "apply_1q_kraus")?;
            build_1q_kraus_recomb(
                &self.scratch_evecs[..mr * mr],
                r,
                r_new,
                kraus,
                &mut self.scratch_c[..c_len],
            );

            colmajor_matmul(
                &self.scratch_s[..s_len],
                &self.scratch_c[..c_len],
                half,
                rows_c,
                cols_c,
                false,
                &mut self.scratch_out,
            )?;

            self.resize_kets(r_new)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            self.compression_steps += 1;
            unpack_1q_sectors(
                &self.scratch_out[..half * cols_c],
                self.num_qubits,
                qubit,
                &mut self.kets,
            );

            if let Some(log) = tape {
                log.push(RecordedCompression {
                    kind: CompressionKind::OneQubit(qubit),
                    r_in: r,
                    r_out: r_new,
                    c_mat: self.scratch_c[..c_len].to_vec(),
                });
            }
            Ok(())
        })
    }

    /// Apply a general two-qubit Kraus channel on `(q0, q1)` with matrix-free Gram compression.
    pub fn apply_2q_kraus(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
    ) -> Result<()> {
        self.apply_2q_kraus_recorded(q0, q1, kraus, None)
    }

    pub(super) fn apply_2q_kraus_recorded(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
        mut tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            let (r_new, dropped, compressed) =
                g.apply_2q_kraus_recorded(q0, q1, kraus, self.options, tape)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            if compressed {
                self.compression_steps += 1;
            }
            return Ok(());
        }
        validate_target(q0, self.num_qubits)?;
        validate_target(q1, self.num_qubits)?;
        if q0 == q1 {
            return Err(PrismError::InvalidParameter {
                message: format!("two-qubit Kraus targets must be distinct, got ({q0}, {q1})"),
            });
        }
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "two-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "two-qubit")?;
        if kraus.len() == 1 {
            let op = kraus[0];
            let r = self.kets.len();
            push_single_kraus_tape(&mut tape, CompressionKind::TwoQubit(q0, q1), r, &op);
            self.apply_gate_unchecked(&Gate::Fused2q(Box::new(op)), &[q0, q1])?;
            return Ok(());
        }

        with_spectral_pool(self.num_qubits, || {
            let r = self.kets.len();
            let m = kraus.len();
            let quarter = 1usize << (self.num_qubits - 2);

            check_spectral_budget(self.num_qubits, r, &self.limits, "apply_2q_kraus")?;
            pack_2q_sectors(&self.kets, self.num_qubits, q0, q1, &mut self.scratch_s)?;
            let s_len = quarter * 4 * r;
            gram_hermitian_into(
                &self.scratch_s[..s_len],
                quarter,
                4 * r,
                &mut self.scratch_a,
            )?;
            let a_mat = &self.scratch_a[..(4 * r) * (4 * r)];

            let mr = m * r;
            let g_len = mr * mr;
            ensure_complex_scratch(&mut self.scratch_g, g_len, "apply_2q_kraus")?;
            build_2q_kraus_gram(a_mat, r, kraus, &mut self.scratch_g[..g_len]);

            hermitian_evd_descending_into(
                &self.scratch_g[..g_len],
                mr,
                &mut self.scratch_evals,
                &mut self.scratch_evecs,
                &mut self.scratch_order,
            )?;
            let (r_new, dropped) = select_retained_rank(&self.scratch_evals[..mr], self.options);
            check_spectral_budget(self.num_qubits, r_new, &self.limits, "apply_2q_kraus")?;

            let rows_c = 4 * r;
            let cols_c = 4 * r_new;
            let c_len = rows_c * cols_c;
            ensure_complex_scratch(&mut self.scratch_c, c_len, "apply_2q_kraus")?;
            build_2q_kraus_recomb(
                &self.scratch_evecs[..mr * mr],
                r,
                r_new,
                kraus,
                &mut self.scratch_c[..c_len],
            );

            colmajor_matmul(
                &self.scratch_s[..s_len],
                &self.scratch_c[..c_len],
                quarter,
                rows_c,
                cols_c,
                false,
                &mut self.scratch_out,
            )?;

            self.resize_kets(r_new)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            self.compression_steps += 1;
            unpack_2q_sectors(
                &self.scratch_out[..quarter * cols_c],
                self.num_qubits,
                q0,
                q1,
                &mut self.kets,
            );

            if let Some(log) = tape {
                log.push(RecordedCompression {
                    kind: CompressionKind::TwoQubit(q0, q1),
                    r_in: r,
                    r_out: r_new,
                    c_mat: self.scratch_c[..c_len].to_vec(),
                });
            }
            Ok(())
        })
    }

    pub(super) fn resize_kets(&mut self, r_new: usize) -> Result<()> {
        if r_new < self.kets.len() {
            let cap = self.options.max_rank.saturating_sub(r_new);
            for ket in self.kets.drain(r_new..) {
                if self.ket_pool.len() < cap {
                    self.ket_pool.push(ket);
                }
            }
            self.ket_pool.truncate(cap);
        } else if r_new > self.kets.len() {
            let need = r_new - self.kets.len();
            let from_pool = need.min(self.ket_pool.len());
            let alloc_count = need - from_pool;
            let mut fresh = Vec::with_capacity(alloc_count);
            for _ in 0..alloc_count {
                fresh.push(zero_ket_with_limits(self.num_qubits, &self.limits)?);
            }
            for _ in 0..from_pool {
                self.kets.push(self.ket_pool.pop().unwrap());
            }
            self.kets.extend(fresh);
        }
        Ok(())
    }

    /// Apply a deterministic reset channel `|0><0| rho |0><0| + |0><1| rho |1><0|` on `qubit`.
    pub fn apply_reset(&mut self, qubit: usize) -> Result<()> {
        validate_target(qubit, self.num_qubits)?;
        let kraus = [[[ONE, ZERO], [ZERO, ZERO]], [[ZERO, ONE], [ZERO, ZERO]]];
        self.apply_1q_kraus_recorded(qubit, &kraus, None)
    }

    /// Apply a CPTP [`NoiseChannel`] on `targets`.
    pub fn apply_channel(&mut self, targets: &[usize], channel: &NoiseChannel) -> Result<()> {
        self.apply_channel_recorded(targets, channel, None)
    }

    pub(super) fn apply_channel_recorded(
        &mut self,
        targets: &[usize],
        channel: &NoiseChannel,
        tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<()> {
        match resolve_channel_kraus(targets, channel, self.num_qubits)? {
            ChannelKraus::Identity => Ok(()),
            ChannelKraus::OneQ(q, ops) => self.apply_1q_kraus_recorded(q, &ops, tape),
            ChannelKraus::TwoQ(q0, q1, ops) => self.apply_2q_kraus_recorded(q0, q1, &ops, tape),
        }
    }

    /// Evolve the state through `circuit` under optional CPTP `noise`.
    ///
    /// Rejects measurements, classical conditionals, guarded regions, save instructions,
    /// readout error, leakage, and quasi-static channels before mutating state.
    pub fn evolve(&mut self, circuit: &Circuit, noise: Option<&NoiseModel>) -> Result<()> {
        validate_evolution_inputs(circuit, noise, self.num_qubits, true)?;

        with_spectral_pool(self.num_qubits, || {
            let mut pending: Vec<Instruction> = Vec::new();
            for (idx, inst) in circuit.instructions.iter().enumerate() {
                let events: &[NoiseEvent] = noise
                    .and_then(|m| m.after_gate.get(idx))
                    .map_or(&[], Vec::as_slice);
                match inst {
                    Instruction::Gate { .. } => {
                        pending.push(inst.clone());
                        if !events.is_empty() {
                            self.apply_unitary_stretch(&pending)?;
                            pending.clear();
                            for ev in events {
                                self.apply_channel(&ev.qubits, &ev.channel)?;
                            }
                        }
                    }
                    Instruction::Reset { qubit } => {
                        self.apply_unitary_stretch(&pending)?;
                        pending.clear();
                        self.apply_reset(*qubit)?;
                        for ev in events {
                            self.apply_channel(&ev.qubits, &ev.channel)?;
                        }
                    }
                    Instruction::Barrier { .. } => {
                        self.apply_unitary_stretch(&pending)?;
                        pending.clear();
                        for ev in events {
                            self.apply_channel(&ev.qubits, &ev.channel)?;
                        }
                    }
                    Instruction::Measure { .. }
                    | Instruction::Conditional { .. }
                    | Instruction::Region(_)
                    | Instruction::Save { .. } => unreachable!("validated above"),
                }
            }
            self.apply_unitary_stretch(&pending)?;
            Ok(())
        })
    }

    /// Computational basis diagonal `P(x) = <x|rho_tilde|x> = sum_k |phi_k[x]|^2`.
    pub fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = statevector_probability_len("spectral_dm", self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, "spectral_dm", "probabilities")?;
        probs.resize(dim, 0.0);
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            g.probabilities(&mut probs)?;
            return Ok(probs);
        }
        for ket in &self.kets {
            for (p, &z) in probs.iter_mut().zip(ket.state_vector().iter()) {
                *p += z.norm_sqr();
            }
        }
        Ok(probs)
    }

    /// Expectation `Tr(rho_tilde P)` on the unnormalized retained spectral state.
    ///
    /// Under CPTP evolution, differs from the exact mixed-state expectation by at most
    /// `discarded_trace()`.
    pub fn pauli_expectation(&self, terms: &[PauliTerm]) -> Result<f64> {
        validate_observable(terms, self.num_qubits)?;
        let (xmask, zmask, num_y) = pauli_masks(terms, self.num_qubits)?;
        let mask = [(xmask, zmask, num_y)];
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return Ok(g.pauli_expectations(&mask)?[0]);
        }
        let mut total = 0.0;
        for ket in &self.kets {
            let s = ket.state_vector();
            total += pauli_sandwiches_from_masks(s, s, &mask)[0].re;
        }
        Ok(total)
    }

    /// Expectations `Tr(rho_tilde P_k)` on the unnormalized retained spectral state.
    pub fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        validate_observables(observables, self.num_qubits)?;
        let masks: Vec<(usize, usize, u32)> = observables
            .iter()
            .map(|terms| pauli_masks(terms, self.num_qubits))
            .collect::<Result<_>>()?;
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.pauli_expectations(&masks);
        }
        let mut totals = vec![0.0f64; observables.len()];
        for ket in &self.kets {
            let s = ket.state_vector();
            let vals = pauli_sandwiches_from_masks(s, s, &masks);
            for (acc, v) in totals.iter_mut().zip(vals) {
                *acc += v.re;
            }
        }
        Ok(totals)
    }

    /// Expectation `Tr(rho_tilde H)` on the unnormalized retained spectral state for a
    /// weighted [`PauliObservable`].
    pub fn observable_expectation(&self, observable: &PauliObservable) -> Result<f64> {
        validate_weighted_observable(observable.terms(), self.num_qubits)?;
        let masks: Vec<(usize, usize, u32)> = observable
            .terms()
            .iter()
            .map(|(_, terms)| pauli_masks(terms, self.num_qubits))
            .collect::<Result<_>>()?;
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            let vals = g.pauli_expectations(&masks)?;
            return Ok(observable
                .terms()
                .iter()
                .zip(vals)
                .map(|((coeff, _), v)| coeff * v)
                .sum());
        }
        let mut total = 0.0;
        for ket in &self.kets {
            let s = ket.state_vector();
            let vals = pauli_sandwiches_from_masks(s, s, &masks);
            for ((coeff, _), v) in observable.terms().iter().zip(vals) {
                total += coeff * v.re;
            }
        }
        Ok(total)
    }

    /// Materialize the dense `2^n x 2^n` row-major density matrix `sum_k |phi_k><phi_k|`.
    pub fn export_density_matrix(&self) -> Result<Vec<Complex64>> {
        if self.num_qubits > MAX_EXPORT_DM_QUBITS {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "export_density_matrix caps at {MAX_EXPORT_DM_QUBITS} qubits, got {}",
                    self.num_qubits
                ),
            });
        }
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.export_density_matrix();
        }
        let dim = 1usize << self.num_qubits;
        let mut rho = alloc_complex_buf(dim * dim, "export_density_matrix")?;
        for ket in &self.kets {
            let s = ket.state_vector();
            for r in 0..dim {
                let sr = s[r];
                if sr == ZERO {
                    continue;
                }
                let row = &mut rho[r * dim..(r + 1) * dim];
                for c in 0..dim {
                    row[c] += sr * s[c].conj();
                }
            }
        }
        Ok(rho)
    }

    pub(super) fn snapshot_kets(&self) -> Result<Vec<Vec<Complex64>>> {
        let mut out = Vec::with_capacity(self.kets.len());
        for k in &self.kets {
            let mut copy = alloc_complex_buf(k.state.len(), "adjoint checkpoint")?;
            copy.copy_from_slice(&k.state);
            out.push(copy);
        }
        Ok(out)
    }

    pub(super) fn restore_kets_clone(&mut self, snap: &[Vec<Complex64>]) -> Result<()> {
        self.kets.truncate(snap.len());
        for (i, s) in snap.iter().enumerate() {
            if i < self.kets.len() {
                self.kets[i].state.copy_from_slice(s);
            } else if let Some(mut pooled) = self.ket_pool.pop() {
                pooled.state.copy_from_slice(s);
                self.kets.push(pooled);
            } else {
                let mut copy = alloc_complex_buf(s.len(), "restore checkpoint")?;
                copy.copy_from_slice(s);
                self.kets
                    .push(new_ket_with_limits(self.num_qubits, copy, &self.limits));
            }
        }
        self.ket_pool
            .truncate(self.options.max_rank.saturating_sub(self.kets.len()));
        Ok(())
    }

    pub(super) fn restore_kets_owned(&mut self, snap: Vec<Vec<Complex64>>) {
        self.kets.truncate(snap.len());
        for (i, s) in snap.into_iter().enumerate() {
            if i < self.kets.len() {
                self.kets[i].state = s;
            } else {
                self.kets
                    .push(new_ket_with_limits(self.num_qubits, s, &self.limits));
            }
        }
        self.ket_pool
            .truncate(self.options.max_rank.saturating_sub(self.kets.len()));
    }
}
