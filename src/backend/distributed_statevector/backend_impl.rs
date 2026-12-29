//! [`Backend`] and [`Sealed`] trait implementations for [`DistributedStatevectorBackend`].

use num_complex::Complex64;

use crate::backend::reduced_density::{dense_reduced_density, normalize_trace};
use crate::backend::{Backend, BasisSamples, dense_probability_len, dense_statevector_len};
use crate::circuit::{Instruction, SmallVec};
use crate::error::Result;
use crate::gates::is_diagonal_2x2;
use crate::pauli::PauliTerm;

use super::shard::{add_shard, pair_rdm_sums};

pub(crate) const BACKEND_NAME: &str = "distributed_statevector";

/// Amplitudes per message when a rank-bit qubit's coherence is read in place, which
/// bounds the receive buffer a per-event noise read allocates (1 MiB).
use super::*;

impl crate::backend::sealed::Sealed for DistributedStatevectorBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.inner.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        let inner = crate::backend::sealed::Sealed::capabilities(&self.inner);
        crate::backend::BackendCapabilities {
            initial_state: true,
            fused_gates: true,
            qft_block: self.is_single_rank() && inner.qft_block,
            pauli_rotation: self.is_single_rank() && inner.pauli_rotation,
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn check_stream_agreement(
        &self,
        raw: &[Instruction],
        fused: &[Instruction],
        num_qubits: usize,
    ) -> Result<()> {
        DistributedStatevectorBackend::check_stream_agreement(self, raw, fused, num_qubits)
    }

    fn prepare_window(&mut self, instructions: &[Instruction], start: usize) -> Result<usize> {
        if self.relabel && self.global_qubits > 0 {
            self.plan_window(instructions, start)
        } else {
            Ok(instructions.len())
        }
    }

    fn prepare_kraus_1q(&mut self, qubit: usize) -> Result<()> {
        if self.relabel && self.global_qubits > 0 {
            self.make_local(&[qubit])?;
        }
        Ok(())
    }
}

impl Backend for DistributedStatevectorBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Distributed
    }

    fn placement(&self) -> crate::metadata::Placement {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            return crate::metadata::Placement::Device;
        }
        crate::metadata::Placement::Host
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        if self.circuit_check_pending.replace(false) && self.context.size() > 1 {
            self.check_circuit_agreement(instructions)?;
        }
        if self.relabel && self.global_qubits > 0 {
            return self.apply_planned(instructions);
        }
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            return self.apply_slice_gpu(instructions);
        }
        for instruction in instructions {
            self.apply(instruction)?;
        }
        Ok(())
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        let local_qubits = self.prepare_shard(num_qubits, num_classical_bits)?;
        #[cfg(feature = "gpu")]
        let ready = if self.gpu_context.is_some() && self.context.rank() != 0 {
            self.inner.init_gpu_zeros(local_qubits, num_classical_bits)
        } else {
            self.inner.init_unpinned(local_qubits, num_classical_bits)
        };
        #[cfg(not(feature = "gpu"))]
        let ready = self.inner.init_unpinned(local_qubits, num_classical_bits);
        self.fail_together_local(ready)?;

        // inner.init seeds index 0 on every rank; only rank 0 owns |0...0>.
        if self.context.rank() != 0
            && let Some(amp) = self.inner.state.get_mut(0)
        {
            *amp = Complex64::new(0.0, 0.0);
        }
        Ok(())
    }

    /// Load this rank's shard from the full `2^n` vector.
    ///
    /// Every rank receives the whole vector and keeps the `2^(n - p)` amplitudes
    /// from `rank * 2^(n - p)`, the identity layout `init` establishes; a map
    /// left permuted by an earlier relabeled run is reset, not written into.
    /// Collective: every rank must call it with an identical vector.
    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let valid = crate::backend::validate_initial_amplitudes(&amplitudes);
        let fp = if valid.is_ok() && self.context.size() > 1 {
            Self::amplitudes_fingerprint(&amplitudes)
        } else {
            0
        };
        self.fail_together_amplitudes(fp, valid)?;
        let num_qubits = amplitudes.len().trailing_zeros() as usize;
        let local_qubits = self.prepare_shard(num_qubits, num_classical_bits)?;
        if self.is_single_rank() {
            let res = self.inner.init_from_state(amplitudes, num_classical_bits);
            self.inner.pinned.disable();
            return res;
        }
        let len = 1usize << local_qubits;
        let start = self.context.rank() * len;
        #[cfg(feature = "gpu")]
        if self.gpu_context.is_some() {
            let ready = self
                .inner
                .init_from_state(amplitudes[start..start + len].to_vec(), num_classical_bits);
            self.inner.pinned.disable();
            return self.fail_together_local(ready);
        }
        let ready = self.inner.init_unpinned(local_qubits, num_classical_bits);
        self.fail_together_local(ready)?;
        self.inner
            .state
            .copy_from_slice(&amplitudes[start..start + len]);
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            // Measurement routes through the distributed path even at a single
            // rank, so `meas_rng` is the sole measurement RNG and one seed
            // draws one outcome stream. Outcomes then agree across rank counts
            // except where the summation order moves a summed probability
            // across the drawn value, the caveat
            // `sample_state_indices` documents for the same reason.
            Instruction::Measure {
                qubit,
                classical_bit,
            } => self.measure_dist(*qubit, *classical_bit),
            Instruction::Reset { qubit } => self.reset_dist(*qubit),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => Err(crate::backend::save_not_applied(
                "StatevectorDistributed",
                label,
            )),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(self.inner.classical_results()) {
                    self.apply_gate(gate, targets)
                } else {
                    Ok(())
                }
            }
            Instruction::Gate { gate, targets } => self.apply_gate(gate, targets),
            // Every rank draws measurement outcomes from the same seeded RNG
            // against a probability summed in rank order, so every rank holds the same
            // classical bits and takes the same branch without a consensus
            // exchange.
            Instruction::Region(region) => self.apply_region(region),
        }
    }

    fn classical_results(&self) -> &[bool] {
        self.inner.classical_results()
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.inner.set_classical_bit(bit, value)
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        if self.global_qubits == 0 {
            return self.inner.probabilities();
        }
        let cap =
            dense_probability_len(BACKEND_NAME, self.num_qubits, &self.inner.limits).map(|_| ());
        self.fail_together_local(cap)?;
        let local = self.inner.probabilities()?;
        let gathered = self.context.comm().allgather_f64(&local);
        Ok(self.unpermuted(gathered))
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        if self.global_qubits == 0 {
            return self.inner.export_statevector();
        }
        let cap = dense_statevector_len(
            BACKEND_NAME,
            "statevector export",
            self.num_qubits,
            &self.inner.limits,
        )
        .map(|_| ());
        self.fail_together_local(cap)?;
        let local = self.inner.export_statevector()?;
        let gathered = self.context.comm().allgather_c64(&local);
        Ok(self.unpermuted(gathered))
    }

    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        self.prob_one_global(self.physical_qubit(qubit))
    }

    /// Trait-level entry to [`DistributedStatevectorBackend::sample_state_indices`],
    /// so a caller holding a `dyn Backend` gets the same rank-local draw the
    /// shot route takes instead of falling back to the dense vector.
    ///
    /// Collective: every rank must call it with identical `num_shots` and
    /// `seed`.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let indices = self.sample_state_indices(num_shots, seed)?;
        let mut samples = BasisSamples::new(num_shots, self.num_qubits);
        for (shot, &index) in indices.iter().enumerate() {
            samples.set_index(shot, index as usize);
        }
        Ok(samples)
    }

    /// Evaluate each observable on the sharded state with no dense gather.
    ///
    /// Observables are grouped by `partner_bits = xphys >> local_qubits` in
    /// ascending order. Terms with `partner_bits == 0` evaluate together with the
    /// local norm in a single slice pass. Each distinct non-zero `partner_bits`
    /// exchanges the partner slice at most once (`<= 2^p - 1` exchanges for an
    /// `M`-term Hamiltonian), respecting `exchange_chunk` message sizing. Partial
    /// norm and observable terms gather in one collective and sum in rank order so
    /// every rank gets identical bits.
    ///
    /// Collective: every rank must call it with identical observables.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let mut masks = Vec::with_capacity(observables.len());
        for observable in observables {
            masks.push(crate::observable::pauli_masks(observable, self.num_qubits)?);
        }
        self.pauli_expectations_from_masks(&masks)
    }

    /// Read in place, since `&self` cannot relabel. A local qubit folds the
    /// rank's own slice. A qubit on a rank bit pairs each rank with the partner
    /// across that bit: each keeps one half of its slice and sends the other, so
    /// each of the pair sums the coherence over half the local indices for one
    /// half-slice exchange, the volume a relabel would move. One gather of four
    /// scalars per rank sums the parts in rank order.
    ///
    /// Collective: every rank must call it with the same qubit.
    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let pos = self.physical_qubit(qubit);
        let (p0, p1, r) = if pos < self.local_qubits() {
            let rho = self.inner.reduced_density_matrix_1q(pos)?;
            (rho[0][0].re, rho[1][1].re, rho[1][0])
        } else {
            let comm = self.context.comm();
            let partner = self.context.rank() ^ (1usize << self.global_bit(pos));
            let high = self.rank_bit_set(pos);
            let state_cow = self.shard_host_cow()?;
            let state = state_cow.as_ref();
            let half = state.len() / 2;
            let (keep, send) = if high {
                (&state[half..], &state[..half])
            } else {
                (&state[..half], &state[half..])
            };
            let chunk = self.exchange_chunk.min(half).clamp(1, RDM_READ_CHUNK);
            let mut recv = vec![Complex64::new(0.0, 0.0); chunk];
            let mut sums = (0.0, 0.0, Complex64::new(0.0, 0.0));
            let mut off = 0;
            while off < half {
                let count = (off + chunk).min(half) - off;
                comm.sendrecv_c64(partner, &send[off..off + count], &mut recv[..count]);
                let kept = &keep[off..off + count];
                let (b0, b1, br) = if high {
                    pair_rdm_sums(&recv[..count], kept)
                } else {
                    pair_rdm_sums(kept, &recv[..count])
                };
                sums = (sums.0 + b0, sums.1 + b1, sums.2 + br);
                off += count;
            }
            #[cfg(feature = "gpu")]
            let pending = self
                .inner
                .gpu_state()
                .map_or(self.inner.pending_norm, |g| g.pending_norm());
            #[cfg(not(feature = "gpu"))]
            let pending = self.inner.pending_norm;
            let norm_sq = pending * pending;
            (sums.0 * norm_sq, sums.1 * norm_sq, sums.2 * norm_sq)
        };
        let parts = self.context.comm().allgather_f64(&[p0, p1, r.re, r.im]);
        let mut total = [0.0f64; 4];
        for part in parts.as_chunks::<4>().0 {
            for (t, &v) in total.iter_mut().zip(part) {
                *t += v;
            }
        }
        let r = Complex64::new(total[2], total[3]);
        Ok([
            [Complex64::new(total[0], 0.0), r.conj()],
            [r, Complex64::new(total[1], 0.0)],
        ])
    }

    /// Partial trace with every kept qubit in a local position: each rank folds
    /// its slice into a partial `2^k x 2^k` block, which already traces the rank
    /// bits it holds fixed, and the blocks are summed in rank order, so every
    /// rank returns the same matrix.
    ///
    /// A kept qubit on a rank bit is relabeled into a local position first, one
    /// half-slice exchange each, evicting the least recently used local qubit
    /// outside the subsystem. With relabeling on, the map keeps that layout for
    /// the gates that follow; with it off, the map is restored to the identity
    /// before returning. A subsystem wider than the local positions cannot be
    /// made local and reads the gathered state instead, under the dense export
    /// cap.
    ///
    /// Collective: every rank must call it with an identical subsystem.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        crate::backend::schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim = crate::backend::reduced_density::reduced_density_side(
            BACKEND_NAME,
            subsystem.len(),
            &self.inner.limits,
        )?;
        if subsystem.len() > self.local_qubits() {
            let state = self.export_statevector()?;
            let mut rho = dense_reduced_density(&state, self.num_qubits, subsystem);
            normalize_trace(&mut rho, dim);
            return Ok(rho);
        }

        self.tick += 1;
        for &q in subsystem {
            self.last_used[q] = self.tick;
        }
        self.make_local(subsystem)?;
        let positions: SmallVec<[usize; 8]> =
            subsystem.iter().map(|&q| self.qubit_map[q]).collect();
        let state_cow = self.shard_host_cow()?;
        let block = dense_reduced_density(state_cow.as_ref(), self.local_qubits(), &positions);
        if !self.relabel {
            self.restore_identity_map()?;
        }

        let gathered = self.context.comm().allgather_c64(&block);
        let mut parts = gathered.chunks_exact(dim * dim);
        let mut rho = parts.next().expect("rank 0 block").to_vec();
        for part in parts {
            add_shard(&mut rho, part);
        }
        normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        crate::backend::schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let side = crate::backend::schmidt::smaller_side(subsystem, self.num_qubits);
        crate::backend::schmidt::check_schmidt_side(
            BACKEND_NAME,
            "Schmidt values",
            side.len(),
            &self.inner.limits,
        )?;
        let rho = self.reduced_density_matrix(&side)?;
        Ok(crate::backend::schmidt::schmidt_values_from_density(
            &rho,
            1usize << side.len(),
        ))
    }

    /// The pair's block reads through [`Backend::reduced_density_matrix`], and
    /// `Gate::Fused2q` runs at any rank split.
    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.reset_dist(qubit)
    }

    /// Apply a 2x2 matrix to one circuit qubit across the rank split, on the same
    /// route `apply_gate` takes for a one-qubit gate: relabel a non-diagonal
    /// target into a local position when a victim exists, apply locally when the
    /// physical position is local, otherwise exchange with the partner rank.
    ///
    /// Collective when the target is global, so every rank must call it with the
    /// same qubit.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        if self.global_qubits == 0 {
            return self.inner.apply_1q_matrix(qubit, matrix);
        }

        let diagonal = is_diagonal_2x2(matrix);
        if self.relabel {
            self.tick += 1;
            self.last_used[qubit] = self.tick;
            if !diagonal {
                self.make_local(&[qubit])?;
            }
        }

        let target = self.physical_qubit(qubit);
        if target < self.local_qubits() {
            return self.inner.apply_1q_matrix(target, matrix);
        }
        if diagonal {
            self.apply_global_diagonal_1q(target, matrix[0][0], matrix[1][1])
        } else {
            self.apply_global_1q(target, *matrix)
        }
    }
}
