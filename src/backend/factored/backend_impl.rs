//! [`Backend`] and [`Sealed`] trait implementations for [`FactoredBackend`].

use num_complex::Complex64;
use rand::RngExt;
use smallvec::{SmallVec, smallvec};

use crate::backend::memory::{dense_probability_len, dense_statevector_len};
use crate::backend::{Backend, BasisSamples, overlap};
use crate::backend::{reduced_density, schmidt, simd};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::is_diagonal_2x2;
use crate::pauli::PauliTerm;

use crate::backend::statevector::kernels::apply_diagonal;
#[cfg(feature = "parallel")]
use crate::backend::statevector::kernels::apply_single_gate_par;
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ELEMS, PARALLEL_THRESHOLD_QUBITS};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::kernels::*;

use super::*;

impl crate::backend::sealed::Sealed for FactoredBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::Factored(self)
    }
}

impl Backend for FactoredBackend {
    fn name(&self) -> &'static str {
        "factored"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Factored
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        self.num_qubits = num_qubits;
        self.qubit_to_substate.clear();
        self.substates.clear();

        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);

        for q in 0..num_qubits {
            self.qubit_to_substate.push(q);
            self.substates.push(Some(SubState {
                state: vec![one, zero],
                qubits: smallvec![q],
                maybe_separable: false,
            }));
        }

        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        let mut pending_disconnects: SmallVec<[usize; 8]> = SmallVec::new();
        for inst in instructions {
            match inst {
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => {
                    let (outcome, pending) = self.collapse_inner(*qubit, false, false);
                    self.classical_bits[*classical_bit] = outcome;
                    if let Some(ss) = pending
                        && !pending_disconnects.contains(&ss)
                    {
                        pending_disconnects.push(ss);
                    }
                }
                Instruction::Reset { qubit } => {
                    let (_, pending) = self.collapse_inner(*qubit, true, false);
                    if let Some(ss) = pending
                        && !pending_disconnects.contains(&ss)
                    {
                        pending_disconnects.push(ss);
                    }
                }
                _ => {
                    for ss in pending_disconnects.drain(..) {
                        if self.substates[ss].is_some() {
                            self.disconnect_substate(ss);
                        }
                    }
                    self.apply(inst)?;
                }
            }
        }
        for ss in pending_disconnects.drain(..) {
            if self.substates[ss].is_some() {
                self.disconnect_substate(ss);
            }
        }
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.apply_measure(*qubit, *classical_bit);
                Ok(())
            }
            Instruction::Reset { qubit } => {
                self.apply_reset(*qubit);
                Ok(())
            }
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => {
                Err(crate::backend::save_not_applied("Factored", label))
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
                Ok(())
            }
            Instruction::Region(region) => self.apply_region(region),
        }
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.apply_reset(qubit);
        Ok(())
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let ss_idx = self.qubit_to_substate[qubit];
        let sub = self.substates[ss_idx].as_ref().unwrap();
        let local = Self::local_qubit(sub, qubit);
        let mask = 1usize << local;

        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        let mut r = Complex64::new(0.0, 0.0);
        for idx in 0..sub.state.len() {
            let amp = sub.state[idx];
            if idx & mask == 0 {
                p0 += amp.norm_sqr();
                r += sub.state[idx | mask] * amp.conj();
            } else {
                p1 += amp.norm_sqr();
            }
        }

        Ok([
            [Complex64::new(p0, 0.0), r.conj()],
            [r, Complex64::new(p1, 0.0)],
        ])
    }

    /// Blocks are exactly unentangled, so the answer is the product of one
    /// partial trace per block that meets `subsystem`, each over
    /// `2^(n_b + k_b)` amplitudes, multiplied in through the bits of the row
    /// and column index that block's qubits occupy, then scaled to trace one.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        let mut rho = vec![Complex64::new(1.0, 0.0); dim * dim];
        for (ss_idx, sub) in self.substates.iter().enumerate() {
            let Some(sub) = sub else { continue };
            let positions: Vec<usize> = (0..subsystem.len())
                .filter(|&i| self.qubit_to_substate[subsystem[i]] == ss_idx)
                .collect();
            if positions.is_empty() {
                continue;
            }
            let local: Vec<usize> = positions
                .iter()
                .map(|&i| Self::local_qubit(sub, subsystem[i]))
                .collect();
            let factor =
                reduced_density::dense_reduced_density(&sub.state, sub.qubits.len(), &local);
            let side = 1usize << local.len();
            reduced_density::multiply_block_factor(&mut rho, dim, &positions, &factor, side);
        }
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    /// Sorted Kronecker product of the spectra of the blocks the cut splits,
    /// a single `1` when it splits none. The product is priced against the
    /// dense export cap, past which only [`Backend::entanglement_entropy`]
    /// answers.
    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let spectra = self.straddling_spectra(subsystem)?;
        let width = spectra
            .iter()
            .map(|s| s.len().next_power_of_two().trailing_zeros() as usize)
            .sum();
        dense_statevector_len(self.name(), "Schmidt values", width, &self.limits)?;
        let mut values = vec![1.0];
        for spectrum in &spectra {
            values = values
                .iter()
                .flat_map(|&a| spectrum.iter().map(move |&b| a * b))
                .collect();
        }
        Ok(schmidt::finish_schmidt_values(values))
    }

    /// Sum of the split blocks' entropies, so the product spectrum is never
    /// built and the export cap bounds only each block's own SVD.
    fn entanglement_entropy(&mut self, subsystem: &[usize]) -> Result<f64> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        Ok(self
            .straddling_spectra(subsystem)?
            .iter()
            .map(|s| schmidt::entropy_of_schmidt_values(s))
            .sum())
    }

    /// Apply a Kraus branch to one qubit without boxing a `Gate::Fused`.
    ///
    /// The default routes through `apply`, which allocates per call, and a
    /// non-Pauli channel on a factored run reaches here once per damping event.
    /// A rank-1 branch (`M = |u><v|`) on a wide sub-state projects `qubit` out
    /// into its own sub-state and disconnects any product components left in the
    /// remainder, matching `collapse`.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        let ss_idx = self.qubit_to_substate[qubit];
        let sub_width = self.substates[ss_idx].as_ref().unwrap().qubits.len();

        if let Some((u, [v0, v1])) = factor_rank1_2x2(matrix)
            && sub_width > 1
        {
            if sub_width >= MIN_SPLIT_QUBITS {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let local = Self::local_qubit(sub, qubit);
                extract_rank1_branch(&mut sub.state, local, v0, v1);
                sub.qubits.remove(local);

                let slot = self.substates.iter().position(Option::is_none).unwrap();
                self.substates[slot] = Some(SubState {
                    state: vec![u[0], u[1]],
                    qubits: smallvec![qubit],
                    maybe_separable: false,
                });
                self.qubit_to_substate[qubit] = slot;
                self.disconnect_substate(ss_idx);
                return Ok(());
            }
            self.substates[ss_idx].as_mut().unwrap().maybe_separable = true;
        }

        let sub = self.substates[ss_idx].as_mut().unwrap();
        let local = Self::local_qubit(sub, qubit);

        if is_diagonal_2x2(matrix) {
            let n = sub.qubits.len();
            apply_diagonal(&mut sub.state, n, local, matrix[0][0], matrix[1][1]);
        } else {
            #[cfg(feature = "parallel")]
            if sub.qubits.len() >= PARALLEL_THRESHOLD_QUBITS {
                apply_single_gate_par(&mut sub.state, local, matrix);
                return Ok(());
            }
            simd::PreparedGate1q::new(matrix).apply_full_sequential(&mut sub.state, local);
        }
        Ok(())
    }

    /// Tensor the live sub-states back into a joint amplitude vector.
    ///
    /// The state is a product over blocks, so the joint amplitude at a global
    /// index is the product of each block's amplitude at the index restricted to
    /// that block's qubits. Sub-states stay normalized through measurement, so no
    /// pending norm is carried.
    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;

        let active: SmallVec<[&SubState; 16]> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .collect();

        if active.len() == 1 && active[0].qubits.len() == self.num_qubits {
            return Ok(active[0].state.clone());
        }

        let mut joint = vec![Complex64::new(0.0, 0.0); dim];
        for (index, amp) in joint.iter_mut().enumerate() {
            let mut product = Complex64::new(1.0, 0.0);
            for sub in &active {
                let mut local = 0usize;
                for (bit, &q) in sub.qubits.iter().enumerate() {
                    local |= ((index >> q) & 1) << bit;
                }
                product *= sub.state[local];
            }
            *amp = product;
        }
        Ok(joint)
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let active: SmallVec<[&SubState; 16]> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .collect();

        if active.len() == 1 && active[0].qubits.len() == self.num_qubits {
            let st = &active[0].state;
            let mut probs = vec![0.0_f64; st.len()];
            #[cfg(feature = "parallel")]
            if active[0].qubits.len() >= PARALLEL_THRESHOLD_QUBITS {
                let src_chunks = st.par_chunks(MIN_PAR_ELEMS);
                let dst_chunks = probs.par_chunks_mut(MIN_PAR_ELEMS);
                src_chunks.zip(dst_chunks).for_each(|(s, d)| {
                    simd::norm_sqr_to_slice(s, d);
                });
                return Ok(probs);
            }
            simd::norm_sqr_to_slice(st, &mut probs);
            return Ok(probs);
        }

        let blocks: Vec<(Vec<f64>, Vec<usize>)> = active
            .iter()
            .map(|sub| {
                let mut probs = vec![0.0_f64; sub.state.len()];
                simd::norm_sqr_to_slice(&sub.state, &mut probs);
                let qubits: Vec<usize> = sub.qubits.to_vec();
                (probs, qubits)
            })
            .collect();

        Ok(crate::backend::probability::merge_probabilities(
            &blocks,
            self.num_qubits,
        ))
    }

    fn block_probabilities(&self) -> Option<crate::backend::probability::Probabilities> {
        // `FactoredBlock::mask` is a u64 and `Probabilities::len` is
        // `1 << total_qubits`, so a wider register has no representable lazy
        // form either; the dense terminal declines it.
        if self.num_qubits >= usize::BITS as usize {
            return None;
        }

        let active: SmallVec<[&SubState; 16]> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .collect();

        if active.len() < 2 {
            return None;
        }

        let blocks = active
            .iter()
            .map(|sub| {
                let mut probs = vec![0.0_f64; sub.state.len()];
                simd::norm_sqr_to_slice(&sub.state, &mut probs);
                let mask = sub.qubits.iter().fold(0u64, |m, &q| m | 1 << q);
                crate::backend::probability::FactoredBlock { probs, mask }
            })
            .collect();

        Some(crate::backend::probability::Probabilities::Factored {
            blocks,
            total_qubits: self.num_qubits,
        })
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Union connected components of the two sub-state partitions, dotted one
    /// component at a time so independent blocks never pay for a `2^n` export.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::Factored(rhs) = other.backend_ref()
            && rhs.num_qubits == self.num_qubits
        {
            return self.overlap_sq_factored(rhs);
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    /// Draws one local index per sub-state and concatenates them, so the cost
    /// is the sum of the block dimensions rather than their product.
    ///
    /// Shots draw in blocks of 256, one ChaCha8 stream per block, and within a
    /// shot the sub-states are visited in slot order with one draw each: the
    /// streams, order and count the dense factored sampler uses, so the two
    /// agree shot for shot at any thread count.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let blocks: Vec<(Vec<f64>, &[usize])> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .map(|sub| {
                let mut probs = vec![0.0_f64; sub.state.len()];
                simd::norm_sqr_to_slice(&sub.state, &mut probs);
                (
                    crate::backend::sampling::build_cdf(&probs),
                    sub.qubits.as_slice(),
                )
            })
            .collect();

        use crate::backend::sampling::{
            draws_split_across_workers, sample_from_cdf, sample_in_shot_blocks,
        };

        let mut samples = BasisSamples::new(num_shots, self.num_qubits);
        let words_per_shot = samples.words_per_shot();
        let parallel = draws_split_across_workers(num_shots, blocks.len());
        sample_in_shot_blocks(
            samples.words_mut(),
            words_per_shot,
            seed,
            parallel,
            |rng, block_words| {
                for shot_words in block_words.chunks_mut(words_per_shot) {
                    for (cdf, qubits) in &blocks {
                        let r: f64 = rng.random();
                        let local = sample_from_cdf(cdf, r);
                        for (bit, &qubit) in qubits.iter().enumerate() {
                            if (local >> bit) & 1 == 1 {
                                shot_words[qubit / 64] |= 1u64 << (qubit % 64);
                            }
                        }
                    }
                }
            },
        );
        Ok(samples)
    }

    /// A joint Pauli factorizes across independent sub-states, so the value is
    /// the product of the per-block expectations. Blocks the observable does
    /// not touch contribute one and are skipped.
    ///
    /// Every observable that touches a given sub-state is evaluated in one
    /// traversal of it, so the block is read once rather than once per
    /// observable. The cross-block product stays per observable.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let mut groups: Vec<MaskGroup> = vec![Vec::new(); self.substates.len()];
        let mut seen = vec![false; self.num_qubits];
        for (index, observable) in observables.iter().enumerate() {
            self.push_substate_pauli_masks(index, observable, &mut seen, &mut groups)?;
        }

        let mut products = vec![1.0f64; observables.len()];
        let mut masks: Vec<(usize, usize, u32)> = Vec::new();
        for (ss, group) in groups.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let sub = self.substates[ss].as_ref().unwrap();
            masks.clear();
            masks.extend(group.iter().map(|&(_, entry)| entry));
            let (values, _) =
                crate::backend::pauli_eval::pauli_expectations_from_masks(&sub.state, &masks);
            for (&(index, _), value) in group.iter().zip(values) {
                products[index] *= value;
            }
        }
        Ok(products)
    }
}

/// The strings reaching one sub-state, as `(string index, (x mask, z mask, Y
/// count))` in string order.
pub(super) type MaskGroup = Vec<(usize, (usize, usize, u32))>;

impl FactoredBackend {
    fn overlap_sq_factored(&self, rhs: &FactoredBackend) -> Result<f64> {
        let n = self.num_qubits;
        if n == 0 {
            return Ok(1.0);
        }
        let mut seen_q = vec![false; n];
        let mut seen_a = vec![false; self.substates.len()];
        let mut seen_b = vec![false; rhs.substates.len()];
        let mut queue = Vec::new();
        let mut global_to_comp = vec![0usize; n];
        let mut product = 1.0f64;

        for start in 0..n {
            if seen_q[start] {
                continue;
            }
            seen_q[start] = true;
            queue.clear();
            queue.push(start);
            let mut comp: Vec<usize> = Vec::new();
            let mut a_ids: SmallVec<[usize; 8]> = SmallVec::new();
            let mut b_ids: SmallVec<[usize; 8]> = SmallVec::new();

            while let Some(q) = queue.pop() {
                comp.push(q);
                let sa = self.qubit_to_substate[q];
                if !seen_a[sa] {
                    seen_a[sa] = true;
                    a_ids.push(sa);
                    for &nq in &self.substates[sa].as_ref().unwrap().qubits {
                        if !seen_q[nq] {
                            seen_q[nq] = true;
                            queue.push(nq);
                        }
                    }
                }
                let sb = rhs.qubit_to_substate[q];
                if !seen_b[sb] {
                    seen_b[sb] = true;
                    b_ids.push(sb);
                    for &nq in &rhs.substates[sb].as_ref().unwrap().qubits {
                        if !seen_q[nq] {
                            seen_q[nq] = true;
                            queue.push(nq);
                        }
                    }
                }
            }

            let factor = if a_ids.len() == 1
                && b_ids.len() == 1
                && self.substates[a_ids[0]].as_ref().unwrap().qubits
                    == rhs.substates[b_ids[0]].as_ref().unwrap().qubits
            {
                let sa = self.substates[a_ids[0]].as_ref().unwrap();
                let sb = rhs.substates[b_ids[0]].as_ref().unwrap();
                overlap::dense_overlap_sq(&sa.state, &sb.state)
            } else {
                comp.sort_unstable();
                let m = comp.len();
                let dim =
                    dense_statevector_len(self.name(), "state overlap component", m, &self.limits)?;
                for (pos, &q) in comp.iter().enumerate() {
                    global_to_comp[q] = pos;
                }
                let a_blocks: Vec<(&[Complex64], SmallVec<[usize; 8]>)> = a_ids
                    .iter()
                    .map(|&id| {
                        let sub = self.substates[id].as_ref().unwrap();
                        let pos = sub.qubits.iter().map(|&q| global_to_comp[q]).collect();
                        (sub.state.as_slice(), pos)
                    })
                    .collect();
                let b_blocks: Vec<(&[Complex64], SmallVec<[usize; 8]>)> = b_ids
                    .iter()
                    .map(|&id| {
                        let sub = rhs.substates[id].as_ref().unwrap();
                        let pos = sub.qubits.iter().map(|&q| global_to_comp[q]).collect();
                        (sub.state.as_slice(), pos)
                    })
                    .collect();

                let mut inner = Complex64::new(0.0, 0.0);
                let mut left_norm = 0.0;
                let mut right_norm = 0.0;
                for idx in 0..dim {
                    let mut amp_a = Complex64::new(1.0, 0.0);
                    for (state, pos) in &a_blocks {
                        let mut local = 0usize;
                        for (bit, &p) in pos.iter().enumerate() {
                            local |= ((idx >> p) & 1) << bit;
                        }
                        amp_a *= state[local];
                    }
                    let mut amp_b = Complex64::new(1.0, 0.0);
                    for (state, pos) in &b_blocks {
                        let mut local = 0usize;
                        for (bit, &p) in pos.iter().enumerate() {
                            local |= ((idx >> p) & 1) << bit;
                        }
                        amp_b *= state[local];
                    }
                    inner += amp_a.conj() * amp_b;
                    left_norm += amp_a.norm_sqr();
                    right_norm += amp_b.norm_sqr();
                }
                overlap::normalized(inner.norm_sqr(), left_norm, right_norm)
            };

            if factor == 0.0 {
                return Ok(0.0);
            }
            product *= factor;
        }
        Ok(product)
    }
}
