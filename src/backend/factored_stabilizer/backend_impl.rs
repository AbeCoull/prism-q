//! [`Backend`] and [`Sealed`] trait implementations for [`FactoredStabilizerBackend`].

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::backend::stabilizer::diagnostics;
use crate::backend::stabilizer::kernels::rowops;
use crate::backend::{
    Backend, dense_probability_len, dense_statevector_len, overlap, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};

use super::*;

impl crate::backend::sealed::Sealed for FactoredStabilizerBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            fused_gates: false,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::FactoredStabilizer(self)
    }
}

impl Backend for FactoredStabilizerBackend {
    fn name(&self) -> &'static str {
        "factored-stabilizer"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::FactoredStabilizer
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.num_qubits = num_qubits;
        self.qubit_to_sub.clear();
        self.subs.clear();
        for q in 0..num_qubits {
            self.qubit_to_sub.push(q);
            self.subs.push(Some(SubTableau::new_single(q)));
        }
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    /// Buffer commuting single-cluster gates per cluster, run lazy
    /// destabilizers on measurement-free and terminal-measurement streams, and
    /// batch consecutive measurements and resets before splitting.
    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        let has_meas_or_reset = instructions.iter().any(instruction_has_measure_or_reset);
        if has_meas_or_reset {
            self.lazy_destab = false;
        }
        let lazy = !has_mid_circuit_meas_or_reset(instructions);

        let mut buffers: Vec<Vec<Instruction>> = Vec::new();
        let mut dirty_gates: Vec<usize> = Vec::new();
        let mut in_dirty: Vec<bool> = Vec::new();
        let mut pending_splits: Vec<usize> = Vec::new();

        let flush_cluster = |subs: &mut [Option<SubTableau>],
                             buffers: &mut [Vec<Instruction>],
                             cluster: usize|
         -> Result<()> {
            if cluster < buffers.len() && !buffers[cluster].is_empty() {
                subs[cluster]
                    .as_mut()
                    .unwrap()
                    .apply_gate_run(&buffers[cluster], lazy)?;
                buffers[cluster].clear();
            }
            Ok(())
        };

        let flush_all_gates = |subs: &mut [Option<SubTableau>],
                               buffers: &mut [Vec<Instruction>],
                               dirty_gates: &mut Vec<usize>,
                               in_dirty: &mut [bool]|
         -> Result<()> {
            for cluster in dirty_gates.drain(..) {
                in_dirty[cluster] = false;
                if !buffers[cluster].is_empty() {
                    subs[cluster]
                        .as_mut()
                        .unwrap()
                        .apply_gate_run(&buffers[cluster], lazy)?;
                    buffers[cluster].clear();
                }
            }
            Ok(())
        };

        for inst in instructions {
            match inst {
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => {
                    let ss = self.qubit_to_sub[*qubit];
                    flush_cluster(&mut self.subs, &mut buffers, ss)?;
                    let sub = self.subs[ss].as_mut().unwrap();
                    let local_q = sub.local_qubit(*qubit);
                    let outcome = sub.measure(local_q, &mut self.rng);
                    self.classical_bits[*classical_bit] = outcome;
                    if !pending_splits.contains(&ss) {
                        pending_splits.push(ss);
                    }
                }
                Instruction::Reset { qubit } => {
                    let ss = self.qubit_to_sub[*qubit];
                    flush_cluster(&mut self.subs, &mut buffers, ss)?;
                    let sub = self.subs[ss].as_mut().unwrap();
                    let local_q = sub.local_qubit(*qubit);
                    sub.reset_qubit(local_q, &mut self.rng);
                    if !pending_splits.contains(&ss) {
                        pending_splits.push(ss);
                    }
                }
                Instruction::Gate { gate, targets } => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    self.buffer_or_apply_gate(
                        gate,
                        targets,
                        lazy,
                        &mut buffers,
                        &mut dirty_gates,
                        &mut in_dirty,
                    )?;
                }
                Instruction::Conditional {
                    condition,
                    gate,
                    targets,
                } => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    if condition.evaluate(&self.classical_bits) {
                        self.buffer_or_apply_gate(
                            gate,
                            targets,
                            lazy,
                            &mut buffers,
                            &mut dirty_gates,
                            &mut in_dirty,
                        )?;
                    }
                }
                Instruction::Barrier { .. } => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    flush_all_gates(
                        &mut self.subs,
                        &mut buffers,
                        &mut dirty_gates,
                        &mut in_dirty,
                    )?;
                }
                Instruction::Save { label, .. } => {
                    return Err(crate::backend::save_not_applied(
                        "FactoredStabilizer",
                        label,
                    ));
                }
                Instruction::Region(region) => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    flush_all_gates(
                        &mut self.subs,
                        &mut buffers,
                        &mut dirty_gates,
                        &mut in_dirty,
                    )?;
                    self.apply_region(region)?;
                }
            }
        }

        flush_all_gates(
            &mut self.subs,
            &mut buffers,
            &mut dirty_gates,
            &mut in_dirty,
        )?;
        for ss in pending_splits.drain(..) {
            self.try_split(ss);
        }
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => {
                let lazy = self.lazy_destab;
                let ss = self.ensure_same_sub(targets, lazy)?;
                let sub = self.subs[ss].as_mut().unwrap();
                let mut local = SmallVec::<[usize; 4]>::new();
                for &t in targets.iter() {
                    local.push(sub.local_qubit(t));
                }
                sub.dispatch_gate(gate, &local, lazy)?;
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.lazy_destab = false;
                let ss = self.qubit_to_sub[*qubit];
                let sub = self.subs[ss].as_mut().unwrap();
                let local_q = sub.local_qubit(*qubit);
                let outcome = sub.measure(local_q, &mut self.rng);
                self.classical_bits[*classical_bit] = outcome;
                self.try_split(ss);
            }
            Instruction::Reset { qubit } => {
                self.lazy_destab = false;
                let ss = self.qubit_to_sub[*qubit];
                let sub = self.subs[ss].as_mut().unwrap();
                let local_q = sub.local_qubit(*qubit);
                sub.reset_qubit(local_q, &mut self.rng);
                self.try_split(ss);
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied(
                    "FactoredStabilizer",
                    label,
                ));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    let lazy = self.lazy_destab;
                    let ss = self.ensure_same_sub(targets, lazy)?;
                    let sub = self.subs[ss].as_mut().unwrap();
                    let mut local = SmallVec::<[usize; 4]>::new();
                    for &t in targets.iter() {
                        local.push(sub.local_qubit(t));
                    }
                    sub.dispatch_gate(gate, &local, lazy)?;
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
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let active: Vec<&SubTableau> = self.subs.iter().filter_map(|s| s.as_ref()).collect();

        if active.len() == 1 && active[0].n == self.num_qubits {
            return active[0].compute_probabilities(&self.limits);
        }

        let blocks: Vec<(Vec<f64>, Vec<usize>)> = active
            .iter()
            .map(|sub| {
                let probs = sub.compute_probabilities(&self.limits)?;
                let qubits: Vec<usize> = sub.qubits.to_vec();
                Ok((probs, qubits))
            })
            .collect::<Result<Vec<_>>>()?;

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

        let active: Vec<&SubTableau> = self.subs.iter().filter_map(|s| s.as_ref()).collect();
        if active.len() < 2 {
            return None;
        }

        let mut blocks = Vec::with_capacity(active.len());
        for sub in active {
            let probs = sub.compute_probabilities(&self.limits).ok()?;
            let mask = sub.qubits.iter().fold(0u64, |m, &q| m | 1 << q);
            blocks.push(crate::backend::probability::FactoredBlock { probs, mask });
        }

        Some(crate::backend::probability::Probabilities::Factored {
            blocks,
            total_qubits: self.num_qubits,
        })
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Stabilizer-group overlap over union connected components against another
    /// `FactoredStabilizerBackend`, or over the joint stabilizer rows against a
    /// `StabilizerBackend`, at any width.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::FactoredStabilizer(rhs) = other.backend_ref()
            && rhs.num_qubits == self.num_qubits
        {
            return Ok(self.overlap_sq_factored(rhs));
        }
        if let crate::backend::BackendRef::Stabilizer(tableau) = other.backend_ref()
            && tableau.num_qubits() == self.num_qubits
        {
            let active: Vec<usize> = self
                .subs
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|_| i))
                .collect();
            let identity: Vec<usize> = (0..self.num_qubits).collect();
            let (xz1, phase1) =
                self.pack_component_stabilizers(&active, self.num_qubits, &identity);
            let (xz2, phase2) = tableau.stabilizer_rows()?;
            return Ok(
                crate::backend::stabilizer::overlap::stabilizer_overlap_sq_rows(
                    &xz1,
                    &phase1,
                    &xz2,
                    &phase2,
                    self.num_qubits,
                ),
            );
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    /// Clusters are mutually unentangled, so a joint string factors into one
    /// string per cluster it touches and the value is the product of the
    /// cluster expectations. Every cluster's packed string lives in one scratch
    /// buffer, so a request packs its factors in a single pass and allocates
    /// nothing per string. A cluster with stale destabilizers is rebuilt once,
    /// on the first string that reaches it.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        for observable in observables {
            crate::observable::validate_observable(observable, self.num_qubits)?;
        }

        let mut rows: Vec<Option<rowops::TableauRows<'_>>> = Vec::with_capacity(self.subs.len());
        let mut offsets = Vec::with_capacity(self.subs.len());
        let mut total = 0;
        let mut max_nw = 0;
        for sub in &self.subs {
            offsets.push(total);
            rows.push(None);
            if let Some(sub) = sub {
                total += 2 * sub.num_words;
                max_nw = max_nw.max(sub.num_words);
            }
        }
        let mut scratch = vec![0u64; total + 2 * max_nw];
        let (terms, acc) = scratch.split_at_mut(total);
        let mut marked = vec![false; self.subs.len()];
        let mut touched: SmallVec<[usize; 8]> = SmallVec::new();

        observables
            .iter()
            .map(|observable| {
                for term in observable {
                    let s = self.qubit_to_sub[term.qubit];
                    let sub = self.subs[s].as_ref().unwrap();
                    let nw = sub.num_words;
                    let region = &mut terms[offsets[s]..offsets[s] + 2 * nw];
                    if !marked[s] {
                        marked[s] = true;
                        touched.push(s);
                        region.fill(0);
                    }
                    let q = rowops::QubitBit::of(sub.local_qubit(term.qubit));
                    match term.axis {
                        PauliAxis::X => region[q.word] |= q.mask,
                        PauliAxis::Z => region[nw + q.word] |= q.mask,
                        PauliAxis::Y => {
                            region[q.word] |= q.mask;
                            region[nw + q.word] |= q.mask;
                        }
                    }
                }

                let mut product = 1.0f64;
                for &s in &touched {
                    marked[s] = false;
                    if product == 0.0 {
                        continue;
                    }
                    let sub = self.subs[s].as_ref().unwrap();
                    let (xz, phase) = rows[s].get_or_insert_with(|| sub.rows_with_destabilizers());
                    let nw = sub.num_words;
                    product *= rowops::pauli_expectation(
                        xz,
                        phase,
                        sub.n,
                        nw,
                        &terms[offsets[s]..offsets[s] + 2 * nw],
                        &mut acc[..2 * nw],
                    );
                }
                touched.clear();
                Ok(product)
            })
            .collect()
    }

    /// `2^r` copies of `2^(-r/2)` for the rank `r` of the cut, as the
    /// stabilizer backend, priced against the dense export cap.
    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        diagnostics::flat_spectrum(self.name(), self.cut_rank(subsystem), &self.limits)
    }

    /// The cut's rank times `ln 2`, at any width. Clusters are unentangled, so
    /// a cut that crosses several of them adds up and one lying wholly on
    /// either side contributes nothing.
    fn entanglement_entropy(&mut self, subsystem: &[usize]) -> Result<f64> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        Ok(self.cut_rank(subsystem) as f64 * std::f64::consts::LN_2)
    }

    /// Kronecker product of the per-cluster marginals, each the projector
    /// its sub-tableau's generators inside the subsystem define.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        let mut rho = vec![Complex64::new(1.0, 0.0); dim * dim];
        for (index, sub) in self.subs.iter().enumerate() {
            let Some(sub) = sub else { continue };
            let positions: Vec<usize> = (0..subsystem.len())
                .filter(|&i| self.qubit_to_sub[subsystem[i]] == index)
                .collect();
            if positions.is_empty() {
                continue;
            }
            let local: Vec<usize> = positions
                .iter()
                .map(|&i| sub.local_qubit(subsystem[i]))
                .collect();
            let side = 1usize << local.len();
            let factor = diagnostics::subsystem_density(
                &sub.xz,
                &sub.phase,
                sub.n,
                sub.num_words,
                &local,
                side,
            );
            reduced_density::multiply_block_factor(&mut rho, dim, &positions, &factor, side);
        }
        Ok(rho)
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.lazy_destab = false;
        let ss = self.qubit_to_sub[qubit];
        let sub = self.subs[ss].as_mut().unwrap();
        let local_q = sub.local_qubit(qubit);
        sub.reset_qubit(local_q, &mut self.rng);
        self.try_split(ss);
        Ok(())
    }

    /// Tensor the live sub-tableaux back into a joint amplitude vector.
    ///
    /// Clusters are mutually unentangled, so the joint amplitude at a global
    /// index is the product of each cluster's amplitude at the index restricted
    /// to that cluster's qubits. `init` gives every qubit a cluster and the
    /// merge and split passes preserve the partition, so the product covers the
    /// whole register.
    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(self.name(), "statevector", self.num_qubits, &self.limits)?;
        let active: Vec<&SubTableau> = self.subs.iter().filter_map(|s| s.as_ref()).collect();

        if active.len() == 1 && active[0].n == self.num_qubits {
            return active[0].compute_statevector(&self.limits);
        }

        let blocks: Vec<(Vec<Complex64>, &[usize])> = active
            .iter()
            .map(|sub| {
                Ok((
                    sub.compute_statevector(&self.limits)?,
                    sub.qubits.as_slice(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut joint = Vec::new();
        reserve_dense_output(&mut joint, dim, self.name(), "statevector")?;
        joint.resize(dim, Complex64::new(0.0, 0.0));
        for (index, amp) in joint.iter_mut().enumerate() {
            let mut product = Complex64::new(1.0, 0.0);
            for (state, qubits) in &blocks {
                let mut local = 0usize;
                for (bit, &q) in qubits.iter().enumerate() {
                    local |= ((index >> q) & 1) << bit;
                }
                product *= state[local];
            }
            *amp = product;
        }
        Ok(joint)
    }
}

pub(super) fn non_clifford_error(gate: &Gate) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "factored-stabilizer".to_string(),
        operation: format!(
            "non-Clifford gate `{}` (factored stabilizer supports Clifford gates only)",
            gate.name()
        ),
    }
}

pub(super) fn is_clifford_gate(gate: &Gate) -> bool {
    match gate {
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap => true,
        Gate::T
        | Gate::Tdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::Fused(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Fused2q(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => false,
    }
}

pub(super) fn instruction_has_measure_or_reset(inst: &Instruction) -> bool {
    match inst {
        Instruction::Measure { .. } | Instruction::Reset { .. } => true,
        Instruction::Region(region) => region.body().iter().any(instruction_has_measure_or_reset),
        Instruction::Gate { .. }
        | Instruction::Barrier { .. }
        | Instruction::Save { .. }
        | Instruction::Conditional { .. } => false,
    }
}

pub(super) fn has_mid_circuit_meas_or_reset(instructions: &[Instruction]) -> bool {
    let mut seen_meas_or_reset = false;
    for inst in instructions {
        match inst {
            Instruction::Measure { .. } | Instruction::Reset { .. } => {
                seen_meas_or_reset = true;
            }
            Instruction::Gate { .. } | Instruction::Conditional { .. } => {
                if seen_meas_or_reset {
                    return true;
                }
            }
            Instruction::Region(region) => {
                if seen_meas_or_reset || region.body().iter().any(instruction_has_measure_or_reset)
                {
                    return true;
                }
            }
            Instruction::Barrier { .. } | Instruction::Save { .. } => {}
        }
    }
    false
}
