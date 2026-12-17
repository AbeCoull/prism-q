//! Gate application, noise channels, circuit evolution, and marginals for [`MpoBackend`].

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use num_complex::Complex64;
use rand::RngExt;

use crate::backend::gemm::gemm_nn_f64;
use crate::backend::tensor_linalg::{
    self, CanonicalScratch, WeightSide, fill_isometry_left, fill_scaled_u_left,
    fill_scaled_vt_right, fill_vt_right, scratch_slice, svd_with_workspace, truncated_svd_rank,
};
#[cfg(feature = "parallel")]
use crate::backend::tensor_linalg::{
    try_full_rank_no_svd, try_gram_evd_factor, write_gram_evd_sites,
};
use crate::backend::{Backend, NORM_CLAMP_MIN};
use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::circuit::{Circuit, Instruction, pauli_rotation_lowering};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, adjoint_2x2, cu_matrix_4x4};
use crate::pauli::PauliAxis;

use ptm::{
    IDENTITY_PTM_1Q, RESET_PTM_1Q, channel_ptm_1q, channel_ptm_2q, fold_1q_channel_into_1q_ptm,
    fold_1q_channel_into_2q_ptm, fold_2q_channel_into_2q_ptm, identity_ptm_2q,
    permute_ptm_2q_qubits, ptm_1q_from_unitary, ptm_2q_from_unitary, swap_ptm_2q_gate,
};

use super::*;

impl MpoBackend {
    /// Apply a memoryless 1-qubit or 2-qubit [`NoiseChannel`] to `qubits`.
    pub fn apply_noise_channel(&mut self, channel: &NoiseChannel, qubits: &[usize]) -> Result<()> {
        match channel.num_qubits() {
            1 => {
                let ptm = channel_ptm_1q(channel)?;
                let site = self.site_for_logical(qubits[0]);
                self.mark_site_dirty(site);
                self.apply_1q_ptm(site, &ptm);
                Ok(())
            }
            2 => {
                let ptm = channel_ptm_2q(channel)?;
                self.apply_2q_ptm(&ptm, qubits[0], qubits[1])
            }
            _ => Err(PrismError::IncompatibleBackend {
                backend: "Mpo".into(),
                reason: "MPO mixed-state evolution supports 1-qubit and 2-qubit channels only"
                    .into(),
            }),
        }
    }

    /// Evolve `circuit` with optional `noise` through this MPO chain.
    ///
    /// Measurements are not collapsed so observables, marginals, reduced density matrices,
    /// and Born samples read from the final mixed state; mid-circuit measurements and
    /// classical conditionals are rejected.
    pub fn evolve_with_noise(
        &mut self,
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
    ) -> Result<()> {
        if !circuit.has_terminal_measurements_under_reset_channel() {
            return Err(PrismError::IncompatibleBackend {
                backend: "Mpo".into(),
                reason: "MPO mixed-state evolution holds every branch at once; move measurements \
                         to the end of the circuit without classical conditionals"
                    .into(),
            });
        }
        if let Some(model) = noise {
            model.validate_for(circuit)?;
            model.ensure_memoryless("mpo")?;
        }

        self.init(circuit.num_qubits, circuit.num_classical_bits)?;
        if let Some(order) = crate::circuit::reorder::recover_1d_order(
            circuit.num_qubits,
            &circuit.instructions,
            noise,
        ) {
            self.logical_to_site = order.old_to_new;
            self.site_to_logical = order.new_to_old;
        }
        self.fresh_zero = false;
        with_narrow_pool(|| {
            if let Some(model) = noise {
                for (inst, events) in circuit.instructions.iter().zip(&model.after_gate) {
                    self.apply_circuit_instruction_with_noise(inst, events)?;
                }
            } else {
                for inst in &circuit.instructions {
                    self.apply_circuit_instruction(inst)?;
                }
            }
            Ok(())
        })
    }

    pub(super) fn apply_measure(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        let site = self.site_for_logical(qubit);
        let (p0, p1) = self.marginals()[qubit];
        let outcome = usize::from(self.rng.random::<f64>() < p1);
        self.classical_bits[classical_bit] = outcome == 1;
        let prob = if outcome == 0 { p0 } else { p1 };
        if prob <= NORM_CLAMP_MIN {
            return Err(PrismError::InvalidParameter {
                message: "MPO measurement encountered zero branch weight".into(),
            });
        }
        let inv = 0.5 / prob;
        let sign = if outcome == 0 { 1.0 } else { -1.0 };
        let mut proj = [[0.0; 4]; 4];
        proj[0][0] = inv;
        proj[0][3] = sign * inv;
        proj[3][0] = sign * inv;
        proj[3][3] = inv;
        self.mark_site_dirty(site);
        self.apply_1q_ptm(site, &proj);
        Ok(())
    }

    pub(super) fn apply_circuit_instruction(&mut self, inst: &Instruction) -> Result<()> {
        match inst {
            Instruction::Measure { .. } | Instruction::Barrier { .. } => Ok(()),
            other => self.apply(other),
        }
    }

    pub(super) fn apply_circuit_instruction_with_noise(
        &mut self,
        inst: &Instruction,
        events: &[NoiseEvent],
    ) -> Result<()> {
        if events.is_empty() {
            return self.apply_circuit_instruction(inst);
        }
        match inst {
            Instruction::Measure { .. } | Instruction::Barrier { .. } => {
                self.apply_noise_events(events)
            }
            Instruction::Reset { qubit } => {
                let mut ptm = RESET_PTM_1Q;
                let mut consumed_mask = 0u64;
                Self::fold_trailing_into_1q_ptm(&mut ptm, *qubit, events, 0, &mut consumed_mask)?;
                let site = self.site_for_logical(*qubit);
                self.mark_site_dirty(site);
                self.apply_1q_ptm(site, &ptm);
                self.apply_noise_events_skipping(events, consumed_mask)
            }
            Instruction::Gate { gate, targets } => {
                self.apply_gate_with_noise(gate, targets, events)
            }
            other => {
                self.apply(other)?;
                self.apply_noise_events(events)
            }
        }
    }

    pub(super) fn apply_gate_with_noise(
        &mut self,
        gate: &Gate,
        targets: &[usize],
        events: &[NoiseEvent],
    ) -> Result<()> {
        match gate {
            Gate::Id => self.apply_noise_events(events),
            Gate::X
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
                self.apply_1q_unitary_with_noise(targets[0], &gate.matrix_2x2(), events)
            }
            Gate::Swap => {
                let ptm = swap_ptm_2q_gate();
                self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
            }
            Gate::Cx | Gate::Cz | Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
                let ptm = ptm_2q_from_unitary(&gate.matrix_4x4());
                self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
            }
            Gate::Mcu(data) => match targets.len() {
                1 => self.apply_1q_unitary_with_noise(targets[0], &data.mat, events),
                2 => {
                    let ptm = ptm_2q_from_unitary(&cu_matrix_4x4(&data.mat));
                    self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
                }
                3 => {
                    self.apply_ccu(targets[0], targets[1], targets[2], &data.mat)?;
                    self.apply_noise_events(events)
                }
                n => Err(PrismError::BackendUnsupported {
                    backend: "mpo".into(),
                    operation: format!("{n}-qubit multi-controlled gate"),
                }),
            },
            Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::BatchRzz(_)
            | Gate::BatchPhase(_)
            | Gate::DiagonalBatch(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => {
                self.dispatch_gate(gate, targets)?;
                self.apply_noise_events(events)
            }
        }
    }

    pub(super) fn apply_1q_unitary_with_noise(
        &mut self,
        q0: usize,
        u: &[[Complex64; 2]; 2],
        events: &[NoiseEvent],
    ) -> Result<()> {
        let mut ptm = ptm_1q_from_unitary(u);
        let mut consumed_mask = 0u64;
        let folded = Self::fold_trailing_into_1q_ptm(&mut ptm, q0, events, 0, &mut consumed_mask)?;
        let site = self.site_for_logical(q0);
        if folded {
            self.mark_site_dirty(site);
        }
        self.apply_1q_ptm(site, &ptm);
        self.apply_noise_events_skipping(events, consumed_mask)
    }

    pub(super) fn apply_2q_ptm_with_noise(
        &mut self,
        mut ptm: [[f64; 16]; 16],
        q0: usize,
        q1: usize,
        events: &[NoiseEvent],
    ) -> Result<()> {
        let mut consumed_mask = 0u64;
        Self::fold_trailing_into_2q_ptm(&mut ptm, q0, q1, events, 0, &mut consumed_mask)?;
        self.apply_2q_ptm(&ptm, q0, q1)?;
        self.apply_noise_events_skipping(events, consumed_mask)
    }

    pub(super) fn apply_noise_events(&mut self, events: &[NoiseEvent]) -> Result<()> {
        self.apply_noise_events_skipping(events, 0)
    }

    pub(super) fn apply_noise_events_skipping(
        &mut self,
        events: &[NoiseEvent],
        mut consumed_mask: u64,
    ) -> Result<()> {
        for (idx, event) in events.iter().enumerate() {
            if idx < 64 && (consumed_mask & (1u64 << idx)) != 0 {
                continue;
            }
            match *event.qubits.as_slice() {
                [q0] => {
                    let mut ptm = IDENTITY_PTM_1Q;
                    fold_1q_channel_into_1q_ptm(&mut ptm, &event.channel)?;
                    if idx < 64 {
                        consumed_mask |= 1u64 << idx;
                        Self::fold_trailing_into_1q_ptm(
                            &mut ptm,
                            q0,
                            events,
                            idx + 1,
                            &mut consumed_mask,
                        )?;
                    }
                    let site = self.site_for_logical(q0);
                    self.mark_site_dirty(site);
                    self.apply_1q_ptm(site, &ptm);
                }
                [q0, q1] => {
                    let mut ptm = identity_ptm_2q();
                    fold_2q_channel_into_2q_ptm(&mut ptm, &event.channel, false)?;
                    if idx < 64 {
                        consumed_mask |= 1u64 << idx;
                        Self::fold_trailing_into_2q_ptm(
                            &mut ptm,
                            q0,
                            q1,
                            events,
                            idx + 1,
                            &mut consumed_mask,
                        )?;
                    }
                    self.apply_2q_ptm(&ptm, q0, q1)?;
                }
                _ => self.apply_noise_event(event)?,
            }
        }
        Ok(())
    }

    pub(super) fn fold_trailing_into_1q_ptm(
        ptm: &mut [[f64; 4]; 4],
        q0: usize,
        events: &[NoiseEvent],
        start: usize,
        consumed_mask: &mut u64,
    ) -> Result<bool> {
        let mut folded = false;
        let mut blocked = false;
        for (j, next) in events.iter().enumerate().skip(start) {
            if j >= 64 {
                break;
            }
            if (*consumed_mask & (1u64 << j)) != 0 {
                continue;
            }
            if !blocked && next.qubits.len() == 1 && next.qubits[0] == q0 {
                fold_1q_channel_into_1q_ptm(ptm, &next.channel)?;
                *consumed_mask |= 1u64 << j;
                folded = true;
            } else if next.qubits.contains(&q0) {
                blocked = true;
            }
        }
        Ok(folded)
    }

    pub(super) fn fold_trailing_into_2q_ptm(
        ptm: &mut [[f64; 16]; 16],
        q0: usize,
        q1: usize,
        events: &[NoiseEvent],
        start: usize,
        consumed_mask: &mut u64,
    ) -> Result<()> {
        let mut blocked_q0 = false;
        let mut blocked_q1 = false;
        for (j, next) in events.iter().enumerate().skip(start) {
            if j >= 64 {
                break;
            }
            if (*consumed_mask & (1u64 << j)) != 0 {
                continue;
            }
            match next.qubits.as_slice() {
                &[q] if q == q0 => {
                    if !blocked_q0 {
                        fold_1q_channel_into_2q_ptm(ptm, &next.channel, false)?;
                        *consumed_mask |= 1u64 << j;
                    }
                }
                &[q] if q == q1 => {
                    if !blocked_q1 {
                        fold_1q_channel_into_2q_ptm(ptm, &next.channel, true)?;
                        *consumed_mask |= 1u64 << j;
                    }
                }
                &[a, b] if a == q0 && b == q1 => {
                    if !blocked_q0 && !blocked_q1 {
                        fold_2q_channel_into_2q_ptm(ptm, &next.channel, false)?;
                        *consumed_mask |= 1u64 << j;
                    } else {
                        blocked_q0 = true;
                        blocked_q1 = true;
                    }
                }
                &[a, b] if a == q1 && b == q0 => {
                    if !blocked_q0 && !blocked_q1 {
                        fold_2q_channel_into_2q_ptm(ptm, &next.channel, true)?;
                        *consumed_mask |= 1u64 << j;
                    } else {
                        blocked_q0 = true;
                        blocked_q1 = true;
                    }
                }
                qs => {
                    if qs.contains(&q0) {
                        blocked_q0 = true;
                    }
                    if qs.contains(&q1) {
                        blocked_q1 = true;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn apply_noise_event(&mut self, event: &NoiseEvent) -> Result<()> {
        self.apply_noise_channel(&event.channel, &event.qubits)
    }

    #[inline(always)]
    pub(super) fn site_for_logical(&self, logical: usize) -> usize {
        self.logical_to_site[logical]
    }

    #[inline(always)]
    pub(super) fn logical_for_site(&self, site: usize) -> usize {
        self.site_to_logical[site]
    }

    pub(super) fn swap_layout_labels(&mut self, left_site: usize) {
        let right_site = left_site + 1;
        let q_left = self.site_to_logical[left_site];
        let q_right = self.site_to_logical[right_site];
        self.site_to_logical.swap(left_site, right_site);
        self.logical_to_site[q_left] = right_site;
        self.logical_to_site[q_right] = left_site;
    }

    #[inline(always)]
    pub(super) fn mark_site_dirty(&mut self, site: usize) {
        self.center_range = Some(match self.center_range {
            Some((lo, hi)) => (lo.min(site), hi.max(site)),
            None => (site, site),
        });
    }

    pub(super) fn apply_1q_ptm(&mut self, site: usize, r: &[[f64; 4]; 4]) {
        let t = &mut self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        for alpha in 0..bl {
            let base = alpha * (4 * br);
            for beta in 0..br {
                let c0 = t.data[base + beta];
                let c1 = t.data[base + br + beta];
                let c2 = t.data[base + 2 * br + beta];
                let c3 = t.data[base + 3 * br + beta];
                t.data[base + beta] = r[0][0] * c0 + r[0][1] * c1 + r[0][2] * c2 + r[0][3] * c3;
                t.data[base + br + beta] =
                    r[1][0] * c0 + r[1][1] * c1 + r[1][2] * c2 + r[1][3] * c3;
                t.data[base + 2 * br + beta] =
                    r[2][0] * c0 + r[2][1] * c1 + r[2][2] * c2 + r[2][3] * c3;
                t.data[base + 3 * br + beta] =
                    r[3][0] * c0 + r[3][1] * c1 + r[3][2] * c2 + r[3][3] * c3;
            }
        }
    }

    pub(super) fn canonicalize_at(&mut self, to: usize) {
        if self.sites.is_empty() {
            return;
        }
        let (lo, hi) = self.center_range.unwrap_or((0, self.sites.len() - 1));
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: None,
            #[cfg(test)]
            center_steps: Some(&mut self.center_steps),
        };
        if lo < to {
            let mut c = Some(lo);
            tensor_linalg::move_center::<f64, 4>(&mut self.sites, &mut c, &mut scratch, to);
        }
        if hi > to {
            let mut c = Some(hi);
            tensor_linalg::move_center::<f64, 4>(&mut self.sites, &mut c, &mut scratch, to);
        }
        self.center_range = Some((to, to));
    }

    pub(super) fn prepare_pair_center(
        &mut self,
        left_site: usize,
        preferred_weight: Option<WeightSide>,
    ) -> WeightSide {
        let right_site = left_site + 1;
        let n = self.sites.len();
        let (lo, hi) = self.center_range.unwrap_or((0, n - 1));
        let mut scratch = CanonicalScratch {
            qr: &mut self.qr,
            mat: &mut self.scratch_mat,
            absorb: &mut self.scratch_absorb,
            #[cfg(test)]
            qr_discarded: None,
            #[cfg(test)]
            center_steps: Some(&mut self.center_steps),
        };
        if lo < left_site {
            let mut c = Some(lo);
            tensor_linalg::move_center::<f64, 4>(&mut self.sites, &mut c, &mut scratch, left_site);
        }
        if hi > right_site {
            let mut c = Some(hi);
            tensor_linalg::move_center::<f64, 4>(&mut self.sites, &mut c, &mut scratch, right_site);
        }
        self.center_range = Some((left_site, right_site));
        if let Some(weight) = preferred_weight {
            return weight;
        }
        if hi <= left_site {
            WeightSide::Right
        } else if lo >= right_site {
            WeightSide::Left
        } else if 2 * left_site < n - 1 {
            WeightSide::Right
        } else {
            WeightSide::Left
        }
    }

    pub(super) fn apply_adjacent_2q_ptm(
        &mut self,
        ptm: &[[f64; 16]; 16],
        left_site: usize,
        left_is_first: bool,
        preferred_weight: Option<WeightSide>,
    ) -> Result<()> {
        let right_site = left_site + 1;
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;

        // Contraction, reshaped SVD input, and SVD workspace in f64 elements (half complex size).
        let workspace =
            20u128 * bl as u128 * br as u128 * 4 + 4u128 * bond_mid as u128 * br as u128;
        if workspace > self.workspace_cap * 2 {
            return Err(crate::backend::workspace_allocation_error(
                "mpo",
                "two-qubit operator gate application",
                workspace / 2,
                &self.limits,
            ));
        }

        let weight = self.prepare_pair_center(left_site, preferred_weight);
        #[cfg(test)]
        {
            self.svd_count += 1;
        }
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;

        let r = if left_is_first {
            *ptm
        } else {
            permute_ptm_2q_qubits(ptm)
        };

        let chunk_size = 16 * br;
        let theta = scratch_slice(&mut self.scratch_theta, bl * chunk_size);
        gemm_nn_f64(
            theta,
            &self.sites[left_site].data,
            &self.sites[right_site].data,
            bl * 4,
            bond_mid,
            4 * br,
        );

        // Apply 16x16 real PTM and reshape into column-major M (rows = 4*bl, cols = 4*br).
        let rows = bl * 4;
        let cols = 4 * br;
        let theta = &self.scratch_theta[..bl * chunk_size];
        let mat = scratch_slice(&mut self.scratch_mat, rows * cols);

        for alpha in 0..bl {
            let base = alpha * chunk_size;
            let r0 = alpha * 4;
            for beta in 0..br {
                let mut v = [0.0f64; 16];
                for (p, dst) in v.iter_mut().enumerate() {
                    *dst = theta[base + p * br + beta];
                }
                for p0p in 0..4 {
                    for p1p in 0..4 {
                        let row_ptm = &r[p0p * 4 + p1p];
                        let mut acc = 0.0;
                        for p in 0..16 {
                            acc += row_ptm[p] * v[p];
                        }
                        let col_idx = p1p * br + beta;
                        mat[col_idx * rows + r0 + p0p] = acc;
                    }
                }
            }
        }

        #[cfg(feature = "parallel")]
        {
            let mut left_data = std::mem::take(&mut self.sites[left_site].data);
            let mut right_data = std::mem::take(&mut self.sites[right_site].data);
            if let Some((chi_new, actual_weight)) = try_full_rank_no_svd::<f64, 4>(
                &mut self.svd,
                &self.scratch_mat[..rows * cols],
                (rows, cols, bond_mid),
                self.svd_epsilon,
                self.max_bond_dim,
                (&mut left_data, &mut right_data),
            ) {
                self.commit_two_site_split(
                    left_site,
                    right_site,
                    (bl, chi_new, br),
                    actual_weight,
                    (left_data, right_data),
                );
                return Ok(());
            }
            if let Some((chi_new, actual_weight)) = try_gram_evd_factor::<f64, 4>(
                &mut self.svd,
                &self.scratch_mat[..rows * cols],
                (rows, cols, bond_mid),
                weight,
                self.svd_epsilon,
                self.max_bond_dim,
            ) {
                self.record_truncation(chi_new);
                write_gram_evd_sites(
                    &self.svd,
                    &self.scratch_mat[..rows * cols],
                    rows,
                    cols,
                    chi_new,
                    actual_weight,
                    (&mut left_data, &mut right_data),
                );
                self.commit_two_site_split(
                    left_site,
                    right_site,
                    (bl, chi_new, br),
                    actual_weight,
                    (left_data, right_data),
                );
                return Ok(());
            }
            self.sites[left_site].data = left_data;
            self.sites[right_site].data = right_data;
        }

        svd_with_workspace(&mut self.svd, &self.scratch_mat[..rows * cols], rows, cols);
        let chi_new = truncated_svd_rank(&self.svd.result.s, self.svd_epsilon, self.max_bond_dim);
        self.record_truncation(chi_new);

        let mut left_data = std::mem::take(&mut self.sites[left_site].data);
        let mut right_data = std::mem::take(&mut self.sites[right_site].data);
        let svd = &self.svd.result;
        match weight {
            WeightSide::Right => {
                fill_isometry_left(&mut left_data, &svd.u, svd.u_rows, bl * 4, chi_new);
                fill_scaled_vt_right(&mut right_data, svd, chi_new, 4 * br);
            }
            WeightSide::Left => {
                fill_scaled_u_left(&mut left_data, svd, bl * 4, chi_new);
                fill_vt_right(&mut right_data, svd, chi_new, 4 * br);
            }
        }

        self.commit_two_site_split(
            left_site,
            right_site,
            (bl, chi_new, br),
            weight,
            (left_data, right_data),
        );
        Ok(())
    }

    pub(super) fn commit_two_site_split(
        &mut self,
        left_site: usize,
        right_site: usize,
        (bl, chi_new, br): (usize, usize, usize),
        weight: WeightSide,
        (left_data, right_data): (Vec<f64>, Vec<f64>),
    ) {
        self.sites[left_site] = MpoSite {
            bond_left: bl,
            bond_right: chi_new,
            data: left_data,
        };
        self.sites[right_site] = MpoSite {
            bond_left: chi_new,
            bond_right: br,
            data: right_data,
        };
        self.bond_high_water = self.bond_high_water.max(chi_new);
        let new_center = match weight {
            WeightSide::Right => right_site,
            WeightSide::Left => left_site,
        };
        self.center_range = Some((new_center, new_center));
    }

    pub(super) fn record_truncation(&mut self, chi_new: usize) {
        let s = &self.svd.result.s;
        if chi_new >= s.len() {
            return;
        }
        let total: f64 = s.iter().map(|x| x * x).sum();
        if total <= 0.0 {
            return;
        }
        let dropped: f64 = s[chi_new..].iter().map(|x| x * x).sum();
        self.truncation_discarded += dropped / total;
    }

    pub(super) fn apply_2q_ptm(
        &mut self,
        ptm: &[[f64; 16]; 16],
        q0: usize,
        q1: usize,
    ) -> Result<()> {
        let p0 = self.site_for_logical(q0);
        let p1 = self.site_for_logical(q1);
        let k = p0.min(p1);
        let m = p0.max(p1);
        let left_is_first = p0 < p1;
        if m - k == 1 {
            self.apply_adjacent_2q_ptm(ptm, k, left_is_first, None)
        } else {
            let swap_ptm = swap_ptm_2q_gate();
            for s in (k + 1..m).rev() {
                self.apply_adjacent_2q_ptm(&swap_ptm, s, true, Some(WeightSide::Left))?;
                self.swap_layout_labels(s);
            }
            self.apply_adjacent_2q_ptm(ptm, k, left_is_first, None)
        }
    }

    pub(super) fn apply_1q_unitary(&mut self, qubit: usize, u: &[[Complex64; 2]; 2]) {
        let site = self.site_for_logical(qubit);
        let ptm = ptm_1q_from_unitary(u);
        // Unitary PTMs are orthogonal so the orthogonality center survives untouched.
        self.apply_1q_ptm(site, &ptm);
    }

    pub(super) fn apply_2q_unitary(
        &mut self,
        u: &[[Complex64; 4]; 4],
        q0: usize,
        q1: usize,
    ) -> Result<()> {
        let ptm = ptm_2q_from_unitary(u);
        self.apply_2q_ptm(&ptm, q0, q1)
    }

    /// Barenco decomposition of any 2-control unitary `CCu` via `V = sqrt(U)`:
    /// `CV(c1, t)`, `CX(c0, c1)`, `CV†(c1, t)`, `CX(c0, c1)`, `CV(c0, t)`.
    pub(super) fn apply_ccu(
        &mut self,
        c0: usize,
        c1: usize,
        target: usize,
        u: &[[Complex64; 2]; 2],
    ) -> Result<()> {
        let v = unitary_2x2_sqrt(u);
        let cv = cu_matrix_4x4(&v);
        let cv_dag = cu_matrix_4x4(&adjoint_2x2(&v));
        let cx = Gate::Cx.matrix_4x4();
        self.apply_2q_unitary(&cv, c1, target)?;
        self.apply_2q_unitary(&cx, c0, c1)?;
        self.apply_2q_unitary(&cv_dag, c1, target)?;
        self.apply_2q_unitary(&cx, c0, c1)?;
        self.apply_2q_unitary(&cv, c0, target)
    }

    pub(super) fn apply_pauli_rotation(
        &mut self,
        theta: f64,
        targets: &[usize],
        axes: &[PauliAxis],
    ) -> Result<()> {
        let mut error = None;
        pauli_rotation_lowering(theta, targets, axes, |gate, tgts| {
            if error.is_none()
                && let Err(err) = self.dispatch_gate(&gate, tgts)
            {
                error = Some(err);
            }
        });
        match error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    pub(super) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Id => Ok(()),
            Gate::X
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
                self.apply_1q_unitary(targets[0], &gate.matrix_2x2());
                Ok(())
            }
            Gate::Swap => {
                let ptm = swap_ptm_2q_gate();
                self.apply_2q_ptm(&ptm, targets[0], targets[1])
            }
            Gate::Cx | Gate::Cz | Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
                self.apply_2q_unitary(&gate.matrix_4x4(), targets[0], targets[1])
            }
            Gate::MultiFused(data) => {
                for (q, mat) in &data.gates {
                    self.apply_1q_unitary(*q, mat);
                }
                Ok(())
            }
            Gate::Multi2q(data) => {
                for (q0, q1, mat) in &data.gates {
                    self.apply_2q_unitary(mat, *q0, *q1)?;
                }
                Ok(())
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in &data.edges {
                    self.apply_2q_unitary(&Gate::Rzz(theta).matrix_4x4(), q0, q1)?;
                }
                Ok(())
            }
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                for &(tgt, phase) in &data.phases {
                    let u = [
                        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                        [Complex64::new(0.0, 0.0), phase],
                    ];
                    self.apply_2q_unitary(&cu_matrix_4x4(&u), ctrl, tgt)?;
                }
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                for entry in &data.entries {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        self.apply_1q_unitary(q, &mat);
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        self.apply_2q_unitary(&mat, q0, q1)?;
                    }
                }
                Ok(())
            }
            Gate::Mcu(data) => match targets.len() {
                1 => {
                    self.apply_1q_unitary(targets[0], &data.mat);
                    Ok(())
                }
                2 => self.apply_2q_unitary(&cu_matrix_4x4(&data.mat), targets[0], targets[1]),
                3 => self.apply_ccu(targets[0], targets[1], targets[2], &data.mat),
                n => Err(PrismError::BackendUnsupported {
                    backend: "mpo".into(),
                    operation: format!("{n}-qubit multi-controlled gate"),
                }),
            },
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                use crate::circuit::QftTextbookStep;
                for step in crate::circuit::qft_textbook_steps(
                    *start as usize,
                    *num as usize,
                    *inverse,
                    *swaps,
                    *big_endian,
                ) {
                    match step {
                        QftTextbookStep::Hadamard(q) => {
                            self.apply_1q_unitary(q, &Gate::H.matrix_2x2());
                        }
                        QftTextbookStep::CPhase {
                            control,
                            target,
                            theta,
                        } => {
                            let u = Gate::P(theta).matrix_2x2();
                            self.apply_2q_unitary(&cu_matrix_4x4(&u), control, target)?;
                        }
                        QftTextbookStep::Swap(q0, q1) => {
                            let ptm = swap_ptm_2q_gate();
                            self.apply_2q_ptm(&ptm, q0, q1)?;
                        }
                    }
                }
                Ok(())
            }
            Gate::PauliRot(data) => self.apply_pauli_rotation(data.theta, targets, &data.axes),
            Gate::MultiPauliRot(data) => {
                let mut rot_targets = Vec::new();
                let mut rot_axes = Vec::new();
                for &(xmask, zmask, theta) in &data.rotations {
                    rot_targets.clear();
                    rot_axes.clear();
                    let mut rest = xmask | zmask;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        let axis = match ((xmask >> q) & 1, (zmask >> q) & 1) {
                            (1, 1) => PauliAxis::Y,
                            (1, _) => PauliAxis::X,
                            _ => PauliAxis::Z,
                        };
                        rot_targets.push(q);
                        rot_axes.push(axis);
                    }
                    self.apply_pauli_rotation(theta, &rot_targets, &rot_axes)?;
                }
                Ok(())
            }
            Gate::Unitary(data) => Err(PrismError::BackendUnsupported {
                backend: "mpo".into(),
                operation: format!("{}-qubit dense unitary gate", data.num_qubits()),
            }),
        }
    }

    /// Precompute left trace vectors `left[k]` (length `sites[k].bond_left`) and right
    /// trace vectors `right[k]` (length `sites[k].bond_right`) so Pauli expectations,
    /// reduced density matrices, marginals, and Born sampling cost `O(n * chi^2)` once.
    pub(super) fn trace_environments(&self) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let n = self.sites.len();
        let mut left = Vec::with_capacity(n);
        let mut v = vec![1.0f64];
        for (k, site) in self.sites.iter().enumerate() {
            let bl = site.bond_left;
            let br = site.bond_right;
            let next = if k + 1 < n {
                let mut next = vec![0.0f64; br];
                for (alpha, &va) in v.iter().enumerate().take(bl) {
                    let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                    let scaled = va * SQRT_2;
                    for (dst, &w) in next.iter_mut().zip(row) {
                        *dst += scaled * w;
                    }
                }
                next
            } else {
                Vec::new()
            };
            left.push(v);
            v = next;
        }

        let mut right = vec![Vec::new(); n];
        let mut rv = vec![1.0f64];
        for k in (0..n).rev() {
            let site = &self.sites[k];
            let bl = site.bond_left;
            let br = site.bond_right;
            let prev = if k > 0 {
                let mut prev = vec![0.0f64; bl];
                for (alpha, dst) in prev.iter_mut().enumerate().take(bl) {
                    let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                    let sum: f64 = row.iter().zip(&rv).map(|(&w, &r)| w * r).sum();
                    *dst = sum * SQRT_2;
                }
                prev
            } else {
                Vec::new()
            };
            right[k] = rv;
            rv = prev;
        }
        (left, right)
    }

    #[inline]
    pub(super) fn trace_from_right(&self, right: &[Vec<f64>]) -> f64 {
        let site = &self.sites[0];
        let br = site.bond_right;
        let row = &site.data[..br];
        let sum: f64 = row.iter().zip(&right[0]).map(|(&w, &r)| w * r).sum();
        sum * SQRT_2
    }

    /// Per-qubit `(P(0), P(1))` marginals in `O(n * chi^2)` without forming a dense vector.
    pub fn marginals(&self) -> Vec<(f64, f64)> {
        if self.num_qubits == 0 {
            return Vec::new();
        }
        let (left, right) = self.trace_environments();
        let tr = self.trace_from_right(&right);
        let inv_tr = if tr.abs() > NORM_CLAMP_MIN {
            1.0 / tr
        } else {
            0.0
        };
        let mut out = vec![(0.5, 0.5); self.num_qubits];
        for (site_idx, site) in self.sites.iter().enumerate() {
            let bl = site.bond_left;
            let br = site.bond_right;
            let l = &left[site_idx];
            let r = &right[site_idx];
            let mut z_val = 0.0;
            for (alpha, &lv) in l.iter().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br) + 3 * br..alpha * (4 * br) + 4 * br];
                let dot: f64 = row.iter().zip(r).map(|(&w, &rv)| w * rv).sum();
                z_val += lv * dot;
            }
            let ez = (z_val * SQRT_2 * inv_tr).clamp(-1.0, 1.0);
            let p0 = (0.5 * (1.0 + ez)).clamp(0.0, 1.0);
            let p1 = (1.0 - p0).clamp(0.0, 1.0);
            out[self.logical_for_site(site_idx)] = (p0, p1);
        }
        out
    }

    pub(super) fn expand_probabilities_rec(
        &self,
        site_idx: usize,
        vec: &[f64],
        bitmask: usize,
        out: &mut [f64],
    ) {
        if site_idx == self.num_qubits {
            out[bitmask] = vec[0];
            return;
        }
        let site = &self.sites[site_idx];
        let bl = site.bond_left;
        let br = site.bond_right;
        let qubit = self.logical_for_site(site_idx);
        let mut v0 = vec![0.0f64; br];
        let mut v1 = vec![0.0f64; br];
        for (alpha, &va) in vec.iter().enumerate().take(bl) {
            let base = alpha * (4 * br);
            let r0 = &site.data[base..base + br];
            let r3 = &site.data[base + 3 * br..base + 4 * br];
            let s = va * FRAC_1_SQRT_2;
            for beta in 0..br {
                v0[beta] += s * (r0[beta] + r3[beta]);
                v1[beta] += s * (r0[beta] - r3[beta]);
            }
        }
        self.expand_probabilities_rec(site_idx + 1, &v0, bitmask, out);
        self.expand_probabilities_rec(site_idx + 1, &v1, bitmask | (1usize << qubit), out);
    }
}

#[inline(always)]
pub(super) fn pauli_axis_index(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 1,
        PauliAxis::Y => 2,
        PauliAxis::Z => 3,
    }
}

/// Principal square root of a 2x2 unitary matrix `u` (`v * v == u`, `v^H v == I`).
pub(super) fn unitary_2x2_sqrt(u: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    // Eigenvalues of 2x2 unitary: lambda = (tr +/- sqrt(tr^2 - 4 det)) / 2.
    let tr = u[0][0] + u[1][1];
    let det = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let disc = (tr * tr - det * 4.0).sqrt();
    let l1 = (tr + disc) * 0.5;
    let l2 = (tr - disc) * 0.5;
    let s1 = l1.sqrt();
    let s2 = l2.sqrt();
    if (l1 - l2).norm() < 1e-12 {
        return [
            [s1, Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), s1],
        ];
    }
    // Sylvester's formula: V = (s1 - s2)/(l1 - l2) * U + (l1*s2 - l2*s1)/(l1 - l2) * I.
    let inv = 1.0 / (l1 - l2);
    let a = (s1 - s2) * inv;
    let b = (l1 * s2 - l2 * s1) * inv;
    [
        [a * u[0][0] + b, a * u[0][1]],
        [a * u[1][0], a * u[1][1] + b],
    ]
}
