//! Gate dispatch, tomography, sequential sampling, and statevector export helpers
//! for [`CampsBackend`].

use std::f64::consts::FRAC_PI_4;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::statevector::StatevectorBackend;
use crate::backend::{Backend, BasisSamples, reduced_density};
use crate::circuit::{Instruction, QftTextbookStep, qft_textbook_steps};
use crate::error::Result;
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};

use super::{CampsBackend, ONE, ZERO, disentangle};

/// Shot count at or above which sequential CAMPS sampling splits across Rayon workers.
#[cfg(feature = "parallel")]
const MIN_SHOTS_FOR_PAR: usize = 16;

impl CampsBackend {
    pub(super) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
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
            | Gate::Swap => {
                self.apply_clifford(gate, targets);
                Ok(())
            }
            Gate::T => self.apply_pauli_rotation(&[PauliTerm::z(targets[0])], FRAC_PI_4),
            Gate::Tdg => self.apply_pauli_rotation(&[PauliTerm::z(targets[0])], -FRAC_PI_4),
            Gate::Rx(theta) => self.apply_pauli_rotation(&[PauliTerm::x(targets[0])], *theta),
            Gate::Ry(theta) => self.apply_pauli_rotation(&[PauliTerm::y(targets[0])], *theta),
            Gate::Rz(theta) | Gate::P(theta) => {
                self.apply_pauli_rotation(&[PauliTerm::z(targets[0])], *theta)
            }
            Gate::Rzz(theta) => self.apply_pauli_rotation(
                &[PauliTerm::z(targets[0]), PauliTerm::z(targets[1])],
                *theta,
            ),
            Gate::PauliRot(data) => {
                let terms: Vec<PauliTerm> = targets
                    .iter()
                    .zip(data.axes())
                    .map(|(&q, &axis)| PauliTerm::new(q, axis))
                    .collect();
                self.apply_pauli_rotation(&terms, data.theta())
            }
            Gate::MultiPauliRot(data) => {
                let mut terms = Vec::new();
                for &(xmask, zmask, theta) in data.rotations() {
                    terms.clear();
                    let mut rest = xmask | zmask;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        let axis = match ((xmask >> q) & 1, (zmask >> q) & 1) {
                            (1, 1) => PauliAxis::Y,
                            (1, _) => PauliAxis::X,
                            _ => PauliAxis::Z,
                        };
                        terms.push(PauliTerm::new(q, axis));
                    }
                    self.apply_pauli_rotation(&terms, theta)?;
                }
                Ok(())
            }
            Gate::Fused(mat) => self.apply_1q_unitary_zyz(targets[0], mat),
            Gate::MultiFused(data) => {
                for &(q, ref mat) in &data.gates {
                    self.apply_1q_unitary_zyz(q, mat)?;
                }
                Ok(())
            }
            Gate::Cu(mat) => self.apply_cu_abc(targets[0], targets[1], mat),
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                for &(tgt, phase) in &data.phases {
                    self.apply_cu_abc(ctrl, tgt, &[[ONE, ZERO], [ZERO, phase]])?;
                }
                Ok(())
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in &data.edges {
                    self.apply_pauli_rotation(&[PauliTerm::z(q0), PauliTerm::z(q1)], theta)?;
                }
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                for entry in &data.entries {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        self.apply_1q_unitary_zyz(q, &mat)?;
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        self.apply_localized_on_mps(&Gate::Fused2q(Box::new(mat)), &[q0, q1])?;
                    }
                }
                Ok(())
            }
            Gate::Fused2q(_) | Gate::Mcu(_) | Gate::Unitary(_) => {
                self.apply_localized_on_mps(gate, targets)
            }
            Gate::Multi2q(data) => {
                for &(q0, q1, ref mat) in &data.gates {
                    self.apply_localized_on_mps(&Gate::Fused2q(Box::new(*mat)), &[q0, q1])?;
                }
                Ok(())
            }
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                for step in qft_textbook_steps(
                    *start as usize,
                    *num as usize,
                    *inverse,
                    *swaps,
                    *big_endian,
                ) {
                    match step {
                        QftTextbookStep::Hadamard(q) => self.apply_clifford(&Gate::H, &[q]),
                        QftTextbookStep::CPhase {
                            control,
                            target,
                            theta,
                        } => {
                            let phase = Complex64::from_polar(1.0, theta);
                            self.apply_cu_abc(control, target, &[[ONE, ZERO], [ZERO, phase]])?;
                        }
                        QftTextbookStep::Swap(a, b) => self.apply_clifford(&Gate::Swap, &[a, b]),
                    }
                }
                Ok(())
            }
        }
    }

    /// Reconstruct the `2^k x 2^k` reduced density matrix on `subsystem` (`k <= 4`) from
    /// its `4^k - 1` Pauli expectations evaluated in a single batched MPS sweep.
    pub(super) fn reduced_density_by_pauli_tomography(
        &self,
        subsystem: &[usize],
    ) -> Result<Vec<Complex64>> {
        let k = subsystem.len();
        let dim = 1usize << k;
        let num_paulis = 1usize << (2 * k);
        let mut observables: Vec<Vec<PauliTerm>> = Vec::with_capacity(num_paulis - 1);
        for code in 1..num_paulis {
            let mut terms = Vec::with_capacity(k);
            for (i, &q) in subsystem.iter().enumerate() {
                match (code >> (2 * i)) & 3 {
                    0 => {}
                    1 => terms.push(PauliTerm::x(q)),
                    2 => terms.push(PauliTerm::y(q)),
                    3 => terms.push(PauliTerm::z(q)),
                    _ => unreachable!(),
                }
            }
            observables.push(terms);
        }
        let values = self.pauli_expectations(&observables)?;

        let inv_dim = 1.0 / (dim as f64);
        let mut rho = vec![ZERO; dim * dim];
        for t in 0..dim {
            rho[t * dim + t] = Complex64::new(inv_dim, 0.0);
        }
        for (idx, &val) in values.iter().enumerate() {
            if val.abs() < 1e-16 {
                continue;
            }
            let code = idx + 1;
            let coeff = Complex64::new(val * inv_dim, 0.0);
            // Each Pauli product P has exactly one nonzero entry per column `tp`.
            for tp in 0..dim {
                let mut t = tp;
                let mut factor = coeff;
                for i in 0..k {
                    let bit = (tp >> i) & 1;
                    match (code >> (2 * i)) & 3 {
                        0 => {}
                        1 => t ^= 1 << i,
                        2 => {
                            t ^= 1 << i;
                            factor *= if bit == 0 {
                                Complex64::new(0.0, 1.0)
                            } else {
                                Complex64::new(0.0, -1.0)
                            };
                        }
                        3 => {
                            if bit == 1 {
                                factor = -factor;
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                rho[t * dim + tp] += factor;
            }
        }
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    /// Polynomial-time sequential CAMPS basis-state sampler: each shot reuses per-worker
    /// scratch buffers to measure `Z_0..Z_{n-1}` in the Clifford frame using a per-shot
    /// substream, skipping disentangling sweeps on the throwaway shot state.
    pub(crate) fn sample_basis_states_sequential(
        &self,
        num_shots: usize,
        seed: u64,
    ) -> Result<BasisSamples> {
        let n = self.num_qubits;
        let mut samples = BasisSamples::new(num_shots, n);
        if n == 0 || num_shots == 0 {
            return Ok(samples);
        }

        let initial_zero_sites: Vec<bool> = (0..n)
            .map(|q| {
                self.mps
                    .is_site_strictly_zero(q, disentangle::ZERO_SITE_TOL_SQ)
            })
            .collect();
        let words_per_shot = samples.words_per_shot();
        let sample_one = |ws: &mut disentangle::SamplingWorkspace,
                          shot: usize,
                          shot_words: &mut [u64]|
         -> Result<()> {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(shot as u64 + 2);
            self.sample_one_shot(&initial_zero_sites, ws, &mut rng, shot_words)
        };

        #[cfg(feature = "parallel")]
        if num_shots >= MIN_SHOTS_FOR_PAR {
            samples
                .words_mut()
                .par_chunks_mut(words_per_shot)
                .enumerate()
                .try_for_each_init(
                    || disentangle::SamplingWorkspace::new(self),
                    |ws, (shot, shot_words)| sample_one(ws, shot, shot_words),
                )?;
            return Ok(samples);
        }

        let mut ws = disentangle::SamplingWorkspace::new(self);
        for shot in 0..num_shots {
            let start = shot * words_per_shot;
            sample_one(
                &mut ws,
                shot,
                &mut samples.words_mut()[start..start + words_per_shot],
            )?;
        }
        Ok(samples)
    }

    pub(super) fn statevector_with_dim(
        &self,
        dim: usize,
        operation: &str,
    ) -> Result<Vec<Complex64>> {
        if self.num_qubits == 0 {
            return Ok(vec![ONE]);
        }
        let mps_state = self.mps.export_statevector_with_dim(dim, operation)?;
        if self.prefix.is_identity() {
            return Ok(mps_state);
        }
        let mut sv = StatevectorBackend::with_limits(0, &self.limits);
        sv.init_from_amplitudes(mps_state, 0)?;
        let gates = self.prefix.synthesize_gates();
        for (gate, targets) in gates {
            sv.apply(&Instruction::Gate { gate, targets })?;
        }
        Ok(sv.into_state())
    }
}
