//! Clifford-Augmented Matrix Product State (CAMPS) simulation backend.
//!
//! Represents an `n`-qubit pure state as `|psi> = C |phi>`, where `C` is a Clifford
//! unitary tracked as an inverse Pauli tableau and `|phi>` is held in an [`MpsBackend`]
//! with bond cap `max_bond_dim`. Clifford gates update `C` directly in `O(n)` word
//! operations with zero MPS entanglement growth. Non-Clifford rotations conjugate through
//! `C` and apply Optimization-Free Disentangling (OFD) when a free `|0>` anchor exists,
//! falling back to exact bond-2 MPO evolution paired with 20-coset local-Clifford 2-Renyi
//! purity disentangling sweeps.
//!
//! # Memory layout
//!
//! - Clifford frame `C`: `2n` packed bit-word rows (`inv_x` and `inv_z`), `O(n^2 / 64)`
//!   words.
//! - MPS core `|phi>`: `n` rank-3 `Complex64` site tensors of shape
//!   `(bond_left, 2, bond_right)` capped at `max_bond_dim`, `O(n * chi^2)` elements.
//! - Precomputed 20-coset purity weights live in a process-wide static table.
//!
//! # Gate support
//!
//! All single-qubit and two-qubit Clifford gates update `C` directly. Pauli rotations
//! (`T`, `Tdg`, `Rx`, `Ry`, `Rz`, `P`, `Rzz`, `PauliRot`) conjugate through `C` and use
//! OFD or bond-2 MPO plus 20-coset sweeps. Arbitrary 1q unitaries (`Fused`) decompose via
//! ZYZ Euler angles and controlled unitaries (`Cu`) decompose via Barenco ABC so Clifford
//! content stays in `C`. General 2q/multi-qubit gates (`Fused2q`, `Mcu`, `Unitary`) and
//! non-unitary 1q Kraus operators localize their target qubits in `C` before applying on
//! the MPS. Measurements, resets, classical conditionals, and guarded regions execute
//! natively in the Clifford frame.
//!
//! # When to prefer this backend
//!
//! - Clifford-heavy and moderate-magic circuits (roughly `t <= n + 10` non-Clifford
//!   rotations, such as 20 to 100 qubit Clifford+T circuits and fault-tolerant gadgets)
//!   where plain MPS saturates its bond dimension.
//!
//! # When NOT to use this backend
//!
//! - Dense non-Clifford rotation circuits (Trotterized Hamiltonians, hardware-efficient
//!   ansatze, Kicked Ising) where every gate breaks Clifford structure and plain MPS is
//!   faster.
//! - Small circuits (under roughly 14 qubits) where `StatevectorBackend` is exact and
//!   faster.

use std::f64::consts::FRAC_PI_4;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::mps::MpsBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{
    Backend, BasisSamples, dense_probability_len, dense_statevector_len, overlap, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::{Instruction, QftTextbookStep, qft_textbook_steps};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::metadata::{BondReport, Exactness, ResolvedBackend};
use crate::pauli::{PauliAxis, PauliTerm};
use prefix::{PauliKind, SignedCliffordPrefix};

mod cosets;
mod disentangle;
pub(crate) mod prefix;
#[cfg(test)]
mod tests;

use cosets::PurityScratch;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Maximum qubit width at which `sample_basis_states` uses exact dense CDF sampling when
/// drawing at least [`DENSE_CDF_MIN_SHOTS`] shots.
const DENSE_CDF_MAX_QUBITS: usize = 14;
const DENSE_CDF_MIN_SHOTS: usize = 64;

/// Shot count at or above which sequential CAMPS sampling splits across Rayon workers.
#[cfg(feature = "parallel")]
const MIN_SHOTS_FOR_PAR: usize = 16;

/// Pure-state Clifford-Augmented Matrix Product State backend with OFD and 20-coset
/// local-Clifford 2-Renyi disentangling.
pub struct CampsBackend {
    num_qubits: usize,
    max_bond_dim: usize,
    prefix: SignedCliffordPrefix,
    mps: MpsBackend,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    limits: ResolvedLimits,
    ofd_count: usize,
    coset_disentangle_count: usize,
    purity_scratch: PurityScratch,
}

impl Clone for CampsBackend {
    fn clone(&self) -> Self {
        Self {
            num_qubits: self.num_qubits,
            max_bond_dim: self.max_bond_dim,
            prefix: self.prefix.clone(),
            mps: self.mps.clone(),
            classical_bits: self.classical_bits.clone(),
            rng: self.rng.clone(),
            limits: self.limits,
            ofd_count: self.ofd_count,
            coset_disentangle_count: self.coset_disentangle_count,
            purity_scratch: PurityScratch::default(),
        }
    }
}

impl CampsBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64, max_bond_dim: usize) -> Self {
        Self::with_limits(seed, max_bond_dim, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, max_bond_dim: usize, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            max_bond_dim,
            prefix: SignedCliffordPrefix::identity(0),
            mps: MpsBackend::with_limits(seed.wrapping_add(1), max_bond_dim, limits),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            limits: *limits,
            ofd_count: 0,
            coset_disentangle_count: 0,
            purity_scratch: PurityScratch::default(),
        }
    }

    /// Configured MPS bond dimension cap.
    pub fn max_bond_dim(&self) -> usize {
        self.max_bond_dim
    }

    /// Widest bond currently held in the MPS core, 1 for a product state.
    pub fn current_max_bond_dim(&self) -> usize {
        self.mps.current_max_bond_dim()
    }

    /// Cumulative relative squared weight discarded by SVD truncation in the MPS core.
    pub fn truncation_discarded(&self) -> f64 {
        self.mps.truncation_discarded()
    }

    /// Number of non-Clifford rotations handled via Optimization-Free Disentangling.
    pub fn ofd_count(&self) -> usize {
        self.ofd_count
    }

    /// Number of bond updates where a non-identity 20-coset Clifford improved 2-Renyi purity.
    pub fn coset_disentangle_count(&self) -> usize {
        self.coset_disentangle_count
    }

    /// Set the relative singular-value truncation threshold on the underlying MPS core.
    ///
    /// # Panics
    /// Panics unless `0 <= epsilon < 1`.
    pub fn set_svd_epsilon(&mut self, epsilon: f64) {
        self.mps.set_svd_epsilon(epsilon);
    }

    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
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
    fn reduced_density_by_pauli_tomography(&self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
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
    fn statevector_with_dim(&self, dim: usize, operation: &str) -> Result<Vec<Complex64>> {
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

impl crate::backend::sealed::Sealed for CampsBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            fused_gates: false,
            pauli_rotation: true,
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn damp_no_jump(&mut self, qubit: usize, gamma: f64, keep: f64) -> Option<f64> {
        self.damp_no_jump_clifford(qubit, gamma, keep)
    }

    fn damping_probability(&mut self, qubit: usize) -> Option<Result<f64>> {
        Some(self.damping_probability_clifford(qubit))
    }

    fn reseed_for_shot(&mut self, seed: u64) -> bool {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        true
    }
}

impl Backend for CampsBackend {
    fn name(&self) -> &'static str {
        "camps"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> ResolvedBackend {
        ResolvedBackend::Camps
    }

    fn exactness(&self) -> Exactness {
        self.mps.exactness()
    }

    fn bond_report(&self) -> Option<BondReport> {
        self.mps.bond_report()
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.limits.validate()?;
        self.num_qubits = num_qubits;
        self.prefix = SignedCliffordPrefix::identity(num_qubits);
        self.mps.init(num_qubits, 0)?;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        self.ofd_count = 0;
        self.coset_disentangle_count = 0;
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let mut rng = std::mem::replace(&mut self.rng, ChaCha8Rng::seed_from_u64(0));
                let res = self.measure_z_with_rng(*qubit, &mut rng);
                self.rng = rng;
                let bit = res?;
                self.classical_bits[*classical_bit] = bit;
                Ok(())
            }
            Instruction::Reset { qubit } => self.reset(*qubit),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => {
                Err(crate::backend::save_not_applied("Camps", label))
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

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        #[cfg(feature = "parallel")]
        return crate::backend::hybrid::on_narrow_pool(true, || {
            for instruction in instructions {
                self.apply(instruction)?;
            }
            Ok(())
        });
        #[cfg(not(feature = "parallel"))]
        {
            for instruction in instructions {
                self.apply(instruction)?;
            }
            Ok(())
        }
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        let mut rng = std::mem::replace(&mut self.rng, ChaCha8Rng::seed_from_u64(0));
        let res = self.measure_z_with_rng(qubit, &mut rng);
        self.rng = rng;
        if res? {
            self.apply_clifford(&Gate::X, &[qubit]);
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

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        if matrix[0][1].norm_sqr() <= disentangle::DIAG_ZERO_TOL_SQ
            && matrix[1][0].norm_sqr() <= disentangle::DIAG_ZERO_TOL_SQ
        {
            return self.apply_diagonal_1q_clifford(qubit, matrix[0][0], matrix[1][1]);
        }
        if matrix[0][0].norm_sqr() <= disentangle::DIAG_ZERO_TOL_SQ
            && matrix[1][1].norm_sqr() <= disentangle::DIAG_ZERO_TOL_SQ
        {
            self.apply_diagonal_1q_clifford(qubit, matrix[1][0], matrix[0][1])?;
            self.apply_clifford(&Gate::X, &[qubit]);
            return Ok(());
        }
        self.apply_localized_1q_matrix(qubit, matrix)
    }

    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        let z = self.qubit_z_expectation(qubit)?;
        Ok((0.5 * (1.0 - z)).clamp(0.0, 1.0))
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let vals = self.pauli_expectations(&[
            vec![PauliTerm::x(qubit)],
            vec![PauliTerm::y(qubit)],
            vec![PauliTerm::z(qubit)],
        ])?;
        let (x, y, z) = (vals[0], vals[1], vals[2]);
        let p0 = (0.5 * (1.0 + z)).clamp(0.0, 1.0);
        let p1 = (0.5 * (1.0 - z)).clamp(0.0, 1.0);
        let r = Complex64::new(0.5 * x, 0.5 * y);
        Ok([
            [Complex64::new(p0, 0.0), r.conj()],
            [r, Complex64::new(p1, 0.0)],
        ])
    }

    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let k = subsystem.len();
        reduced_density::reduced_density_side(self.name(), k, &self.limits)?;
        if k <= 4 {
            return self.reduced_density_by_pauli_tomography(subsystem);
        }
        let state = self.export_statevector()?;
        let mut rho = reduced_density::dense_reduced_density(&state, self.num_qubits, subsystem);
        reduced_density::normalize_trace(&mut rho, 1usize << k);
        Ok(rho)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let n = self.num_qubits;
        if n <= DENSE_CDF_MAX_QUBITS && n < self.limits.export_cap() {
            let state = self.export_statevector()?;
            return schmidt::dense_schmidt_values(self.name(), &state, n, subsystem, &self.limits);
        }
        let smaller = schmidt::smaller_side(subsystem, n);
        if smaller.len() <= 4 {
            let rho = self.reduced_density_by_pauli_tomography(&smaller)?;
            return Ok(schmidt::schmidt_values_from_density(
                &rho,
                1usize << smaller.len(),
            ));
        }
        let state = self.export_statevector()?;
        schmidt::dense_schmidt_values(self.name(), &state, n, subsystem, &self.limits)
    }

    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        if self.num_qubits == 0 {
            return Ok(vec![1.0; observables.len()]);
        }
        let n = self.num_qubits;
        let mut signs = Vec::with_capacity(observables.len());
        let mut twisted_obs = Vec::with_capacity(observables.len());
        for obs in observables {
            let combined = self.prefix.conjugate_pauli(obs);
            let sign = match combined.phase4 & 3 {
                0 => 1.0,
                2 => -1.0,
                p => {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "CAMPS Pauli expectation: expected Hermitian (+-1) twisted \
                             coefficient, got i^{p}"
                        ),
                    });
                }
            };
            let terms: Vec<PauliTerm> = (0..n)
                .filter_map(|q| match combined.pauli_at(q) {
                    PauliKind::I => None,
                    PauliKind::X => Some(PauliTerm::x(q)),
                    PauliKind::Y => Some(PauliTerm::y(q)),
                    PauliKind::Z => Some(PauliTerm::z(q)),
                })
                .collect();
            signs.push(sign);
            twisted_obs.push(terms);
        }
        let mps_vals = self.mps.pauli_expectations(&twisted_obs)?;
        Ok(signs
            .into_iter()
            .zip(mps_vals)
            .map(|(s, v)| s * v)
            .collect())
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        self.statevector_with_dim(dim, "statevector export")
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let n = self.num_qubits;
        let dim = dense_probability_len(self.name(), n, &self.limits)?;
        if self.prefix.is_identity() {
            return self.mps.probabilities();
        }
        let state = self.statevector_with_dim(dim, "probabilities")?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        probs.extend(state.iter().map(Complex64::norm_sqr));
        Ok(probs)
    }

    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let n = self.num_qubits;
        if n == 0 || num_shots == 0 {
            return Ok(BasisSamples::new(num_shots, n));
        }
        if self.prefix.is_identity() {
            return self.mps.sample_basis_states(num_shots, seed);
        }
        if n <= DENSE_CDF_MAX_QUBITS
            && num_shots >= DENSE_CDF_MIN_SHOTS
            && dense_statevector_len(self.name(), "shot sampling", n, &self.limits).is_ok()
        {
            let probs = self.probabilities()?;
            let mut cdf = Vec::with_capacity(probs.len());
            let mut acc = 0.0f64;
            for &p in &probs {
                acc += p;
                cdf.push(acc);
            }
            if let Some(last) = cdf.last_mut() {
                *last = 1.0;
            }
            let mut samples = BasisSamples::new(num_shots, n);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for shot in 0..num_shots {
                let u: f64 = rng.random();
                let idx = cdf
                    .partition_point(|&c| c <= u)
                    .min(probs.len().saturating_sub(1));
                samples.set_index(shot, idx);
            }
            return Ok(samples);
        }
        self.sample_basis_states_sequential(num_shots, seed)
    }

    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }
}
