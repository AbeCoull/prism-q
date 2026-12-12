//! Exact factorized multi-sector `U(1)` subspace statevector and adjoint gradient engine.

mod adjoint;
mod bipartite;
mod bipartite_helpers;
mod detect;
mod half_split;
mod kernels;
#[cfg(test)]
mod tests;

use num_complex::Complex64;

use crate::backend::BasisSamples;
use crate::error::Result;
use crate::observable::{PauliObservable, pauli_masks};
use crate::pauli::PauliTerm;

pub(crate) use adjoint::{can_run_subspace_adjoint, try_subspace_adjoint_gradient};
pub(crate) use detect::{SubspaceKind, SubspacePlan, detect_subspace_plan};

/// Factorized subspace statevector storage shared between forward simulation and adjoint gradients.
#[derive(Debug, Clone)]
enum SubspaceState {
    Bipartite(bipartite::BipartiteSubspaceSv),
    HalfSplit(Box<half_split::HalfSplitSubspaceSv>),
}

impl SubspaceState {
    fn new(plan: &SubspacePlan) -> Result<Self> {
        match plan.kind {
            SubspaceKind::Bipartite2Sector | SubspaceKind::MultiSector => {
                Ok(Self::Bipartite(bipartite::BipartiteSubspaceSv::new(plan)?))
            }
            SubspaceKind::SingleHalfSplit => Ok(Self::HalfSplit(Box::new(
                half_split::HalfSplitSubspaceSv::new(plan)?,
            ))),
        }
    }

    fn new_zero(plan: &SubspacePlan) -> Result<Self> {
        match plan.kind {
            SubspaceKind::Bipartite2Sector | SubspaceKind::MultiSector => Ok(Self::Bipartite(
                bipartite::BipartiteSubspaceSv::new_zero(plan)?,
            )),
            SubspaceKind::SingleHalfSplit => Ok(Self::HalfSplit(Box::new(
                half_split::HalfSplitSubspaceSv::new_zero(plan)?,
            ))),
        }
    }

    fn apply_op(&mut self, op: &detect::SubspaceOp) {
        match self {
            Self::Bipartite(sv) => sv.apply_op(op),
            Self::HalfSplit(sv) => sv.apply_op(op),
        }
    }

    fn apply_op_inverse(&mut self, op: &detect::SubspaceOp) {
        match self {
            Self::Bipartite(sv) => sv.apply_op_inverse(op),
            Self::HalfSplit(sv) => sv.apply_op_inverse(op),
        }
    }

    fn expect_diag_batch(&self, zmasks: &[u64]) -> Vec<f64> {
        match self {
            Self::Bipartite(sv) => sv.expect_diag_batch(zmasks),
            Self::HalfSplit(sv) => sv.expect_diag_batch(zmasks),
        }
    }

    fn pauli_sandwich(&self, lambda: &Self, xmask: u64, zmask: u64, num_y: u32) -> Complex64 {
        match (self, lambda) {
            (Self::Bipartite(phi), Self::Bipartite(lam)) => {
                phi.pauli_sandwich(lam, xmask, zmask, num_y)
            }
            (Self::HalfSplit(phi), Self::HalfSplit(lam)) => {
                phi.pauli_sandwich(lam, xmask, zmask, num_y)
            }
            _ => unreachable!("phi and lambda share the same subspace layout"),
        }
    }

    fn diag_sandwiches_im(&self, lambda: &Self, zmasks: &[u64]) -> Vec<f64> {
        match (self, lambda) {
            (Self::Bipartite(phi), Self::Bipartite(lam)) => phi.diag_sandwiches_im(lam, zmasks),
            (Self::HalfSplit(phi), Self::HalfSplit(lam)) => phi.diag_sandwiches_im(lam, zmasks),
            _ => unreachable!("phi and lambda share the same subspace layout"),
        }
    }

    fn apply_hamiltonian_projected(
        &self,
        terms: &[(f64, u64, u64, u32)],
        lambda: &mut Self,
    ) -> f64 {
        match (self, lambda) {
            (Self::Bipartite(phi), Self::Bipartite(lam)) => {
                phi.apply_hamiltonian_projected(terms, lam)
            }
            (Self::HalfSplit(phi), Self::HalfSplit(lam)) => {
                phi.apply_hamiltonian_projected(terms, lam)
            }
            _ => unreachable!("phi and lambda share the same subspace layout"),
        }
    }

    fn marginals(&self) -> Vec<(f64, f64)> {
        match self {
            Self::Bipartite(sv) => sv.marginals(),
            Self::HalfSplit(sv) => sv.marginals(),
        }
    }

    #[cfg(test)]
    fn to_dense_state(&self) -> Vec<Complex64> {
        match self {
            Self::Bipartite(sv) => sv.to_dense_state(),
            Self::HalfSplit(sv) => sv.to_dense_state(),
        }
    }
}

/// Evolved `U(1)` subspace state supporting exact expectations, marginals, and sampling.
#[derive(Debug, Clone)]
pub(crate) struct SubspaceEngine {
    num_qubits: usize,
    inner: SubspaceState,
}

impl SubspaceEngine {
    /// Allocate and evolve the factorized subspace state specified by `plan`.
    pub(crate) fn simulate(plan: &SubspacePlan) -> Result<Self> {
        let mut inner = SubspaceState::new(plan)?;
        for op in &plan.ops {
            inner.apply_op(op);
        }
        Ok(Self {
            num_qubits: plan.num_qubits,
            inner,
        })
    }

    /// Evaluate exact `<psi | P | psi>` for each Pauli observable without densifying.
    pub(crate) fn expect_paulis(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let mut masks = Vec::with_capacity(observables.len());
        for obs in observables {
            let (xm, zm, ny) = pauli_masks(obs, self.num_qubits)?;
            masks.push((xm as u64, zm as u64, ny));
        }
        Ok(self.expect_pauli_masks(&masks))
    }

    fn expect_pauli_masks(&self, masks: &[(u64, u64, u32)]) -> Vec<f64> {
        let mut results = vec![0.0f64; masks.len()];
        let mut diag_indices = Vec::new();
        let mut diag_zmasks = Vec::new();
        for (i, &(xm, zm, ny)) in masks.iter().enumerate() {
            if xm == 0 {
                diag_indices.push(i);
                diag_zmasks.push(zm);
            } else {
                results[i] = self.inner.pauli_sandwich(&self.inner, xm, zm, ny).re;
            }
        }
        if !diag_indices.is_empty() {
            let diag_vals = self.inner.expect_diag_batch(&diag_zmasks);
            for (idx, val) in diag_indices.into_iter().zip(diag_vals) {
                results[idx] = val;
            }
        }
        results
    }

    /// Evaluate exact `<psi | H | psi>` for a weighted Pauli sum without densifying.
    pub(crate) fn expect_weighted_observable(&self, observable: &PauliObservable) -> Result<f64> {
        let mut terms = Vec::with_capacity(observable.terms().len());
        for (coeff, factors) in observable.terms() {
            let (xm, zm, ny) = pauli_masks(factors, self.num_qubits)?;
            terms.push((*coeff, xm as u64, zm as u64, ny));
        }
        Ok(self.expect_weighted_masks(&terms))
    }

    fn expect_weighted_masks(&self, terms: &[(f64, u64, u64, u32)]) -> f64 {
        let mut diag_z = Vec::new();
        let mut diag_c = Vec::new();
        let mut total = 0.0f64;
        for &(coeff, xm, zm, ny) in terms {
            if coeff == 0.0 {
                continue;
            }
            if xm == 0 {
                diag_z.push(zm);
                diag_c.push(coeff);
            } else {
                total += coeff * self.inner.pauli_sandwich(&self.inner, xm, zm, ny).re;
            }
        }
        if !diag_z.is_empty() {
            let vals = self.inner.expect_diag_batch(&diag_z);
            for (c, v) in diag_c.into_iter().zip(vals) {
                total += c * v;
            }
        }
        total
    }

    /// Exact per-qubit marginal probabilities `(P(0), P(1))`.
    pub(crate) fn marginals(&self) -> Vec<(f64, f64)> {
        self.inner.marginals()
    }

    /// Draw `num_shots` exact computational basis samples using `ChaCha8Rng::seed_from_u64(seed)`.
    pub(crate) fn sample_basis_states(&self, num_shots: usize, seed: u64) -> BasisSamples {
        match &self.inner {
            SubspaceState::Bipartite(sv) => kernels::sample_basis_states(
                sv.state_slice(),
                self.num_qubits,
                num_shots,
                seed,
                |flat| sv.flat_index_to_basis(flat),
            ),
            SubspaceState::HalfSplit(sv) => kernels::sample_basis_states(
                sv.state_slice(),
                self.num_qubits,
                num_shots,
                seed,
                |flat| sv.flat_index_to_basis(flat),
            ),
        }
    }

    #[cfg(test)]
    pub(super) fn sample_basis_states_with_draws(
        &self,
        draws: &mut [(f64, usize)],
    ) -> BasisSamples {
        match &self.inner {
            SubspaceState::Bipartite(sv) => kernels::sample_basis_states_from_draws(
                sv.state_slice(),
                self.num_qubits,
                draws,
                |flat| sv.flat_index_to_basis(flat),
            ),
            SubspaceState::HalfSplit(sv) => kernels::sample_basis_states_from_draws(
                sv.state_slice(),
                self.num_qubits,
                draws,
                |flat| sv.flat_index_to_basis(flat),
            ),
        }
    }

    #[cfg(test)]
    pub(crate) fn to_dense_state(&self) -> Vec<Complex64> {
        self.inner.to_dense_state()
    }
}
