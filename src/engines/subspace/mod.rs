//! Exact factorized multi-sector `U(1)` subspace statevector and adjoint gradient engine.

mod adjoint;
mod bipartite;
mod bipartite_helpers;
mod detect;
mod half_split;
mod kernels;
#[cfg(test)]
mod tests;

#[cfg(test)]
use num_complex::Complex64;

use crate::backend::BasisSamples;
use crate::error::Result;
use crate::observable::{PauliObservable, pauli_masks};
use crate::pauli::PauliTerm;

pub(crate) use adjoint::{can_run_subspace_adjoint, try_subspace_adjoint_gradient};
pub(crate) use detect::{SubspaceKind, SubspacePlan, detect_subspace_plan};

/// Evolved `U(1)` subspace state supporting exact expectations, marginals, and sampling.
#[derive(Debug, Clone)]
pub(crate) struct SubspaceEngine {
    num_qubits: usize,
    inner: EngineInner,
}

#[derive(Debug, Clone)]
enum EngineInner {
    Bipartite(bipartite::BipartiteSubspaceSv),
    HalfSplit(Box<half_split::HalfSplitSubspaceSv>),
}

impl SubspaceEngine {
    /// Allocate and evolve the factorized subspace state specified by `plan`.
    pub(crate) fn simulate(plan: &SubspacePlan) -> Result<Self> {
        let inner = match plan.kind {
            SubspaceKind::Bipartite2Sector | SubspaceKind::MultiSector => {
                let mut sv = bipartite::BipartiteSubspaceSv::new(plan)?;
                for op in &plan.ops {
                    sv.apply_op(op);
                }
                EngineInner::Bipartite(sv)
            }
            SubspaceKind::SingleHalfSplit => {
                let mut sv = half_split::HalfSplitSubspaceSv::new(plan)?;
                for op in &plan.ops {
                    sv.apply_op(op);
                }
                EngineInner::HalfSplit(Box::new(sv))
            }
        };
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
        Ok(match &self.inner {
            EngineInner::Bipartite(sv) => sv.expect_pauli_masks(&masks),
            EngineInner::HalfSplit(sv) => sv.expect_pauli_masks(&masks),
        })
    }

    /// Evaluate exact `<psi | H | psi>` for a weighted Pauli sum without densifying.
    pub(crate) fn expect_weighted_observable(&self, observable: &PauliObservable) -> Result<f64> {
        let mut terms = Vec::with_capacity(observable.terms().len());
        for (coeff, factors) in observable.terms() {
            let (xm, zm, ny) = pauli_masks(factors, self.num_qubits)?;
            terms.push((*coeff, xm as u64, zm as u64, ny));
        }
        Ok(match &self.inner {
            EngineInner::Bipartite(sv) => sv.expect_weighted_masks(&terms),
            EngineInner::HalfSplit(sv) => sv.expect_weighted_masks(&terms),
        })
    }

    /// Exact per-qubit marginal probabilities `(P(0), P(1))`.
    pub(crate) fn marginals(&self) -> Vec<(f64, f64)> {
        match &self.inner {
            EngineInner::Bipartite(sv) => sv.marginals(),
            EngineInner::HalfSplit(sv) => sv.marginals(),
        }
    }

    /// Draw `num_shots` exact computational basis samples using `ChaCha8Rng::seed_from_u64(seed)`.
    pub(crate) fn sample_basis_states(&self, num_shots: usize, seed: u64) -> BasisSamples {
        match &self.inner {
            EngineInner::Bipartite(sv) => sv.sample_basis_states(num_shots, seed),
            EngineInner::HalfSplit(sv) => sv.sample_basis_states(num_shots, seed),
        }
    }

    #[cfg(test)]
    pub(crate) fn to_dense_state(&self) -> Vec<Complex64> {
        match &self.inner {
            EngineInner::Bipartite(sv) => sv.to_dense_state(),
            EngineInner::HalfSplit(sv) => sv.to_dense_state(),
        }
    }
}
