//! Native projection, measurement, normalization, and checkpoint helpers for
//! [`SparseBackend`].

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use super::key::BasisKey;
use super::state::SparseState;
use super::{SparseBackend, SparseStorage};
use crate::backend::validate::PROJECT_ZERO_EPS;
use crate::error::{PrismError, Result};

fn project_sparse<K: BasisKey>(
    s: &mut SparseState<K>,
    qubit: usize,
    outcome: bool,
    normalize: bool,
) -> Result<f64> {
    let prob = s.masked_prob(qubit, outcome);
    if !prob.is_finite() || prob <= PROJECT_ZERO_EPS {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "impossible postselection: qubit {qubit} has probability {prob:.3e} for outcome {}",
                usize::from(outcome)
            ),
        });
    }
    let scale = if normalize { 1.0 / prob.sqrt() } else { 1.0 };
    s.state.retain(|idx, amp| {
        let matches = idx.has_bit(qubit) == outcome;
        if matches && normalize {
            *amp *= scale;
        }
        matches
    });
    Ok(prob)
}

fn measure_sparse<K: BasisKey>(s: &mut SparseState<K>, qubit: usize, rng: &mut ChaCha8Rng) -> bool {
    let prob_one = s.masked_prob(qubit, true);
    let outcome = rng.random::<f64>() < prob_one;
    let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);
    s.state.retain(|idx, amp| {
        let matches = idx.has_bit(qubit) == outcome;
        if matches {
            *amp *= inv_norm;
        }
        matches
    });
    outcome
}

fn normalize_sparse<K: BasisKey>(s: &mut SparseState<K>) -> Result<f64> {
    let norm_sq: f64 = s.state.values().map(Complex64::norm_sqr).sum();
    if !norm_sq.is_finite() || norm_sq <= PROJECT_ZERO_EPS {
        return Err(PrismError::InvalidParameter {
            message: format!("cannot normalize sparse state with squared norm {norm_sq:.3e}"),
        });
    }
    let inv = 1.0 / norm_sq.sqrt();
    for amp in s.state.values_mut() {
        *amp *= inv;
    }
    Ok(norm_sq)
}

impl SparseBackend {
    pub(crate) fn project_qubit(
        &mut self,
        qubit: usize,
        outcome: bool,
        normalize: bool,
    ) -> Result<f64> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        match &mut self.storage {
            SparseStorage::U64(s) => project_sparse(s, qubit, outcome, normalize),
            SparseStorage::U128(s) => project_sparse(s, qubit, outcome, normalize),
            SparseStorage::Wide(s) => project_sparse(s, qubit, outcome, normalize),
        }
    }

    pub(crate) fn measure_qubit(&mut self, qubit: usize) -> Result<bool> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        let rng = &mut self.rng;
        Ok(match &mut self.storage {
            SparseStorage::U64(s) => measure_sparse(s, qubit, rng),
            SparseStorage::U128(s) => measure_sparse(s, qubit, rng),
            SparseStorage::Wide(s) => measure_sparse(s, qubit, rng),
        })
    }

    pub(crate) fn normalize_state(&mut self) -> Result<f64> {
        match &mut self.storage {
            SparseStorage::U64(s) => normalize_sparse(s),
            SparseStorage::U128(s) => normalize_sparse(s),
            SparseStorage::Wide(s) => normalize_sparse(s),
        }
    }

    pub(crate) fn clone_logical(&self) -> Self {
        let storage = match &self.storage {
            SparseStorage::U64(s) => {
                SparseStorage::U64(SparseState::from_map(s.num_qubits, s.state.clone()))
            }
            SparseStorage::U128(s) => {
                SparseStorage::U128(SparseState::from_map(s.num_qubits, s.state.clone()))
            }
            SparseStorage::Wide(s) => {
                SparseStorage::Wide(SparseState::from_map(s.num_qubits, s.state.clone()))
            }
        };
        Self {
            num_qubits: self.num_qubits,
            storage,
            classical_bits: self.classical_bits.clone(),
            rng: self.rng.clone(),
            epsilon: self.epsilon,
            pruned_weight: self.pruned_weight,
            raised: self.raised,
            entry_cap: self.entry_cap,
            limits: self.limits,
        }
    }

    pub(crate) fn memory_usage_bytes(&self) -> usize {
        let map_bytes = match &self.storage {
            SparseStorage::U64(s) => s.state.capacity() * (std::mem::size_of::<u64>() + 24),
            SparseStorage::U128(s) => s.state.capacity() * (std::mem::size_of::<u128>() + 24),
            SparseStorage::Wide(s) => {
                s.state.capacity() * (std::mem::size_of::<super::key::WideKey>() + 32)
            }
        };
        map_bytes + self.classical_bits.capacity() * std::mem::size_of::<bool>()
    }

    pub(crate) fn rng(&self) -> &ChaCha8Rng {
        &self.rng
    }

    pub(crate) fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    pub(crate) fn set_rng(&mut self, rng: ChaCha8Rng) {
        self.rng = rng;
    }
}
