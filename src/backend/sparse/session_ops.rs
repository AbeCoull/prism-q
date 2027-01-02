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
    s.entries.retain(|idx, amp| {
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
    s.entries.retain(|idx, amp| {
        let matches = idx.has_bit(qubit) == outcome;
        if matches {
            *amp *= inv_norm;
        }
        matches
    });
    outcome
}

fn normalize_sparse<K: BasisKey>(s: &mut SparseState<K>) -> Result<f64> {
    let norm_sq = s.entries.norm_sqr();
    if !norm_sq.is_finite() || norm_sq <= PROJECT_ZERO_EPS {
        return Err(PrismError::InvalidParameter {
            message: format!("cannot normalize sparse state with squared norm {norm_sq:.3e}"),
        });
    }
    let inv = 1.0 / norm_sq.sqrt();
    s.entries.scale_each(|_, amp| *amp *= inv);
    Ok(norm_sq)
}

/// `map_overhead` is the table cost per usable slot on top of the entry: its control byte
/// and its share of the slots the load factor keeps empty, rounded up.
fn entry_store_bytes<K: BasisKey>(s: &SparseState<K>, map_overhead: usize) -> usize {
    let entry = std::mem::size_of::<(K, Complex64)>();
    let (map_slots, list_slots) = s.entries.capacities();
    map_slots * (entry + map_overhead) + list_slots * entry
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
            SparseStorage::U64(s) => SparseStorage::U64(s.clone_logical()),
            SparseStorage::U128(s) => SparseStorage::U128(s.clone_logical()),
            SparseStorage::Wide(s) => SparseStorage::Wide(s.clone_logical()),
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
        let entry_bytes = match &self.storage {
            SparseStorage::U64(s) => entry_store_bytes(s, 8),
            SparseStorage::U128(s) => entry_store_bytes(s, 8),
            SparseStorage::Wide(s) => entry_store_bytes(s, 16),
        };
        entry_bytes + self.classical_bits.capacity() * std::mem::size_of::<bool>()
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
