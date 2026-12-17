//! Factored stabilizer simulation backend.
//!
//! Keeps one sub-tableau per disentangled qubit group, merging two groups when
//! a gate bridges them (O((a+b)²/64) per merge) and splitting when measurement
//! reveals product structure.
//!
//! # Memory layout
//!
//! - One Aaronson-Gottesman sub-tableau per group: 2n+1 rows of bit-packed
//!   X words then Z words plus a phase bit per row, for an n-qubit group.
//! - Each group lists its global qubits; merging tensors two tableaux, and
//!   measurement or reset triggers a split check that factors disentangled
//!   qubits back out.
//!
//! # Gate support
//!
//! Clifford gates only: H, S, Sdg, SX, SXdg, X, Y, Z, Id, CX, CZ, SWAP.
//! Non-Clifford gates return `BackendUnsupported`, and fusion is skipped
//! (`supports_fused_gates` is false). Pauli expectations are answered per
//! cluster and multiplied, so marginals and observables run at any width.
//!
//! # When to prefer this backend
//!
//! - Large Clifford circuits with sparse entanglement, where per-group
//!   tableaux beat one O(n²) tableau. Auto dispatch routes such circuits here.
//!
//! # When NOT to use this backend
//!
//! - Densely entangling Clifford circuits; merges converge to one joint
//!   tableau and the dense stabilizer backend does the same work without
//!   merge and split overhead.
//! - Any circuit containing a non-Clifford gate.

mod remap;

#[cfg(test)]
use self::remap::{consecutive_runs, or_bit_run, or_shifted_bits, position_runs};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::limits::ResolvedLimits;

#[cfg(test)]
mod tests;

mod backend_impl;
mod ops;
mod subtableau;

use backend_impl::*;
use ops::*;
use subtableau::*;

/// Factored stabilizer simulation: dynamic sub-tableau partitioning.
pub struct FactoredStabilizerBackend {
    num_qubits: usize,
    qubit_to_sub: Vec<usize>,
    subs: Vec<Option<SubTableau>>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    lazy_destab: bool,
    /// Merged-cluster qubit cap is `limits.stabilizer_cluster_qubits`, fixed at
    /// construction so the per-merge check is a field compare.
    limits: ResolvedLimits,
}

impl FactoredStabilizerBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            limits: *limits,
            qubit_to_sub: Vec::new(),
            subs: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            lazy_destab: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_lazy_destab(mut self) -> Self {
        self.lazy_destab = true;
        self
    }
}
