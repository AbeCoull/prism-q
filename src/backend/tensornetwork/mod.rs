//! Tensor-network simulation backend.
//!
//! Represents the quantum state as a network of tensors. Gate application
//! appends gate tensors to the network (deferred contraction). Contraction
//! happens lazily when `probabilities()` or another query is requested.
//!
//! # Memory layout
//!
//! - Each tensor: contiguous `Vec<Complex64>` plus a shape vector and leg ids
//!   (up to 6 held inline).
//! - Gates append tensors, so memory grows with gate count until a query
//!   contracts the network. Measurement and reset absorb a projector into the
//!   tensor holding the measured qubit's output leg and keep the deferred
//!   form: the outcome marginal contracts the doubled network, so mid-circuit
//!   measurement carries no dense width ceiling and does not grow the network.
//!
//! # Gate support
//!
//! The full gate set: 1q and 2q gates as rank-2/rank-4 tensors, MCU as one
//! dense multi-qubit tensor, batched variants expanded per entry.
//! `Gate::QftBlock` is expanded to textbook gates before dispatch.
//!
//! # When to prefer this backend
//!
//! - Circuits with low treewidth (shallow or geometrically local).
//! - Circuits where full statevector is infeasible (>30 qubits) but structure
//!   permits efficient contraction.
//!
//! # When NOT to use this backend
//!
//! - High-treewidth circuits, where contraction intermediates outgrow the
//!   dense statevector.
//!
//! # Contraction strategy
//!
//! A metadata-only planner picks the pair order, then the kernel replays it.
//! The baseline plan is the greedy min-size heuristic: repeatedly contract the
//! pair of tensors whose result has the smallest total element count,
//! preferring pairs sharing a leg. O(T·r·log T) for T tensors of rank at most
//! r. When the greedy plan's peak intermediate reaches
//! `RESTART_PEAK_THRESHOLD`, the planner reruns with seeded multiplicative
//! noise on the size key, `PLAN_RESTARTS_PER_TEMPERATURE` passes at each
//! `PLAN_NOISE_TEMPERATURES` entry, and keeps the tree with the smallest peak
//! intermediate, the greedy tree included, so the peak never rises. Planning
//! touches shapes and legs only, so a restart costs a heap walk, not data
//! movement. The winning plan's peak is held to `PRISM_MAX_TN_PEAK_QUBITS`
//! (a memory-derived `2^q` elements by default) before the replay allocates
//! anything, so a contraction the host cannot hold errors instead of aborting.
//!
//! # Index slicing at the memory ceiling
//!
//! A plan whose peak clears the cap is not rejected outright. Legs are fixed
//! one at a time, greedily by the peak each choice buys, and the network is
//! contracted once per assignment of the fixed legs and summed: a
//! multiplicative time factor in exchange for a divided peak. Only a plan
//! still over the cap once `PRISM_MAX_TN_SLICES` assignments are on the table
//! is rejected, and the rejection names the cap. Slices are independent, so
//! the parallel build runs them through Rayon, but only as many at once as fit
//! under the cap together: the cap bounds the live intermediates of a sliced
//! run the way it bounds an unsliced one. Sliced legs are shared by exactly two
//! tensors, so the slice results sum; open legs stay whole. Every terminal
//! contracts through the same path, and the result is exact either way.
//!
//! # Bounded contraction
//!
//! [`TensorNetworkBackend::with_tolerance`] trades exactness for reach. With
//! a tolerance set, a plan over the cap first has an intermediate factored
//! across the cut that separates its partner-facing legs from the rest, the
//! new bond kept only as far as the tolerance on that cut's relative
//! discarded weight allows. The factored halves go back into the network and
//! the rest is replanned, so the peak comes down without the whole tensor
//! ever forming. Slicing then covers whatever truncation leaves above the
//! cap. Without a tolerance, slicing is the only lever and the answer is
//! exact.
//!
//! # Observables and shots both contract natively
//!
//! `Backend::pauli_expectations`, `Backend::reduced_density_matrix_1q` and
//! `Backend::reduced_density_matrix` answer by doubling the network against its
//! conjugate: the bra copy's legs are shifted clear of the ket id space, and each
//! qubit's boundary is closed against its twin (a trace), joined through an
//! operator, or left open. No `2^n` vector is built, so none of them passes the
//! dense ceiling.
//!
//! An identity factor is a closed leg rather than an appended tensor, so a
//! weight-`k` observable adds `k` tensors to a network of `2T`, not `n`.
//!
//! `Backend::sample_basis_states` answers below the dense ceiling from one
//! contraction of the full distribution, a measured 66x cheaper than the
//! sweep at 16 qubits and 32 shots. Past the ceiling it samples qubit by
//! qubit: each bit is drawn from the conditioned single-qubit marginal, and
//! the outcome projector is absorbed before the next qubit's marginal, so a
//! shot costs `n` doubled contractions whose peak is set by treewidth rather
//! than `2^n`, each planned on the first shot and replayed from a per-call
//! cache on the rest.
//!
//! `expectation_zero_state` remains a separate path, contracting `⟨0|U†PU|0⟩`
//! from a circuit rather than an evolved backend over the observable's backward
//! light cone, less the gates the observable commutes with. Explicit `TensorNetwork` expectations, the `Auto` bounded route
//! and the QEC estimator ladder use it.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::limits::ResolvedLimits;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod backend_impl;
#[cfg(feature = "parallel")]
mod concurrent;
pub(crate) mod expectation;
mod frontier;
mod fuse;
mod hypercut;
mod ops;
mod partition;
mod plan;
mod reconf;
mod slice;
mod split;
mod tci;
mod tensor;
mod treesa;

use tensor::Tensor;

pub(crate) use expectation::{
    AUTO_EXPECTATION_PEAK_BOUND, BoundedExpectations, cone_entangling_gates,
    expectation_zero_state, plan_bounded_expectations, plan_expectations,
};
#[doc(hidden)]
pub use slice::last_slice_count;
pub(crate) use tci::TciConfig;

type LegId = usize;

const UNITARY_EPS: f64 = 1e-9;

/// Tensor-network simulation backend with deferred contraction.
pub struct TensorNetworkBackend {
    num_qubits: usize,
    tensors: Vec<Tensor>,
    output_legs: Vec<LegId>,
    next_leg: usize,
    is_unitary: Vec<bool>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    tolerance: Option<f64>,
    tci: Option<TciConfig>,
    tci_fidelity_bound: std::cell::Cell<Option<f64>>,
    /// Discard from the marginals of mid-circuit measurements and resets, which
    /// every later answer inherits.
    run_discarded: f64,
    /// Discard booked so far by the query still being answered.
    query_discarded: std::cell::Cell<f64>,
    worst_query_discarded: std::cell::Cell<f64>,
    limits: ResolvedLimits,
}

impl TensorNetworkBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, None, &ResolvedLimits::process_default())
    }

    /// A backend whose contractions may truncate an intermediate bond when
    /// the planned peak crosses the memory cap, discarding at most
    /// `tolerance` of a cut tensor's squared weight per cut.
    ///
    /// A tolerance of zero discards nothing and stays exact.
    ///
    /// # Panics
    ///
    /// When `tolerance` is negative or not finite.
    pub fn with_tolerance(seed: u64, tolerance: f64) -> Self {
        assert!(
            tolerance.is_finite() && tolerance >= 0.0,
            "tensor-network tolerance must be a finite fraction at or above zero, got {tolerance}"
        );
        Self::with_limits(seed, Some(tolerance), &ResolvedLimits::process_default())
    }

    /// A backend under `limits`, truncating up to `tolerance` per cut when set.
    /// The tolerance is checked as [`Self::with_tolerance`] checks it, by the
    /// caller.
    pub(crate) fn with_limits(seed: u64, tolerance: Option<f64>, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            tensors: Vec::new(),
            output_legs: Vec::new(),
            next_leg: 0,
            is_unitary: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            tolerance,
            tci: None,
            tci_fidelity_bound: std::cell::Cell::new(None),
            run_discarded: 0.0,
            query_discarded: std::cell::Cell::new(0.0),
            worst_query_discarded: std::cell::Cell::new(0.0),
            limits: *limits,
        }
    }

    /// A backend under `limits` configured for TCI MPS surrogate high-shot sampling
    /// past the dense probability ceiling.
    pub(crate) fn with_tci_limits(seed: u64, tci: TciConfig, limits: &ResolvedLimits) -> Self {
        let mut backend = Self::with_limits(seed, None, limits);
        backend.tci = Some(tci);
        backend
    }

    /// Fraction of squared weight behind the reported bound: the worst single
    /// query answered since [`Backend::init`], plus what the marginals of
    /// mid-circuit measurements and resets discarded.
    ///
    /// A query is one shot of the conditional sweep, one observable of
    /// `pauli_expectations` with the norm contraction it divides by, or one
    /// other terminal contraction. Each truncates its own copy of the network,
    /// so queries do not add up, while the cuts inside one query do. A shot's
    /// cuts depend on its outcomes, so a later shot can still raise the total.
    /// The sum takes one relative discard per cut rather than measuring the
    /// final state, so a query that truncates heavily can carry it past 1,
    /// where the fidelity it implies clamps to zero and certifies nothing.
    ///
    /// [`Backend::init`]: crate::backend::Backend::init
    pub fn truncation_discarded(&self) -> f64 {
        self.run_discarded + self.worst_query_discarded.get()
    }
}

#[cfg(test)]
mod cone_tests;
#[cfg(test)]
mod hypercut_tests;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod slice_tests;
#[cfg(test)]
mod tci_tests;
#[cfg(test)]
mod tests;
