//! Limits and ordering choice of the quotient engine.

use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::metadata::LimitSource;

/// How commuting rotations are ordered before propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum QuotientOrdering {
    /// Search, then keep the circuit's order unless another one proves cheaper.
    #[default]
    Auto,
    /// The circuit's order.
    Original,
    /// One rotation at a time, the one that adds least to the width bound.
    Greedy,
    /// Close one independent X mask at a time, the one fewest rotations stand before.
    Wavefront,
    /// The wavefront search over several partial orders at once.
    Beam,
}

/// Limits and search effort of [`run_pauli_quotient`](super::run_pauli_quotient).
///
/// `max_terms` is a hard stop with [`PrismError::ResourceLimit`]; nothing is truncated.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PauliQuotientOptions {
    pub ordering: QuotientOrdering,
    /// Pauli strings one observable term may hold at once.
    pub max_terms: usize,
    /// Word operations each observable term may spend looking for an order.
    pub search_work: u64,
    /// Partial orders the beam search keeps, and extensions it tries of each.
    pub beam_width: usize,
    /// Evaluations the order is expected to serve. More of them justify a wider search.
    pub expected_evaluations: usize,
    /// Drop strings that an antiunitary symmetry of the remaining rotations forces to zero.
    pub use_antiunitary: bool,
}

impl Default for PauliQuotientOptions {
    fn default() -> Self {
        Self {
            ordering: QuotientOrdering::Auto,
            max_terms: 1 << 20,
            search_work: 1 << 28,
            beam_width: 4,
            expected_evaluations: 1,
            use_antiunitary: true,
        }
    }
}

impl PauliQuotientOptions {
    pub fn with_ordering(mut self, ordering: QuotientOrdering) -> Self {
        self.ordering = ordering;
        self
    }

    pub fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    pub fn with_search_work(mut self, search_work: u64) -> Self {
        self.search_work = search_work;
        self
    }

    pub fn with_beam_width(mut self, beam_width: usize) -> Self {
        self.beam_width = beam_width;
        self
    }

    pub fn with_expected_evaluations(mut self, expected_evaluations: usize) -> Self {
        self.expected_evaluations = expected_evaluations;
        self
    }

    pub fn with_antiunitary(mut self, use_antiunitary: bool) -> Self {
        self.use_antiunitary = use_antiunitary;
        self
    }

    pub(super) fn validate(&self) -> Result<()> {
        let zero = [
            ("max_terms", self.max_terms),
            ("beam_width", self.beam_width),
            ("expected_evaluations", self.expected_evaluations),
        ]
        .into_iter()
        .find(|&(_, value)| value == 0);
        match zero {
            Some((name, _)) => Err(PrismError::InvalidParameter {
                message: format!("Pauli quotient option `{name}` must be at least 1"),
            }),
            None => Ok(()),
        }
    }
}

pub(super) fn over_limit(
    operation: &str,
    (resource, required, limit): (ResourceKind, usize, usize),
) -> PrismError {
    PrismError::ResourceLimit(Box::new(ResourceLimit {
        backend: "PauliQuotient".into(),
        operation: operation.into(),
        resource,
        required: required as u128,
        limit: limit as u128,
        env_var: None,
        knob: None,
        limit_source: LimitSource::Request,
    }))
}
