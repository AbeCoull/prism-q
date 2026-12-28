//! Limits of the quotient engine.

use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::metadata::LimitSource;

/// Limits of [`run_pauli_quotient`](super::run_pauli_quotient).
///
/// `max_terms` is a hard stop with [`PrismError::ResourceLimit`]; nothing is truncated.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PauliQuotientOptions {
    /// Pauli strings one observable term may hold at once.
    pub max_terms: usize,
    /// Drop strings that an antiunitary symmetry of the remaining rotations forces to zero.
    pub use_antiunitary: bool,
}

impl Default for PauliQuotientOptions {
    fn default() -> Self {
        Self {
            max_terms: 1 << 20,
            use_antiunitary: true,
        }
    }
}

impl PauliQuotientOptions {
    pub fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    pub fn with_antiunitary(mut self, use_antiunitary: bool) -> Self {
        self.use_antiunitary = use_antiunitary;
        self
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.max_terms == 0 {
            return Err(PrismError::InvalidParameter {
                message: "Pauli quotient option `max_terms` must be at least 1".into(),
            });
        }
        Ok(())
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
