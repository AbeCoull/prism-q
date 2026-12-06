//! Weighted Pauli-sum observables and dense-statevector evaluation re-exports.

pub(crate) use crate::backend::pauli_eval::{
    pauli_expectation_from_masks, pauli_expectations_from_masks, pauli_sandwiches_from_masks,
    rotate_to_z_basis, weighted_group_moments,
};
pub use crate::observable::{ObservableExpectation, PauliObservable};
pub(crate) use crate::observable::{
    OperatorTable, i_pow, pauli_masks, validate_observable, validate_observables,
    validate_weighted_observable,
};

#[cfg(test)]
#[path = "observable_tests.rs"]
mod tests;
