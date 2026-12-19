//! Simulation builder, Pauli observable helpers, and result types.

mod builder;
mod counts_svg;
mod outcomes;
mod pauli;
mod results;

pub use builder::{PySimulation, run_batch, run_qasm, simulate};
pub(crate) use outcomes::counts_to_dict;
pub use outcomes::{PyCountsResult, PyRunOutcome, PyShotsResult};
pub use pauli::PyPauliObservable;
pub(crate) use pauli::{
    Hamiltonian, Observables, PauliString, check_text_width, parse_axis, parse_hamiltonians,
    parse_observables, parse_pauli_string, widest_string,
};
pub use results::{
    PyBondReport, PyEntropyResult, PyExpectationGradient, PyExpectationJacobian,
    PyExpectationResult, PyExpectationVjp, PyMarginalsResult, PyObservableExpectation,
    PyObservableVariance, PyOverlapResult, PyReducedDensityMatrix, PyRunMetadata,
};

pub(crate) const DEFAULT_SEED: u64 = 42;
