//! Error bridging between `prism_q::PrismError` and the Python `PrismError` exception.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

create_exception!(
    prism_q,
    PrismError,
    PyException,
    "Error raised by PRISM-Q operations."
);

/// Newtype bridging `prism_q::PrismError` to `PyErr` across the orphan rule.
pub struct PyPrismError(pub prism_q::PrismError);

impl From<prism_q::PrismError> for PyPrismError {
    fn from(err: prism_q::PrismError) -> Self {
        PyPrismError(err)
    }
}

/// Stable discriminant for a [`prism_q::PrismError`], surfaced as the raised
/// exception's `kind` attribute so callers need not match on message text.
fn error_kind(err: &prism_q::PrismError) -> &'static str {
    use prism_q::PrismError as E;
    match err {
        E::Parse { .. } => "parse",
        E::UnsupportedConstruct { .. } => "unsupported_construct",
        E::InvalidQubit { .. } => "invalid_qubit",
        E::InvalidClassicalBit { .. } => "invalid_classical_bit",
        E::GateArity { .. } => "gate_arity",
        E::BackendUnsupported { .. } => "backend_unsupported",
        E::InvalidParameter { .. } => "invalid_parameter",
        E::UndefinedRegister { .. } => "undefined_register",
        E::ExportUnsupported { .. } => "export_unsupported",
        E::IncompatibleBackend { .. } => "incompatible_backend",
        E::ResourceLimit { .. } => "resource_limit",
        E::StepLimit { .. } => "step_limit",
        _ => "other",
    }
}

fn limit_source_name(source: prism_q::LimitSource) -> &'static str {
    use prism_q::LimitSource as S;
    match source {
        S::Detected => "detected",
        S::Env => "env",
        S::ProcessDefault => "process_default",
        S::Request => "request",
        _ => "other",
    }
}

const RUST_TO_PYTHON_REPLACEMENTS: &[(&str, &str)] = &[
    ("openqasm::parse_dynamic", "parse_qasm_dynamic"),
    (
        "BackendKind::DensityMatrixGpu",
        "BackendKind.density_matrix_gpu()",
    ),
    ("BackendKind::DensityMatrix", "BackendKind.density_matrix()"),
    (
        "BackendKind::StatevectorDistributed",
        "BackendKind.statevector_distributed()",
    ),
    (
        "BackendKind::StatevectorGpu",
        "BackendKind.statevector_gpu()",
    ),
    ("BackendKind::Statevector", "BackendKind.statevector()"),
    ("BackendKind::StabilizerGpu", "BackendKind.stabilizer_gpu()"),
    (
        "BackendKind::StabilizerRank",
        "BackendKind.stabilizer_rank()",
    ),
    (
        "BackendKind::FermionicGaussian",
        "BackendKind.fermionic_gaussian()",
    ),
    ("BackendKind::Stabilizer", "BackendKind.stabilizer()"),
    (
        "BackendKind::FactoredStabilizer",
        "BackendKind.factored_stabilizer()",
    ),
    ("BackendKind::Factored", "BackendKind.factored()"),
    ("BackendKind::ProductState", "BackendKind.product_state()"),
    (
        "BackendKind::TensorNetworkBounded",
        "BackendKind.tensor_network_bounded()",
    ),
    (
        "BackendKind::TensorNetworkTci",
        "BackendKind.tensor_network_tci()",
    ),
    (
        "BackendKind::TensorNetworkBp",
        "BackendKind.tensor_network_bp()",
    ),
    ("BackendKind::TensorNetwork", "BackendKind.tensor_network()"),
    ("BackendKind::Sparse", "BackendKind.sparse()"),
    ("BackendKind::Mps", "BackendKind.mps()"),
    ("BackendKind::Mpo", "BackendKind.mpo()"),
    ("BackendKind::Camps", "BackendKind.camps()"),
    ("BackendKind::AutoGpu", "BackendKind.auto_gpu()"),
    ("BackendKind::Auto", "BackendKind.auto()"),
    (
        "BackendKind::StochasticPauli",
        "BackendKind.stochastic_pauli()",
    ),
    (
        "BackendKind::DeterministicPauli",
        "BackendKind.deterministic_pauli()",
    ),
    ("BackendKind::PauliPath", "BackendKind.pauli_path()"),
    ("Limits::", "Limits."),
    ("Simulate::", "Simulation."),
];

fn translate_rust_names(mut message: String) -> String {
    for &(rust, python) in RUST_TO_PYTHON_REPLACEMENTS {
        if message.contains(rust) {
            message = message.replace(rust, python);
        }
    }
    message
}

impl From<PyPrismError> for PyErr {
    fn from(err: PyPrismError) -> PyErr {
        let kind = error_kind(&err.0);
        let message = translate_rust_names(err.0.to_string());
        let py_err = PrismError::new_err(message);
        Python::attach(|py| {
            // Failing to annotate must not displace the error being reported.
            let value = py_err.value(py);
            let _ = value.setattr("kind", kind);
            if let prism_q::PrismError::ResourceLimit(data) = &err.0 {
                let _ = value.setattr("resource", data.resource.to_string());
                let _ = value.setattr("required", data.required);
                let _ = value.setattr("limit", data.limit);
                let _ = value.setattr("env_var", data.env_var);
                let _ = value.setattr("knob", data.knob.map(prism_q::LimitKnob::name));
                let _ = value.setattr("limit_source", limit_source_name(data.limit_source));
            } else {
                for name in [
                    "resource",
                    "required",
                    "limit",
                    "env_var",
                    "knob",
                    "limit_source",
                ] {
                    let _ = value.setattr(name, py.None());
                }
            }
        });
        py_err
    }
}

pub type PyPrismResult<T> = Result<T, PyPrismError>;

/// Construct an `InvalidParameter` error for binding-layer validation failures.
pub fn invalid(message: impl Into<String>) -> PyPrismError {
    PyPrismError(prism_q::PrismError::InvalidParameter {
        message: message.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::translate_rust_names;

    #[test]
    fn translates_rust_names_to_python_spellings() {
        let msg = translate_rust_names(
            "use `openqasm::parse_dynamic`, `BackendKind::DensityMatrixGpu`, `BackendKind::DensityMatrix`, or raise `Limits::max_statevector_qubits` via `Simulate::limits`"
                .into(),
        );
        assert!(msg.contains("`parse_qasm_dynamic`"), "{msg}");
        assert!(msg.contains("`BackendKind.density_matrix_gpu()`"), "{msg}");
        assert!(msg.contains("`BackendKind.density_matrix()`"), "{msg}");
        assert!(msg.contains("`Limits.max_statevector_qubits`"), "{msg}");
        assert!(msg.contains("`Simulation.limits`"), "{msg}");
        assert!(!msg.contains("::"), "{msg}");
    }
}
