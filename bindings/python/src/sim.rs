//! Simulation builder and result types. `PySimulation` stores owned data and rebuilds
//! the core `Simulate` chain inside each terminal, so no Rust lifetimes or typestate
//! parameters reach Python.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use num_complex::Complex64;
use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use prism_q::{
    BackendKind, BondReport, Circuit, CountsResult, Exactness, ExpectationGradient,
    ExpectationJacobian, ExpectationVjp, Limits, MarginalsResult, NoiseModel,
    ObservableExpectation, PauliAxis, PauliObservable, PauliTerm, Placement, Probabilities,
    ReducedDensityMatrix, RunMetadata, RunOutcome, SaveRecord, SavedValue, Seeded, ShotsResult,
    Simulate, simulate as core_simulate,
};
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PySlice, PyString, PyTuple};

use crate::backend::PyBackendKind;
use crate::circuit::PyCircuit;
use crate::codec;
use crate::error::{PyPrismError, PyPrismResult, invalid};
use crate::limits::PyLimits;
use crate::noise::{PyNoiseBuilder, PyNoiseModel};
use crate::numpy_util::{
    bool_matrix, complex_array, complex_matrix, f64_array, f64_array_readonly, f64_matrix,
    u64_array, u64_matrix,
};
use crate::parameter::PyParameters;
use crate::pickle::{Reduced, reduce};
use crate::shadow::{PyClassicalShadow, PyShadowEnsemble};

pub(crate) const DEFAULT_SEED: u64 = 42;

/// A configured simulation. Set options with `.seed()`, `.backend()`,
/// `.noise()`, then run one terminal, which consumes the request.
#[pyclass(name = "Simulation", module = "prism_q")]
pub struct PySimulation {
    circuit: Circuit,
    seed: Option<u64>,
    kind: Option<BackendKind>,
    noise: Option<Py<PyNoiseModel>>,
    shadow_noise: Option<Py<PyNoiseBuilder>>,
    initial_state: Option<Vec<Complex64>>,
    initial_density_matrix: Option<Vec<Complex64>>,
    require_exact: bool,
    limits: Option<Limits>,
}

#[pymethods]
impl PySimulation {
    /// Set the random seed (default 42).
    fn seed(mut slf: PyRefMut<'_, Self>, seed: u64) -> PyRefMut<'_, Self> {
        slf.seed = Some(seed);
        slf
    }

    /// Select an explicit backend.
    fn backend(mut slf: PyRefMut<'_, Self>, kind: PyBackendKind) -> PyRefMut<'_, Self> {
        slf.kind = Some(kind.0);
        slf
    }

    /// Reject a route that could return an approximate answer instead of
    /// taking it and reporting it through `result.metadata`.
    ///
    /// Automatic dispatch sends a circuit past the statevector cap to a
    /// bounded-bond MPS, which is the only route those circuits have. Call this
    /// when an approximate answer is worse than no answer.
    fn require_exact(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.require_exact = true;
        slf
    }

    /// Resolve this request's caps against `limits` before the process default and the
    /// environment. A run past a cap raises `PrismError` with `limit_source` of
    /// `"request"`.
    fn limits<'py>(mut slf: PyRefMut<'py, Self>, limits: &PyLimits) -> PyRefMut<'py, Self> {
        slf.limits = Some(limits.0);
        slf
    }

    /// Attach a noise model.
    ///
    /// `.shots()` and `.sample_counts()` average trajectories. `.run()`,
    /// `.marginals()`, and `.expectation()` answer from the exact
    /// mixture, which requires `BackendKind.density_matrix()`. Readout error
    /// is not part of that mixture, so `.run()` and `.marginals()` reject a
    /// model carrying it and `.sample_counts()` is the terminal that applies it.
    fn noise(mut slf: PyRefMut<'_, Self>, model: Py<PyNoiseModel>) -> PyRefMut<'_, Self> {
        slf.noise = Some(model);
        slf
    }

    /// Attach a rule-based `NoiseBuilder` applied to the random shadow measurement
    /// unitaries `V_i` during `classical_shadows()`.
    fn shadow_noise(
        mut slf: PyRefMut<'_, Self>,
        builder: Py<PyNoiseBuilder>,
    ) -> PyRefMut<'_, Self> {
        slf.shadow_noise = Some(builder);
        slf
    }

    /// Start from `amplitudes` instead of |0...0>.
    ///
    /// Takes any sequence of complex numbers, including a `complex128` NumPy
    /// array, indexed with qubit 0 in the least significant bit. The length must
    /// be `2 ** num_qubits` and the vector must be normalized. A start state
    /// runs on the statevector (dense, GPU, or distributed) or density-matrix
    /// backend only. `.shots()` and `.sample_counts()` reject one with a noise
    /// model attached.
    fn initial_state(
        mut slf: PyRefMut<'_, Self>,
        amplitudes: Vec<Complex64>,
    ) -> PyRefMut<'_, Self> {
        slf.initial_state = Some(amplitudes);
        slf.initial_density_matrix = None;
        slf
    }

    /// Start from the mixture `rho` instead of |0...0>.
    ///
    /// Takes a square `complex128` NumPy array, or a sequence of equal-length
    /// rows, in the layout `reduced_density_matrix()` over the whole register
    /// returns: row-major `2 ** n` by `2 ** n` with qubit 0 in the least
    /// significant bit of both indices. The matrix must be Hermitian to 1e-12
    /// per entry and have unit trace to 1e-9; positive semidefiniteness is not
    /// checked. Only `BackendKind.density_matrix()` and its GPU sibling accept
    /// one; every other backend, `auto()` included, raises `PrismError`
    /// naming itself. Replaces an earlier `.initial_state()`, and vice versa.
    fn initial_density_matrix<'py>(
        mut slf: PyRefMut<'py, Self>,
        rho: &Bound<'py, PyAny>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let (rows, cols, flat) = match rho.extract::<PyReadonlyArray2<'py, Complex64>>() {
            Ok(array) => {
                let view = array.as_array();
                let (rows, cols) = view.dim();
                (rows, cols, view.iter().copied().collect::<Vec<_>>())
            }
            Err(_) => {
                let rows: Vec<Vec<Complex64>> = rho.extract().map_err(|_| {
                    invalid(
                        "initial_density_matrix() takes a complex128 matrix or a sequence of \
                         complex rows",
                    )
                })?;
                let cols = rows.first().map_or(0, Vec::len);
                if rows.iter().any(|row| row.len() != cols) {
                    return Err(invalid("initial_density_matrix() takes rows of one length"));
                }
                (rows.len(), cols, rows.concat())
            }
        };
        if rows != cols {
            return Err(invalid(format!(
                "initial_density_matrix() takes a square matrix, got shape ({rows}, {cols})"
            )));
        }
        slf.initial_density_matrix = Some(flat);
        slf.initial_state = None;
        Ok(slf)
    }

    /// Inspect a terminal without consuming the request or executing its circuit.
    /// A Pauli string wider than the circuit is reported in `would_fail`, as the
    /// terminal raises it.
    fn plan(
        &self,
        py: Python<'_>,
        query: &crate::plan::PyQuery,
    ) -> PyPrismResult<crate::plan::PyPlan> {
        let owned_noise = self.owned_noise(py);
        let too_wide = check_text_width(query.text_width(), self.circuit.num_qubits).err();
        let empty = PauliObservable::new();
        let planned = match too_wide {
            Some(_) => query.as_query_without_terms(&empty),
            None => query.as_query(),
        };
        let mut plan = py.detach(|| self.core(owned_noise.as_ref()).plan(planned))?;
        if let Some(error) = too_wide {
            plan.would_fail = Some(error.0);
        }
        Ok(crate::plan::PyPlan(plan))
    }

    /// Run once and return classical bits plus the probability distribution.
    fn run(&self, py: Python<'_>) -> PyPrismResult<PyRunOutcome> {
        let owned_noise = self.owned_noise(py);
        let outcome: RunOutcome = py.detach(|| self.core(owned_noise.as_ref()).run())?;
        Ok(PyRunOutcome::from_outcome_with_limits(
            py,
            outcome,
            self.limits,
        ))
    }

    /// Sample `num_shots` measurement records.
    fn shots(&self, py: Python<'_>, num_shots: usize) -> PyPrismResult<PyShotsResult> {
        let owned_noise = self.owned_noise(py);
        let result: ShotsResult = py.detach(|| self.core(owned_noise.as_ref()).shots(num_shots))?;
        Ok(PyShotsResult { inner: result })
    }

    /// Sample `num_shots` shots and return a frequency histogram.
    fn sample_counts(&self, py: Python<'_>, num_shots: usize) -> PyPrismResult<PyCountsResult> {
        let owned_noise = self.owned_noise(py);
        let result: CountsResult =
            py.detach(|| self.core(owned_noise.as_ref()).sample_counts(num_shots))?;
        Ok(PyCountsResult {
            counts: result.counts,
            num_classical_bits: result.num_classical_bits,
            metadata: PyRunMetadata::new(result.metadata),
        })
    }

    /// Per-qubit marginal probabilities `(p0, p1)` with the route that produced
    /// them. The result indexes and iterates as the list of pairs.
    fn marginals(&self, py: Python<'_>) -> PyPrismResult<PyMarginalsResult> {
        let owned_noise = self.owned_noise(py);
        let result: MarginalsResult = py.detach(|| self.core(owned_noise.as_ref()).marginals())?;
        Ok(PyMarginalsResult {
            marginals: result.marginals,
            metadata: PyRunMetadata::new(result.metadata),
        })
    }

    /// Exact statevector amplitudes as a `complex128` array.
    ///
    /// Indexed with qubit 0 in the least significant bit, so `x q[0]` puts the
    /// amplitude at index 1. Honours `.backend(...)`; a backend holding no pure
    /// state declines rather than answering from a statevector the caller did
    /// not ask for. An attached noise model declines for the same reason.
    fn state_vector<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray1<Complex64>>> {
        let owned_noise = self.owned_noise(py);
        let amps: Vec<Complex64> = py.detach(|| self.core(owned_noise.as_ref()).state_vector())?;
        Ok(complex_array(py, amps))
    }

    /// Compute `⟨H⟩` and its exact gradient with respect to the trainable
    /// parameters via the adjoint method.
    ///
    /// `hamiltonian` is a `PauliObservable` or a list of `(coefficient, pauli)`
    /// terms, each `pauli` a string such as `"ZZI"` or `(qubit, axis)` factors.
    /// `parameters` is a `Parameters` set over the circuit, such as the one
    /// `CircuitBuilder.build_parametric()` returns. Runs on the statevector
    /// backend; the circuit must be unitary.
    #[pyo3(signature = (hamiltonian, parameters))]
    fn expectation_gradient<'py>(
        &self,
        py: Python<'py>,
        hamiltonian: Hamiltonian<'py>,
        parameters: &PyParameters,
    ) -> PyPrismResult<PyExpectationGradient> {
        if self.noise.is_some() {
            return Err(invalid("expectation_gradient() does not support noise"));
        }
        hamiltonian.check_width(self.circuit.num_qubits)?;
        let observable = hamiltonian.observable()?;
        let params = &parameters.0;
        let result = py.detach(|| self.core(None).expectation_gradient(&observable, params))?;
        Ok(PyExpectationGradient::from(result))
    }

    /// Compute `<O_k>` for each observable and the vector-Jacobian product
    /// `sum_k cotangents[k] * d<O_k>/dtheta` in one forward pass and one backward sweep.
    #[pyo3(signature = (observables, cotangents, parameters))]
    fn expectation_vjp<'py>(
        &self,
        py: Python<'py>,
        observables: Vec<Hamiltonian<'py>>,
        cotangents: Vec<f64>,
        parameters: &PyParameters,
    ) -> PyPrismResult<PyExpectationVjp> {
        if self.noise.is_some() {
            return Err(invalid("expectation_vjp() does not support noise"));
        }
        let parsed = parse_hamiltonians(observables, self.circuit.num_qubits)?;
        let params = &parameters.0;
        let result = py.detach(|| {
            self.core(None)
                .expectation_vjp(&parsed, &cotangents, params)
        })?;
        Ok(PyExpectationVjp::from(result))
    }

    /// Compute `<O_k>` and the full Jacobian `d<O_k>/dtheta` across `observables`
    /// from one shared forward pass.
    #[pyo3(signature = (observables, parameters))]
    fn expectation_jacobian<'py>(
        &self,
        py: Python<'py>,
        observables: Vec<Hamiltonian<'py>>,
        parameters: &PyParameters,
    ) -> PyPrismResult<PyExpectationJacobian> {
        if self.noise.is_some() {
            return Err(invalid("expectation_jacobian() does not support noise"));
        }
        let parsed = parse_hamiltonians(observables, self.circuit.num_qubits)?;
        let params = &parameters.0;
        let num_params = params.num_slots();
        let result = py.detach(|| self.core(None).expectation_jacobian(&parsed, params))?;
        Ok(PyExpectationJacobian::from_result(result, num_params))
    }

    /// Same gradient by the parameter-shift rule: two extra circuit runs per
    /// parameter instead of one backward sweep, and the only route for a
    /// backend with no adjoint pass. Takes the `expectation_gradient()`
    /// argument shape and returns the same result type.
    ///
    /// Honours `.initial_state()`. With a noise model attached every evaluation
    /// reads the exact mixture, so the backend must be
    /// `BackendKind.density_matrix()`, its GPU sibling, or `pauli_path()`.
    #[pyo3(signature = (hamiltonian, parameters))]
    fn expectation_gradient_shift<'py>(
        &self,
        py: Python<'py>,
        hamiltonian: Hamiltonian<'py>,
        parameters: &PyParameters,
    ) -> PyPrismResult<PyExpectationGradient> {
        hamiltonian.check_width(self.circuit.num_qubits)?;
        let observable = hamiltonian.observable()?;
        let params = &parameters.0;
        let owned_noise = self.owned_noise(py);
        let result = py.detach(|| {
            self.core(owned_noise.as_ref())
                .expectation_gradient_shift(&observable, params)
        })?;
        Ok(PyExpectationGradient::from(result))
    }

    /// Expectation values on the circuit's output state, honoring the selected
    /// backend.
    ///
    /// `observables` is a list of Pauli strings, each text such as `"ZZI"`
    /// (character `i` on qubit `i`) or `(qubit, axis)` factors with identities
    /// omitted, and returns an `ExpectationResult` with one value per string.
    /// A `PauliObservable` returns an `ObservableExpectation` instead: the
    /// weighted mean, with the grouped-measurement variance on the statevector
    /// family. Both carry the provenance of the run. Weighted terms go in a
    /// `PauliObservable`; a bare `(coefficient, pauli)` list raises `TypeError`.
    /// The circuit must be unitary, except that `BackendKind.density_matrix()`
    /// and its GPU sibling evolve a reset as a channel. With a noise model
    /// attached the value is the exact `Tr(rho P)`, which requires
    /// `BackendKind.density_matrix()`.
    #[pyo3(signature = (observables))]
    fn expectation<'py>(
        &self,
        py: Python<'py>,
        observables: Observables<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        observables.check_width(self.circuit.num_qubits)?;
        let owned_noise = self.owned_noise(py);
        match observables {
            Observables::Weighted(held) => {
                let observable = held.borrow().0.clone();
                let result = py
                    .detach(|| {
                        self.core(owned_noise.as_ref())
                            .observable_expectation(&observable)
                    })
                    .map_err(PyPrismError::from)?;
                Ok(Bound::new(py, PyObservableExpectation::from_result(result))?.into_any())
            }
            Observables::Strings(strings) => {
                let observables = parse_observables(strings)?;
                let result = py
                    .detach(|| {
                        self.core(owned_noise.as_ref())
                            .expectation_values_reported(&observables)
                    })
                    .map_err(PyPrismError::from)?;
                let result = PyExpectationResult {
                    values: result.values,
                    std_errors: result.std_errors,
                    metadata: PyRunMetadata::new(result.metadata),
                };
                Ok(Bound::new(py, result)?.into_any())
            }
        }
    }

    /// Estimate noisy Pauli expectation values by averaging across `trajectories`
    /// pure-state noise trajectories. Returns sample means and standard errors.
    #[pyo3(signature = (observables, trajectories))]
    fn expectation_sampled(
        &self,
        py: Python<'_>,
        observables: Vec<PauliString>,
        trajectories: usize,
    ) -> PyPrismResult<PyExpectationResult> {
        let max_width = observables
            .iter()
            .map(PauliString::text_width)
            .max()
            .unwrap_or(0);
        check_text_width(max_width, self.circuit.num_qubits)?;
        let parsed = parse_observables(observables)?;
        let owned_noise = self.owned_noise(py);
        let result = py.detach(|| {
            self.core(owned_noise.as_ref())
                .expectation_values_sampled(&parsed, trajectories)
        })?;
        Ok(PyExpectationResult {
            values: result.values,
            std_errors: result.std_errors,
            metadata: PyRunMetadata::new(result.metadata),
        })
    }

    /// Joint probability distribution over `qubits`, `2 ** len(qubits)` entries
    /// with `qubits[0]` in the lowest bit.
    ///
    /// Generalizes `marginals()`, which reports each qubit on its own and so
    /// cannot show correlation: a Bell pair reads `(0.5, 0.5)` twice there and
    /// `[0.5, 0, 0, 0.5]` here. Honours `.backend(...)` and an attached noise
    /// model, whose answer is the marginal of the exact mixture.
    #[pyo3(signature = (qubits))]
    fn probabilities_of<'py>(
        &self,
        py: Python<'py>,
        qubits: Vec<usize>,
    ) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let owned_noise = self.owned_noise(py);
        let values = py.detach(|| self.core(owned_noise.as_ref()).probabilities_of(&qubits))?;
        Ok(f64_array(py, values))
    }

    /// Reduced density matrix of `qubits`, with the route that produced it.
    ///
    /// `result.matrix[t][u]` is `<t|rho|u>` with bit `i` of `t` the state of
    /// `qubits[i]`, so `qubits[0]` is the lowest bit as it is in a basis index.
    /// The circuit must be unitary: the answer is read off one state, and a
    /// measurement or reset leaves one seeded branch of several. With a noise
    /// model attached the answer is the marginal of the exact mixture.
    #[pyo3(signature = (qubits))]
    fn reduced_density_matrix(
        &self,
        py: Python<'_>,
        qubits: Vec<usize>,
    ) -> PyPrismResult<PyReducedDensityMatrix> {
        let owned_noise = self.owned_noise(py);
        let reduced: ReducedDensityMatrix = py.detach(|| {
            self.core(owned_noise.as_ref())
                .reduced_density_matrix(&qubits)
        })?;
        Ok(PyReducedDensityMatrix {
            purity: reduced.purity(),
            qubits: reduced.qubits,
            data: reduced.data,
            metadata: PyRunMetadata::new(reduced.metadata),
        })
    }

    /// Von Neumann entropy of `subsystem` in nats, with the Schmidt spectrum
    /// behind it.
    ///
    /// A Bell pair cut in half reads `ln 2`. The cut must leave both sides
    /// non-empty, so the whole register is rejected. `schmidt_values` is `None`
    /// where the backend holds the entropy without the spectrum, as a
    /// stabilizer cut past the export cap does.
    #[pyo3(signature = (subsystem))]
    fn entanglement_entropy(
        &self,
        py: Python<'_>,
        subsystem: Vec<usize>,
    ) -> PyPrismResult<PyEntropyResult> {
        let owned_noise = self.owned_noise(py);
        let result = py.detach(|| {
            self.core(owned_noise.as_ref())
                .entanglement_entropy(&subsystem)
        })?;
        Ok(PyEntropyResult {
            subsystem: result.subsystem,
            entropy: result.entropy,
            schmidt_values: result.schmidt_values,
            metadata: PyRunMetadata::new(result.metadata),
        })
    }

    /// `Var(H) = <H^2> - <H>^2` for a weighted Pauli observable.
    ///
    /// This is the spread of the operator itself, not
    /// `ObservableExpectation.variance`, which sums per-group variances and so
    /// drops the covariance between measurement groups. `hamiltonian` is a
    /// `PauliObservable` or a list of `(coefficient, pauli)` terms, each `pauli` a
    /// string such as `"ZZI"` or `(qubit, axis)` factors.
    #[pyo3(signature = (hamiltonian))]
    fn observable_variance(
        &self,
        py: Python<'_>,
        hamiltonian: Hamiltonian<'_>,
    ) -> PyPrismResult<PyObservableVariance> {
        hamiltonian.check_width(self.circuit.num_qubits)?;
        let observable = hamiltonian.observable()?;
        let owned_noise = self.owned_noise(py);
        let result = py.detach(|| {
            self.core(owned_noise.as_ref())
                .observable_variance(&observable)
        })?;
        Ok(PyObservableVariance {
            variance: result.variance,
            mean: result.mean,
            metadata: PyRunMetadata::new(result.metadata),
        })
    }

    /// `|<a|b>|^2` between this circuit's output state and `other`'s.
    ///
    /// Both circuits must declare the same width and both must be unitary.
    /// Each side keeps its own backend, seed and start state, so the result
    /// carries one provenance per side. Two states in the same representation
    /// contract natively at any width; a mismatched pair is served by a dense
    /// export of both, so it reaches only as far as the export cap. A noise
    /// model on either side is rejected, since the fidelity of two mixtures is
    /// not an inner product.
    #[pyo3(signature = (other))]
    fn overlap(&self, py: Python<'_>, other: &PySimulation) -> PyPrismResult<PyOverlapResult> {
        let left_noise = self.owned_noise(py);
        let right_noise = other.owned_noise(py);
        let result = py.detach(|| {
            self.core(left_noise.as_ref())
                .overlap(other.core(right_noise.as_ref()))
        })?;
        Ok(PyOverlapResult {
            fidelity: result.fidelity,
            left: PyRunMetadata::new(result.left),
            right: PyRunMetadata::new(result.right),
        })
    }

    /// Acquire `num_snapshots` randomized classical shadow snapshots using `ensemble`.
    fn classical_shadows(
        &self,
        py: Python<'_>,
        ensemble: PyShadowEnsemble,
        num_snapshots: usize,
    ) -> PyPrismResult<PyClassicalShadow> {
        let owned_noise = self.owned_noise(py);
        let owned_shadow_noise = self.owned_shadow_noise(py);
        let shadow = py.detach(|| {
            let mut sim = self.core(owned_noise.as_ref());
            if let Some(builder) = owned_shadow_noise.as_ref() {
                sim = sim.shadow_noise(builder);
            }
            sim.classical_shadows(ensemble.0, num_snapshots)
        })?;
        Ok(PyClassicalShadow(shadow))
    }
}

pub(crate) fn parse_observables(
    observables: Vec<PauliString>,
) -> PyPrismResult<Vec<Vec<PauliTerm>>> {
    observables.iter().map(PauliString::terms).collect()
}

fn parse_terms(hamiltonian: &[(f64, PauliString)]) -> PyPrismResult<Vec<(f64, Vec<PauliTerm>)>> {
    hamiltonian
        .iter()
        .map(|(coefficient, string)| Ok((*coefficient, string.terms()?)))
        .collect()
}

fn build_observable(hamiltonian: &[(f64, PauliString)]) -> PyPrismResult<PauliObservable> {
    Ok(PauliObservable::from_terms(parse_terms(hamiltonian)?)?)
}

/// One Pauli string argument: text such as `"ZIX"`, whose character `i` acts on
/// qubit `i`, or a list of `(qubit, axis)` factors with identities omitted.
pub(crate) enum PauliString {
    Text(String),
    Factors(Vec<(usize, String)>),
}

impl<'py> FromPyObject<'_, 'py> for PauliString {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyString>() {
            Ok(text) => Ok(Self::Text(text.to_str()?.to_owned())),
            Err(_) => obj.extract().map(Self::Factors),
        }
    }
}

impl PauliString {
    pub(crate) fn terms(&self) -> PyPrismResult<Vec<PauliTerm>> {
        match self {
            Self::Factors(factors) => parse_pauli_string(factors),
            Self::Text(text) => parse_pauli_text(text),
        }
    }

    /// Characters of a text string, `0` for factors. Trailing identities parse to
    /// no factor, so the qubit range check alone would let `"ZIII"` pass on two
    /// qubits; [`check_text_width`] compares this against the register instead.
    pub(crate) fn text_width(&self) -> usize {
        match self {
            Self::Text(text) => text.chars().count(),
            Self::Factors(_) => 0,
        }
    }
}

pub(crate) fn check_text_width(text_width: usize, num_qubits: usize) -> PyPrismResult<()> {
    if text_width > num_qubits {
        return Err(invalid(format!(
            "a Pauli string has {text_width} characters but the circuit has {num_qubits} \
             qubits; give at most one character per qubit"
        )));
    }
    Ok(())
}

pub(crate) fn widest_string(strings: &[PauliString]) -> usize {
    strings
        .iter()
        .map(PauliString::text_width)
        .max()
        .unwrap_or(0)
}

fn widest_term(terms: &[(f64, PauliString)]) -> usize {
    terms
        .iter()
        .map(|(_, string)| string.text_width())
        .max()
        .unwrap_or(0)
}

fn parse_pauli_text(text: &str) -> PyPrismResult<Vec<PauliTerm>> {
    let mut terms = Vec::new();
    for (qubit, letter) in text.chars().enumerate() {
        let axis = match letter.to_ascii_uppercase() {
            'I' => continue,
            'X' => PauliAxis::X,
            'Y' => PauliAxis::Y,
            'Z' => PauliAxis::Z,
            other => {
                return Err(invalid(format!(
                    "Pauli string {text:?} has {other:?} at position {qubit}; each \
                     character must be one of I, X, Y, Z"
                )));
            }
        };
        terms.push(PauliTerm::new(qubit, axis));
    }
    Ok(terms)
}

pub(crate) fn parse_pauli_string(factors: &[(usize, String)]) -> PyPrismResult<Vec<PauliTerm>> {
    factors
        .iter()
        .map(|(qubit, axis)| Ok(PauliTerm::new(*qubit, parse_axis(axis)?)))
        .collect()
}

/// The `expectation()` argument: a held weighted observable, or a list of
/// unweighted Pauli strings.
pub(crate) enum Observables<'py> {
    Weighted(Bound<'py, PyPauliObservable>),
    Strings(Vec<PauliString>),
}

impl<'py> FromPyObject<'_, 'py> for Observables<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(held) = obj.cast::<PyPauliObservable>() {
            return Ok(Self::Weighted(held.to_owned()));
        }
        obj.extract().map(Self::Strings).map_err(|_| {
            PyTypeError::new_err(
                "expectation() takes PauliObservable([(coefficient, pauli), ...]) for a \
                 weighted sum, or a list of Pauli strings, each text such as \"ZZI\" or a \
                 list of (qubit, axis) factors: [\"ZI\", [(0, \"Z\"), (1, \"Z\")]]. One \
                 factor-list string is [[(0, \"Z\")]], not [(0, \"Z\")]",
            )
        })
    }
}

impl Observables<'_> {
    pub(crate) fn check_width(&self, num_qubits: usize) -> PyPrismResult<()> {
        match self {
            Self::Weighted(held) => held.borrow().check_width(num_qubits),
            Self::Strings(strings) => check_text_width(widest_string(strings), num_qubits),
        }
    }
}

/// A Hamiltonian argument: a held `PauliObservable`, or a term list parsed on
/// every call.
pub(crate) enum Hamiltonian<'py> {
    Held(Bound<'py, PyPauliObservable>),
    Terms(Vec<(f64, PauliString)>),
}

impl<'py> FromPyObject<'_, 'py> for Hamiltonian<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyPauliObservable>() {
            Ok(held) => Ok(Self::Held(held.to_owned())),
            Err(_) => obj.extract().map(Self::Terms),
        }
    }
}

impl Hamiltonian<'_> {
    pub(crate) fn check_width(&self, num_qubits: usize) -> PyPrismResult<()> {
        check_text_width(self.text_width(), num_qubits)
    }

    /// Characters in the longest Pauli text, the width [`check_text_width`] takes.
    pub(crate) fn text_width(&self) -> usize {
        match self {
            Self::Held(held) => held.borrow().1,
            Self::Terms(terms) => widest_term(terms),
        }
    }

    pub(crate) fn observable(&self) -> PyPrismResult<Cow<'_, PauliObservable>> {
        match self {
            Self::Held(held) => Ok(Cow::Owned(held.borrow().0.clone())),
            Self::Terms(terms) => Ok(Cow::Owned(build_observable(terms)?)),
        }
    }
}

pub(crate) fn parse_hamiltonians(
    observables: Vec<Hamiltonian<'_>>,
    num_qubits: usize,
) -> PyPrismResult<Vec<PauliObservable>> {
    let mut out = Vec::with_capacity(observables.len());
    for h in observables {
        h.check_width(num_qubits)?;
        out.push(h.observable()?.into_owned());
    }
    Ok(out)
}

/// Weighted Pauli sum parsed once, for reuse across expectation calls.
///
/// Takes the `(coefficient, pauli)` terms a Hamiltonian argument takes, each
/// `pauli` a string such as `"XZ"` (character `i` on qubit `i`) or `(qubit, axis)`
/// factors, and every such argument accepts one in its place. The
/// qubit-wise-commuting grouping is computed on first use and kept.
#[pyclass(name = "PauliObservable", module = "prism_q")]
pub struct PyPauliObservable(pub(crate) PauliObservable, pub(crate) usize);

impl PyPauliObservable {
    pub(crate) fn inner(&self) -> &PauliObservable {
        &self.0
    }

    /// Reject a register narrower than the longest Pauli text the observable was
    /// built from.
    pub(crate) fn check_width(&self, num_qubits: usize) -> PyPrismResult<()> {
        check_text_width(self.1, num_qubits)
    }
}

#[pymethods]
impl PyPauliObservable {
    #[new]
    #[pyo3(signature = (terms = vec![]))]
    fn new(terms: Vec<(f64, PauliString)>) -> PyPrismResult<Self> {
        Ok(Self(build_observable(&terms)?, widest_term(&terms)))
    }

    /// Add `coefficient` times `pauli`, merging into an existing term with the
    /// same string. Returns `self` for chaining.
    fn add_term<'py>(
        mut slf: PyRefMut<'py, Self>,
        coefficient: f64,
        pauli: PauliString,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let width = pauli.text_width();
        let factors = pauli.terms()?;
        slf.0.add_term(coefficient, factors)?;
        slf.1 = slf.1.max(width);
        Ok(slf)
    }

    /// Canonical terms: factors sorted by qubit, identical strings merged,
    /// ordered by Pauli string.
    fn terms(&self) -> Vec<(f64, Vec<(usize, char)>)> {
        self.0
            .terms()
            .iter()
            .map(|(coefficient, factors)| {
                (
                    *coefficient,
                    factors.iter().map(|t| (t.qubit, t.axis.letter())).collect(),
                )
            })
            .collect()
    }

    #[getter]
    fn num_terms(&self) -> usize {
        self.0.num_terms()
    }

    /// Qubit-wise-commuting groups; identity terms belong to none.
    #[getter]
    fn num_groups(&self) -> usize {
        self.0.num_groups()
    }

    fn __len__(&self) -> usize {
        self.0.num_terms()
    }

    fn __add__(&self, other: &PyPauliObservable) -> PyPauliObservable {
        PyPauliObservable(self.0.clone() + other.0.clone(), self.1.max(other.1))
    }

    fn __sub__(&self, other: &PyPauliObservable) -> PyPauliObservable {
        PyPauliObservable(self.0.clone() - other.0.clone(), self.1.max(other.1))
    }

    fn __neg__(&self) -> PyPauliObservable {
        PyPauliObservable(-self.0.clone(), self.1)
    }

    fn __mul__(&self, scalar: f64) -> PyPrismResult<PyPauliObservable> {
        if !scalar.is_finite() {
            return Err(invalid(format!(
                "observable scale factor {scalar} is not finite"
            )));
        }
        Ok(PyPauliObservable(self.0.clone() * scalar, self.1))
    }

    fn __rmul__(&self, scalar: f64) -> PyPrismResult<PyPauliObservable> {
        self.__mul__(scalar)
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let (observable, text_width) = codec::decode_observable(data)?;
        Ok(Self(observable, text_width))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let held = slf.borrow();
        reduce(slf.as_any(), codec::encode_observable(&held.0, held.1))
    }

    fn __repr__(&self) -> String {
        format!("PauliObservable(num_terms={})", self.0.num_terms())
    }
}

pub(crate) fn parse_axis(axis: &str) -> PyPrismResult<PauliAxis> {
    match axis.to_ascii_uppercase().as_str() {
        "X" => Ok(PauliAxis::X),
        "Y" => Ok(PauliAxis::Y),
        "Z" => Ok(PauliAxis::Z),
        other => Err(invalid(format!(
            "Pauli axis must be one of \"X\", \"Y\", \"Z\"; got {other:?}"
        ))),
    }
}

impl PySimulation {
    /// Rebuild the core request from the stored options, with `noise` the copy
    /// `owned_noise` took.
    fn core<'a>(&'a self, noise: Option<&'a NoiseModel>) -> Simulate<'a, Seeded> {
        let mut sim = core_simulate(&self.circuit);
        if self.require_exact {
            sim = sim.require_exact();
        }
        if let Some(kind) = &self.kind {
            sim = sim.backend(kind.clone());
        }
        if let Some(model) = noise {
            sim = sim.noise(model);
        }
        if let Some(amplitudes) = self.initial_state.as_deref() {
            sim = sim.initial_state(amplitudes);
        }
        if let Some(rho) = self.initial_density_matrix.as_deref() {
            sim = sim.initial_density_matrix(rho);
        }
        if let Some(limits) = self.limits {
            sim = sim.limits(limits);
        }
        sim.seed(self.seed.unwrap_or(DEFAULT_SEED))
    }

    /// Borrow the attached noise model and produce an owned copy, so the GIL can
    /// be released during the run without holding a `PyRef`.
    fn owned_noise(&self, py: Python<'_>) -> Option<NoiseModel> {
        self.noise.as_ref().map(|pn| pn.borrow(py).clone_model())
    }

    fn owned_shadow_noise(&self, py: Python<'_>) -> Option<prism_q::NoiseBuilder> {
        self.shadow_noise.as_ref().map(|pb| pb.borrow(py).0.clone())
    }
}

/// Start a `Simulation` builder for `circuit`.
#[pyfunction]
#[pyo3(name = "simulate")]
pub fn simulate(circuit: &PyCircuit) -> PySimulation {
    PySimulation {
        circuit: circuit.inner().clone(),
        seed: None,
        kind: None,
        noise: None,
        shadow_noise: None,
        initial_state: None,
        initial_density_matrix: None,
        require_exact: false,
        limits: None,
    }
}

/// Run a list of circuits, holding one backend across those that can share it.
///
/// Up to 16 qubits (8 on the density matrix) the circuits split across cores, one
/// circuit per core, which a loop cannot reach; above that this saves only the
/// crossing into Rust.
///
/// Results are identical to running each circuit on its own with the same seed.
/// A failing batch raises the first failure in list order.
#[pyfunction]
#[pyo3(signature = (circuits, backend = None, seed = DEFAULT_SEED))]
pub fn run_batch(
    py: Python<'_>,
    circuits: Vec<PyRef<'_, PyCircuit>>,
    backend: Option<PyBackendKind>,
    seed: u64,
) -> PyPrismResult<Vec<PyRunOutcome>> {
    let kind = backend.map(|b| b.0).unwrap_or(BackendKind::Auto);
    let owned: Vec<Circuit> = circuits.iter().map(|c| c.0.clone()).collect();
    let outcomes = py.detach(|| prism_q::sim::run_batch(&owned, kind, seed))?;
    Ok(outcomes
        .into_iter()
        .map(|o| PyRunOutcome::from_outcome(py, o))
        .collect())
}

/// Parse an OpenQASM string and run with automatic backend selection.
#[pyfunction]
#[pyo3(signature = (source, seed = DEFAULT_SEED))]
pub fn run_qasm(py: Python<'_>, source: &str, seed: u64) -> PyPrismResult<PyRunOutcome> {
    let outcome = py.detach(|| prism_q::run_qasm(source, seed))?;
    Ok(PyRunOutcome::from_outcome(py, outcome))
}

/// Lookup table expanding one little-endian byte to eight ASCII `'0'`/`'1'` bytes,
/// bit 0 at index 0.
const BYTE_ASCII: [[u8; 8]; 256] = {
    let mut table = [[b'0'; 8]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            if (byte >> bit) & 1 != 0 {
                table[byte][bit] = b'1';
            }
            bit += 1;
        }
        byte += 1;
    }
    table
};

pub(crate) fn counts_to_dict<'py>(
    py: Python<'py>,
    counts: &HashMap<Vec<u64>, u64>,
    num_bits: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let mut chars = vec![b'0'; num_bits];
    let small: [Bound<'py, PyAny>; 17] = std::array::from_fn(|v| {
        (v as u64)
            .into_pyobject(py)
            .expect("small u64 converts to PyInt")
            .into_any()
    });
    for (key, &count) in counts {
        let mut written = 0usize;
        for (index, word_chars) in chars.chunks_mut(64).enumerate() {
            let word = key.get(index).copied().unwrap_or(0);
            let bytes = word.to_le_bytes();
            let full_bytes = word_chars.len() / 8;
            for b in 0..full_bytes {
                word_chars[b * 8..(b + 1) * 8].copy_from_slice(&BYTE_ASCII[bytes[b] as usize]);
            }
            let rem_start = full_bytes * 8;
            if rem_start < word_chars.len() {
                let tail = &BYTE_ASCII[bytes[full_bytes] as usize];
                let rem = word_chars.len() - rem_start;
                word_chars[rem_start..].copy_from_slice(&tail[..rem]);
            }
            written += word_chars.len();
        }
        debug_assert_eq!(written, num_bits);
        // SAFETY: every byte in `chars` comes from `BYTE_ASCII` (only `b'0'` and `b'1'`),
        // which is valid ASCII and therefore valid UTF-8. Skipping the UTF-8 scan avoids
        // scanning `distinct * num_bits` bytes on wide stabilizer histograms.
        let text = unsafe { std::str::from_utf8_unchecked(&chars) };
        let key_py = PyString::new(py, text);
        if (count as usize) < small.len() {
            dict.set_item(key_py, &small[count as usize])?;
        } else {
            dict.set_item(key_py, count)?;
        }
    }
    Ok(dict)
}

/// How a result was produced: which engine ran, whether the answer is exact,
/// and where the state lived.
#[pyclass(name = "RunMetadata", module = "prism_q")]
#[derive(Clone)]
pub struct PyRunMetadata {
    inner: RunMetadata,
}

impl PyRunMetadata {
    pub(crate) fn new(inner: RunMetadata) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyRunMetadata {
    #[getter]
    fn reason(&self) -> String {
        crate::plan::rule_name(self.inner.reason)
    }

    /// Engine name after automatic dispatch, for example `"Mps"`.
    #[getter]
    fn backend(&self) -> String {
        format!("{:?}", self.inner.backend)
    }

    /// Which sampler ran when `backend` is a label several share, for example
    /// `"FrameSampler"` under `"CompiledStabilizer"`. `None` when the backend
    /// is the whole answer.
    #[getter]
    fn engine(&self) -> Option<String> {
        self.inner.engine.map(|engine| format!("{engine:?}"))
    }

    /// False when the engine that ran can discard state weight or estimate by
    /// sampling. An MPS run that discarded nothing past rounding reports True;
    /// `fidelity_lower_bound` reports what an approximate run discarded.
    #[getter]
    fn is_exact(&self) -> bool {
        self.inner.is_exact()
    }

    /// Lower bound on the fidelity of the produced state. `None` when the
    /// result is exact or the engine reports no bound; 1.0 when an approximate
    /// engine discarded nothing.
    #[getter]
    fn fidelity_lower_bound(&self) -> Option<f64> {
        self.inner.fidelity_lower_bound()
    }

    /// `"host"` or `"device"`, or `"unknown"` for a placement newer than
    /// this binding.
    #[getter]
    fn placement(&self) -> &'static str {
        match self.inner.placement {
            Placement::Host => "host",
            Placement::Device => "device",
            _ => "unknown",
        }
    }

    /// Shots drawn, `None` for an analytic result.
    #[getter]
    fn shots(&self) -> Option<usize> {
        self.inner.shots
    }

    /// Peak bond dimension against the cap, `None` unless the MPS ran.
    #[getter]
    fn bond(&self) -> Option<PyBondReport> {
        self.inner.bond.map(|inner| PyBondReport { inner })
    }

    /// Engine name per independent block, ordered by each block's lowest
    /// qubit, when `backend` is `"Decomposed"`; empty otherwise.
    #[getter]
    fn blocks(&self) -> Vec<String> {
        self.inner
            .blocks
            .iter()
            .map(|backend| format!("{backend:?}"))
            .collect()
    }

    fn __repr__(&self) -> String {
        let exact = match self.inner.exactness {
            Exactness::Exact => "exact".to_string(),
            Exactness::Approximate {
                fidelity_lower_bound: Some(bound),
            } => format!("approximate(fidelity>={bound:.6})"),
            Exactness::Approximate { .. } => "approximate".to_string(),
            _ => "unknown".to_string(),
        };
        let engine = self
            .engine()
            .map(|engine| format!(", engine={engine}"))
            .unwrap_or_default();
        format!(
            "RunMetadata(backend={}{engine}, {exact}, placement={})",
            self.backend(),
            self.placement()
        )
    }
}

/// Peak bond dimension an MPS run kept, beside the cap it ran under.
#[pyclass(name = "BondReport", module = "prism_q")]
pub struct PyBondReport {
    inner: BondReport,
}

#[pymethods]
impl PyBondReport {
    /// Widest bond any cut kept over the run, never above `cap`.
    #[getter]
    fn peak(&self) -> usize {
        self.inner.peak
    }

    /// The configured maximum bond dimension.
    #[getter]
    fn cap(&self) -> usize {
        self.inner.cap
    }

    /// True when some cut reached the cap.
    #[getter]
    fn saturated(&self) -> bool {
        self.inner.saturated()
    }

    fn __repr__(&self) -> String {
        format!(
            "BondReport(peak={}, cap={}, saturated={})",
            self.inner.peak,
            self.inner.cap,
            if self.inner.saturated() {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// Operator variance of a weighted Pauli observable and the mean beside it.
#[pyclass(name = "ObservableVariance", module = "prism_q")]
pub struct PyObservableVariance {
    variance: f64,
    mean: f64,
    metadata: PyRunMetadata,
}

#[pymethods]
impl PyObservableVariance {
    /// `<H^2> - <H>^2` on the output state.
    #[getter]
    fn variance(&self) -> f64 {
        self.variance
    }

    /// `<H>` on the same state, evaluated on the way to the variance.
    #[getter]
    fn mean(&self) -> f64 {
        self.mean
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ObservableVariance(variance={:.6}, mean={:.6})",
            self.variance, self.mean
        )
    }
}

/// Reduced density matrix of a qubit subset and the route that produced it.
#[pyclass(name = "ReducedDensityMatrix", module = "prism_q")]
pub struct PyReducedDensityMatrix {
    qubits: Vec<usize>,
    data: Vec<Complex64>,
    purity: f64,
    metadata: PyRunMetadata,
}

impl PyReducedDensityMatrix {
    pub(crate) fn from_core(rdm: ReducedDensityMatrix) -> Self {
        let purity = rdm.purity();
        Self {
            qubits: rdm.qubits,
            data: rdm.data,
            purity,
            metadata: PyRunMetadata::new(rdm.metadata),
        }
    }
}

#[pymethods]
impl PyReducedDensityMatrix {
    /// The subsystem as it was requested, which fixes the index order of
    /// `matrix`.
    #[getter]
    fn qubits(&self) -> Vec<usize> {
        self.qubits.clone()
    }

    /// The matrix as a `complex128` array of side `2 ** len(qubits)`, row
    /// major, with `qubits[0]` the lowest bit of both indices.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<Complex64>>> {
        let side = 1usize << self.qubits.len();
        complex_matrix(py, side, side, self.data.clone())
    }

    /// `Tr(rho^2)`: 1 for a pure marginal, `2 ** -len(qubits)` for the
    /// maximally mixed one.
    #[getter]
    fn purity(&self) -> f64 {
        self.purity
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ReducedDensityMatrix(qubits={:?}, purity={:.6})",
            self.qubits, self.purity
        )
    }
}

/// Per-qubit marginals with the provenance of the run that produced them.
///
/// Indexes, iterates and measures its length as the `(p0, p1)` list it holds.
#[pyclass(name = "MarginalsResult", module = "prism_q", sequence)]
pub struct PyMarginalsResult {
    marginals: Vec<(f64, f64)>,
    metadata: PyRunMetadata,
}

#[pymethods]
impl PyMarginalsResult {
    /// `(P(0), P(1))` per qubit, indexed by qubit number.
    #[getter]
    fn marginals(&self) -> Vec<(f64, f64)> {
        self.marginals.clone()
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __len__(&self) -> usize {
        self.marginals.len()
    }

    fn __getitem__(&self, index: isize) -> PyResult<(f64, f64)> {
        let len = self.marginals.len() as isize;
        let resolved = if index < 0 { index + len } else { index };
        if !(0..len).contains(&resolved) {
            return Err(PyIndexError::new_err("marginal index out of range"));
        }
        Ok(self.marginals[resolved as usize])
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(py, &self.marginals)?.try_iter()
    }

    fn __repr__(&self) -> String {
        format!("MarginalsResult(num_qubits={})", self.marginals.len())
    }
}

/// Expectation values with the provenance of the run that produced them.
#[pyclass(name = "ExpectationResult", module = "prism_q")]
pub struct PyExpectationResult {
    values: Vec<f64>,
    std_errors: Option<Vec<f64>>,
    metadata: PyRunMetadata,
}

#[pymethods]
impl PyExpectationResult {
    /// One value per observable, in the order they were passed.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.values.clone())
    }

    /// One standard error per value as a `float64` array when a sampling route
    /// estimated them, `None` when the route evaluates exactly.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.std_errors
            .as_ref()
            .map(|errors| f64_array(py, errors.clone()))
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __len__(&self) -> usize {
        self.values.len()
    }

    /// A slice returns a `float64` array, as slicing `values` does.
    fn __getitem__<'py>(&self, py: Python<'py>, index: Index<'py>) -> PyResult<Bound<'py, PyAny>> {
        let index = match index {
            Index::Int(index) => index,
            Index::Slice(slice) => return self.values(py).as_any().get_item(slice),
        };
        let len = self.values.len() as isize;
        let resolved = if index < 0 { index + len } else { index };
        if !(0..len).contains(&resolved) {
            return Err(PyIndexError::new_err("expectation index out of range"));
        }
        Ok(self.values[resolved as usize].into_pyobject(py)?.into_any())
    }

    /// `values` for `np.asarray(result)`. Each call builds a fresh array, so
    /// `copy` changes nothing.
    #[pyo3(signature = (dtype = None, copy = None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = copy;
        let values = self.values(py).into_any();
        match dtype {
            Some(dtype) => values.call_method1("astype", (dtype,)),
            None => Ok(values),
        }
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let (values, std_errors, metadata) = codec::decode_expectation_result(data)?;
        Ok(Self {
            values,
            std_errors,
            metadata: PyRunMetadata::new(metadata),
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let this = slf.borrow();
        let data = codec::encode_expectation_result(
            &this.values,
            this.std_errors.as_deref(),
            &this.metadata.inner,
        )?;
        reduce(slf.as_any(), data)
    }

    fn __repr__(&self) -> String {
        format!("ExpectationResult(values={} terms)", self.values.len())
    }
}

impl PyExpectationResult {
    pub(crate) fn from_result(result: prism_q::ExpectationResult) -> Self {
        Self {
            values: result.values,
            std_errors: result.std_errors,
            metadata: PyRunMetadata::new(result.metadata),
        }
    }
}

/// A `__getitem__` argument on the sequence-like results.
#[derive(FromPyObject)]
enum Index<'py> {
    Int(isize),
    Slice(Bound<'py, PySlice>),
}

/// `⟨H⟩` and its gradient, one entry per parameter slot. Unpacks as
/// `value, gradient`.
#[pyclass(name = "ExpectationGradient", module = "prism_q", frozen)]
pub struct PyExpectationGradient {
    pub(crate) value: f64,
    pub(crate) gradient: Vec<f64>,
}

impl From<ExpectationGradient> for PyExpectationGradient {
    fn from(result: ExpectationGradient) -> Self {
        Self {
            value: result.value,
            gradient: result.gradient,
        }
    }
}

#[pymethods]
impl PyExpectationGradient {
    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    /// `d⟨H⟩/dθ` per parameter slot as a `float64` array.
    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.gradient.clone())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        (self.value, self.gradient(py))
            .into_pyobject(py)?
            .try_iter()
    }

    fn __len__(&self) -> usize {
        2
    }

    /// `0` (or `-2`) is `value` and `1` (or `-1`) is `gradient`, as on the pair;
    /// a slice returns a tuple of the selected items.
    fn __getitem__<'py>(&self, py: Python<'py>, index: Index<'py>) -> PyResult<Bound<'py, PyAny>> {
        match index {
            Index::Int(0 | -2) => Ok(self.value.into_pyobject(py)?.into_any()),
            Index::Int(1 | -1) => Ok(self.gradient(py).into_any()),
            Index::Int(_) => Err(PyIndexError::new_err(
                "ExpectationGradient index out of range; it holds (value, gradient)",
            )),
            Index::Slice(slice) => {
                let pair = PyTuple::new(
                    py,
                    [
                        self.value.into_pyobject(py)?.into_any(),
                        self.gradient(py).into_any(),
                    ],
                )?;
                pair.as_any().get_item(slice)
            }
        }
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let (value, gradient) = codec::decode_gradient(data)?;
        Ok(Self { value, gradient })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let this = slf.get();
        reduce(
            slf.as_any(),
            codec::encode_gradient(this.value, &this.gradient),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "ExpectationGradient(value={}, num_slots={})",
            self.value,
            self.gradient.len()
        )
    }
}

/// Expectation values `<O_k>` and the vector-Jacobian product `sum_k cotangents[k] * d<O_k>/dtheta`.
/// Unpacks as `values, gradient`.
#[pyclass(name = "ExpectationVjp", module = "prism_q", frozen)]
pub struct PyExpectationVjp {
    values: Vec<f64>,
    gradient: Vec<f64>,
}

impl From<ExpectationVjp> for PyExpectationVjp {
    fn from(result: ExpectationVjp) -> Self {
        Self {
            values: result.values,
            gradient: result.gradient,
        }
    }
}

#[pymethods]
impl PyExpectationVjp {
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.values.clone())
    }

    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.gradient.clone())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        (self.values(py), self.gradient(py))
            .into_pyobject(py)?
            .try_iter()
    }

    fn __len__(&self) -> usize {
        2
    }

    fn __getitem__<'py>(&self, py: Python<'py>, index: Index<'py>) -> PyResult<Bound<'py, PyAny>> {
        match index {
            Index::Int(0 | -2) => Ok(self.values(py).into_any()),
            Index::Int(1 | -1) => Ok(self.gradient(py).into_any()),
            Index::Int(_) => Err(PyIndexError::new_err(
                "ExpectationVjp index out of range; it holds (values, gradient)",
            )),
            Index::Slice(slice) => {
                let pair = PyTuple::new(
                    py,
                    [self.values(py).into_any(), self.gradient(py).into_any()],
                )?;
                pair.as_any().get_item(slice)
            }
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ExpectationVjp(num_observables={}, num_slots={})",
            self.values.len(),
            self.gradient.len()
        )
    }
}

/// Expectation values `<O_k>` and the Jacobian matrix `d<O_k>/dtheta`.
/// Unpacks as `values, jacobian`.
#[pyclass(name = "ExpectationJacobian", module = "prism_q", frozen)]
pub struct PyExpectationJacobian {
    values: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    num_params: usize,
}

impl PyExpectationJacobian {
    pub(crate) fn from_result(result: ExpectationJacobian, num_params: usize) -> Self {
        Self {
            values: result.values,
            jacobian: result.jacobian,
            num_params,
        }
    }
}

#[pymethods]
impl PyExpectationJacobian {
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.values.clone())
    }

    #[getter]
    fn jacobian<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<f64>>> {
        let rows = self.jacobian.len();
        let cols = self.jacobian.first().map_or(self.num_params, Vec::len);
        let flat: Vec<f64> = self.jacobian.iter().flatten().copied().collect();
        f64_matrix(py, rows, cols, flat)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let jac = self.jacobian(py)?;
        (self.values(py), jac).into_pyobject(py)?.try_iter()
    }

    fn __len__(&self) -> usize {
        2
    }

    fn __getitem__<'py>(&self, py: Python<'py>, index: Index<'py>) -> PyResult<Bound<'py, PyAny>> {
        match index {
            Index::Int(0 | -2) => Ok(self.values(py).into_any()),
            Index::Int(1 | -1) => Ok(self.jacobian(py)?.into_any()),
            Index::Int(_) => Err(PyIndexError::new_err(
                "ExpectationJacobian index out of range; it holds (values, jacobian)",
            )),
            Index::Slice(slice) => {
                let jac = self.jacobian(py)?;
                let pair = PyTuple::new(py, [self.values(py).into_any(), jac.into_any()])?;
                pair.as_any().get_item(slice)
            }
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ExpectationJacobian(num_observables={}, num_slots={})",
            self.values.len(),
            self.num_params
        )
    }
}

/// Squared overlap of two output states, with one provenance per side.
#[pyclass(name = "OverlapResult", module = "prism_q")]
pub struct PyOverlapResult {
    fidelity: f64,
    left: PyRunMetadata,
    right: PyRunMetadata,
}

#[pymethods]
impl PyOverlapResult {
    /// `|<a|b>|^2` over the two normalized states: 1 for the same state up to
    /// phase, 0 for orthogonal ones. The amplitude itself is not reported,
    /// since a tableau keeps no global phase and every truncation moves one.
    #[getter]
    fn fidelity(&self) -> f64 {
        self.fidelity
    }

    /// Provenance of the run the terminal was called on.
    #[getter]
    fn left(&self) -> PyRunMetadata {
        self.left.clone()
    }

    /// Provenance of the run passed as the argument.
    #[getter]
    fn right(&self) -> PyRunMetadata {
        self.right.clone()
    }

    fn __repr__(&self) -> String {
        format!("OverlapResult(fidelity={:.6})", self.fidelity)
    }
}

/// Entanglement entropy of a subsystem and the Schmidt spectrum behind it.
#[pyclass(name = "EntropyResult", module = "prism_q")]
pub struct PyEntropyResult {
    subsystem: Vec<usize>,
    entropy: f64,
    schmidt_values: Option<Vec<f64>>,
    metadata: PyRunMetadata,
}

#[pymethods]
impl PyEntropyResult {
    /// The subsystem as it was requested, the side of the cut the entropy is
    /// read on.
    #[getter]
    fn subsystem(&self) -> Vec<usize> {
        self.subsystem.clone()
    }

    /// Von Neumann entropy in nats: a Bell pair cut in half reads `ln 2`.
    #[getter]
    fn entropy(&self) -> f64 {
        self.entropy
    }

    /// Schmidt values across the cut as a `float64` array, descending, with
    /// squares summing to 1. `None` where the backend holds the entropy
    /// without the spectrum.
    #[getter]
    fn schmidt_values<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.schmidt_values
            .as_ref()
            .map(|values| f64_array(py, values.clone()))
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "EntropyResult(subsystem={:?}, entropy={:.6})",
            self.subsystem, self.entropy
        )
    }
}

/// Weighted-observable expectation: mean, grouped-measurement variance, and
/// provenance.
#[pyclass(name = "ObservableExpectation", module = "prism_q")]
pub struct PyObservableExpectation {
    mean: f64,
    variance: Option<f64>,
    group_variances: Option<Vec<f64>>,
    std_error: Option<f64>,
    metadata: PyRunMetadata,
}

impl PyObservableExpectation {
    pub(crate) fn from_result(result: ObservableExpectation) -> Self {
        Self {
            mean: result.mean,
            variance: result.variance,
            group_variances: result.group_variances,
            std_error: result.std_error,
            metadata: PyRunMetadata::new(result.metadata),
        }
    }
}

#[pymethods]
impl PyObservableExpectation {
    /// `⟨H⟩`, including identity-term constants.
    #[getter]
    fn mean(&self) -> f64 {
        self.mean
    }

    /// Sum of per-group variances `Var(H_g)`, the variance of a grouped
    /// measurement estimate drawing one shot per commuting group. Excludes
    /// cross-group covariances, so it equals `Var(H)` only when one group
    /// covers every term. `None` on a route without the grouped evaluator.
    #[getter]
    fn variance(&self) -> Option<f64> {
        self.variance
    }

    /// Per-group `Var(H_g)` as a `float64` array in grouping order, the input
    /// to shot allocation. `None` whenever `variance` is.
    #[getter]
    fn group_variances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.group_variances
            .as_ref()
            .map(|v| f64_array(py, v.clone()))
    }

    /// Standard error of `mean` when a sampling route estimated the per-term
    /// values, `None` for analytic routes.
    #[getter]
    fn std_error(&self) -> Option<f64> {
        self.std_error
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        match self.variance {
            Some(variance) => format!(
                "ObservableExpectation(mean={}, variance={variance})",
                self.mean
            ),
            None => format!("ObservableExpectation(mean={}, variance=None)", self.mean),
        }
    }
}

type FactoredBlockPy<'py> = (Vec<usize>, Bound<'py, PyArray1<f64>>);

enum StoredProbabilities {
    Dense {
        array: Py<PyArray1<f64>>,
        len: usize,
    },
    Other {
        raw: Probabilities,
        cached: OnceLock<Py<PyArray1<f64>>>,
    },
}

/// Result of a single run: classical bits and the probability distribution.
///
/// The distribution is held in whatever form the run produced it and is only
/// made dense when `probabilities` is read, so a factored result wider than
/// memory is still usable through `probabilities_factored`.
#[pyclass(name = "RunOutcome", module = "prism_q")]
pub struct PyRunOutcome {
    classical_bits: Vec<bool>,
    probabilities: Option<StoredProbabilities>,
    metadata: PyRunMetadata,
    saves: Vec<SaveRecord>,
    limits: Option<Limits>,
}

impl PyRunOutcome {
    pub(crate) fn from_outcome(py: Python<'_>, outcome: RunOutcome) -> Self {
        Self::from_outcome_with_limits(py, outcome, None)
    }

    pub(crate) fn from_outcome_with_limits(
        py: Python<'_>,
        outcome: RunOutcome,
        limits: Option<Limits>,
    ) -> Self {
        let probabilities = match outcome.probabilities {
            None => None,
            Some(Probabilities::Dense(values)) => {
                let len = values.len();
                let array = f64_array_readonly(py, values).unbind();
                Some(StoredProbabilities::Dense { array, len })
            }
            Some(raw) => Some(StoredProbabilities::Other {
                raw,
                cached: OnceLock::new(),
            }),
        };
        Self {
            classical_bits: outcome.classical_bits,
            probabilities,
            metadata: PyRunMetadata::new(outcome.metadata),
            saves: outcome.saves,
            limits,
        }
    }
}

fn check_factored_probabilities_allowed(
    total_qubits: usize,
    limits: Option<Limits>,
) -> Result<(), prism_q::PrismError> {
    if total_qubits >= usize::BITS as usize {
        return Err(prism_q::PrismError::BackendUnsupported {
            backend: "factored".to_string(),
            operation: format!(
                "probabilities for {total_qubits} qubits (exceeds addressable memory)"
            ),
        });
    }
    let mut probe_limits = limits.unwrap_or_default();
    probe_limits.max_statevector_qubits = Some(usize::MAX);
    let mut probe = Circuit::new(total_qubits, 0);
    for q in 0..total_qubits.saturating_sub(1) {
        probe.add_gate(prism_q::Gate::Cx, &[q, q + 1]);
    }
    let plan = core_simulate(&probe)
        .backend(BackendKind::Statevector)
        .limits(probe_limits)
        .plan(prism_q::Query::Run)?;
    if let Some(err) = plan.would_fail {
        return Err(err);
    }
    Ok(())
}

#[pymethods]
impl PyRunOutcome {
    #[getter]
    fn classical_bits(&self) -> Vec<bool> {
        self.classical_bits.clone()
    }

    /// What each save point recorded, in the order the points were reached.
    ///
    /// One dictionary per record with `label`, `kind`, and `value`. A
    /// statevector or density matrix arrives as a `complex128` array and
    /// probabilities as `float64`; a density matrix is flat and row major over
    /// `2^n` rows.
    #[getter]
    fn saves<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for record in &self.saves {
            let entry = PyDict::new(py);
            entry.set_item("label", &record.label)?;
            match &record.value {
                SavedValue::StateVector(amps) => {
                    entry.set_item("kind", "statevector")?;
                    entry.set_item("value", complex_array(py, amps.clone()))?;
                }
                SavedValue::Probabilities(probs) => {
                    entry.set_item("kind", "probabilities")?;
                    entry.set_item("value", f64_array(py, probs.clone()))?;
                }
                SavedValue::DensityMatrix(rho) => {
                    entry.set_item("kind", "density_matrix")?;
                    entry.set_item("value", complex_array(py, rho.clone()))?;
                }
                other => {
                    return Err(PyNotImplementedError::new_err(format!(
                        "saved value {other:?} is newer than this binding"
                    )));
                }
            }
            out.append(entry)?;
        }
        Ok(out)
    }

    /// Probability of each basis state as a `float64` array, or `None` if the
    /// backend cannot expose a dense distribution.
    ///
    /// A factored result is multiplied out here, which costs `2 ** num_qubits`
    /// entries. Read `num_basis_states` first, or take the blocks from
    /// `probabilities_factored()`.
    #[getter]
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
    ) -> PyPrismResult<Option<Bound<'py, PyArray1<f64>>>> {
        let Some(stored) = self.probabilities.as_ref() else {
            return Ok(None);
        };
        match stored {
            StoredProbabilities::Dense { array, .. } => Ok(Some(array.bind(py).clone())),
            StoredProbabilities::Other { raw, cached } => {
                if let Some(array) = cached.get() {
                    return Ok(Some(array.bind(py).clone()));
                }
                if let Probabilities::Factored { total_qubits, .. } = raw {
                    check_factored_probabilities_allowed(*total_qubits, self.limits)?;
                    let n = 1usize << *total_qubits;
                    let mut probe = Vec::<f64>::new();
                    probe
                        .try_reserve_exact(n)
                        .map_err(|_| prism_q::PrismError::BackendUnsupported {
                            backend: "factored".to_string(),
                            operation: format!(
                                "probabilities for {total_qubits} qubits (failed to reserve {n} floats)"
                            ),
                        })?;
                    drop(probe);
                }
                let dense = py.detach(|| raw.to_vec());
                let arr = f64_array_readonly(py, dense);
                let _ = cached.set(arr.clone().unbind());
                Ok(Some(arr))
            }
        }
    }

    /// Per-block distributions of a factored result, or `None` when the run
    /// produced a dense one.
    ///
    /// Each block is `(qubits, probs)`, where `qubits` is ascending and `probs`
    /// is indexed by those qubits packed in that order, `qubits[0]` in the
    /// least significant bit. The joint probability of a basis state is the
    /// product of one entry per block, which is what `probabilities` computes.
    fn probabilities_factored<'py>(&self, py: Python<'py>) -> Option<Vec<FactoredBlockPy<'py>>> {
        let Some(StoredProbabilities::Other {
            raw: Probabilities::Factored { blocks, .. },
            ..
        }) = &self.probabilities
        else {
            return None;
        };
        Some(
            blocks
                .iter()
                .map(|block| {
                    let qubits = (0..u64::BITS as usize)
                        .filter(|bit| block.mask & (1u64 << bit) != 0)
                        .collect();
                    (qubits, f64_array(py, block.probs.clone()))
                })
                .collect(),
        )
    }

    /// Basis states the distribution covers, `2 ** num_qubits`, without
    /// materializing it. `None` when the backend exposed no distribution.
    #[getter]
    fn num_basis_states(&self) -> Option<usize> {
        match self.probabilities.as_ref()? {
            StoredProbabilities::Dense { len, .. } => Some(*len),
            StoredProbabilities::Other { raw, .. } => match raw {
                Probabilities::Dense(v) => Some(v.len()),
                Probabilities::Factored { total_qubits, .. } => u32::try_from(*total_qubits)
                    .ok()
                    .and_then(|bits| 1usize.checked_shl(bits)),
                other => Some(other.len()),
            },
        }
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        let form = match &self.probabilities {
            None => "none",
            Some(StoredProbabilities::Dense { .. }) => "dense",
            Some(StoredProbabilities::Other {
                raw: Probabilities::Factored { .. },
                ..
            }) => "factored",
            Some(_) => "other",
        };
        format!(
            "RunOutcome(classical_bits={}, probabilities={form})",
            self.classical_bits.len()
        )
    }
}

/// Result of multi-shot sampling.
#[pyclass(name = "ShotsResult", module = "prism_q")]
pub struct PyShotsResult {
    inner: ShotsResult,
}

impl PyShotsResult {
    pub(crate) fn from_result(inner: ShotsResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyShotsResult {
    /// Shot records as a `(num_shots, num_classical_bits)` bool array.
    ///
    /// Column `i` is classical bit `i`, matching the `counts` key order.
    #[getter]
    fn shots<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let rows = self.inner.num_shots();
        let cols = self.inner.num_classical_bits();
        let mut flat = Vec::with_capacity(rows * cols);
        for shot in &self.inner.shots {
            flat.extend_from_slice(shot);
        }
        bool_matrix(py, rows, cols, flat)
    }

    #[getter]
    fn num_shots(&self) -> usize {
        self.inner.num_shots()
    }

    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.inner.num_classical_bits()
    }

    /// Frequency histogram keyed by bitstring, character `i` being classical
    /// bit `i`. Bit 0 is leftmost: a shot with only `c[0]` set reads `"10..."`, not
    /// `"...01"`.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let counts = py.detach(|| self.inner.counts());
        counts_to_dict(py, &counts, self.inner.num_classical_bits())
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        PyRunMetadata::new(self.inner.metadata.clone())
    }

    /// Erasure herald as a `(num_shots, num_qubits)` bool array, set where a qubit
    /// leaked at any point of the shot; `None` unless the noise model carries a
    /// leakage channel.
    #[getter]
    fn leaked<'py>(&self, py: Python<'py>) -> PyPrismResult<Option<Bound<'py, PyArray2<bool>>>> {
        let Some(leaked) = &self.inner.leaked else {
            return Ok(None);
        };
        let cols = leaked.first().map_or(0, Vec::len);
        let flat: Vec<bool> = leaked.iter().flatten().copied().collect();
        bool_matrix(py, leaked.len(), cols, flat).map(Some)
    }

    fn __repr__(&self) -> String {
        format!(
            "ShotsResult(num_shots={}, num_classical_bits={})",
            self.inner.num_shots(),
            self.inner.num_classical_bits()
        )
    }
}

type PackedCountsPy<'py> = (Bound<'py, PyArray2<u64>>, Bound<'py, PyArray1<u64>>);

/// Frequency histogram from `sample_counts`.
#[pyclass(name = "CountsResult", module = "prism_q")]
pub struct PyCountsResult {
    counts: HashMap<Vec<u64>, u64>,
    num_classical_bits: usize,
    metadata: PyRunMetadata,
}

impl PyCountsResult {
    pub(crate) fn from_result(result: CountsResult) -> Self {
        Self {
            counts: result.counts,
            num_classical_bits: result.num_classical_bits,
            metadata: PyRunMetadata::new(result.metadata),
        }
    }
}

#[pymethods]
impl PyCountsResult {
    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.num_classical_bits
    }

    /// Frequency histogram keyed by bitstring, character `i` being classical
    /// bit `i`. Bit 0 is leftmost: a shot with only `c[0]` set reads `"10..."`, not
    /// `"...01"`.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        counts_to_dict(py, &self.counts, self.num_classical_bits)
    }

    /// Packed histogram as `(keys, counts)` without string formatting.
    ///
    /// `keys` is a `(distinct, num_words)` `uint64` array where bit `i` of row
    /// `r` is classical bit `i` (`word = i // 64`, `bit = i % 64`), and `counts`
    /// is a `(distinct,)` `uint64` array of frequencies in matching row order.
    fn packed_counts<'py>(&self, py: Python<'py>) -> PyPrismResult<PackedCountsPy<'py>> {
        let distinct = self.counts.len();
        let words = self.num_classical_bits.div_ceil(64);
        let (flat_keys, freq) = py.detach(|| {
            let mut flat_keys = vec![0u64; distinct * words];
            let mut freq = Vec::with_capacity(distinct);
            for (row, (key, &count)) in self.counts.iter().enumerate() {
                let dst = &mut flat_keys[row * words..(row + 1) * words];
                let copy_len = key.len().min(words);
                dst[..copy_len].copy_from_slice(&key[..copy_len]);
                freq.push(count);
            }
            (flat_keys, freq)
        });
        Ok((
            u64_matrix(py, distinct, words, flat_keys)?,
            u64_array(py, freq),
        ))
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "CountsResult(distinct={}, num_classical_bits={})",
            self.counts.len(),
            self.num_classical_bits
        )
    }
}

#[cfg(test)]
mod tests {
    use super::check_factored_probabilities_allowed;
    use prism_q::{Limits, PrismError};

    #[test]
    fn factored_probabilities_respects_max_probability_qubits() {
        let err =
            check_factored_probabilities_allowed(10, Some(Limits::new().max_probability_qubits(4)))
                .expect_err("10 qubits above max_probability_qubits(4) should fail");
        assert!(
            matches!(err, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err:?}"
        );

        check_factored_probabilities_allowed(10, Some(Limits::new().max_probability_qubits(10)))
            .expect("10 qubits within max_probability_qubits(10) should pass");
    }

    #[test]
    fn factored_probabilities_rejects_64_qubits() {
        let err = check_factored_probabilities_allowed(64, None)
            .expect_err("64 qubits should be refused before probing");
        assert!(
            matches!(err, PrismError::BackendUnsupported { .. }),
            "expected BackendUnsupported, got {err:?}"
        );
    }

    #[test]
    fn factored_probabilities_rejects_40_qubits_under_limit_and_budget() {
        let err_cap = check_factored_probabilities_allowed(
            40,
            Some(Limits::new().max_probability_qubits(10)),
        )
        .expect_err("40 qubits above max_probability_qubits(10) should fail");
        assert!(
            matches!(err_cap, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err_cap:?}"
        );

        let err_budget = check_factored_probabilities_allowed(
            40,
            Some(Limits::new().memory_budget_bytes(1024 * 1024)),
        )
        .expect_err("40 qubits above 1 MiB budget should fail");
        assert!(
            matches!(err_budget, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err_budget:?}"
        );

        let err_default = check_factored_probabilities_allowed(40, Some(Limits::default()))
            .expect_err("40 qubits under default host budget should fail");
        assert!(
            matches!(err_default, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err_default:?}"
        );
    }
}
