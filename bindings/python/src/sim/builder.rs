//! `Simulation` builder and top-level `simulate`/`run_qasm`/`run_batch` entry points.

use num_complex::Complex64;
use numpy::{PyArray1, PyReadonlyArray2};
use prism_q::{
    BackendKind, Circuit, CountsResult, Limits, MarginalsResult, NoiseModel, PauliObservable,
    ReducedDensityMatrix, RunOutcome, Seeded, ShotsResult, Simulate, simulate as core_simulate,
};
use pyo3::prelude::*;

use crate::backend::PyBackendKind;
use crate::circuit::PyCircuit;
use crate::error::{PyPrismError, PyPrismResult, invalid};
use crate::limits::PyLimits;
use crate::noise::{PyNoiseBuilder, PyNoiseModel};
use crate::numpy_util::{ComplexVec, F64Vec, complex_array, f64_array};
use crate::parameter::PyParameters;
use crate::shadow::{PyClassicalShadow, PyShadowEnsemble};

use super::outcomes::*;
use super::pauli::*;
use super::results::*;
use super::*;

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
    fn initial_state(mut slf: PyRefMut<'_, Self>, amplitudes: ComplexVec) -> PyRefMut<'_, Self> {
        slf.initial_state = Some(amplitudes.0);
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
        let (rows, cols, flat) =
            if let Ok(array) = rho.extract::<PyReadonlyArray2<'py, Complex64>>() {
                let view = array.as_array();
                let (rows, cols) = view.dim();
                let flat = match view.as_slice() {
                    Some(slice) => slice.to_vec(),
                    None => view.iter().copied().collect(),
                };
                (rows, cols, flat)
            } else if let Ok(array) = rho.extract::<PyReadonlyArray2<'py, f64>>() {
                let view = array.as_array();
                let (rows, cols) = view.dim();
                let flat = match view.as_slice() {
                    Some(slice) => slice.iter().map(|&re| Complex64::new(re, 0.0)).collect(),
                    None => view.iter().map(|&re| Complex64::new(re, 0.0)).collect(),
                };
                (rows, cols, flat)
            } else {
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

    /// Analyze circuit feasibility, structure, resources, and recommendations
    /// without consuming the request or executing its circuit.
    #[pyo3(signature = (query = None, *, detailed = false))]
    fn analyze(
        &self,
        py: Python<'_>,
        query: Option<&crate::plan::PyQuery>,
        detailed: bool,
    ) -> PyPrismResult<crate::analyze::PyAnalysisReport> {
        self.analyze_inner(py, query, crate::analyze::run_options(detailed))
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
        cotangents: F64Vec,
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

impl PySimulation {
    pub(crate) fn analyze_inner(
        &self,
        py: Python<'_>,
        query: Option<&crate::plan::PyQuery>,
        options: prism_q::AnalysisOptions,
    ) -> PyPrismResult<crate::analyze::PyAnalysisReport> {
        let owned_noise = self.owned_noise(py);
        let owned_shadow_noise = self.owned_shadow_noise(py);
        let too_wide =
            query.and_then(|q| check_text_width(q.text_width(), self.circuit.num_qubits).err());
        let empty = PauliObservable::new();
        let planned = match (query, &too_wide) {
            (Some(q), Some(_)) => q.as_query_without_terms(&empty),
            (Some(q), None) => q.as_query(),
            (None, _) => crate::analyze::default_query(),
        };
        let mut report = py.detach(|| {
            let mut sim = self.core(owned_noise.as_ref());
            if let Some(builder) = owned_shadow_noise.as_ref() {
                sim = sim.shadow_noise(builder);
            }
            sim.analyze_with(planned, options)
        })?;
        if let Some(error) = too_wide {
            let msg = error.0.to_string();
            report.plan.would_fail = Some(error.0);
            report.feasibility.status = prism_q::Feasibility::Infeasible;
            report.feasibility.reasons = vec![prism_q::FeasibilityReason {
                code: prism_q::FeasibilityReasonCode::IncompatibleBackend,
                message: msg,
            }];
            report.recommendations.clear();
        }
        Ok(crate::analyze::PyAnalysisReport(report))
    }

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
