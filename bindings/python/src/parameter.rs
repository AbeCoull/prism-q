//! Parameter slots over a circuit's rotation angles, and the circuit held
//! across bindings that reuses the fusion and dispatch work they imply.

use std::sync::Mutex;

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use prism_q::engines::surrogate::SurrogateOptions;
use prism_q::engines::unified_pauli::quotient::PauliQuotientOptions;
use prism_q::{
    BackendKind, Circuit, ExpectationGradient, Instruction, Parameters, PreparedAdjoint,
    PreparedCircuit, RunOutcome,
};
use pyo3::prelude::*;

use crate::backend::PyBackendKind;
use crate::circuit::PyCircuit;
use crate::codec::{Pin, decode_parameters, encode_parameters, restore_parameters};
use crate::error::{PyPrismError, PyPrismResult, invalid};
use crate::limits::PyLimits;
use crate::noise::PyNoiseModel;
use crate::numpy_util::{ComplexSlice, F64Slice, F64Vec, f64_array, f64_matrix};
use crate::pickle::{Reduced, reduce};
use crate::quotient::{PyCompiledPauliQuotient, parse_ordering};
use crate::sim::{
    DEFAULT_SEED, Hamiltonian, Observables, PauliString, PyCountsResult, PyExpectationGradient,
    PyExpectationJacobian, PyExpectationResult, PyExpectationVjp, PyObservableExpectation,
    PyRunOutcome, PyShotsResult, check_text_width, parse_hamiltonians, parse_observables,
};
use crate::surrogate::{PySurrogateOptions, PyTrigonometricSurrogate};

/// Parameter slots over the rotation angles of a circuit.
///
/// A slot may drive several instructions: `bind` writes one angle to each and
/// the adjoint gradient accumulates their contributions into one entry.
/// Bindable gates are `rx`, `ry`, `rz`, `rzz`, `p`, and `pauli_rot`.
#[pyclass(name = "Parameters", module = "prism_q", from_py_object)]
#[derive(Clone)]
pub struct PyParameters(pub Parameters, Option<Pin>);

impl PyParameters {
    /// Wrap a set that carries no pin.
    pub(crate) fn unpinned(params: Parameters) -> Self {
        Self(params, None)
    }

    /// Wrap a set that may be pinned to `circuit`, recording the gates the pin
    /// compared so pickling can rebuild it.
    pub(crate) fn against(params: Parameters, circuit: &Circuit) -> Self {
        let pin: Option<Pin> = params
            .links()
            .iter()
            .map(|link| match circuit.instructions.get(link.instruction) {
                Some(Instruction::Gate { gate, targets }) => Some((gate.clone(), targets.clone())),
                _ => None,
            })
            .collect();
        let pin = pin.filter(|pin| {
            let links = params.links().to_vec();
            let names = names_of(&params);
            let pinned =
                restore_parameters(params.num_slots(), links.clone(), names.clone(), Some(pin));
            let unpinned = restore_parameters(params.num_slots(), links, names, None);
            pinned.is_ok_and(|p| p == params) && unpinned.is_ok_and(|p| p != params)
        });
        Self(params, pin)
    }
}

fn names_of(params: &Parameters) -> Option<Vec<String>> {
    params.name_of(0)?;
    Some(
        (0..params.num_slots())
            .map(|slot| params.name_of(slot).unwrap_or_default().to_owned())
            .collect(),
    )
}

#[pymethods]
impl PyParameters {
    /// Declare `num_slots` slots with no links yet.
    #[new]
    fn new(num_slots: usize) -> Self {
        Self::unpinned(Parameters::new(num_slots))
    }

    /// Give every bindable gate in `circuit` its own slot, in circuit order.
    #[staticmethod]
    fn all_rotations(circuit: &PyCircuit) -> Self {
        Self::against(Parameters::all_rotations(circuit.inner()), circuit.inner())
    }

    /// Record that instruction `instruction` reads `slot`.
    fn link(&mut self, instruction: usize, slot: usize) -> PyPrismResult<()> {
        if slot >= self.0.num_slots() {
            return Err(invalid(format!(
                "slot {slot} out of bounds (parameter set declares {} slots)",
                self.0.num_slots()
            )));
        }
        self.0.link(instruction, slot);
        Ok(())
    }

    /// Record that instruction `instruction` reads `scale * values[slot] + offset`.
    fn link_affine(
        &mut self,
        instruction: usize,
        slot: usize,
        scale: f64,
        offset: f64,
    ) -> PyPrismResult<()> {
        if slot >= self.0.num_slots() {
            return Err(invalid(format!(
                "slot {slot} out of bounds (parameter set declares {} slots)",
                self.0.num_slots()
            )));
        }
        if !scale.is_finite() || !offset.is_finite() {
            return Err(invalid(format!(
                "affine link scale ({scale}) and offset ({offset}) must be finite"
            )));
        }
        self.0.link_affine(instruction, slot, scale, offset);
        Ok(())
    }

    /// A copy naming the slots in slot order. Names are what OpenQASM `input`
    /// declarations carry.
    fn with_names(&self, names: Vec<String>) -> PyPrismResult<Self> {
        if names.len() != self.0.num_slots() {
            return Err(invalid(format!(
                "expected {} slot names, got {}",
                self.0.num_slots(),
                names.len()
            )));
        }
        Ok(Self(self.0.clone().with_names(names), self.1.clone()))
    }

    /// Length of the value vector `bind` expects.
    #[getter]
    fn num_slots(&self) -> usize {
        self.0.num_slots()
    }

    /// True when no instruction is linked. A set may still declare slots.
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The recorded `(instruction_index, slot)` links, in the order added. A link
    /// `parse_qasm_parametric` read from an affine angle also carries the scale and
    /// offset `bind` applies.
    fn links(&self) -> Vec<(usize, usize)> {
        self.0
            .links()
            .iter()
            .map(|link| (link.instruction, link.slot))
            .collect()
    }

    /// Name of `slot`, or `None` when the set is positional only.
    fn name_of(&self, slot: usize) -> Option<String> {
        self.0.name_of(slot).map(str::to_owned)
    }

    fn slot_of(&self, name: &str) -> Option<usize> {
        self.0.slot_of(name)
    }

    /// Declared slots that no instruction reads, whose bound values are
    /// discarded. Legal, but usually a mistake worth surfacing.
    fn unread_slots(&self) -> Vec<usize> {
        self.0.unread_slots()
    }

    /// Check every link against `circuit` without binding.
    fn validate(&self, circuit: &PyCircuit) -> PyPrismResult<()> {
        self.0.validate(circuit.inner())?;
        Ok(())
    }

    /// Write `values` into a copy of `template`.
    fn bind(&self, template: &PyCircuit, values: F64Slice<'_>) -> PyPrismResult<PyCircuit> {
        Ok(PyCircuit(self.0.bind(template.inner(), &values)?))
    }

    /// Read the angle each slot currently holds in `circuit`.
    fn values(&self, circuit: &PyCircuit) -> PyPrismResult<Vec<f64>> {
        Ok(self.0.values(circuit.inner())?)
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let (params, pin) = decode_parameters(data)?;
        Ok(Self(params, pin))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let this = slf.borrow();
        reduce(slf.as_any(), encode_parameters(&this.0, this.1.as_ref())?)
    }

    fn __repr__(&self) -> String {
        format!(
            "Parameters(num_slots={}, links={})",
            self.0.num_slots(),
            self.0.links().len()
        )
    }
}

/// A parameter template plus the fusion and dispatch work its structure
/// implies, held across bindings.
///
/// The constructor settles fusion and backend choice once, since a sweep keeps
/// the gate sequence fixed, and `run` rebuilds only what the angles change.
///
/// Automatic dispatch reads the template, so build it at angles representative
/// of the sweep. A template whose rotations are all zero reads as Clifford and
/// settles on a backend that then rejects the bound circuit.
#[pyclass(name = "PreparedCircuit", module = "prism_q")]
pub struct PyPreparedCircuit {
    // The held backend is `Send` but not `Sync`; the lock lets `run` release the GIL.
    inner: Mutex<PreparedCircuit>,
    limits: Option<prism_q::Limits>,
}

impl PyPreparedCircuit {
    /// The lock is only ever taken by the methods below and never held across a
    /// call into Python, so poisoning means a panic already unwound through one
    /// of them and the prepared state is not worth recovering.
    fn locked(&self) -> std::sync::MutexGuard<'_, PreparedCircuit> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PyPreparedCircuit {
    /// Settle the fused structure and the backend choice for `circuit` under
    /// `parameters`, with automatic backend selection unless `backend` is given.
    #[new]
    #[pyo3(signature = (circuit, parameters, backend = None, limits = None, noise = None))]
    fn new(
        circuit: &PyCircuit,
        parameters: &PyParameters,
        backend: Option<PyBackendKind>,
        limits: Option<&PyLimits>,
        noise: Option<&PyNoiseModel>,
    ) -> PyPrismResult<Self> {
        let kind = backend.map_or(BackendKind::Auto, |b| b.0);
        let limit_val = limits.map(|l| l.0);
        let mut prepared = match limit_val {
            Some(limits) => PreparedCircuit::with_limits(
                circuit.inner().clone(),
                parameters.0.clone(),
                kind,
                limits,
            )?,
            None => {
                PreparedCircuit::with_backend(circuit.inner().clone(), parameters.0.clone(), kind)?
            }
        };
        if let Some(model) = noise {
            prepared = prepared.noise(model.inner.clone())?;
        }
        Ok(Self {
            inner: Mutex::new(prepared),
            limits: limit_val,
        })
    }

    /// Attach a noise model validated against the template circuit. Returns
    /// `self` for chaining.
    fn noise<'py>(slf: Bound<'py, Self>, model: &PyNoiseModel) -> PyPrismResult<Bound<'py, Self>> {
        {
            let this = slf.borrow();
            let mut guard = this.locked();
            model.inner.validate_for(guard.template())?;
            let dummy = PreparedCircuit::new(Circuit::new(0, 0), Parameters::new(0))
                .expect("empty template is valid");
            let current = std::mem::replace(&mut *guard, dummy);
            *guard = current.noise(model.inner.clone())?;
        }
        Ok(slf)
    }

    /// Start every binding from `amplitudes` instead of `|0...0>`. Returns `self`
    /// for chaining.
    fn initial_state<'py>(
        slf: Bound<'py, Self>,
        amplitudes: ComplexSlice<'py>,
    ) -> PyPrismResult<Bound<'py, Self>> {
        {
            let this = slf.borrow();
            let mut guard = this.locked();
            let updated = guard.clone().initial_state(&amplitudes)?;
            *guard = updated;
        }
        Ok(slf)
    }

    /// Bind `values` and return the unfused circuit, ready for `simulate` or
    /// any other consumer of a plain `Circuit`.
    fn bind(&self, values: F64Slice<'_>) -> PyPrismResult<PyCircuit> {
        Ok(PyCircuit(self.locked().bind(&values)?.clone()))
    }

    /// Bind `values` and execute, reusing the settled backend choice and, where
    /// the backend accepts fused gates, the fusion plan.
    #[pyo3(signature = (values, seed = DEFAULT_SEED))]
    fn run(&self, py: Python<'_>, values: F64Vec, seed: u64) -> PyPrismResult<PyRunOutcome> {
        let outcome: RunOutcome = py.detach(|| self.locked().run(&values, seed))?;
        Ok(PyRunOutcome::from_outcome_with_limits(
            py,
            outcome,
            self.limits,
        ))
    }

    /// Bind `values` and collect `num_shots` measurement records.
    #[pyo3(signature = (values, num_shots, seed = DEFAULT_SEED))]
    fn shots(
        &self,
        py: Python<'_>,
        values: F64Vec,
        num_shots: usize,
        seed: u64,
    ) -> PyPrismResult<PyShotsResult> {
        let result = py.detach(|| self.locked().shots(&values, num_shots, seed))?;
        Ok(PyShotsResult::from_result(result))
    }

    /// Bind `values` and count distinct measurement outcomes across `num_shots`.
    #[pyo3(signature = (values, num_shots, seed = DEFAULT_SEED))]
    fn sample_counts(
        &self,
        py: Python<'_>,
        values: F64Vec,
        num_shots: usize,
        seed: u64,
    ) -> PyPrismResult<PyCountsResult> {
        let result = py.detach(|| self.locked().sample_counts(&values, num_shots, seed))?;
        Ok(PyCountsResult::from_result(result))
    }

    /// Bind `values` and estimate Pauli expectation values across `trajectories`
    /// noise trajectories.
    #[pyo3(signature = (values, observables, trajectories, seed = DEFAULT_SEED))]
    fn expectation_sampled(
        &self,
        py: Python<'_>,
        values: F64Vec,
        observables: Vec<PauliString>,
        trajectories: usize,
        seed: u64,
    ) -> PyPrismResult<PyExpectationResult> {
        let max_width = observables
            .iter()
            .map(PauliString::text_width)
            .max()
            .unwrap_or(0);
        check_text_width(max_width, self.locked().template().num_qubits)?;
        let parsed = parse_observables(observables)?;
        let result = py.detach(|| {
            self.locked()
                .expectation_values_sampled(&values, &parsed, trajectories, seed)
        })?;
        Ok(PyExpectationResult::from_result(result))
    }

    /// Bind `values` and evaluate `observables` as `Simulation.expectation()` does on
    /// the bound circuit, without dispatching or fusing again. A list of Pauli strings
    /// returns a `float64` array, one value per string; a `PauliObservable` returns an
    /// `ObservableExpectation`.
    #[pyo3(signature = (values, observables, seed = DEFAULT_SEED))]
    fn expectation<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
        observables: Observables<'py>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        observables.check_width(self.locked().template().num_qubits)?;
        match observables {
            Observables::Weighted(held) => {
                let observable = held.borrow().0.clone();
                let result = py
                    .detach(|| {
                        self.locked()
                            .observable_expectation(&values, &observable, seed)
                    })
                    .map_err(PyPrismError::from)?;
                Ok(Bound::new(py, PyObservableExpectation::from_result(result))?.into_any())
            }
            Observables::Strings(strings) => {
                let observables = parse_observables(strings)?;
                let result = py
                    .detach(|| {
                        self.locked()
                            .expectation_values(&values, &observables, seed)
                    })
                    .map_err(PyPrismError::from)?;
                Ok(f64_array(py, result).into_any())
            }
        }
    }

    /// `run` on each row of `bindings`, a `(points, num_slots)` array, in one call
    /// that releases the GIL once. Up to 16 qubits the rows split across cores.
    #[pyo3(signature = (bindings, seed = DEFAULT_SEED))]
    fn run_many(
        &self,
        py: Python<'_>,
        bindings: &Bound<'_, PyAny>,
        seed: u64,
    ) -> PyPrismResult<Vec<PyRunOutcome>> {
        let rows = binding_rows(bindings)?;
        let outcomes = py.detach(|| self.locked().run_many(&rows, seed))?;
        Ok(outcomes
            .into_iter()
            .map(|o| PyRunOutcome::from_outcome_with_limits(py, o, self.limits))
            .collect())
    }

    /// `shots` on each row of `bindings`, split as `run_many` splits.
    #[pyo3(signature = (bindings, num_shots, seed = DEFAULT_SEED))]
    fn shots_many(
        &self,
        py: Python<'_>,
        bindings: &Bound<'_, PyAny>,
        num_shots: usize,
        seed: u64,
    ) -> PyPrismResult<Vec<PyShotsResult>> {
        let rows = binding_rows(bindings)?;
        let results = py.detach(|| self.locked().shots_many(&rows, num_shots, seed))?;
        Ok(results
            .into_iter()
            .map(PyShotsResult::from_result)
            .collect())
    }

    /// `sample_counts` on each row of `bindings`, split as `run_many` splits.
    #[pyo3(signature = (bindings, num_shots, seed = DEFAULT_SEED))]
    fn sample_counts_many(
        &self,
        py: Python<'_>,
        bindings: &Bound<'_, PyAny>,
        num_shots: usize,
        seed: u64,
    ) -> PyPrismResult<Vec<PyCountsResult>> {
        let rows = binding_rows(bindings)?;
        let results = py.detach(|| self.locked().sample_counts_many(&rows, num_shots, seed))?;
        Ok(results
            .into_iter()
            .map(PyCountsResult::from_result)
            .collect())
    }

    /// `expectation_sampled` on each row of `bindings`, split as `run_many` splits.
    #[pyo3(signature = (bindings, observables, trajectories, seed = DEFAULT_SEED))]
    fn expectation_sampled_many(
        &self,
        py: Python<'_>,
        bindings: &Bound<'_, PyAny>,
        observables: Vec<PauliString>,
        trajectories: usize,
        seed: u64,
    ) -> PyPrismResult<Vec<PyExpectationResult>> {
        let rows = binding_rows(bindings)?;
        let max_width = observables
            .iter()
            .map(PauliString::text_width)
            .max()
            .unwrap_or(0);
        check_text_width(max_width, self.locked().template().num_qubits)?;
        let parsed = parse_observables(observables)?;
        let results = py.detach(|| {
            self.locked()
                .expectation_values_sampled_many(&rows, &parsed, trajectories, seed)
        })?;
        Ok(results
            .into_iter()
            .map(PyExpectationResult::from_result)
            .collect())
    }

    /// `expectation` on each row of `bindings`, split as `run_many` splits. A list of
    /// Pauli strings returns a `(points, observables)` array; a `PauliObservable` returns
    /// one `ObservableExpectation` per row.
    #[pyo3(signature = (bindings, observables, seed = DEFAULT_SEED))]
    fn expectation_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
        observables: Observables<'py>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = binding_rows(bindings)?;
        observables.check_width(self.locked().template().num_qubits)?;
        match observables {
            Observables::Weighted(held) => {
                let observable = held.borrow().0.clone();
                let results = py
                    .detach(|| {
                        self.locked()
                            .observable_expectation_many(&rows, &observable, seed)
                    })
                    .map_err(PyPrismError::from)?;
                let results: Vec<PyObservableExpectation> = results
                    .into_iter()
                    .map(PyObservableExpectation::from_result)
                    .collect();
                Ok(results.into_pyobject(py)?.into_any())
            }
            Observables::Strings(strings) => {
                let observables = parse_observables(strings)?;
                let values = py
                    .detach(|| {
                        self.locked()
                            .expectation_values_many(&rows, &observables, seed)
                    })
                    .map_err(PyPrismError::from)?;
                Ok(f64_matrix(py, rows.len(), observables.len(), values.concat())?.into_any())
            }
        }
    }

    /// Bind `values` and compute `⟨H⟩` and its adjoint gradient as
    /// `Simulation.expectation_gradient()` does on the bound circuit with the held
    /// parameters, reusing the fusion plan for the forward pass.
    #[pyo3(signature = (values, hamiltonian, seed = DEFAULT_SEED))]
    fn expectation_gradient<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
        hamiltonian: Hamiltonian<'py>,
        seed: u64,
    ) -> PyPrismResult<PyExpectationGradient> {
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let result = py.detach(|| {
            self.locked()
                .expectation_gradient(&values, &observable, seed)
        })?;
        Ok(PyExpectationGradient::from(result))
    }

    /// `expectation_gradient` by the parameter-shift rule, as
    /// `Simulation.expectation_gradient_shift()` computes it.
    #[pyo3(signature = (values, hamiltonian, seed = DEFAULT_SEED))]
    fn expectation_gradient_shift<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
        hamiltonian: Hamiltonian<'py>,
        seed: u64,
    ) -> PyPrismResult<PyExpectationGradient> {
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let result = py.detach(|| {
            self.locked()
                .expectation_gradient_shift(&values, &observable, seed)
        })?;
        Ok(PyExpectationGradient::from(result))
    }

    /// `expectation_gradient` on each row of `bindings`, a `(points, num_slots)`
    /// array. Returns `(values, gradients)`: `float64` arrays of shape `(points,)`
    /// and `(points, num_slots)`. Up to 14 qubits the rows split across cores.
    #[pyo3(signature = (bindings, hamiltonian, seed = DEFAULT_SEED))]
    fn expectation_gradient_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
        hamiltonian: Hamiltonian<'py>,
        seed: u64,
    ) -> PyPrismResult<GradientArrays<'py>> {
        let rows = binding_rows(bindings)?;
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let results = py.detach(|| {
            self.locked()
                .expectation_gradient_many(&rows, &observable, seed)
        })?;
        self.gradient_arrays(py, results)
    }

    /// `expectation_gradient_many` by the parameter-shift rule.
    #[pyo3(signature = (bindings, hamiltonian, seed = DEFAULT_SEED))]
    fn expectation_gradient_shift_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
        hamiltonian: Hamiltonian<'py>,
        seed: u64,
    ) -> PyPrismResult<GradientArrays<'py>> {
        let rows = binding_rows(bindings)?;
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let results = py.detach(|| {
            self.locked()
                .expectation_gradient_shift_many(&rows, &observable, seed)
        })?;
        self.gradient_arrays(py, results)
    }

    /// Precompile a reusable reverse-mode adjoint gradient handle for `hamiltonian`.
    fn prepare_adjoint<'py>(
        &self,
        py: Python<'py>,
        hamiltonian: Hamiltonian<'py>,
    ) -> PyPrismResult<PyPreparedAdjoint> {
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let adjoint = py.detach(|| self.locked().prepare_adjoint(&observable))?;
        Ok(PyPreparedAdjoint {
            inner: Mutex::new(adjoint),
        })
    }

    /// Bind `values` and compute `<O_k>` and the vector-Jacobian product
    /// `sum_k cotangents[k] * d<O_k>/dtheta` in one forward pass and one backward sweep.
    #[pyo3(signature = (values, observables, cotangents, seed = DEFAULT_SEED))]
    fn expectation_vjp<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
        observables: Vec<Hamiltonian<'py>>,
        cotangents: F64Vec,
        seed: u64,
    ) -> PyPrismResult<PyExpectationVjp> {
        let num_qubits = self.locked().template().num_qubits;
        let parsed = parse_hamiltonians(observables, num_qubits)?;
        let result = py.detach(|| {
            self.locked()
                .expectation_vjp(&values, &parsed, &cotangents, seed)
        })?;
        Ok(PyExpectationVjp::from(result))
    }

    /// Bind `values` and compute `<O_k>` and the Jacobian `d<O_k>/dtheta` across
    /// `observables` from one shared forward pass.
    #[pyo3(signature = (values, observables, seed = DEFAULT_SEED))]
    fn expectation_jacobian<'py>(
        &self,
        py: Python<'py>,
        values: F64Vec,
        observables: Vec<Hamiltonian<'py>>,
        seed: u64,
    ) -> PyPrismResult<PyExpectationJacobian> {
        let (num_qubits, num_params) = {
            let guard = self.locked();
            (guard.template().num_qubits, guard.parameters().num_slots())
        };
        let parsed = parse_hamiltonians(observables, num_qubits)?;
        let result = py.detach(|| self.locked().expectation_jacobian(&values, &parsed, seed))?;
        Ok(PyExpectationJacobian::from_result(result, num_params))
    }

    /// Compile a trigonometric tensor cross interpolation surrogate for `hamiltonian`.
    #[pyo3(signature = (hamiltonian, options = None, seed = DEFAULT_SEED))]
    fn compile_surrogate<'py>(
        &self,
        py: Python<'py>,
        hamiltonian: Hamiltonian<'py>,
        options: Option<&PySurrogateOptions>,
        seed: u64,
    ) -> PyPrismResult<PyTrigonometricSurrogate> {
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let opts = options.map_or_else(SurrogateOptions::default, |o| o.inner.clone());
        let surrogate = py.detach(|| self.locked().compile_surrogate(&observable, &opts, seed))?;
        Ok(PyTrigonometricSurrogate::from(surrogate))
    }

    /// Compile `hamiltonian` to a graph over the parameters that answers any binding
    /// exactly, by Pauli quotient propagation.
    ///
    /// A limit left at `None` takes the engine's default. Reaching one raises an
    /// error with kind `resource_limit`; nothing is ever truncated.
    #[pyo3(signature = (
        hamiltonian,
        ordering = "auto",
        *,
        expected_evaluations = 1,
        max_terms = None,
        max_nodes = None,
        max_edges = None,
        max_compile_bytes = None,
        max_workspace_bytes = None,
        search_work = None,
        beam_width = None,
        use_antiunitary = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_pauli_quotient<'py>(
        &self,
        py: Python<'py>,
        hamiltonian: Hamiltonian<'py>,
        ordering: &str,
        expected_evaluations: usize,
        max_terms: Option<usize>,
        max_nodes: Option<usize>,
        max_edges: Option<usize>,
        max_compile_bytes: Option<usize>,
        max_workspace_bytes: Option<usize>,
        search_work: Option<u64>,
        beam_width: Option<usize>,
        use_antiunitary: bool,
    ) -> PyPrismResult<PyCompiledPauliQuotient> {
        hamiltonian.check_width(self.locked().template().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let mut options = PauliQuotientOptions::default()
            .with_ordering(parse_ordering(ordering)?)
            .with_expected_evaluations(expected_evaluations)
            .with_antiunitary(use_antiunitary);
        for (limit, value) in [
            (&mut options.max_terms, max_terms),
            (&mut options.max_nodes, max_nodes),
            (&mut options.max_edges, max_edges),
            (&mut options.max_compile_bytes, max_compile_bytes),
            (&mut options.max_workspace_bytes, max_workspace_bytes),
            (&mut options.beam_width, beam_width),
        ] {
            *limit = value.unwrap_or(*limit);
        }
        options.search_work = search_work.unwrap_or(options.search_work);
        let inner = py.detach(|| self.locked().compile_pauli_quotient(&observable, &options))?;
        Ok(PyCompiledPauliQuotient { inner })
    }

    /// The unbound template this was built from.
    #[getter]
    fn template(&self) -> PyCircuit {
        PyCircuit(self.locked().template().clone())
    }

    #[getter]
    fn parameters(&self) -> PyParameters {
        let prepared = self.locked();
        PyParameters::against(prepared.parameters().clone(), prepared.template())
    }

    /// True when the fused structure was captured and bindings reuse it, false
    /// when every binding re-runs the pass pipeline. Results agree either way.
    #[getter]
    fn reuses_fusion_plan(&self) -> bool {
        self.locked().reuses_fusion_plan()
    }

    fn __repr__(&self) -> String {
        let inner = self.locked();
        format!(
            "PreparedCircuit(num_qubits={}, num_slots={}, reuses_fusion_plan={})",
            inner.template().num_qubits,
            inner.parameters().num_slots(),
            inner.reuses_fusion_plan()
        )
    }
}

type GradientArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

fn pack_gradient_arrays<'py>(
    py: Python<'py>,
    num_slots: usize,
    results: Vec<ExpectationGradient>,
) -> PyPrismResult<GradientArrays<'py>> {
    let rows = results.len();
    let values = results.iter().map(|g| g.value).collect();
    let gradients = results.into_iter().flat_map(|g| g.gradient).collect();
    Ok((
        f64_array(py, values),
        f64_matrix(py, rows, num_slots, gradients)?,
    ))
}

impl PyPreparedCircuit {
    fn gradient_arrays<'py>(
        &self,
        py: Python<'py>,
        results: Vec<ExpectationGradient>,
    ) -> PyPrismResult<GradientArrays<'py>> {
        let num_slots = self.locked().parameters().num_slots();
        pack_gradient_arrays(py, num_slots, results)
    }
}

/// Reusable reverse-mode adjoint gradient handle compiled from a `PreparedCircuit`.
#[pyclass(name = "PreparedAdjoint", module = "prism_q")]
pub struct PyPreparedAdjoint {
    inner: Mutex<PreparedAdjoint>,
}

impl PyPreparedAdjoint {
    fn locked(&self) -> std::sync::MutexGuard<'_, PreparedAdjoint> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PyPreparedAdjoint {
    /// Evaluate `<H>` and its exact gradient at `values`.
    fn evaluate(&self, py: Python<'_>, values: F64Vec) -> PyPrismResult<PyExpectationGradient> {
        let result = py.detach(|| self.locked().evaluate(&values))?;
        Ok(PyExpectationGradient::from(result))
    }

    /// Evaluate `<H>` and its exact gradient on each row of `bindings`.
    /// Returns `(values, gradients)` as 1-D and 2-D `float64` arrays.
    fn evaluate_many<'py>(
        &self,
        py: Python<'py>,
        bindings: &Bound<'py, PyAny>,
    ) -> PyPrismResult<GradientArrays<'py>> {
        let rows = binding_rows(bindings)?;
        let (num_params, results) = py.detach(|| {
            let mut guard = self.locked();
            let num_params = guard.num_params();
            guard.evaluate_many(&rows).map(|res| (num_params, res))
        })?;
        pack_gradient_arrays(py, num_params, results)
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.locked().num_params()
    }

    #[getter]
    fn has_cached_prefix(&self) -> bool {
        self.locked().has_cached_prefix()
    }

    #[getter]
    fn is_real(&self) -> bool {
        self.locked().is_real()
    }

    fn __repr__(&self) -> String {
        let inner = self.locked();
        format!(
            "PreparedAdjoint(num_params={}, has_cached_prefix={}, is_real={})",
            inner.num_params(),
            if inner.has_cached_prefix() {
                "True"
            } else {
                "False"
            },
            if inner.is_real() { "True" } else { "False" }
        )
    }
}

/// Rows of a `float64` matrix, or of any sequence of float sequences.
pub(crate) fn binding_rows(bindings: &Bound<'_, PyAny>) -> PyPrismResult<Vec<Vec<f64>>> {
    if let Ok(array) = bindings.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = array.as_array();
        if let Some(slice) = view.as_slice() {
            let cols = view.ncols();
            if cols == 0 {
                return Ok(vec![Vec::new(); view.nrows()]);
            }
            return Ok(slice.chunks_exact(cols).map(<[f64]>::to_vec).collect());
        }
        return Ok(view.rows().into_iter().map(|row| row.to_vec()).collect());
    }
    bindings
        .extract()
        .map_err(|_| invalid("bindings takes a 2-D float array or a sequence of float rows"))
}
