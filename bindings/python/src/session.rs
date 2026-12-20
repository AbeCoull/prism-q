//! Persistent simulation session and immutable checkpoint bindings.

use std::collections::BTreeMap;
use std::sync::Mutex;

use numpy::{PyArray1, PyArray2};
use prism_q::{BackendKind, Limits, Session, SessionCheckpoint};
use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::backend::PyBackendKind;
use crate::circuit::PyCircuit;
use crate::error::{PyPrismResult, invalid};
use crate::gate::{PyGate, extract_square_complex_matrix};
use crate::limits::PyLimits;
use crate::noise::PyNoiseChannel;
use crate::numpy_util::{complex_array, complex_matrix, f64_array, u64_array};
use crate::sim::{DEFAULT_SEED, Hamiltonian};

fn parse_backend_arg(py: Python<'_>, backend: Option<&Bound<'_, PyAny>>) -> PyResult<BackendKind> {
    let Some(obj) = backend else {
        return Ok(BackendKind::Auto);
    };
    if let Ok(kind) = obj.extract::<PyBackendKind>() {
        return Ok(kind.0);
    }
    if let Ok(name) = obj.extract::<String>() {
        return match name.to_ascii_lowercase().as_str() {
            "auto" => Ok(BackendKind::Auto),
            "statevector" | "state_vector" | "sv" => Ok(BackendKind::Statevector),
            "density_matrix" | "densitymatrix" | "dm" => Ok(BackendKind::DensityMatrix),
            "stabilizer" => Ok(BackendKind::Stabilizer),
            "product_state" | "productstate" | "product" => Ok(BackendKind::ProductState),
            "sparse" => Ok(BackendKind::Sparse),
            "mps" => Ok(BackendKind::Mps { max_bond_dim: 256 }),
            #[cfg(feature = "gpu")]
            "statevector_gpu" | "sv_gpu" | "gpu" => {
                let context = crate::gpu::open_gpu_context(py, 0)?;
                Ok(BackendKind::StatevectorGpu { context })
            }
            #[cfg(feature = "gpu")]
            "density_matrix_gpu" | "dm_gpu" => {
                let context = crate::gpu::open_gpu_context(py, 0)?;
                Ok(BackendKind::DensityMatrixGpu { context })
            }
            #[cfg(not(feature = "gpu"))]
            "statevector_gpu" | "sv_gpu" | "gpu" | "density_matrix_gpu" | "dm_gpu" => {
                let _ = py;
                Err(crate::gpu::unsupported().into())
            }
            other => Err(invalid(format!(
                "unknown session backend {other:?}; expected 'auto', 'statevector', \
                 'density_matrix', 'stabilizer', 'product_state', 'sparse', 'mps', \
                 or a BackendKind instance"
            ))
            .into()),
        };
    }
    Err(invalid("backend must be a string name or a BackendKind instance").into())
}

fn parse_outcome(outcome: &Bound<'_, PyAny>) -> PyPrismResult<bool> {
    if let Ok(b) = outcome.extract::<bool>() {
        return Ok(b);
    }
    if let Ok(v) = outcome.extract::<i64>() {
        return match v {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(invalid(format!(
                "projection outcome must be 0, 1, False, or True, got {other}"
            ))),
        };
    }
    Err(invalid("projection outcome must be 0, 1, False, or True"))
}

/// Immutable, representation-aware snapshot of a `Session`.
#[pyclass(name = "SessionCheckpoint", module = "prism_q", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySessionCheckpoint {
    pub(crate) inner: SessionCheckpoint,
}

#[pymethods]
impl PySessionCheckpoint {
    /// Number of qubits stored in this checkpoint.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Number of classical bits stored in this checkpoint.
    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.inner.num_classical_bits()
    }

    /// Whether the saved state was normalized when checkpointed.
    #[getter]
    fn is_normalized(&self) -> bool {
        self.inner.is_normalized()
    }

    /// Backend representation captured by this checkpoint.
    fn backend(&self) -> String {
        format!("{:?}", self.inner.backend())
    }

    /// Logical memory owned by this checkpoint in bytes.
    fn memory_usage(&self) -> usize {
        self.inner.memory_usage()
    }

    fn __repr__(&self) -> String {
        format!(
            "SessionCheckpoint(num_qubits={}, backend={:?}, memory_usage={})",
            self.inner.num_qubits(),
            self.inner.backend(),
            self.inner.memory_usage()
        )
    }
}

/// Persistent stateful quantum execution session.
///
/// Maintains the active simulation backend, quantum state, RNG stream, and
/// classical register across incremental circuit, gate, unitary, channel,
/// projection, measurement, reset, and checkpoint calls.
#[pyclass(name = "Session", module = "prism_q")]
pub struct PySession {
    inner: Mutex<Option<Session>>,
}

impl PySession {
    fn with_session<R>(&self, f: impl FnOnce(&Session) -> R) -> PyPrismResult<R> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| invalid("session lock poisoned"))?;
        let s = guard
            .as_ref()
            .ok_or_else(|| invalid("session has been closed"))?;
        Ok(f(s))
    }

    fn session_mut(&mut self) -> PyPrismResult<&mut Session> {
        self.inner
            .get_mut()
            .map_err(|_| invalid("session lock poisoned"))?
            .as_mut()
            .ok_or_else(|| invalid("session has been closed"))
    }
}

#[pymethods]
impl PySession {
    #[new]
    #[pyo3(signature = (num_qubits, backend = None, seed = DEFAULT_SEED, limits = None))]
    fn new(
        py: Python<'_>,
        num_qubits: usize,
        backend: Option<&Bound<'_, PyAny>>,
        seed: u64,
        limits: Option<PyRef<'_, PyLimits>>,
    ) -> PyResult<Self> {
        let kind = parse_backend_arg(py, backend)?;
        let lim = limits.map_or_else(Limits::default, |l| l.0);
        let session = py
            .detach(|| Session::with_limits(num_qubits, kind, seed, &lim))
            .map_err(crate::error::PyPrismError)?;
        Ok(Self {
            inner: Mutex::new(Some(session)),
        })
    }

    /// Construct a fresh, independent session from a `SessionCheckpoint`.
    ///
    /// Pass `seed` for an independent RNG stream or `None` to inherit the
    /// checkpoint's saved RNG state.
    #[staticmethod]
    #[pyo3(signature = (checkpoint, seed = None))]
    fn from_checkpoint(
        py: Python<'_>,
        checkpoint: &PySessionCheckpoint,
        seed: Option<u64>,
    ) -> PyPrismResult<Self> {
        let cp = checkpoint.inner.clone();
        let session = py.detach(|| Session::from_checkpoint(&cp, seed))?;
        Ok(Self {
            inner: Mutex::new(Some(session)),
        })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyPrismResult<PyRef<'_, Self>> {
        slf.with_session(|_| ())?;
        Ok(slf)
    }

    #[pyo3(signature = (_exc_type = None, _exc_val = None, _exc_tb = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        if let Ok(slot) = self.inner.get_mut() {
            *slot = None;
        }
        false
    }

    /// Release all Rust-owned simulation state immediately.
    fn close(&mut self) {
        if let Ok(slot) = self.inner.get_mut() {
            *slot = None;
        }
    }

    #[getter]
    fn num_qubits(&self) -> PyPrismResult<usize> {
        self.with_session(Session::num_qubits)
    }

    #[getter]
    fn num_classical_bits(&self) -> PyPrismResult<usize> {
        self.with_session(Session::num_classical_bits)
    }

    #[getter]
    fn classical_results(&self) -> PyPrismResult<Vec<bool>> {
        self.with_session(|s| s.classical_results().to_vec())
    }

    #[getter]
    fn is_normalized(&self) -> PyPrismResult<bool> {
        self.with_session(Session::is_normalized)
    }

    /// Active simulation backend name, for example `"Statevector"`.
    fn backend(&self) -> PyPrismResult<String> {
        self.with_session(|s| format!("{:?}", s.backend()))
    }

    /// Approximate host memory footprint of the active session state in bytes.
    fn memory_usage(&self) -> PyPrismResult<usize> {
        self.with_session(Session::memory_usage)
    }

    /// Apply every instruction in `circuit` to the persistent session state.
    fn apply_circuit(&mut self, py: Python<'_>, circuit: &PyCircuit) -> PyPrismResult<()> {
        let circuit = circuit.inner().clone();
        let session = self.session_mut()?;
        py.detach(|| session.apply_circuit(&circuit))?;
        Ok(())
    }

    /// Apply a single `Gate` on `targets`.
    fn apply_gate(
        &mut self,
        py: Python<'_>,
        gate: &PyGate,
        targets: Vec<usize>,
    ) -> PyPrismResult<()> {
        let gate = gate.inner().clone();
        let session = self.session_mut()?;
        py.detach(|| session.apply_gate(&gate, &targets))?;
        Ok(())
    }

    /// Apply a `2^k x 2^k` complex unitary matrix on `targets` (`targets[0]` = MSB).
    fn apply_unitary(
        &mut self,
        py: Python<'_>,
        matrix: &Bound<'_, PyAny>,
        targets: Vec<usize>,
    ) -> PyPrismResult<()> {
        let (flat, k) = extract_square_complex_matrix(matrix)?;
        if targets.len() != k {
            return Err(crate::error::PyPrismError(prism_q::PrismError::GateArity {
                gate: "unitary".into(),
                expected: k,
                got: targets.len(),
            }));
        }
        let session = self.session_mut()?;
        py.detach(|| session.apply_unitary(flat, &targets))?;
        Ok(())
    }

    /// Apply a `2^k x 2^k` unitary on `targets`, controlled on `controls` taking
    /// `control_values` (`True` for `|1>`, `False` for `|0>`).
    #[pyo3(signature = (matrix, controls, targets, control_values = None))]
    fn apply_controlled_unitary(
        &mut self,
        py: Python<'_>,
        matrix: &Bound<'_, PyAny>,
        controls: Vec<usize>,
        targets: Vec<usize>,
        control_values: Option<Vec<bool>>,
    ) -> PyPrismResult<()> {
        let (flat, k) = extract_square_complex_matrix(matrix)?;
        if targets.len() != k {
            return Err(crate::error::PyPrismError(prism_q::PrismError::GateArity {
                gate: "unitary".into(),
                expected: k,
                got: targets.len(),
            }));
        }
        let values = control_values.unwrap_or_else(|| vec![true; controls.len()]);
        let session = self.session_mut()?;
        py.detach(|| session.apply_controlled_unitary(flat, &controls, &values, &targets))?;
        Ok(())
    }

    /// Apply a CPTP `NoiseChannel` on `targets` using exact mixed-state evolution.
    fn apply_channel(
        &mut self,
        py: Python<'_>,
        channel: &PyNoiseChannel,
        targets: Vec<usize>,
    ) -> PyPrismResult<()> {
        let channel = channel.0.clone();
        let session = self.session_mut()?;
        py.detach(|| session.apply_channel(&channel, &targets))?;
        Ok(())
    }

    /// Apply one stochastic quantum-jump trajectory step of `channel` on `targets`,
    /// returning the sampled Kraus operator index.
    fn apply_channel_trajectory(
        &mut self,
        py: Python<'_>,
        channel: &PyNoiseChannel,
        targets: Vec<usize>,
    ) -> PyPrismResult<usize> {
        let channel = channel.0.clone();
        let session = self.session_mut()?;
        Ok(py.detach(|| session.apply_channel_trajectory(&channel, &targets))?)
    }

    /// Project `qubit` onto computational basis `outcome` (`0`/`False` or `1`/`True`),
    /// returning the outcome probability before projection.
    #[pyo3(signature = (qubit, outcome, normalize = true))]
    fn project(
        &mut self,
        py: Python<'_>,
        qubit: usize,
        outcome: &Bound<'_, PyAny>,
        normalize: bool,
    ) -> PyPrismResult<f64> {
        let outcome = parse_outcome(outcome)?;
        let session = self.session_mut()?;
        Ok(py.detach(|| session.project(qubit, outcome, normalize))?)
    }

    /// Measure `qubit` in the computational basis with collapse, returning `0` or `1`.
    #[pyo3(signature = (qubit, classical_bit = None))]
    fn measure(
        &mut self,
        py: Python<'_>,
        qubit: usize,
        classical_bit: Option<usize>,
    ) -> PyPrismResult<u8> {
        let session = self.session_mut()?;
        let bit = py.detach(|| match classical_bit {
            Some(c) => session.measure_into(qubit, c),
            None => session.measure(qubit),
        })?;
        Ok(u8::from(bit))
    }

    /// Measure each qubit in `qubits` sequentially, returning a list of `0`/`1` outcomes.
    fn measure_qubits(&mut self, py: Python<'_>, qubits: Vec<usize>) -> PyPrismResult<Vec<u8>> {
        let session = self.session_mut()?;
        let bits = py.detach(|| session.measure_qubits(&qubits))?;
        Ok(bits.into_iter().map(u8::from).collect())
    }

    /// Reset `qubit` to `|0>`.
    ///
    /// Applies the exact reset channel on density-matrix sessions and sampled
    /// measurement plus conditional X on pure-state sessions.
    fn reset(&mut self, py: Python<'_>, qubit: usize) -> PyPrismResult<()> {
        let session = self.session_mut()?;
        py.detach(|| session.reset(qubit))?;
        Ok(())
    }

    /// Renormalize the session state in place, returning the squared norm or trace
    /// prior to normalization.
    fn normalize(&mut self, py: Python<'_>) -> PyPrismResult<f64> {
        let session = self.session_mut()?;
        Ok(py.detach(|| session.normalize())?)
    }

    /// Exact computational-basis probabilities (`float64` array of length `2^n`).
    fn probabilities<'py>(&mut self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        let session = self.session_mut()?;
        let probs = py.detach(|| session.probabilities())?;
        Ok(f64_array(py, probs))
    }

    /// Exact expectation value of a `PauliObservable` or list of `(coeff, pauli)` terms.
    fn expectation(&mut self, py: Python<'_>, observable: Hamiltonian<'_>) -> PyPrismResult<f64> {
        let n = self.session_mut()?.num_qubits();
        observable.check_width(n)?;
        let obs = observable.observable()?;
        let session = self.session_mut()?;
        Ok(py.detach(|| session.expectation(&obs))?)
    }

    /// Non-destructive computational-basis sampling (`uint64` array of basis indices).
    #[pyo3(signature = (shots = 1000))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyPrismResult<Bound<'py, PyArray1<u64>>> {
        let session = self.session_mut()?;
        let indices = py.detach(|| session.sample(shots))?;
        let words: Vec<u64> = indices.into_iter().map(|i| i as u64).collect();
        Ok(u64_array(py, words))
    }

    /// Non-destructive computational-basis shot counts as LSB-first bitstrings.
    #[pyo3(signature = (shots = 1000))]
    fn sample_counts(
        &mut self,
        py: Python<'_>,
        shots: usize,
    ) -> PyPrismResult<BTreeMap<String, usize>> {
        let session = self.session_mut()?;
        Ok(py.detach(|| session.sample_counts(shots))?)
    }

    /// Export an owned copy of the pure statevector (`1-D complex128` array).
    fn state_vector<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyPrismResult<Bound<'py, PyArray1<num_complex::Complex64>>> {
        let session = self.session_mut()?;
        let sv = py.detach(|| session.state_vector())?;
        Ok(complex_array(py, sv))
    }

    /// Export an owned copy of the density matrix (`2-D (2^n, 2^n) complex128` array).
    fn density_matrix<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyPrismResult<Bound<'py, PyArray2<num_complex::Complex64>>> {
        let session = self.session_mut()?;
        let dim = 1usize << session.num_qubits();
        let rho = py.detach(|| session.density_matrix())?;
        complex_matrix(py, dim, dim, rho)
    }

    /// Reset the entire quantum state to `|0...0>` and clear classical bits.
    fn reset_all(&mut self, py: Python<'_>) -> PyPrismResult<()> {
        let session = self.session_mut()?;
        py.detach(|| session.reset_all())?;
        Ok(())
    }

    /// Re-seed the session's RNG stream.
    fn reseed(&mut self, seed: u64) -> PyPrismResult<()> {
        self.session_mut()?.reseed(seed);
        Ok(())
    }

    /// Capture an immutable, representation-aware checkpoint of this session.
    fn checkpoint(&mut self, py: Python<'_>) -> PyPrismResult<PySessionCheckpoint> {
        let session = self.session_mut()?;
        let cp = py.detach(|| session.checkpoint())?;
        Ok(PySessionCheckpoint { inner: cp })
    }

    /// Restore this session from `checkpoint`, rewinding the RNG when `restore_rng=True`.
    #[pyo3(signature = (checkpoint, restore_rng = true))]
    fn restore(
        &mut self,
        py: Python<'_>,
        checkpoint: &PySessionCheckpoint,
        restore_rng: bool,
    ) -> PyPrismResult<()> {
        let cp = checkpoint.inner.clone();
        let session = self.session_mut()?;
        py.detach(|| session.restore_with_rng(&cp, restore_rng))?;
        Ok(())
    }

    /// Create an independent branch of this session starting from its current state.
    #[pyo3(signature = (seed = None))]
    fn fork(&mut self, py: Python<'_>, seed: Option<u64>) -> PyPrismResult<Self> {
        let session = self.session_mut()?;
        let forked = py.detach(|| session.fork(seed))?;
        Ok(Self {
            inner: Mutex::new(Some(forked)),
        })
    }

    fn __repr__(&self) -> String {
        match self.inner.lock().ok().and_then(|g| {
            g.as_ref().map(|s| {
                format!(
                    "Session(num_qubits={}, backend={:?}, normalized={})",
                    s.num_qubits(),
                    s.backend(),
                    s.is_normalized()
                )
            })
        }) {
            Some(repr) => repr,
            None => "Session(closed)".into(),
        }
    }
}
