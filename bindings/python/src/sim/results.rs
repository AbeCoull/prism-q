//! Metadata, expectation, gradient, variance, entropy, overlap, and RDM result wrappers.

use num_complex::Complex64;
use numpy::{PyArray1, PyArray2};
use prism_q::{
    BondReport, Exactness, ExpectationGradient, ExpectationJacobian, ExpectationVjp,
    ObservableExpectation, Placement, ReducedDensityMatrix, RunMetadata,
};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PyList, PySlice, PyTuple};

use crate::codec;
use crate::error::PyPrismResult;
use crate::numpy_util::{complex_matrix, f64_array, f64_matrix};
use crate::pickle::{Reduced, reduce};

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
    pub(super) variance: f64,
    pub(super) mean: f64,
    pub(super) metadata: PyRunMetadata,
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
    pub(super) qubits: Vec<usize>,
    pub(super) data: Vec<Complex64>,
    pub(super) purity: f64,
    pub(super) metadata: PyRunMetadata,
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
    pub(super) marginals: Vec<(f64, f64)>,
    pub(super) metadata: PyRunMetadata,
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
    pub(super) values: Vec<f64>,
    pub(super) std_errors: Option<Vec<f64>>,
    pub(super) metadata: PyRunMetadata,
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
pub(super) enum Index<'py> {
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
    pub(super) fidelity: f64,
    pub(super) left: PyRunMetadata,
    pub(super) right: PyRunMetadata,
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
    pub(super) subsystem: Vec<usize>,
    pub(super) entropy: f64,
    pub(super) schmidt_values: Option<Vec<f64>>,
    pub(super) metadata: PyRunMetadata,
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
