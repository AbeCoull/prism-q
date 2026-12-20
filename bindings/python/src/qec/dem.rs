//! `DetectorErrorModel` and `HeraldedDem` Python bindings.

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use prism_q::{DetectorErrorModel, HeraldedDem};
use pyo3::prelude::*;

use crate::error::{PyPrismError, PyPrismResult};
use crate::numpy_util::{bool_matrix, f64_array};

use super::results::*;
use super::*;

/// Detector error model derived from a QEC program: independent error
/// mechanisms over the program's detectors and observables.
#[pyclass(name = "DetectorErrorModel", module = "prism_q", frozen)]
pub struct PyDetectorErrorModel {
    pub(super) inner: DetectorErrorModel,
}

#[pymethods]
impl PyDetectorErrorModel {
    /// Parse the common detector error model text format, expanding `repeat` blocks.
    /// Accepts a `str` or any object defining `__str__`.
    #[staticmethod]
    fn from_text(text: &Bound<'_, PyAny>) -> PyResult<Self> {
        let text = extract_text_or_str(text, "DetectorErrorModel.from_text")?;
        let inner = DetectorErrorModel::from_text(text.to_str()?).map_err(PyPrismError::from)?;
        Ok(Self { inner })
    }

    /// Suggested `^` decomposition of each mechanism as lists of `(detectors,
    /// observables)` components, empty for mechanisms without one.
    fn suggested_decompositions(&self) -> Vec<Vec<(Vec<usize>, Vec<usize>)>> {
        self.inner
            .mechanisms()
            .iter()
            .map(|m| m.suggested_decomposition().to_vec())
            .collect()
    }

    #[getter]
    fn num_detectors(&self) -> usize {
        self.inner.num_detectors()
    }
    #[getter]
    fn num_observables(&self) -> usize {
        self.inner.num_observables()
    }
    #[getter]
    fn num_mechanisms(&self) -> usize {
        self.inner.num_mechanisms()
    }

    /// Mechanism probabilities as a `(num_mechanisms,)` float64 array.
    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let probabilities = self
            .inner
            .mechanisms()
            .iter()
            .map(|m| m.probability())
            .collect();
        f64_array(py, probabilities)
    }

    /// Check matrix as a `(num_detectors, num_mechanisms)` bool array:
    /// entry `(d, m)` is true when mechanism `m` flips detector `d`.
    fn detector_matrix<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let cols = self.inner.num_mechanisms();
        let mut flat = vec![false; self.inner.num_detectors() * cols];
        for (mechanism, entry) in self.inner.mechanisms().iter().enumerate() {
            for &detector in entry.detectors() {
                flat[detector * cols + mechanism] = true;
            }
        }
        bool_matrix(py, self.inner.num_detectors(), cols, flat)
    }

    /// Observable flip matrix as a `(num_observables, num_mechanisms)` bool
    /// array: entry `(o, m)` is true when mechanism `m` flips observable `o`.
    fn observable_matrix<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let cols = self.inner.num_mechanisms();
        let mut flat = vec![false; self.inner.num_observables() * cols];
        for (mechanism, entry) in self.inner.mechanisms().iter().enumerate() {
            for &observable in entry.observables() {
                flat[observable * cols + mechanism] = true;
            }
        }
        bool_matrix(py, self.inner.num_observables(), cols, flat)
    }

    /// Coordinates per detector, empty lists for detectors without any.
    fn detector_coords(&self) -> Vec<Vec<f64>> {
        self.inner.detector_coords().to_vec()
    }

    /// Decompose hypergraph mechanisms into graphlike components (at most two
    /// detectors per mechanism); errors when a mechanism has no cover.
    fn decompose_graphlike(&self) -> PyPrismResult<PyDetectorErrorModel> {
        Ok(PyDetectorErrorModel {
            inner: self.inner.decompose_graphlike()?,
        })
    }

    /// Compute the minimum-weight undetectable logical error distance and multiplicity.
    fn effective_distance(&self) -> PyPrismResult<PyEffectiveDistance> {
        Ok(PyEffectiveDistance(self.inner.effective_distance()?))
    }

    /// Compute the leading-order low-`p` logical error rate asymptote under `decoder`.
    fn leading_logical_error_asymptote(
        &self,
        p_scale: f64,
        decoder: &PyMatchingDecoder,
    ) -> PyPrismResult<PyLeadingAsymptote> {
        Ok(PyLeadingAsymptote(
            self.inner
                .leading_logical_error_asymptote(p_scale, &decoder.inner)?,
        ))
    }

    /// Render the model in the common detector error model text format.
    fn to_text(&self) -> String {
        self.inner.to_text()
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        let ctor = slf.get_type().getattr("from_text")?;
        Ok((ctor, (slf.get().inner.to_text(),)))
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectorErrorModel(mechanisms={}, detectors={}, observables={})",
            self.inner.num_mechanisms(),
            self.inner.num_detectors(),
            self.inner.num_observables()
        )
    }
}

/// Circuit effective distance and multiplicity returned by `DetectorErrorModel.effective_distance`.
#[pyclass(name = "EffectiveDistance", module = "prism_q", frozen)]
#[derive(Clone)]
pub struct PyEffectiveDistance(prism_q::EffectiveDistance);

#[pymethods]
impl PyEffectiveDistance {
    #[getter]
    fn distance(&self) -> usize {
        self.0.distance
    }

    #[getter]
    fn multiplicity(&self) -> u64 {
        self.0.multiplicity
    }

    #[getter]
    fn graphlike(&self) -> bool {
        self.0.graphlike
    }

    fn __repr__(&self) -> String {
        format!(
            "EffectiveDistance(distance={}, multiplicity={}, graphlike={})",
            self.0.distance, self.0.multiplicity, self.0.graphlike
        )
    }
}

/// Leading-order low-`p` logical error asymptote returned by `DetectorErrorModel.leading_logical_error_asymptote`.
#[pyclass(name = "LeadingAsymptote", module = "prism_q", frozen)]
#[derive(Clone)]
pub struct PyLeadingAsymptote(prism_q::LeadingAsymptote);

#[pymethods]
impl PyLeadingAsymptote {
    #[getter]
    fn distance(&self) -> usize {
        self.0.distance
    }

    #[getter]
    fn failing_weight(&self) -> usize {
        self.0.failing_weight
    }

    #[getter]
    fn failing_subsets(&self) -> usize {
        self.0.failing_subsets
    }

    #[getter]
    fn chains_evaluated(&self) -> usize {
        self.0.chains_evaluated
    }

    #[getter]
    fn coefficient(&self) -> f64 {
        self.0.coefficient
    }

    fn evaluate(&self, p: f64) -> f64 {
        self.0.evaluate(p)
    }

    fn __repr__(&self) -> String {
        format!(
            "LeadingAsymptote(distance={}, failing_weight={}, coefficient={:.4e})",
            self.0.distance, self.0.failing_weight, self.0.coefficient
        )
    }
}

/// Detector error model augmented with per-herald conditional fault tables.
#[pyclass(name = "HeraldedDem", module = "prism_q", frozen)]
pub struct PyHeraldedDem {
    pub(super) inner: HeraldedDem,
}

#[pymethods]
impl PyHeraldedDem {
    #[getter]
    fn num_detectors(&self) -> usize {
        self.inner.num_detectors()
    }
    #[getter]
    fn num_observables(&self) -> usize {
        self.inner.num_observables()
    }
    #[getter]
    fn num_mechanisms(&self) -> usize {
        self.inner.num_mechanisms()
    }
    #[getter]
    fn num_heralds(&self) -> usize {
        self.inner.num_heralds()
    }

    /// Underlying static marginal detector error model.
    fn static_model(&self) -> PyDetectorErrorModel {
        PyDetectorErrorModel {
            inner: self.inner.static_model().clone(),
        }
    }

    /// Per-mechanism probability when all targeting heralds are 0.
    fn background_probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        f64_array(py, self.inner.background_probabilities().to_vec())
    }

    /// Measurement record index in `QecSampleResult.measurements` for each herald.
    fn herald_records(&self) -> Vec<usize> {
        self.inner.herald_records().to_vec()
    }

    /// CSR offsets into `herald_targets()`, length `num_heralds + 1`.
    fn herald_offsets(&self) -> Vec<u32> {
        self.inner.herald_offsets().to_vec()
    }

    /// `(mechanism_index, conditional_probability)` pairs affected when a herald fires.
    fn herald_targets(&self) -> Vec<(u32, f64)> {
        self.inner.herald_targets().to_vec()
    }

    /// Extract the `(shots, num_heralds)` bool herald matrix from raw measurements.
    fn extract_heralds<'py>(
        &self,
        py: Python<'py>,
        measurements: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let packed = pack_bool_rows(&measurements)?;
        let extracted = py.detach(|| self.inner.extract_heralds(&packed))?;
        packed_to_2d(py, &extracted)
    }

    /// Decompose hypergraph mechanisms into graphlike components while preserving
    /// background probabilities and per-herald conditional targets.
    fn decompose_graphlike(&self) -> PyPrismResult<Self> {
        Ok(Self {
            inner: self.inner.decompose_graphlike()?,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "HeraldedDem(mechanisms={}, detectors={}, observables={}, heralds={})",
            self.inner.num_mechanisms(),
            self.inner.num_detectors(),
            self.inner.num_observables(),
            self.inner.num_heralds()
        )
    }
}
