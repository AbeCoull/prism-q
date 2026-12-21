//! `QecProgram` and `QecCompiledSampler` Python bindings.

use std::borrow::Cow;
use std::sync::Mutex;

use prism_q::{
    PackedShots, QecCircuitNoise, QecCompiledSampler, QecDetectorReference, QecOptions, QecPauli,
    QecProgram, QecRecordRef, ShotLayout, run_qec_program, run_qec_program_reference,
    run_qec_program_with_strategy,
};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::codec::{self};
use crate::error::{PyPrismError, PyPrismResult, invalid};
use crate::gate::PyGate;
use crate::pickle::{Reduced, reduce};

use super::results::*;
use super::*;

pub(super) fn generator_noise(noise: Option<PyQecCircuitNoise>) -> QecCircuitNoise {
    noise.map_or_else(QecCircuitNoise::default, |noise| noise.0)
}

/// A native measurement-record QEC program.
#[pyclass(name = "QecProgram", module = "prism_q")]
pub struct PyQecProgram {
    inner: QecProgram,
}

#[pymethods]
impl PyQecProgram {
    #[new]
    fn new(num_qubits: usize) -> Self {
        Self {
            inner: QecProgram::new(num_qubits),
        }
    }

    /// Parse a native QEC program from text.
    #[staticmethod]
    fn from_text(text: &str) -> PyPrismResult<Self> {
        Ok(Self {
            inner: QecProgram::from_text(text)?,
        })
    }

    /// Parse a circuit in the Stim circuit file format. Accepts a `str` or any object
    /// defining `__str__`.
    #[staticmethod]
    fn from_stim(text: &Bound<'_, PyAny>) -> PyResult<Self> {
        let text = extract_text_or_str(text, "QecProgram.from_stim")?;
        let inner = QecProgram::from_stim(text.to_str()?).map_err(PyPrismError::from)?;
        Ok(Self { inner })
    }

    /// Render the program in the native QEC text format that `from_text` reads.
    fn to_text(&self) -> PyPrismResult<String> {
        Ok(self.inner.to_text()?)
    }

    /// Render the program in the Stim circuit file format that `from_stim` reads.
    fn to_stim(&self) -> PyPrismResult<String> {
        Ok(self.inner.to_stim()?)
    }

    /// Repetition-code Z memory with `distance` data qubits and `rounds` rounds.
    #[staticmethod]
    #[pyo3(signature = (distance, rounds, noise = None))]
    fn repetition_memory(
        distance: usize,
        rounds: usize,
        noise: Option<PyQecCircuitNoise>,
    ) -> PyPrismResult<Self> {
        Ok(Self {
            inner: QecProgram::repetition_memory(distance, rounds, &generator_noise(noise))?,
        })
    }

    /// Rotated surface-code memory in the X or Z logical basis.
    #[staticmethod]
    #[pyo3(signature = (distance, rounds, basis = PyQecBasis::Z, noise = None))]
    fn surface_memory(
        distance: usize,
        rounds: usize,
        basis: PyQecBasis,
        noise: Option<PyQecCircuitNoise>,
    ) -> PyPrismResult<Self> {
        Ok(Self {
            inner: QecProgram::surface_memory(
                distance,
                rounds,
                basis.to_core(),
                &generator_noise(noise),
            )?,
        })
    }

    /// Triangular 6.6.6 color-code memory in the X or Z logical basis, odd distance.
    #[staticmethod]
    #[pyo3(signature = (distance, rounds, basis = PyQecBasis::Z, noise = None))]
    fn color_memory(
        distance: usize,
        rounds: usize,
        basis: PyQecBasis,
        noise: Option<PyQecCircuitNoise>,
    ) -> PyPrismResult<Self> {
        Ok(Self {
            inner: QecProgram::color_memory(
                distance,
                rounds,
                basis.to_core(),
                &generator_noise(noise),
            )?,
        })
    }

    /// `detector_reference` is `"noiseless"`, measuring detectors and observables
    /// against the noiseless reference run, or `"raw"` for the parity of their records.
    #[pyo3(signature = (
        shots,
        seed = 42,
        chunk_size = None,
        keep_measurements = true,
        detector_reference = "noiseless",
    ))]
    fn set_options(
        &mut self,
        shots: usize,
        seed: u64,
        chunk_size: Option<usize>,
        keep_measurements: bool,
        detector_reference: &str,
    ) -> PyPrismResult<()> {
        let detector_reference = match detector_reference {
            "noiseless" => QecDetectorReference::Noiseless,
            "raw" => QecDetectorReference::Raw,
            other => {
                return Err(invalid(format!(
                    "unknown detector_reference `{other}`; expected `noiseless` or `raw`"
                )));
            }
        };
        self.inner.set_options(QecOptions {
            shots,
            seed,
            chunk_size,
            keep_measurements,
            detector_reference,
        });
        Ok(())
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }
    #[getter]
    fn num_measurements(&self) -> usize {
        self.inner.num_measurements()
    }
    #[getter]
    fn num_detectors(&self) -> usize {
        self.inner.num_detectors()
    }
    #[getter]
    fn num_observables(&self) -> usize {
        self.inner.num_observables()
    }

    fn push_gate(&mut self, gate: &PyGate, targets: Vec<usize>) -> PyPrismResult<()> {
        self.inner.push_gate(gate.inner().clone(), &targets)?;
        Ok(())
    }

    /// Reset a qubit to the +1 eigenstate of `basis`.
    fn reset(&mut self, basis: PyQecBasis, qubit: usize) -> PyPrismResult<()> {
        self.inner.reset(basis.to_core(), qubit)?;
        Ok(())
    }

    /// Measure a qubit in `basis`; returns the record index.
    fn measure(&mut self, basis: PyQecBasis, qubit: usize) -> PyPrismResult<usize> {
        Ok(self.inner.measure(basis.to_core(), qubit)?)
    }

    /// Z-basis measurement; returns the record index.
    fn measure_z(&mut self, qubit: usize) -> PyPrismResult<usize> {
        Ok(self.inner.measure_z(qubit)?)
    }

    /// X-basis measurement; returns the record index.
    fn measure_x(&mut self, qubit: usize) -> PyPrismResult<usize> {
        Ok(self.inner.measure_x(qubit)?)
    }

    /// Pauli-product (MPP) measurement from `(basis, qubit)` terms; returns the
    /// record index.
    fn measure_pauli_product(&mut self, terms: Vec<(PyQecBasis, usize)>) -> PyPrismResult<usize> {
        let terms: Vec<QecPauli> = terms
            .into_iter()
            .map(|(basis, qubit)| QecPauli::new(basis.to_core(), qubit))
            .collect();
        Ok(self.inner.measure_pauli_product(&terms)?)
    }

    /// Append a detector over `records`; returns the detector index.
    #[pyo3(signature = (records, coords = None))]
    fn detector(
        &mut self,
        records: Vec<PyRecordRef>,
        coords: Option<Vec<f64>>,
    ) -> PyPrismResult<usize> {
        let refs: Vec<QecRecordRef> = records.iter().map(|r| r.0).collect();
        let coords = coords.unwrap_or_default();
        Ok(self.inner.detector_with_coords(&refs, &coords)?)
    }

    /// Append a detector from lookback distances; returns the detector index.
    fn detector_lookback(&mut self, distances: Vec<usize>) -> PyPrismResult<usize> {
        let refs: Vec<QecRecordRef> = distances
            .into_iter()
            .map(QecRecordRef::lookback)
            .collect::<prism_q::Result<_>>()?;
        Ok(self.inner.detector(&refs)?)
    }

    /// Contribute `records` to logical observable `observable`.
    fn observable_include(
        &mut self,
        observable: usize,
        records: Vec<PyRecordRef>,
    ) -> PyPrismResult<()> {
        let refs: Vec<QecRecordRef> = records.iter().map(|r| r.0).collect();
        self.inner.observable_include(observable, &refs)?;
        Ok(())
    }

    /// Accept a shot only when the parity over `records` matches `expected`.
    fn postselect(&mut self, records: Vec<PyRecordRef>, expected: bool) -> PyPrismResult<()> {
        let refs: Vec<QecRecordRef> = records.iter().map(|r| r.0).collect();
        self.inner.postselect(&refs, expected)?;
        Ok(())
    }

    /// Apply the operations of `body` only in shots where the parity over
    /// `records` equals `expected`. `body` admits gates and resets only, so the
    /// measurement record keeps one layout across shots. `run` samples a body of
    /// Pauli gates; any other body needs `run_reference`.
    fn feedforward(
        &mut self,
        records: Vec<PyRecordRef>,
        expected: bool,
        body: &PyQecProgram,
    ) -> PyPrismResult<()> {
        let refs: Vec<QecRecordRef> = records.iter().map(|r| r.0).collect();
        self.inner
            .feedforward(&refs, expected, body.inner.ops().to_vec())?;
        Ok(())
    }

    /// Append a Pauli-noise annotation on `targets`.
    fn noise(&mut self, channel: &PyQecNoise, targets: Vec<usize>) -> PyPrismResult<()> {
        self.inner.noise(channel.0.clone(), &targets)?;
        Ok(())
    }

    /// Append an `EXP_VAL` op estimating `coefficient * <P>` for the Pauli
    /// product over `(basis, qubit)` terms. The estimates arrive in op order in
    /// `QecSampleResult.expectation_values`.
    #[pyo3(signature = (terms, coefficient = 1.0))]
    fn expectation_value(
        &mut self,
        terms: Vec<(PyQecBasis, usize)>,
        coefficient: f64,
    ) -> PyPrismResult<()> {
        let terms: Vec<QecPauli> = terms
            .into_iter()
            .map(|(basis, qubit)| QecPauli::new(basis.to_core(), qubit))
            .collect();
        self.inner.expectation_value(&terms, coefficient)?;
        Ok(())
    }

    #[getter]
    fn num_expectation_values(&self) -> usize {
        self.inner.num_expectation_values()
    }

    /// Sample the program. When `strategy` is given, route through
    /// `run_qec_program_with_strategy`; otherwise use the default runner.
    #[pyo3(signature = (strategy = None))]
    fn run(
        &self,
        py: Python<'_>,
        strategy: Option<PyQecTStrategy>,
    ) -> PyPrismResult<PyQecSampleResult> {
        let program = &self.inner;
        let result = py.detach(|| match strategy {
            Some(strategy) => run_qec_program_with_strategy(program, strategy.to_core()),
            None => run_qec_program(program),
        })?;
        Ok(PyQecSampleResult { inner: result })
    }

    /// Compile once for repeated sampling through the packed Clifford path, with the
    /// program's seed, chunk size, and detector reference. Measurement records are
    /// dropped unless `keep_measurements`, which only `sample_result` returns.
    #[pyo3(signature = (*, keep_measurements = false))]
    fn compile_sampler(
        &self,
        py: Python<'_>,
        keep_measurements: bool,
    ) -> PyPrismResult<PyQecCompiledSampler> {
        let program = if self.inner.options().keep_measurements == keep_measurements {
            Cow::Borrowed(&self.inner)
        } else {
            let mut program = self.inner.clone();
            program.set_options(QecOptions {
                keep_measurements,
                ..program.options()
            });
            Cow::Owned(program)
        };
        let sampler = py.detach(|| program.compile_sampler())?;
        Ok(PyQecCompiledSampler {
            num_measurements: sampler.num_measurements(),
            num_detectors: sampler.num_detectors(),
            num_observables: sampler.num_observables(),
            inner: Mutex::new(sampler),
        })
    }

    /// Sample through the per-shot statevector reference path, the route that
    /// executes a `feedforward` body with non-Pauli gates or resets. Costs
    /// `O(shots * 2^n)`, so it suits small programs rather than bulk sampling.
    fn run_reference(&self, py: Python<'_>) -> PyPrismResult<PyQecSampleResult> {
        let program = &self.inner;
        let result = py.detach(|| run_qec_program_reference(program))?;
        Ok(PyQecSampleResult { inner: result })
    }

    /// Derive the detector error model from the program's noise annotations,
    /// detectors, and observables.
    fn detector_error_model(&self) -> PyPrismResult<PyDetectorErrorModel> {
        Ok(PyDetectorErrorModel {
            inner: self.inner.detector_error_model()?,
        })
    }

    /// Derive a herald-aware detector error model linking `HERALDED_ERASE` and
    /// `HERALDED_PAULI_CHANNEL_1` sites to their per-shot herald columns.
    fn heralded_detector_error_model(&self) -> PyPrismResult<PyHeraldedDem> {
        Ok(PyHeraldedDem {
            inner: self.inner.heralded_detector_error_model()?,
        })
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        Ok(Self {
            inner: codec::decode_qec_program(data)?,
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let data = codec::encode_qec_program(&slf.borrow().inner)?;
        reduce(slf.as_any(), data)
    }

    fn __repr__(&self) -> String {
        format!(
            "QecProgram(num_qubits={}, measurements={}, detectors={}, observables={})",
            self.inner.num_qubits(),
            self.inner.num_measurements(),
            self.inner.num_detectors(),
            self.inner.num_observables()
        )
    }
}

/// A QEC program compiled once by `QecProgram.compile_sampler`, sampled any number of
/// times without recompiling.
///
/// `seed=None` continues one stream that starts at the program's seed, so a fresh
/// sampler replays it; an explicit seed draws what `run()` draws at that seed. Calls
/// from several threads are serialized.
#[pyclass(name = "QecCompiledSampler", module = "prism_q")]
pub struct PyQecCompiledSampler {
    // The sampler is `Send` but not `Sync`; the lock lets calls release the GIL.
    inner: Mutex<QecCompiledSampler>,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
}

impl PyQecCompiledSampler {
    /// Never held across a call into Python, so poisoning means a panic already
    /// unwound through a method and the sampler state is not worth recovering.
    fn locked(&self) -> std::sync::MutexGuard<'_, QecCompiledSampler> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PyQecCompiledSampler {
    #[getter]
    fn num_measurements(&self) -> usize {
        self.num_measurements
    }
    #[getter]
    fn num_detectors(&self) -> usize {
        self.num_detectors
    }
    #[getter]
    fn num_observables(&self) -> usize {
        self.num_observables
    }

    /// Detector and observable samples of `shots` shots, every shot whether or not
    /// postselection accepts it. Packed rows use the `QecSampleResult.packed_detectors()`
    /// layout and plain rows are bool. Returns `(detectors, observables)`, or with
    /// `separate_observables=False` one array whose columns are the detectors and then
    /// the observables.
    #[pyo3(signature = (shots, *, seed = None, bit_packed = true, separate_observables = true))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
        bit_packed: bool,
        separate_observables: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = py
            .detach(|| self.locked().sample(shots, seed))
            .map_err(PyPrismError::from)?;
        let to_array = |packed: &PackedShots| -> PyPrismResult<Bound<'py, PyAny>> {
            Ok(if bit_packed {
                packed_to_bytes(py, packed)?.into_any()
            } else {
                packed_to_2d(py, packed)?.into_any()
            })
        };
        if separate_observables {
            let detectors = to_array(&result.detectors)?;
            let observables = to_array(&result.observables)?;
            return Ok(PyTuple::new(py, [detectors, observables])?.into_any());
        }
        let joined = py.detach(|| join_columns(result.detectors, &result.observables));
        Ok(to_array(&joined)?)
    }

    /// Sample `shots` shots into a `QecSampleResult`, with postselection counts, logical
    /// errors, heralds, and the measurement records the sampler was compiled to keep.
    #[pyo3(signature = (shots, *, seed = None))]
    fn sample_result(
        &self,
        py: Python<'_>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyPrismResult<PyQecSampleResult> {
        let result = py.detach(|| self.locked().sample(shots, seed))?;
        Ok(PyQecSampleResult { inner: result })
    }

    fn __repr__(&self) -> String {
        format!(
            "QecCompiledSampler(measurements={}, detectors={}, observables={})",
            self.num_measurements, self.num_detectors, self.num_observables
        )
    }
}

/// The columns of `left` followed by those of `right`, over the same shots.
pub(super) fn join_columns(left: PackedShots, right: &PackedShots) -> PackedShots {
    let shots = left.num_shots();
    let columns = left.num_measurements() + right.num_measurements();
    let mut data = match left.layout() {
        ShotLayout::MeasMajor => left.into_data(),
        _ => left.to_meas_major().into_data(),
    };
    match right.layout() {
        ShotLayout::MeasMajor => data.extend_from_slice(right.raw_data()),
        _ => data.extend_from_slice(right.to_meas_major().raw_data()),
    }
    PackedShots::from_meas_major(data, shots, columns)
}
