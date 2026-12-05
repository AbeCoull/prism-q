//! Native QEC programs: construction, sampling, and packed-shot output.

use std::borrow::Cow;
use std::sync::Mutex;

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use prism_q::{
    BpMethod, BpOsdDecoder, BpOsdOptions, DetectorErrorModel, HeraldedDem, MatchingDecoder,
    OsdMethod, PackedShots, PrismError, QecBasis, QecCircuitNoise, QecCompiledSampler,
    QecDetectorReference, QecNoise, QecObservableEstimate, QecOptions, QecPauli, QecProgram,
    QecRecordRef, QecSampleResult, QecTStrategy, ShotLayout, SplittingEstimate, SplittingLevel,
    SplittingOptions, TesseractDecodeReport, TesseractDecoder, TesseractFallback, TesseractOptions,
    UnionFindDecoder, run_qec_program, run_qec_program_reference, run_qec_program_with_strategy,
};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::codec::{self, Kind, Reader, Writer};
use crate::error::{PyPrismError, PyPrismResult, invalid};
use crate::gate::PyGate;
use crate::numpy_util::{bool_matrix, f64_array, u8_matrix};
use crate::pickle::{Reduced, ReducedMember, reduce, reduce_member};

/// Pauli basis for QEC measurements and resets.
#[pyclass(name = "QecBasis", module = "prism_q", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyQecBasis {
    X,
    Y,
    Z,
}

#[pymethods]
impl PyQecBasis {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<ReducedMember<'py>> {
        let name = match *slf.borrow() {
            PyQecBasis::X => "X",
            PyQecBasis::Y => "Y",
            PyQecBasis::Z => "Z",
        };
        reduce_member(slf.as_any(), name)
    }
}

impl PyQecBasis {
    fn to_core(self) -> QecBasis {
        match self {
            PyQecBasis::X => QecBasis::X,
            PyQecBasis::Y => QecBasis::Y,
            PyQecBasis::Z => QecBasis::Z,
        }
    }
}

/// Strategy for running a QEC program containing `T`/`Tdg` gates or `EXP_VAL`.
#[pyclass(name = "QecTStrategy", module = "prism_q", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyQecTStrategy {
    Auto,
    Reference,
    Camps,
    Spd,
}

#[pymethods]
impl PyQecTStrategy {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<ReducedMember<'py>> {
        let name = match *slf.borrow() {
            PyQecTStrategy::Auto => "Auto",
            PyQecTStrategy::Reference => "Reference",
            PyQecTStrategy::Camps => "Camps",
            PyQecTStrategy::Spd => "Spd",
        };
        reduce_member(slf.as_any(), name)
    }
}

impl PyQecTStrategy {
    fn to_core(self) -> QecTStrategy {
        match self {
            PyQecTStrategy::Auto => QecTStrategy::Auto,
            PyQecTStrategy::Reference => QecTStrategy::Reference,
            PyQecTStrategy::Camps => QecTStrategy::Camps,
            PyQecTStrategy::Spd => QecTStrategy::Spd,
        }
    }
}

/// Reference to a prior measurement record (absolute index or lookback).
#[pyclass(name = "QecRecordRef", module = "prism_q", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyRecordRef(QecRecordRef);

#[pymethods]
impl PyRecordRef {
    /// Absolute measurement record index.
    #[staticmethod]
    fn absolute(index: usize) -> Self {
        Self(QecRecordRef::Absolute(index))
    }

    /// Relative lookback; `lookback(1)` is the most recent record.
    #[staticmethod]
    fn lookback(distance: usize) -> PyPrismResult<Self> {
        Ok(Self(QecRecordRef::lookback(distance)?))
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let mut r = Reader::new(data, Kind::RecordRef)?;
        let record = codec::read_record(&mut r)?;
        r.finish()?;
        Ok(Self(record))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let mut w = Writer::new(Kind::RecordRef);
        codec::write_record(&mut w, &slf.get().0)?;
        reduce(slf.as_any(), w.finish())
    }

    fn __repr__(&self) -> String {
        format!("QecRecordRef({:?})", self.0)
    }
}

/// Noise annotation for a QEC program: Pauli channels and leakage.
#[pyclass(name = "QecNoise", module = "prism_q", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyQecNoise(QecNoise);

#[pymethods]
impl PyQecNoise {
    #[staticmethod]
    fn x_error(p: f64) -> Self {
        Self(QecNoise::XError(p))
    }
    #[staticmethod]
    fn z_error(p: f64) -> Self {
        Self(QecNoise::ZError(p))
    }
    #[staticmethod]
    fn depolarize1(p: f64) -> Self {
        Self(QecNoise::Depolarize1(p))
    }
    #[staticmethod]
    fn depolarize2(p: f64) -> Self {
        Self(QecNoise::Depolarize2(p))
    }
    #[staticmethod]
    fn y_error(p: f64) -> Self {
        Self(QecNoise::YError(p))
    }
    /// X, Y, Z with probabilities `px`, `py`, `pz` per target.
    #[staticmethod]
    fn pauli_channel_1(px: f64, py: f64, pz: f64) -> Self {
        Self(QecNoise::PauliChannel1([px, py, pz]))
    }
    /// Fifteen two-qubit Pauli probabilities per target pair, in the order `IX, IY, IZ,
    /// XI, ..., ZZ` with the first letter on the first target.
    #[staticmethod]
    fn pauli_channel_2(probabilities: [f64; 15]) -> Self {
        Self(QecNoise::PauliChannel2(Box::new(probabilities)))
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let mut r = Reader::new(data, Kind::QecNoise)?;
        let channel = codec::read_qec_noise(&mut r)?;
        r.finish()?;
        Ok(Self(channel))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let mut w = Writer::new(Kind::QecNoise);
        codec::write_qec_noise(&mut w, &slf.get().0)?;
        reduce(slf.as_any(), w.finish())
    }

    /// Per target, an unleaked qubit leaks with probability `p`; each target adds a
    /// herald column.
    #[staticmethod]
    fn leak(p: f64) -> Self {
        Self(QecNoise::Leak(p))
    }
    /// Per target, a leaked qubit returns in a random basis state with probability `p`.
    #[staticmethod]
    fn seep(p: f64) -> Self {
        Self(QecNoise::Seep(p))
    }
    /// Per target pair, leakage spreads from a leaked qubit to its partner with
    /// probability `p`.
    #[staticmethod]
    fn leak_transport(p: f64) -> Self {
        Self(QecNoise::LeakTransport(p))
    }

    fn __repr__(&self) -> String {
        format!("QecNoise({:?})", self.0)
    }
}

/// Circuit-level noise for the memory-experiment generators; a zero rate adds nothing.
#[pyclass(name = "QecCircuitNoise", module = "prism_q", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyQecCircuitNoise(QecCircuitNoise);

#[pymethods]
impl PyQecCircuitNoise {
    #[new]
    #[pyo3(signature = (
        after_clifford_depolarization = 0.0,
        before_measure_flip_probability = 0.0,
        after_reset_flip_probability = 0.0,
        before_round_data_depolarization = 0.0,
    ))]
    fn new(
        after_clifford_depolarization: f64,
        before_measure_flip_probability: f64,
        after_reset_flip_probability: f64,
        before_round_data_depolarization: f64,
    ) -> Self {
        Self(QecCircuitNoise {
            after_clifford_depolarization,
            before_measure_flip_probability,
            after_reset_flip_probability,
            before_round_data_depolarization,
        })
    }

    /// Every term at rate `p`.
    #[staticmethod]
    fn uniform(p: f64) -> Self {
        Self(QecCircuitNoise::uniform(p))
    }

    #[getter]
    fn after_clifford_depolarization(&self) -> f64 {
        self.0.after_clifford_depolarization
    }
    #[getter]
    fn before_measure_flip_probability(&self) -> f64 {
        self.0.before_measure_flip_probability
    }
    #[getter]
    fn after_reset_flip_probability(&self) -> f64 {
        self.0.after_reset_flip_probability
    }
    #[getter]
    fn before_round_data_depolarization(&self) -> f64 {
        self.0.before_round_data_depolarization
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn generator_noise(noise: Option<PyQecCircuitNoise>) -> QecCircuitNoise {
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

    /// Parse a circuit in the Stim circuit file format.
    #[staticmethod]
    fn from_stim(text: &str) -> PyPrismResult<Self> {
        Ok(Self {
            inner: QecProgram::from_stim(text)?,
        })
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
fn join_columns(left: PackedShots, right: &PackedShots) -> PackedShots {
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

/// Detector error model derived from a QEC program: independent error
/// mechanisms over the program's detectors and observables.
#[pyclass(name = "DetectorErrorModel", module = "prism_q", frozen)]
pub struct PyDetectorErrorModel {
    inner: DetectorErrorModel,
}

#[pymethods]
impl PyDetectorErrorModel {
    /// Parse the common detector error model text format, expanding `repeat` blocks.
    #[staticmethod]
    fn from_text(text: &str) -> PyPrismResult<Self> {
        Ok(Self {
            inner: DetectorErrorModel::from_text(text)?,
        })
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

    /// Render the model in the common detector error model text format.
    fn to_text(&self) -> String {
        self.inner.to_text()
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

/// Detector error model augmented with per-herald conditional fault tables.
#[pyclass(name = "HeraldedDem", module = "prism_q", frozen)]
pub struct PyHeraldedDem {
    inner: HeraldedDem,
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

/// Union-find decoder over a graphlike detector error model: predicts
/// observable flips from detector samples.
#[pyclass(name = "UnionFindDecoder", module = "prism_q", frozen)]
pub struct PyUnionFindDecoder {
    inner: UnionFindDecoder,
}

#[pymethods]
impl PyUnionFindDecoder {
    /// Compile a decoder from a graphlike model (at most two detectors per
    /// mechanism; apply `decompose_graphlike` first when needed).
    #[new]
    fn new(model: &PyDetectorErrorModel) -> PyPrismResult<Self> {
        Ok(Self {
            inner: UnionFindDecoder::from_model(&model.inner)?,
        })
    }

    /// Compile a herald-aware union-find decoder from a graphlike `HeraldedDem`.
    #[staticmethod]
    fn from_heralded_model(dem: &PyHeraldedDem) -> PyPrismResult<Self> {
        Ok(Self {
            inner: UnionFindDecoder::from_heralded_model(&dem.inner)?,
        })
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
    fn num_heralds(&self) -> usize {
        self.inner.num_heralds()
    }

    /// Decode a `(shots, num_detectors)` bool array of detector samples into
    /// a `(shots, num_observables)` bool array of predicted observable flips.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let packed = pack_bool_rows(&detectors)?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode detector rows in the `QecSampleResult.packed_detectors()` layout
    /// into predicted observable flips in the same layout.
    fn decode_packed<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_bytes(py, &decoded)
    }

    /// Decode `(shots, num_detectors)` bool detector samples using per-shot
    /// `(shots, num_heralds)` bool heralds.
    fn decode_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
        heralds: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let dets = pack_bool_rows(&detectors)?;
        let hers = pack_bool_rows(&heralds)?;
        let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode packed detector and herald rows into packed predicted observable flips.
    fn decode_packed_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        heralds: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
        let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
        packed_to_bytes(py, &decoded)
    }

    /// Fraction of shots whose predicted flips differ from `observables` in any
    /// observable. Both arrays are bool rows, or both are packed in the
    /// `packed_detectors()` layout.
    fn logical_error_rate<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let detectors = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let observables = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate(&detectors, &observables))?)
    }

    /// Fraction of shots whose herald-aware predicted flips differ from `observables`.
    fn logical_error_rate_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        heralds: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
        let obs = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate_heralded(&dets, &hers, &obs))?)
    }

    /// Estimate the logical error rate under `model` via Bravyi-Vargo
    /// multilevel splitting.
    #[pyo3(signature = (model, options = None))]
    fn estimate_logical_error_rate_splitting(
        &self,
        py: Python<'_>,
        model: &PyDetectorErrorModel,
        options: Option<PySplittingOptions>,
    ) -> PyPrismResult<PySplittingEstimate> {
        let options = options.map_or_else(SplittingOptions::default, |o| o.0);
        let estimate = py.detach(|| {
            self.inner
                .estimate_logical_error_rate_splitting(&model.inner, &options)
        })?;
        Ok(PySplittingEstimate { inner: estimate })
    }

    fn __repr__(&self) -> String {
        format!(
            "UnionFindDecoder(detectors={}, observables={})",
            self.inner.num_detectors(),
            self.inner.num_observables()
        )
    }
}

/// Exact minimum-weight perfect matching decoder over a graphlike detector
/// error model: predicts observable flips from detector samples.
#[pyclass(name = "MatchingDecoder", module = "prism_q", frozen)]
pub struct PyMatchingDecoder {
    inner: MatchingDecoder,
}

#[pymethods]
impl PyMatchingDecoder {
    /// Compile a decoder from a graphlike model (at most two detectors per
    /// mechanism; apply `decompose_graphlike` first when needed).
    #[new]
    fn new(model: &PyDetectorErrorModel) -> PyPrismResult<Self> {
        Ok(Self {
            inner: MatchingDecoder::from_model(&model.inner)?,
        })
    }

    /// Compile a herald-aware MWPM decoder from a graphlike `HeraldedDem`.
    #[staticmethod]
    fn from_heralded_model(dem: &PyHeraldedDem) -> PyPrismResult<Self> {
        Ok(Self {
            inner: MatchingDecoder::from_heralded_model(&dem.inner)?,
        })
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
    fn num_heralds(&self) -> usize {
        self.inner.num_heralds()
    }

    /// Decode a `(shots, num_detectors)` bool array of detector samples into
    /// a `(shots, num_observables)` bool array of predicted observable flips.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let packed = pack_bool_rows(&detectors)?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode detector rows in the `QecSampleResult.packed_detectors()` layout
    /// into predicted observable flips in the same layout.
    fn decode_packed<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_bytes(py, &decoded)
    }

    /// Decode `(shots, num_detectors)` bool detector samples using per-shot
    /// `(shots, num_heralds)` bool heralds.
    fn decode_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
        heralds: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let dets = pack_bool_rows(&detectors)?;
        let hers = pack_bool_rows(&heralds)?;
        let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode packed detector and herald rows into packed predicted observable flips.
    fn decode_packed_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        heralds: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
        let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
        packed_to_bytes(py, &decoded)
    }

    /// Fraction of shots whose predicted flips differ from `observables` in any
    /// observable. Both arrays are bool rows, or both are packed in the
    /// `packed_detectors()` layout.
    fn logical_error_rate<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let detectors = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let observables = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate(&detectors, &observables))?)
    }

    /// Fraction of shots whose herald-aware predicted flips differ from `observables`.
    fn logical_error_rate_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        heralds: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
        let obs = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate_heralded(&dets, &hers, &obs))?)
    }

    /// Estimate the logical error rate under `model` via Bravyi-Vargo
    /// multilevel splitting.
    #[pyo3(signature = (model, options = None))]
    fn estimate_logical_error_rate_splitting(
        &self,
        py: Python<'_>,
        model: &PyDetectorErrorModel,
        options: Option<PySplittingOptions>,
    ) -> PyPrismResult<PySplittingEstimate> {
        let options = options.map_or_else(SplittingOptions::default, |o| o.0);
        let estimate = py.detach(|| {
            self.inner
                .estimate_logical_error_rate_splitting(&model.inner, &options)
        })?;
        Ok(PySplittingEstimate { inner: estimate })
    }

    fn __repr__(&self) -> String {
        format!(
            "MatchingDecoder(detectors={}, observables={})",
            self.inner.num_detectors(),
            self.inner.num_observables()
        )
    }
}

fn parse_bp_osd_options(
    max_iterations: usize,
    bp_method: &str,
    min_sum_scaling: f64,
    osd_method: &str,
    osd_order: usize,
) -> PyPrismResult<BpOsdOptions> {
    let bp_method = match bp_method {
        "min_sum" => BpMethod::MinSum {
            scaling: min_sum_scaling,
        },
        "product_sum" => BpMethod::ProductSum,
        other => {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "unknown bp_method `{other}`; expected `min_sum` or `product_sum`"
                ),
            }
            .into());
        }
    };
    let osd_method = match osd_method {
        "osd0" => OsdMethod::Zero,
        "cs" => OsdMethod::CombinationSweep { order: osd_order },
        "exhaustive" => OsdMethod::Exhaustive { order: osd_order },
        other => {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "unknown osd_method `{other}`; expected `osd0`, `cs`, or `exhaustive`"
                ),
            }
            .into());
        }
    };
    Ok(BpOsdOptions {
        max_iterations,
        bp_method,
        osd_method,
    })
}

/// Belief propagation with ordered-statistics post-processing over any
/// detector error model, hypergraph mechanisms included.
#[pyclass(name = "BpOsdDecoder", module = "prism_q", frozen)]
pub struct PyBpOsdDecoder {
    inner: BpOsdDecoder,
}

#[pymethods]
impl PyBpOsdDecoder {
    /// Compile a decoder. `bp_method` is `"min_sum"` (messages scaled by
    /// `min_sum_scaling`) or `"product_sum"`; `osd_method` is `"osd0"`,
    /// `"cs"` (combination sweep), or `"exhaustive"`, searching `osd_order`
    /// free columns.
    #[new]
    #[pyo3(signature = (
        model,
        *,
        max_iterations = 30,
        bp_method = "min_sum",
        min_sum_scaling = 0.625,
        osd_method = "cs",
        osd_order = 7,
        localized_statistics = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &PyDetectorErrorModel,
        max_iterations: usize,
        bp_method: &str,
        min_sum_scaling: f64,
        osd_method: &str,
        osd_order: usize,
        localized_statistics: bool,
    ) -> PyPrismResult<Self> {
        let options = parse_bp_osd_options(
            max_iterations,
            bp_method,
            min_sum_scaling,
            osd_method,
            osd_order,
        )?;
        Ok(Self {
            inner: BpOsdDecoder::with_options(&model.inner, options)?
                .with_localized_statistics(localized_statistics),
        })
    }

    /// Compile a herald-aware BP+OSD (or BP+LSD) decoder from a `HeraldedDem`.
    #[staticmethod]
    #[pyo3(signature = (
        dem,
        *,
        max_iterations = 30,
        bp_method = "min_sum",
        min_sum_scaling = 0.625,
        osd_method = "cs",
        osd_order = 7,
        localized_statistics = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_heralded_model(
        dem: &PyHeraldedDem,
        max_iterations: usize,
        bp_method: &str,
        min_sum_scaling: f64,
        osd_method: &str,
        osd_order: usize,
        localized_statistics: bool,
    ) -> PyPrismResult<Self> {
        let options = parse_bp_osd_options(
            max_iterations,
            bp_method,
            min_sum_scaling,
            osd_method,
            osd_order,
        )?;
        Ok(Self {
            inner: BpOsdDecoder::with_heralded_options(&dem.inner, options)?
                .with_localized_statistics(localized_statistics),
        })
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
    fn num_heralds(&self) -> usize {
        self.inner.num_heralds()
    }
    #[getter]
    fn localized_statistics(&self) -> bool {
        self.inner.localized_statistics()
    }

    /// Decode a `(shots, num_detectors)` bool array of detector samples into
    /// a `(shots, num_observables)` bool array of predicted observable flips.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let packed = pack_bool_rows(&detectors)?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode detector rows in the `QecSampleResult.packed_detectors()` layout
    /// into predicted observable flips in the same layout.
    fn decode_packed<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_bytes(py, &decoded)
    }

    /// Decode `(shots, num_detectors)` bool detector samples using per-shot
    /// `(shots, num_heralds)` bool heralds.
    fn decode_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
        heralds: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let dets = pack_bool_rows(&detectors)?;
        let hers = pack_bool_rows(&heralds)?;
        let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode packed detector and herald rows into packed predicted observable flips.
    fn decode_packed_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        heralds: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
        let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
        packed_to_bytes(py, &decoded)
    }

    /// Fraction of shots whose predicted flips differ from `observables` in any
    /// observable. Both arrays are bool rows, or both are packed in the
    /// `packed_detectors()` layout.
    fn logical_error_rate<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let detectors = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let observables = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate(&detectors, &observables))?)
    }

    /// Fraction of shots whose herald-aware predicted flips differ from `observables`.
    fn logical_error_rate_heralded<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        heralds: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
        let obs = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate_heralded(&dets, &hers, &obs))?)
    }

    /// Estimate the logical error rate under `model` via Bravyi-Vargo
    /// multilevel splitting.
    #[pyo3(signature = (model, options = None))]
    fn estimate_logical_error_rate_splitting(
        &self,
        py: Python<'_>,
        model: &PyDetectorErrorModel,
        options: Option<PySplittingOptions>,
    ) -> PyPrismResult<PySplittingEstimate> {
        let options = options.map_or_else(SplittingOptions::default, |o| o.0);
        let estimate = py.detach(|| {
            self.inner
                .estimate_logical_error_rate_splitting(&model.inner, &options)
        })?;
        Ok(PySplittingEstimate { inner: estimate })
    }

    fn __repr__(&self) -> String {
        format!(
            "BpOsdDecoder(detectors={}, observables={})",
            self.inner.num_detectors(),
            self.inner.num_observables()
        )
    }
}

/// Batch decode output and search diagnostics returned by
/// `TesseractDecoder.decode_detailed`.
#[pyclass(name = "TesseractDecodeReport", module = "prism_q", frozen)]
pub struct PyTesseractDecodeReport {
    inner: TesseractDecodeReport,
}

#[pymethods]
impl PyTesseractDecodeReport {
    /// Predicted observable flips as a `(shots, num_observables)` bool array.
    #[getter]
    fn predictions<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        packed_to_2d(py, &self.inner.predictions)
    }

    /// Predicted observable flips in the `QecSampleResult.packed_observables()` layout.
    fn packed_predictions<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        packed_to_bytes(py, &self.inner.predictions)
    }

    #[getter]
    fn low_confidence_count(&self) -> usize {
        self.inner.low_confidence_count
    }

    #[getter]
    fn fallback_count(&self) -> usize {
        self.inner.fallback_count
    }

    #[getter]
    fn total_node_expansions(&self) -> usize {
        self.inner.total_node_expansions
    }

    fn __repr__(&self) -> String {
        format!(
            "TesseractDecodeReport(shots={}, low_confidence_count={}, fallback_count={}, \
             total_node_expansions={})",
            self.inner.predictions.num_shots(),
            self.inner.low_confidence_count,
            self.inner.fallback_count,
            self.inner.total_node_expansions
        )
    }
}

/// A* shortest-path maximum-likelihood hypergraph decoder (Tesseract) over any
/// detector error model, hypergraph mechanisms included.
#[pyclass(name = "TesseractDecoder", module = "prism_q", frozen)]
pub struct PyTesseractDecoder {
    inner: TesseractDecoder,
}

#[pymethods]
impl PyTesseractDecoder {
    /// Compile a Tesseract decoder. `fallback` is `"none"`, `"bposd"`, or `"bplsd"`.
    #[new]
    #[pyo3(signature = (
        model,
        *,
        det_beam = Some(10),
        pqlimit = Some(50_000),
        no_revisit_dets = true,
        num_det_orders = 1,
        fallback = "none",
    ))]
    fn new(
        model: &PyDetectorErrorModel,
        det_beam: Option<usize>,
        pqlimit: Option<usize>,
        no_revisit_dets: bool,
        num_det_orders: usize,
        fallback: &str,
    ) -> PyPrismResult<Self> {
        let fallback = match fallback {
            "none" => TesseractFallback::None,
            "bposd" => TesseractFallback::BpOsd(BpOsdOptions::default()),
            "bplsd" => TesseractFallback::BpLsd(BpOsdOptions::default()),
            other => {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "unknown fallback `{other}`; expected `none`, `bposd`, or `bplsd`"
                    ),
                }
                .into());
            }
        };
        let options = TesseractOptions {
            det_beam,
            pqlimit,
            no_revisit_dets,
            num_det_orders,
            fallback,
        };
        Ok(Self {
            inner: TesseractDecoder::with_options(&model.inner, options)?,
        })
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
    fn det_beam(&self) -> Option<usize> {
        self.inner.options().det_beam
    }
    #[getter]
    fn pqlimit(&self) -> Option<usize> {
        self.inner.options().pqlimit
    }
    #[getter]
    fn no_revisit_dets(&self) -> bool {
        self.inner.options().no_revisit_dets
    }
    #[getter]
    fn num_det_orders(&self) -> usize {
        self.inner.options().num_det_orders
    }

    /// Decode a `(shots, num_detectors)` bool array of detector samples into
    /// a `(shots, num_observables)` bool array of predicted observable flips.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        detectors: PyReadonlyArray2<'py, bool>,
    ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let packed = pack_bool_rows(&detectors)?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_2d(py, &decoded)
    }

    /// Decode detector rows in the `QecSampleResult.packed_detectors()` layout
    /// into predicted observable flips in the same layout.
    fn decode_packed<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
    ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
        packed_to_bytes(py, &decoded)
    }

    /// Decode bool or packed detector rows and return a `TesseractDecodeReport`
    /// with predictions and search diagnostics.
    fn decode_detailed<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
    ) -> PyPrismResult<PyTesseractDecodeReport> {
        let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let report = py.detach(|| self.inner.decode_batch_detailed(&packed))?;
        Ok(PyTesseractDecodeReport { inner: report })
    }

    /// Fraction of shots whose predicted flips differ from `observables` in any
    /// observable. Both arrays are bool rows, or both are packed in the
    /// `packed_detectors()` layout.
    fn logical_error_rate<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
    ) -> PyPrismResult<f64> {
        let detectors = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let observables = pack_rows(observables, self.inner.num_observables(), "observables")?;
        Ok(py.detach(|| self.inner.logical_error_rate(&detectors, &observables))?)
    }

    /// Estimate the logical error rate under `model` via Bravyi-Vargo
    /// multilevel splitting.
    #[pyo3(signature = (model, options = None))]
    fn estimate_logical_error_rate_splitting(
        &self,
        py: Python<'_>,
        model: &PyDetectorErrorModel,
        options: Option<PySplittingOptions>,
    ) -> PyPrismResult<PySplittingEstimate> {
        let options = options.map_or_else(SplittingOptions::default, |o| o.0);
        let estimate = py.detach(|| {
            self.inner
                .estimate_logical_error_rate_splitting(&model.inner, &options)
        })?;
        Ok(PySplittingEstimate { inner: estimate })
    }

    fn __repr__(&self) -> String {
        format!(
            "TesseractDecoder(detectors={}, observables={})",
            self.inner.num_detectors(),
            self.inner.num_observables()
        )
    }
}

/// Configuration for Bravyi-Vargo Metropolis-Hastings multilevel splitting.
#[pyclass(
    name = "SplittingOptions",
    module = "prism_q",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySplittingOptions(SplittingOptions);

#[pymethods]
impl PySplittingOptions {
    #[new]
    #[pyo3(signature = (
        seed = 42,
        top_level_shots = 8_000,
        num_walkers = 8,
        burn_steps = 1_500,
        sample_steps = 4_000,
        thin = 10,
        initial_scale = None,
    ))]
    fn new(
        seed: u64,
        top_level_shots: usize,
        num_walkers: usize,
        burn_steps: usize,
        sample_steps: usize,
        thin: usize,
        initial_scale: Option<f64>,
    ) -> Self {
        Self(SplittingOptions {
            seed,
            top_level_shots,
            num_walkers,
            burn_steps,
            sample_steps,
            thin,
            initial_scale,
        })
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.0.seed
    }
    #[getter]
    fn top_level_shots(&self) -> usize {
        self.0.top_level_shots
    }
    #[getter]
    fn num_walkers(&self) -> usize {
        self.0.num_walkers
    }
    #[getter]
    fn burn_steps(&self) -> usize {
        self.0.burn_steps
    }
    #[getter]
    fn sample_steps(&self) -> usize {
        self.0.sample_steps
    }
    #[getter]
    fn thin(&self) -> usize {
        self.0.thin
    }
    #[getter]
    fn initial_scale(&self) -> Option<f64> {
        self.0.initial_scale
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Summary of one noise-scale level in a multilevel splitting ladder.
#[pyclass(
    name = "SplittingLevel",
    module = "prism_q",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySplittingLevel(SplittingLevel);

#[pymethods]
impl PySplittingLevel {
    #[getter]
    fn scale(&self) -> f64 {
        self.0.scale
    }
    #[getter]
    fn ratio(&self) -> f64 {
        self.0.ratio
    }
    #[getter]
    fn cumulative_rate(&self) -> f64 {
        self.0.cumulative_rate
    }
    #[getter]
    fn mean_weight(&self) -> f64 {
        self.0.mean_weight
    }
    #[getter]
    fn acceptance_rate(&self) -> f64 {
        self.0.acceptance_rate
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Logical error rate estimate produced by multilevel splitting.
#[pyclass(name = "SplittingEstimate", module = "prism_q", frozen, eq)]
#[derive(PartialEq)]
pub struct PySplittingEstimate {
    inner: SplittingEstimate,
}

#[pymethods]
impl PySplittingEstimate {
    #[getter]
    fn logical_error_rate(&self) -> f64 {
        self.inner.logical_error_rate
    }
    #[getter]
    fn log10_error_rate(&self) -> f64 {
        self.inner.log10_error_rate
    }
    #[getter]
    fn standard_error(&self) -> f64 {
        self.inner.standard_error
    }
    #[getter]
    fn relative_error(&self) -> f64 {
        self.inner.relative_error
    }
    #[getter]
    fn total_decoder_calls(&self) -> usize {
        self.inner.total_decoder_calls
    }
    #[getter]
    fn levels(&self) -> Vec<PySplittingLevel> {
        self.inner
            .levels
            .iter()
            .copied()
            .map(PySplittingLevel)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "SplittingEstimate(logical_error_rate={:.6e}, log10_error_rate={:.3}, \
             relative_error={:.4}, levels={}, total_decoder_calls={})",
            self.inner.logical_error_rate,
            self.inner.log10_error_rate,
            self.inner.relative_error,
            self.inner.levels.len(),
            self.inner.total_decoder_calls
        )
    }
}

/// Pack a `(shots, columns)` bool array into shot-major words.
fn pack_bool_rows(array: &PyReadonlyArray2<'_, bool>) -> PyPrismResult<PackedShots> {
    let array = array.as_array();
    let shots = array.nrows();
    let columns = array.ncols();
    let m_words = columns.div_ceil(64);
    let mut data = vec![0u64; shots * m_words];
    for (shot, row) in array.outer_iter().enumerate() {
        let base = shot * m_words;
        for (column, &bit) in row.iter().enumerate() {
            if bit {
                data[base + column / 64] |= 1u64 << (column % 64);
            }
        }
    }
    Ok(PackedShots::try_from_shot_major(data, shots, columns)?)
}

/// Pack a bool `(shots, columns)` array, or take a `uint8` one already in the
/// `packed_to_bytes` layout, whose width alone cannot carry the column count.
fn pack_rows(array: &Bound<'_, PyAny>, columns: usize, what: &str) -> PyPrismResult<PackedShots> {
    if let Ok(bools) = array.extract::<PyReadonlyArray2<'_, bool>>() {
        return pack_bool_rows(&bools);
    }
    let Ok(bytes) = array.extract::<PyReadonlyArray2<'_, u8>>() else {
        return Err(invalid(format!(
            "{what} must be a 2-D bool array or a 2-D uint8 array of packed rows"
        )));
    };
    let bytes = bytes.as_array();
    let (shots, width) = bytes.dim();
    let row_bytes = columns.div_ceil(8);
    if width != row_bytes {
        return Err(invalid(format!(
            "packed {what} rows hold {width} bytes; {columns} columns pack into {row_bytes}"
        )));
    }
    let m_words = columns.div_ceil(64);
    let mut data = vec![0u64; shots * m_words];
    for (shot, row) in bytes.outer_iter().enumerate() {
        for (index, &byte) in row.iter().enumerate() {
            data[shot * m_words + index / 8] |= u64::from(byte) << (8 * (index % 8));
        }
    }
    Ok(PackedShots::try_from_shot_major(data, shots, columns)?)
}

/// One `EXP_VAL` op or one observable, estimated over the accepted shots.
#[pyclass(name = "QecObservableEstimate", module = "prism_q", frozen)]
pub struct PyQecObservableEstimate(QecObservableEstimate);

#[pymethods]
impl PyQecObservableEstimate {
    #[getter]
    fn mean(&self) -> f64 {
        self.0.mean
    }

    /// Per-shot sample variance, or the squared truncation weight on an
    /// analytical route (0.0 when exact).
    #[getter]
    fn variance(&self) -> f64 {
        self.0.variance
    }

    /// Shots that contributed, postselection rejections excluded.
    #[getter]
    fn num_shots(&self) -> usize {
        self.0.num_shots
    }

    fn __repr__(&self) -> String {
        format!(
            "QecObservableEstimate(mean={}, variance={}, num_shots={})",
            self.0.mean, self.0.variance, self.0.num_shots
        )
    }
}

fn estimates(values: &Option<Vec<QecObservableEstimate>>) -> Option<Vec<PyQecObservableEstimate>> {
    values.as_ref().map(|values| {
        values
            .iter()
            .copied()
            .map(PyQecObservableEstimate)
            .collect()
    })
}

/// Result of sampling a QEC program.
#[pyclass(name = "QecSampleResult", module = "prism_q")]
pub struct PyQecSampleResult {
    inner: QecSampleResult,
}

/// The z-score of a two-sided 95 percent interval.
const WILSON_95: f64 = 1.959963984540054;

/// Byte value to its eight bits, least significant first.
const BYTE_BITS: [[bool; 8]; 256] = {
    let mut table = [[false; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut bit = 0;
        while bit < 8 {
            table[byte][bit] = (byte >> bit) & 1 == 1;
            bit += 1;
        }
        byte += 1;
    }
    table
};

/// Write the low `out.len()` bits of `word` into `out`, bit 0 first.
fn unpack_word(word: u64, out: &mut [bool]) {
    let full = out.len() / 8;
    let (bytes, tail) = out.split_at_mut(full * 8);
    for (chunk, byte) in bytes
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(word.to_le_bytes())
    {
        chunk.copy_from_slice(&BYTE_BITS[byte as usize]);
    }
    for (bit, slot) in tail.iter_mut().enumerate() {
        *slot = (word >> (full * 8 + bit)) & 1 != 0;
    }
}

pub(crate) fn packed_to_2d<'py>(
    py: Python<'py>,
    packed: &PackedShots,
) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
    let n_shots = packed.num_shots();
    let n_meas = packed.num_measurements();
    let flat = py.detach(|| {
        let mut flat = vec![false; n_shots * n_meas];
        if n_meas > 0 {
            let converted;
            let rows = match packed.layout() {
                ShotLayout::ShotMajor => packed,
                _ => {
                    converted = packed.to_shot_major();
                    &converted
                }
            };
            for (shot, row) in flat.chunks_exact_mut(n_meas).enumerate() {
                for (&word, bits) in rows.shot_words(shot).iter().zip(row.chunks_mut(64)) {
                    unpack_word(word, bits);
                }
            }
        }
        flat
    });
    bool_matrix(py, n_shots, n_meas, flat)
}

/// Repack shot-major as `(shots, ceil(n / 8))` bytes: record `j` is bit `j % 8` of
/// byte `j / 8`, and the padding bits of the last byte are clear.
pub(crate) fn packed_to_bytes<'py>(
    py: Python<'py>,
    packed: &PackedShots,
) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
    let flat = py.detach(|| packed.to_shot_major_bytes());
    u8_matrix(
        py,
        packed.num_shots(),
        packed.num_measurements().div_ceil(8),
        flat,
    )
}

#[pymethods]
impl PyQecSampleResult {
    #[getter]
    fn total_shots(&self) -> usize {
        self.inner.total_shots
    }
    #[getter]
    fn accepted_shots(&self) -> usize {
        self.inner.accepted_shots
    }
    #[getter]
    fn discarded_shots(&self) -> usize {
        self.inner.discarded_shots
    }
    #[getter]
    fn logical_errors(&self) -> Vec<u64> {
        self.inner.logical_errors.clone()
    }

    /// Per-observable logical-error rate among accepted shots.
    fn logical_error_rates(&self) -> Vec<f64> {
        self.inner.logical_error_rates()
    }

    /// Fraction of shots accepted after postselection.
    fn survivor_rate(&self) -> f64 {
        self.inner.survivor_rate()
    }

    /// Wilson score interval `(low, high)` for `survivor_rate()`; the default
    /// `z_score` gives a two-sided 95 percent interval.
    #[pyo3(signature = (z_score = WILSON_95))]
    fn survivor_rate_wilson_interval(&self, z_score: f64) -> (f64, f64) {
        self.inner.survivor_rate_wilson_interval(z_score)
    }

    /// Wilson score intervals for `logical_error_rates()`, one per observable.
    #[pyo3(signature = (z_score = WILSON_95))]
    fn logical_error_rate_wilson_intervals(&self, z_score: f64) -> Vec<(f64, f64)> {
        self.inner.logical_error_rate_wilson_intervals(z_score)
    }

    /// One estimate per `EXP_VAL` op in op order, each scaled by its coefficient;
    /// `None` when the program has none.
    #[getter]
    fn expectation_values(&self) -> Option<Vec<PyQecObservableEstimate>> {
        estimates(&self.inner.expectation_values)
    }

    /// Per-observable `<1 - 2 * parity>` estimates from a weighted or analytical
    /// T strategy; `None` when only bit counts exist.
    #[getter]
    fn observable_expectations(&self) -> Option<Vec<PyQecObservableEstimate>> {
        estimates(&self.inner.observable_expectations)
    }

    /// Detector records as a `(shots, num_detectors)` bool array.
    #[getter]
    fn detectors<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        packed_to_2d(py, &self.inner.detectors)
    }

    /// Observable records as a `(shots, num_observables)` bool array.
    #[getter]
    fn observables<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        packed_to_2d(py, &self.inner.observables)
    }

    /// Raw measurement records as a `(shots, num_measurements)` bool array
    /// (empty rows when `keep_measurements` is false).
    #[getter]
    fn measurements<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        packed_to_2d(py, &self.inner.measurements)
    }

    /// Detector records as `(shots, ceil(num_detectors / 8))` uint8 in little bit
    /// order, the layout `np.unpackbits(..., bitorder="little")` reverses.
    fn packed_detectors<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        packed_to_bytes(py, &self.inner.detectors)
    }

    /// Observable records in the `packed_detectors` layout.
    fn packed_observables<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        packed_to_bytes(py, &self.inner.observables)
    }

    /// Measurement records in the `packed_detectors` layout.
    fn packed_measurements<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        packed_to_bytes(py, &self.inner.measurements)
    }

    /// Erasure heralds as a `(shots, num_heralds)` bool array, one column per `LEAK`
    /// target or per `HERALDED_ERASE` / `HERALDED_PAULI_CHANNEL_1` op in program order;
    /// `None` for programs with neither leakage nor heralded channels.
    #[getter]
    fn heralds<'py>(&self, py: Python<'py>) -> PyPrismResult<Option<Bound<'py, PyArray2<bool>>>> {
        self.inner
            .heralds
            .as_ref()
            .map(|heralds| packed_to_2d(py, heralds))
            .transpose()
    }

    /// Erasure heralds in the `packed_detectors` layout, or `None` when absent.
    fn packed_heralds<'py>(
        &self,
        py: Python<'py>,
    ) -> PyPrismResult<Option<Bound<'py, PyArray2<u8>>>> {
        self.inner
            .heralds
            .as_ref()
            .map(|heralds| packed_to_bytes(py, heralds))
            .transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "QecSampleResult(total_shots={}, accepted={}, discarded={}, observables={})",
            self.inner.total_shots,
            self.inner.accepted_shots,
            self.inner.discarded_shots,
            self.inner.logical_errors.len()
        )
    }
}
