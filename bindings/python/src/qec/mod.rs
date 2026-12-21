//! Native QEC program, detector error model, decoder, and sample result bindings.

mod decoders;
mod dem;
mod program;
mod results;

use prism_q::{QecBasis, QecCircuitNoise, QecNoise, QecRecordRef, QecTStrategy};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{
    PyByteArray, PyBytes, PyComplex, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString,
    PyTuple,
};

use crate::codec::{self, Kind, Reader, Writer};
use crate::error::PyPrismResult;
use crate::pickle::{Reduced, ReducedMember, reduce, reduce_member};

pub use decoders::{
    PyBpOsdDecoder, PyMatchingDecoder, PySplittingEstimate, PySplittingLevel, PySplittingOptions,
    PyTesseractDecodeReport, PyTesseractDecoder, PyUnionFindDecoder,
};
pub use dem::{PyDetectorErrorModel, PyEffectiveDistance, PyHeraldedDem, PyLeadingAsymptote};
pub use program::{PyQecCompiledSampler, PyQecProgram};
pub use results::{PyQecObservableEstimate, PyQecSampleResult};
pub(crate) use results::{packed_to_2d, packed_to_bytes};

/// Extract text from a `str` directly or via `str(obj)` for objects that define a custom
/// `__str__` (such as third-party circuit or DEM objects). Primitives, raw bytes,
/// collections, and objects inheriting `object.__str__` raise `TypeError`.
pub(super) fn extract_text_or_str<'py>(
    obj: &Bound<'py, PyAny>,
    fn_name: &str,
) -> PyResult<Bound<'py, PyString>> {
    if let Ok(text) = obj.cast::<PyString>() {
        return Ok(text.clone());
    }
    let rejected = obj.is_none()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyComplex>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || obj.is_instance_of::<PyList>()
        || obj.is_instance_of::<PyTuple>()
        || obj.is_instance_of::<PyDict>()
        || obj.is_instance_of::<PySet>()
        || obj.is_instance_of::<PyFrozenSet>();
    if rejected {
        return Err(PyTypeError::new_err(format!(
            "{fn_name}() expects a str or an object defining __str__, got {}",
            obj.get_type().name()?
        )));
    }
    let object_str = obj
        .py()
        .import("builtins")?
        .getattr("object")?
        .getattr("__str__")?;
    let cls_str = obj.get_type().getattr("__str__")?;
    if cls_str.is(&object_str) {
        return Err(PyTypeError::new_err(format!(
            "{fn_name}() expects a str or an object defining __str__, got {}",
            obj.get_type().name()?
        )));
    }
    obj.str()
}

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
