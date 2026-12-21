//! NumPy conversion helpers.

use std::ops::Deref;

use num_complex::Complex64;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::error::{PyPrismResult, invalid};

/// Move a `Vec<f64>` into a 1-D `float64` NumPy array.
pub fn f64_array(py: Python<'_>, values: Vec<f64>) -> Bound<'_, PyArray1<f64>> {
    values.into_pyarray(py)
}

/// Move a `Vec<f64>` into a read-only 1-D `float64` NumPy array without copying.
pub fn f64_array_readonly(py: Python<'_>, values: Vec<f64>) -> Bound<'_, PyArray1<f64>> {
    let arr = values.into_pyarray(py);
    let _ = arr
        .as_any()
        .getattr("flags")
        .and_then(|f| f.setattr("writeable", false));
    arr
}

/// Move a `Vec<u64>` into a 1-D `uint64` NumPy array.
pub fn u64_array(py: Python<'_>, values: Vec<u64>) -> Bound<'_, PyArray1<u64>> {
    values.into_pyarray(py)
}

/// Build a row-major `(rows, cols)` `uint64` NumPy matrix from a flat buffer.
pub fn u64_matrix(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    flat: Vec<u64>,
) -> PyPrismResult<Bound<'_, PyArray2<u64>>> {
    let array = Array2::from_shape_vec((rows, cols), flat).map_err(|e| {
        invalid(format!(
            "failed to shape ({rows}, {cols}) uint64 matrix: {e}"
        ))
    })?;
    Ok(array.into_pyarray(py))
}

/// Move a `Vec<Complex64>` into a 1-D `complex128` NumPy array.
pub fn complex_array(py: Python<'_>, values: Vec<Complex64>) -> Bound<'_, PyArray1<Complex64>> {
    values.into_pyarray(py)
}

/// Build a row-major `(rows, cols)` `complex128` NumPy matrix from a flat
/// buffer.
pub fn complex_matrix(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    flat: Vec<Complex64>,
) -> PyPrismResult<Bound<'_, PyArray2<Complex64>>> {
    let array = Array2::from_shape_vec((rows, cols), flat).map_err(|e| {
        invalid(format!(
            "failed to shape ({rows}, {cols}) complex matrix: {e}"
        ))
    })?;
    Ok(array.into_pyarray(py))
}

/// Build a row-major `(rows, cols)` `float64` NumPy matrix from a flat buffer.
pub fn f64_matrix(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    flat: Vec<f64>,
) -> PyPrismResult<Bound<'_, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((rows, cols), flat).map_err(|e| {
        invalid(format!(
            "failed to shape ({rows}, {cols}) float matrix: {e}"
        ))
    })?;
    Ok(array.into_pyarray(py))
}

/// Build a row-major `(rows, cols)` boolean NumPy matrix from a flat buffer.
pub fn bool_matrix(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    flat: Vec<bool>,
) -> PyPrismResult<Bound<'_, PyArray2<bool>>> {
    let array = Array2::from_shape_vec((rows, cols), flat)
        .map_err(|e| invalid(format!("failed to shape ({rows}, {cols}) bool matrix: {e}")))?;
    Ok(array.into_pyarray(py))
}

/// Build a row-major `(rows, cols)` `uint8` NumPy matrix from a flat buffer.
pub fn u8_matrix(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    flat: Vec<u8>,
) -> PyPrismResult<Bound<'_, PyArray2<u8>>> {
    let array = Array2::from_shape_vec((rows, cols), flat).map_err(|e| {
        invalid(format!(
            "failed to shape ({rows}, {cols}) uint8 matrix: {e}"
        ))
    })?;
    Ok(array.into_pyarray(py))
}

/// Read a 1-D `uint64` NumPy array, or any sequence of ints, into a `Vec`.
pub fn u64_words(value: &Bound<'_, PyAny>) -> PyPrismResult<Vec<u64>> {
    if let Ok(array) = value.cast::<PyArray1<u64>>() {
        return Ok(array.readonly().as_array().to_vec());
    }
    value.extract().map_err(|e| {
        invalid(format!(
            "expected a uint64 array or a sequence of ints: {e}"
        ))
    })
}

/// Read a 1-D `bool` NumPy array, or any sequence of bools, into a `Vec`.
pub fn bool_flags(value: &Bound<'_, PyAny>) -> PyPrismResult<Vec<bool>> {
    if let Ok(array) = value.cast::<PyArray1<bool>>() {
        return Ok(array.readonly().as_array().to_vec());
    }
    value
        .extract()
        .map_err(|e| invalid(format!("expected a bool array or a sequence of bools: {e}")))
}

/// Contiguous 1-D `float64` NumPy slice borrowed without copying, or an owned fallback
/// vector for strided arrays, other dtypes, and Python sequences.
pub enum F64Slice<'py> {
    Contiguous(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> FromPyObject<'_, 'py> for F64Slice<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            if array.as_slice().is_ok() {
                return Ok(Self::Contiguous(array));
            }
            return Ok(Self::Owned(array.as_array().iter().copied().collect()));
        }
        obj.extract::<Vec<f64>>().map(Self::Owned)
    }
}

impl F64Slice<'_> {
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Contiguous(array) => array.as_slice().expect("checked contiguous at extraction"),
            Self::Owned(values) => values.as_slice(),
        }
    }

    pub fn into_vec(self) -> Vec<f64> {
        match self {
            Self::Contiguous(array) => array
                .as_slice()
                .expect("checked contiguous at extraction")
                .to_vec(),
            Self::Owned(values) => values,
        }
    }
}

impl Deref for F64Slice<'_> {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        self.as_slice()
    }
}

/// Owned `Vec<f64>` extracted through the contiguous `float64` NumPy fast path,
/// safe to pass across `py.detach`.
pub struct F64Vec(pub Vec<f64>);

impl<'py> FromPyObject<'_, 'py> for F64Vec {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        F64Slice::extract(obj).map(|buf| Self(buf.into_vec()))
    }
}

impl Deref for F64Vec {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.0
    }
}

/// Contiguous 1-D `complex128` NumPy slice borrowed without copying, or an owned fallback
/// vector for strided arrays, real arrays, other dtypes, and Python sequences.
pub enum ComplexSlice<'py> {
    Contiguous(PyReadonlyArray1<'py, Complex64>),
    Owned(Vec<Complex64>),
}

impl<'py> FromPyObject<'_, 'py> for ComplexSlice<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = obj.extract::<PyReadonlyArray1<'py, Complex64>>() {
            if array.as_slice().is_ok() {
                return Ok(Self::Contiguous(array));
            }
            return Ok(Self::Owned(array.as_array().iter().copied().collect()));
        }
        if let Ok(array) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            let values = match array.as_slice() {
                Ok(slice) => slice.iter().map(|&re| Complex64::new(re, 0.0)).collect(),
                Err(_) => array
                    .as_array()
                    .iter()
                    .map(|&re| Complex64::new(re, 0.0))
                    .collect(),
            };
            return Ok(Self::Owned(values));
        }
        obj.extract::<Vec<Complex64>>().map(Self::Owned)
    }
}

impl ComplexSlice<'_> {
    pub fn as_slice(&self) -> &[Complex64] {
        match self {
            Self::Contiguous(array) => array.as_slice().expect("checked contiguous at extraction"),
            Self::Owned(values) => values.as_slice(),
        }
    }

    pub fn into_vec(self) -> Vec<Complex64> {
        match self {
            Self::Contiguous(array) => array
                .as_slice()
                .expect("checked contiguous at extraction")
                .to_vec(),
            Self::Owned(values) => values,
        }
    }
}

impl Deref for ComplexSlice<'_> {
    type Target = [Complex64];

    fn deref(&self) -> &[Complex64] {
        self.as_slice()
    }
}

/// Owned `Vec<Complex64>` extracted through the contiguous `complex128`/`float64` NumPy
/// fast path, safe to store or pass across `py.detach`.
pub struct ComplexVec(pub Vec<Complex64>);

impl<'py> FromPyObject<'_, 'py> for ComplexVec {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        ComplexSlice::extract(obj).map(|buf| Self(buf.into_vec()))
    }
}

impl Deref for ComplexVec {
    type Target = [Complex64];

    fn deref(&self) -> &[Complex64] {
        &self.0
    }
}
