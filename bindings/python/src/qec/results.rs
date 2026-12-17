//! `QecSampleResult`, `QecObservableEstimate`, and packed-bit conversion helpers.

use numpy::{PyArray2, PyReadonlyArray2};
use prism_q::{PackedShots, QecObservableEstimate, QecSampleResult, ShotLayout};
use pyo3::prelude::*;

use crate::error::{PyPrismResult, invalid};
use crate::numpy_util::{bool_matrix, u8_matrix};

pub(super) fn pack_bool_rows(array: &PyReadonlyArray2<'_, bool>) -> PyPrismResult<PackedShots> {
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
pub(super) fn pack_rows(
    array: &Bound<'_, PyAny>,
    columns: usize,
    what: &str,
) -> PyPrismResult<PackedShots> {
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

pub(super) fn estimates(
    values: &Option<Vec<QecObservableEstimate>>,
) -> Option<Vec<PyQecObservableEstimate>> {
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
    pub(super) inner: QecSampleResult,
}

/// The z-score of a two-sided 95 percent interval.
pub(super) const WILSON_95: f64 = 1.959963984540054;

/// Byte value to its eight bits, least significant first.
pub(super) const BYTE_BITS: [[bool; 8]; 256] = {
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
pub(super) fn unpack_word(word: u64, out: &mut [bool]) {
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
