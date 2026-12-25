//! `RunOutcome`, `ShotsResult`, `CountsResult`, and count-dict conversion helpers.

use std::collections::HashMap;
use std::sync::OnceLock;

use numpy::{PyArray1, PyArray2};
use prism_q::{
    BackendKind, Circuit, CountsResult, Limits, Probabilities, RunOutcome, SaveRecord, SavedValue,
    ShotsResult, simulate as core_simulate,
};
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use crate::error::PyPrismResult;
use crate::numpy_util::{
    bool_matrix, complex_array, f64_array, f64_array_readonly, u64_array, u64_matrix,
};

use super::results::PyRunMetadata;

pub(crate) fn counts_to_dict<'py>(
    py: Python<'py>,
    counts: &HashMap<Vec<u64>, u64>,
    num_bits: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let mut chars = vec![b'0'; num_bits];
    let small: [Bound<'py, PyAny>; 17] = std::array::from_fn(|v| {
        (v as u64)
            .into_pyobject(py)
            .expect("small u64 converts to PyInt")
            .into_any()
    });
    for (key, &count) in counts {
        let mut written = 0usize;
        for (index, word_chars) in chars.chunks_mut(64).enumerate() {
            let word = key.get(index).copied().unwrap_or(0);
            let bytes = word.to_le_bytes();
            let full_bytes = word_chars.len() / 8;
            for b in 0..full_bytes {
                word_chars[b * 8..(b + 1) * 8].copy_from_slice(&BYTE_ASCII[bytes[b] as usize]);
            }
            let rem_start = full_bytes * 8;
            if rem_start < word_chars.len() {
                let tail = &BYTE_ASCII[bytes[full_bytes] as usize];
                let rem = word_chars.len() - rem_start;
                word_chars[rem_start..].copy_from_slice(&tail[..rem]);
            }
            written += word_chars.len();
        }
        debug_assert_eq!(written, num_bits);
        // SAFETY: every byte in `chars` comes from `BYTE_ASCII` (only `b'0'` and `b'1'`),
        // which is valid ASCII and therefore valid UTF-8. Skipping the UTF-8 scan avoids
        // scanning `distinct * num_bits` bytes on wide stabilizer histograms.
        let text = unsafe { std::str::from_utf8_unchecked(&chars) };
        let key_py = PyString::new(py, text);
        if (count as usize) < small.len() {
            dict.set_item(key_py, &small[count as usize])?;
        } else {
            dict.set_item(key_py, count)?;
        }
    }
    Ok(dict)
}

pub(super) enum StoredProbabilities {
    Dense {
        array: Py<PyArray1<f64>>,
        len: usize,
    },
    Other {
        raw: Probabilities,
        cached: OnceLock<Py<PyArray1<f64>>>,
    },
}

/// Result of a single run: classical bits and the probability distribution.
///
/// The distribution is held in whatever form the run produced it and is only
/// made dense when `probabilities` is read, so a factored result wider than
/// memory is still usable through `probabilities_factored`.
#[pyclass(name = "RunOutcome", module = "prism_q")]
pub struct PyRunOutcome {
    classical_bits: Vec<bool>,
    probabilities: Option<StoredProbabilities>,
    metadata: PyRunMetadata,
    saves: Vec<SaveRecord>,
    limits: Option<Limits>,
}

impl PyRunOutcome {
    pub(crate) fn from_outcome(py: Python<'_>, outcome: RunOutcome) -> Self {
        Self::from_outcome_with_limits(py, outcome, None)
    }

    pub(crate) fn from_outcome_with_limits(
        py: Python<'_>,
        outcome: RunOutcome,
        limits: Option<Limits>,
    ) -> Self {
        let probabilities = match outcome.probabilities {
            None => None,
            Some(Probabilities::Dense(values)) => {
                let len = values.len();
                let array = f64_array_readonly(py, values).unbind();
                Some(StoredProbabilities::Dense { array, len })
            }
            Some(raw) => Some(StoredProbabilities::Other {
                raw,
                cached: OnceLock::new(),
            }),
        };
        Self {
            classical_bits: outcome.classical_bits,
            probabilities,
            metadata: PyRunMetadata::new(outcome.metadata),
            saves: outcome.saves,
            limits,
        }
    }
}

pub(super) fn check_factored_probabilities_allowed(
    total_qubits: usize,
    limits: Option<Limits>,
) -> Result<(), prism_q::PrismError> {
    if total_qubits >= usize::BITS as usize {
        return Err(prism_q::PrismError::BackendUnsupported {
            backend: "factored".to_string(),
            operation: format!(
                "probabilities for {total_qubits} qubits (exceeds addressable memory)"
            ),
        });
    }
    let mut probe_limits = limits.unwrap_or_default();
    probe_limits.max_statevector_qubits = Some(usize::MAX);
    let mut probe = Circuit::new(total_qubits, 0);
    for q in 0..total_qubits.saturating_sub(1) {
        probe.add_gate(prism_q::Gate::Cx, &[q, q + 1]);
    }
    let plan = core_simulate(&probe)
        .backend(BackendKind::Statevector)
        .limits(probe_limits)
        .plan(prism_q::Query::Run)?;
    if let Some(err) = plan.would_fail {
        return Err(err);
    }
    Ok(())
}

#[pymethods]
impl PyRunOutcome {
    #[getter]
    fn classical_bits(&self) -> Vec<bool> {
        self.classical_bits.clone()
    }

    /// What each save point recorded, in the order the points were reached.
    ///
    /// One dictionary per record with `label`, `kind`, and `value`. A
    /// statevector or density matrix arrives as a `complex128` array and
    /// probabilities as `float64`; a density matrix is flat and row major over
    /// `2^n` rows.
    #[getter]
    fn saves<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for record in &self.saves {
            let entry = PyDict::new(py);
            entry.set_item("label", &record.label)?;
            match &record.value {
                SavedValue::StateVector(amps) => {
                    entry.set_item("kind", "statevector")?;
                    entry.set_item("value", complex_array(py, amps.clone()))?;
                }
                SavedValue::Probabilities(probs) => {
                    entry.set_item("kind", "probabilities")?;
                    entry.set_item("value", f64_array(py, probs.clone()))?;
                }
                SavedValue::DensityMatrix(rho) => {
                    entry.set_item("kind", "density_matrix")?;
                    entry.set_item("value", complex_array(py, rho.clone()))?;
                }
                other => {
                    return Err(PyNotImplementedError::new_err(format!(
                        "saved value {other:?} is newer than this binding"
                    )));
                }
            }
            out.append(entry)?;
        }
        Ok(out)
    }

    /// Probability of each basis state as a `float64` array, or `None` if the
    /// backend cannot expose a dense distribution.
    ///
    /// A factored result is multiplied out here, which costs `2 ** num_qubits`
    /// entries. Read `num_basis_states` first, or take the blocks from
    /// `probabilities_factored()`.
    #[getter]
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
    ) -> PyPrismResult<Option<Bound<'py, PyArray1<f64>>>> {
        let Some(stored) = self.probabilities.as_ref() else {
            return Ok(None);
        };
        match stored {
            StoredProbabilities::Dense { array, .. } => Ok(Some(array.bind(py).clone())),
            StoredProbabilities::Other { raw, cached } => {
                if let Some(array) = cached.get() {
                    return Ok(Some(array.bind(py).clone()));
                }
                if let Probabilities::Factored { total_qubits, .. } = raw {
                    check_factored_probabilities_allowed(*total_qubits, self.limits)?;
                    let n = 1usize << *total_qubits;
                    let mut probe = Vec::<f64>::new();
                    probe
                        .try_reserve_exact(n)
                        .map_err(|_| prism_q::PrismError::BackendUnsupported {
                            backend: "factored".to_string(),
                            operation: format!(
                                "probabilities for {total_qubits} qubits (failed to reserve {n} floats)"
                            ),
                        })?;
                    drop(probe);
                }
                let dense = py.detach(|| raw.to_vec());
                let arr = f64_array_readonly(py, dense);
                let _ = cached.set(arr.clone().unbind());
                Ok(Some(arr))
            }
        }
    }

    /// Per-block distributions of a factored result, or `None` when the run
    /// produced a dense one.
    ///
    /// Each block is `(qubits, probs)`, where `qubits` is ascending and `probs`
    /// is indexed by those qubits packed in that order, `qubits[0]` in the
    /// least significant bit. The joint probability of a basis state is the
    /// product of one entry per block, which is what `probabilities` computes.
    fn probabilities_factored<'py>(&self, py: Python<'py>) -> Option<Vec<FactoredBlockPy<'py>>> {
        let Some(StoredProbabilities::Other {
            raw: Probabilities::Factored { blocks, .. },
            ..
        }) = &self.probabilities
        else {
            return None;
        };
        Some(
            blocks
                .iter()
                .map(|block| {
                    let qubits = (0..u64::BITS as usize)
                        .filter(|bit| block.mask & (1u64 << bit) != 0)
                        .collect();
                    (qubits, f64_array(py, block.probs.clone()))
                })
                .collect(),
        )
    }

    /// Basis states the distribution covers, `2 ** num_qubits`, without
    /// materializing it. `None` when the backend exposed no distribution.
    #[getter]
    fn num_basis_states(&self) -> Option<usize> {
        match self.probabilities.as_ref()? {
            StoredProbabilities::Dense { len, .. } => Some(*len),
            StoredProbabilities::Other { raw, .. } => match raw {
                Probabilities::Dense(v) => Some(v.len()),
                Probabilities::Factored { total_qubits, .. } => u32::try_from(*total_qubits)
                    .ok()
                    .and_then(|bits| 1usize.checked_shl(bits)),
                other => Some(other.len()),
            },
        }
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    fn __repr__(&self) -> String {
        let form = match &self.probabilities {
            None => "none",
            Some(StoredProbabilities::Dense { .. }) => "dense",
            Some(StoredProbabilities::Other {
                raw: Probabilities::Factored { .. },
                ..
            }) => "factored",
            Some(_) => "other",
        };
        format!(
            "RunOutcome(classical_bits={}, probabilities={form})",
            self.classical_bits.len()
        )
    }
}

/// Result of multi-shot sampling.
#[pyclass(name = "ShotsResult", module = "prism_q")]
pub struct PyShotsResult {
    pub(super) inner: ShotsResult,
}

impl PyShotsResult {
    pub(crate) fn from_result(inner: ShotsResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyShotsResult {
    /// Shot records as a `(num_shots, num_classical_bits)` bool array.
    ///
    /// Column `i` is classical bit `i`, matching the `counts` key order.
    #[getter]
    fn shots<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        let rows = self.inner.num_shots();
        let cols = self.inner.num_classical_bits();
        let mut flat = Vec::with_capacity(rows * cols);
        for shot in &self.inner.shots {
            flat.extend_from_slice(shot);
        }
        bool_matrix(py, rows, cols, flat)
    }

    #[getter]
    fn num_shots(&self) -> usize {
        self.inner.num_shots()
    }

    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.inner.num_classical_bits()
    }

    /// Frequency histogram keyed by bitstring, character `i` being classical
    /// bit `i`. Bit 0 is leftmost: a shot with only `c[0]` set reads `"10..."`, not
    /// `"...01"`.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let counts = py.detach(|| self.inner.counts());
        counts_to_dict(py, &counts, self.inner.num_classical_bits())
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        PyRunMetadata::new(self.inner.metadata.clone())
    }

    /// Erasure herald as a `(num_shots, num_qubits)` bool array, set where a qubit
    /// leaked at any point of the shot; `None` unless the noise model carries a
    /// leakage channel.
    #[getter]
    fn leaked<'py>(&self, py: Python<'py>) -> PyPrismResult<Option<Bound<'py, PyArray2<bool>>>> {
        let Some(leaked) = &self.inner.leaked else {
            return Ok(None);
        };
        let cols = leaked.first().map_or(0, Vec::len);
        let flat: Vec<bool> = leaked.iter().flatten().copied().collect();
        bool_matrix(py, leaked.len(), cols, flat).map(Some)
    }

    fn __repr__(&self) -> String {
        format!(
            "ShotsResult(num_shots={}, num_classical_bits={})",
            self.inner.num_shots(),
            self.inner.num_classical_bits()
        )
    }
}

type PackedCountsPy<'py> = (Bound<'py, PyArray2<u64>>, Bound<'py, PyArray1<u64>>);

/// Frequency histogram from `sample_counts`.
#[pyclass(name = "CountsResult", module = "prism_q")]
pub struct PyCountsResult {
    pub(super) counts: HashMap<Vec<u64>, u64>,
    pub(super) num_classical_bits: usize,
    pub(super) metadata: PyRunMetadata,
}

impl PyCountsResult {
    pub(crate) fn from_result(result: CountsResult) -> Self {
        Self {
            counts: result.counts,
            num_classical_bits: result.num_classical_bits,
            metadata: PyRunMetadata::new(result.metadata),
        }
    }
}

#[pymethods]
impl PyCountsResult {
    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.num_classical_bits
    }

    /// Frequency histogram keyed by bitstring, character `i` being classical
    /// bit `i`. Bit 0 is leftmost: a shot with only `c[0]` set reads `"10..."`, not
    /// `"...01"`.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        counts_to_dict(py, &self.counts, self.num_classical_bits)
    }

    /// Packed histogram as `(keys, counts)` without string formatting.
    ///
    /// `keys` is a `(distinct, num_words)` `uint64` array where bit `i` of row
    /// `r` is classical bit `i` (`word = i // 64`, `bit = i % 64`), and `counts`
    /// is a `(distinct,)` `uint64` array of frequencies in matching row order.
    fn packed_counts<'py>(&self, py: Python<'py>) -> PyPrismResult<PackedCountsPy<'py>> {
        let distinct = self.counts.len();
        let words = self.num_classical_bits.div_ceil(64);
        let (flat_keys, freq) = py.detach(|| {
            let mut flat_keys = vec![0u64; distinct * words];
            let mut freq = Vec::with_capacity(distinct);
            for (row, (key, &count)) in self.counts.iter().enumerate() {
                let dst = &mut flat_keys[row * words..(row + 1) * words];
                let copy_len = key.len().min(words);
                dst[..copy_len].copy_from_slice(&key[..copy_len]);
                freq.push(count);
            }
            (flat_keys, freq)
        });
        Ok((
            u64_matrix(py, distinct, words, flat_keys)?,
            u64_array(py, freq),
        ))
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        self.metadata.clone()
    }

    /// Jupyter rich display: a bar chart of the 16 most frequent bitstrings, the
    /// rest summed into an `other` bar, following the page theme.
    fn _repr_svg_(&self) -> String {
        super::counts_svg::counts_svg(&self.counts, self.num_classical_bits)
    }

    fn __repr__(&self) -> String {
        format!(
            "CountsResult(distinct={}, num_classical_bits={})",
            self.counts.len(),
            self.num_classical_bits
        )
    }
}

type FactoredBlockPy<'py> = (Vec<usize>, Bound<'py, PyArray1<f64>>);

/// Lookup table expanding one little-endian byte to eight ASCII `'0'`/`'1'` bytes,
/// bit 0 at index 0.
const BYTE_ASCII: [[u8; 8]; 256] = {
    let mut table = [[b'0'; 8]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            if (byte >> bit) & 1 != 0 {
                table[byte][bit] = b'1';
            }
            bit += 1;
        }
        byte += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use super::check_factored_probabilities_allowed;
    use prism_q::{Limits, PrismError};

    #[test]
    fn factored_probabilities_respects_max_probability_qubits() {
        let err =
            check_factored_probabilities_allowed(10, Some(Limits::new().max_probability_qubits(4)))
                .expect_err("10 qubits above max_probability_qubits(4) should fail");
        assert!(
            matches!(err, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err:?}"
        );

        check_factored_probabilities_allowed(10, Some(Limits::new().max_probability_qubits(10)))
            .expect("10 qubits within max_probability_qubits(10) should pass");
    }

    #[test]
    fn factored_probabilities_rejects_64_qubits() {
        let err = check_factored_probabilities_allowed(64, None)
            .expect_err("64 qubits should be refused before probing");
        assert!(
            matches!(err, PrismError::BackendUnsupported { .. }),
            "expected BackendUnsupported, got {err:?}"
        );
    }

    #[test]
    fn factored_probabilities_rejects_40_qubits_under_limit_and_budget() {
        let err_cap = check_factored_probabilities_allowed(
            40,
            Some(Limits::new().max_probability_qubits(10)),
        )
        .expect_err("40 qubits above max_probability_qubits(10) should fail");
        assert!(
            matches!(err_cap, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err_cap:?}"
        );

        let err_budget = check_factored_probabilities_allowed(
            40,
            Some(Limits::new().memory_budget_bytes(1024 * 1024)),
        )
        .expect_err("40 qubits above 1 MiB budget should fail");
        assert!(
            matches!(err_budget, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err_budget:?}"
        );

        let err_default = check_factored_probabilities_allowed(40, Some(Limits::default()))
            .expect_err("40 qubits under default host budget should fail");
        assert!(
            matches!(err_default, PrismError::ResourceLimit(_)),
            "expected ResourceLimit, got {err_default:?}"
        );
    }
}
