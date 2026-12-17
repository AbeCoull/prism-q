//! Pauli string, observable, and Hamiltonian argument conversions.

use std::borrow::Cow;

use prism_q::{PauliAxis, PauliObservable, PauliTerm};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::codec;
use crate::error::{PyPrismResult, invalid};
use crate::pickle::{Reduced, reduce};

pub(crate) fn parse_observables(
    observables: Vec<PauliString>,
) -> PyPrismResult<Vec<Vec<PauliTerm>>> {
    observables.iter().map(PauliString::terms).collect()
}

pub(super) fn parse_terms(
    hamiltonian: &[(f64, PauliString)],
) -> PyPrismResult<Vec<(f64, Vec<PauliTerm>)>> {
    hamiltonian
        .iter()
        .map(|(coefficient, string)| Ok((*coefficient, string.terms()?)))
        .collect()
}

pub(super) fn build_observable(
    hamiltonian: &[(f64, PauliString)],
) -> PyPrismResult<PauliObservable> {
    Ok(PauliObservable::from_terms(parse_terms(hamiltonian)?)?)
}

/// One Pauli string argument: text such as `"ZIX"`, whose character `i` acts on
/// qubit `i`, or a list of `(qubit, axis)` factors with identities omitted.
pub(crate) enum PauliString {
    Text(String),
    Factors(Vec<(usize, String)>),
}

impl<'py> FromPyObject<'_, 'py> for PauliString {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyString>() {
            Ok(text) => Ok(Self::Text(text.to_str()?.to_owned())),
            Err(_) => obj.extract().map(Self::Factors),
        }
    }
}

impl PauliString {
    pub(crate) fn terms(&self) -> PyPrismResult<Vec<PauliTerm>> {
        match self {
            Self::Factors(factors) => parse_pauli_string(factors),
            Self::Text(text) => parse_pauli_text(text),
        }
    }

    /// Characters of a text string, `0` for factors. Trailing identities parse to
    /// no factor, so the qubit range check alone would let `"ZIII"` pass on two
    /// qubits; [`check_text_width`] compares this against the register instead.
    pub(crate) fn text_width(&self) -> usize {
        match self {
            Self::Text(text) => text.chars().count(),
            Self::Factors(_) => 0,
        }
    }
}

pub(crate) fn check_text_width(text_width: usize, num_qubits: usize) -> PyPrismResult<()> {
    if text_width > num_qubits {
        return Err(invalid(format!(
            "a Pauli string has {text_width} characters but the circuit has {num_qubits} \
             qubits; give at most one character per qubit"
        )));
    }
    Ok(())
}

pub(crate) fn widest_string(strings: &[PauliString]) -> usize {
    strings
        .iter()
        .map(PauliString::text_width)
        .max()
        .unwrap_or(0)
}

pub(super) fn widest_term(terms: &[(f64, PauliString)]) -> usize {
    terms
        .iter()
        .map(|(_, string)| string.text_width())
        .max()
        .unwrap_or(0)
}

pub(super) fn parse_pauli_text(text: &str) -> PyPrismResult<Vec<PauliTerm>> {
    let mut terms = Vec::new();
    for (qubit, letter) in text.chars().enumerate() {
        let axis = match letter.to_ascii_uppercase() {
            'I' => continue,
            'X' => PauliAxis::X,
            'Y' => PauliAxis::Y,
            'Z' => PauliAxis::Z,
            other => {
                return Err(invalid(format!(
                    "Pauli string {text:?} has {other:?} at position {qubit}; each \
                     character must be one of I, X, Y, Z"
                )));
            }
        };
        terms.push(PauliTerm::new(qubit, axis));
    }
    Ok(terms)
}

pub(crate) fn parse_pauli_string(factors: &[(usize, String)]) -> PyPrismResult<Vec<PauliTerm>> {
    factors
        .iter()
        .map(|(qubit, axis)| Ok(PauliTerm::new(*qubit, parse_axis(axis)?)))
        .collect()
}

/// The `expectation()` argument: a held weighted observable, or a list of
/// unweighted Pauli strings.
pub(crate) enum Observables<'py> {
    Weighted(Bound<'py, PyPauliObservable>),
    Strings(Vec<PauliString>),
}

impl<'py> FromPyObject<'_, 'py> for Observables<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(held) = obj.cast::<PyPauliObservable>() {
            return Ok(Self::Weighted(held.to_owned()));
        }
        obj.extract().map(Self::Strings).map_err(|_| {
            PyTypeError::new_err(
                "expectation() takes PauliObservable([(coefficient, pauli), ...]) for a \
                 weighted sum, or a list of Pauli strings, each text such as \"ZZI\" or a \
                 list of (qubit, axis) factors: [\"ZI\", [(0, \"Z\"), (1, \"Z\")]]. One \
                 factor-list string is [[(0, \"Z\")]], not [(0, \"Z\")]",
            )
        })
    }
}

impl Observables<'_> {
    pub(crate) fn check_width(&self, num_qubits: usize) -> PyPrismResult<()> {
        match self {
            Self::Weighted(held) => held.borrow().check_width(num_qubits),
            Self::Strings(strings) => check_text_width(widest_string(strings), num_qubits),
        }
    }
}

/// A Hamiltonian argument: a held `PauliObservable`, or a term list parsed on
/// every call.
pub(crate) enum Hamiltonian<'py> {
    Held(Bound<'py, PyPauliObservable>),
    Terms(Vec<(f64, PauliString)>),
}

impl<'py> FromPyObject<'_, 'py> for Hamiltonian<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyPauliObservable>() {
            Ok(held) => Ok(Self::Held(held.to_owned())),
            Err(_) => obj.extract().map(Self::Terms),
        }
    }
}

impl Hamiltonian<'_> {
    pub(crate) fn check_width(&self, num_qubits: usize) -> PyPrismResult<()> {
        check_text_width(self.text_width(), num_qubits)
    }

    /// Characters in the longest Pauli text, the width [`check_text_width`] takes.
    pub(crate) fn text_width(&self) -> usize {
        match self {
            Self::Held(held) => held.borrow().1,
            Self::Terms(terms) => widest_term(terms),
        }
    }

    pub(crate) fn observable(&self) -> PyPrismResult<Cow<'_, PauliObservable>> {
        match self {
            Self::Held(held) => Ok(Cow::Owned(held.borrow().0.clone())),
            Self::Terms(terms) => Ok(Cow::Owned(build_observable(terms)?)),
        }
    }
}

pub(crate) fn parse_hamiltonians(
    observables: Vec<Hamiltonian<'_>>,
    num_qubits: usize,
) -> PyPrismResult<Vec<PauliObservable>> {
    let mut out = Vec::with_capacity(observables.len());
    for h in observables {
        h.check_width(num_qubits)?;
        out.push(h.observable()?.into_owned());
    }
    Ok(out)
}

/// Weighted Pauli sum parsed once, for reuse across expectation calls.
///
/// Takes the `(coefficient, pauli)` terms a Hamiltonian argument takes, each
/// `pauli` a string such as `"XZ"` (character `i` on qubit `i`) or `(qubit, axis)`
/// factors, and every such argument accepts one in its place. The
/// qubit-wise-commuting grouping is computed on first use and kept.
#[pyclass(name = "PauliObservable", module = "prism_q")]
pub struct PyPauliObservable(pub(crate) PauliObservable, pub(crate) usize);

impl PyPauliObservable {
    pub(crate) fn inner(&self) -> &PauliObservable {
        &self.0
    }

    /// Reject a register narrower than the longest Pauli text the observable was
    /// built from.
    pub(crate) fn check_width(&self, num_qubits: usize) -> PyPrismResult<()> {
        check_text_width(self.1, num_qubits)
    }
}

#[pymethods]
impl PyPauliObservable {
    #[new]
    #[pyo3(signature = (terms = vec![]))]
    fn new(terms: Vec<(f64, PauliString)>) -> PyPrismResult<Self> {
        Ok(Self(build_observable(&terms)?, widest_term(&terms)))
    }

    /// Add `coefficient` times `pauli`, merging into an existing term with the
    /// same string. Returns `self` for chaining.
    fn add_term<'py>(
        mut slf: PyRefMut<'py, Self>,
        coefficient: f64,
        pauli: PauliString,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let width = pauli.text_width();
        let factors = pauli.terms()?;
        slf.0.add_term(coefficient, factors)?;
        slf.1 = slf.1.max(width);
        Ok(slf)
    }

    /// Canonical terms: factors sorted by qubit, identical strings merged,
    /// ordered by Pauli string.
    fn terms(&self) -> Vec<(f64, Vec<(usize, char)>)> {
        self.0
            .terms()
            .iter()
            .map(|(coefficient, factors)| {
                (
                    *coefficient,
                    factors.iter().map(|t| (t.qubit, t.axis.letter())).collect(),
                )
            })
            .collect()
    }

    #[getter]
    fn num_terms(&self) -> usize {
        self.0.num_terms()
    }

    /// Qubit-wise-commuting groups; identity terms belong to none.
    #[getter]
    fn num_groups(&self) -> usize {
        self.0.num_groups()
    }

    fn __len__(&self) -> usize {
        self.0.num_terms()
    }

    fn __add__(&self, other: &PyPauliObservable) -> PyPauliObservable {
        PyPauliObservable(self.0.clone() + other.0.clone(), self.1.max(other.1))
    }

    fn __sub__(&self, other: &PyPauliObservable) -> PyPauliObservable {
        PyPauliObservable(self.0.clone() - other.0.clone(), self.1.max(other.1))
    }

    fn __neg__(&self) -> PyPauliObservable {
        PyPauliObservable(-self.0.clone(), self.1)
    }

    fn __mul__(&self, scalar: f64) -> PyPrismResult<PyPauliObservable> {
        if !scalar.is_finite() {
            return Err(invalid(format!(
                "observable scale factor {scalar} is not finite"
            )));
        }
        Ok(PyPauliObservable(self.0.clone() * scalar, self.1))
    }

    fn __rmul__(&self, scalar: f64) -> PyPrismResult<PyPauliObservable> {
        self.__mul__(scalar)
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let (observable, text_width) = codec::decode_observable(data)?;
        Ok(Self(observable, text_width))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let held = slf.borrow();
        reduce(slf.as_any(), codec::encode_observable(&held.0, held.1))
    }

    fn __repr__(&self) -> String {
        format!("PauliObservable(num_terms={})", self.0.num_terms())
    }
}

pub(crate) fn parse_axis(axis: &str) -> PyPrismResult<PauliAxis> {
    match axis.to_ascii_uppercase().as_str() {
        "X" => Ok(PauliAxis::X),
        "Y" => Ok(PauliAxis::Y),
        "Z" => Ok(PauliAxis::Z),
        other => Err(invalid(format!(
            "Pauli axis must be one of \"X\", \"Y\", \"Z\"; got {other:?}"
        ))),
    }
}
