//! `Gate` wrapper exposing only the user-constructible gates. Batched variants
//! (`BatchPhase`, `MultiFused`, ...) carry internal qubit indices and are never exposed;
//! a dense matrix reaches the fused forms through `Gate.unitary`, which validates it.

use num_complex::Complex64;
use numpy::PyReadonlyArray2;
use prism_q::Gate;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::codec::{self, Kind, Reader, Writer};
use crate::error::{PyPrismResult, invalid};
use crate::pickle::{Reduced, reduce};

/// A quantum gate. Construct via the named static methods (`Gate.h()`,
/// `Gate.rx(theta)`, `Gate.cu(matrix)`, ...).
#[pyclass(name = "Gate", module = "prism_q", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyGate(pub Gate);

fn extract_fixed_complex_matrix<const N: usize>(
    obj: &Bound<'_, PyAny>,
) -> PyPrismResult<[[Complex64; N]; N]> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, Complex64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        if rows != N || cols != N {
            return Err(invalid(format!(
                "matrix must be {N}x{N}, got {rows}x{cols}"
            )));
        }
        let mut mat = [[Complex64::new(0.0, 0.0); N]; N];
        if let Some(slice) = view.as_slice() {
            for (r, dst) in mat.iter_mut().enumerate() {
                dst.copy_from_slice(&slice[r * N..(r + 1) * N]);
            }
        } else {
            for (r, dst) in mat.iter_mut().enumerate() {
                for (c, cell) in dst.iter_mut().enumerate() {
                    *cell = view[[r, c]];
                }
            }
        }
        return Ok(mat);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        if rows != N || cols != N {
            return Err(invalid(format!(
                "matrix must be {N}x{N}, got {rows}x{cols}"
            )));
        }
        let mut mat = [[Complex64::new(0.0, 0.0); N]; N];
        if let Some(slice) = view.as_slice() {
            for (r, dst) in mat.iter_mut().enumerate() {
                for (c, cell) in dst.iter_mut().enumerate() {
                    *cell = Complex64::new(slice[r * N + c], 0.0);
                }
            }
        } else {
            for (r, dst) in mat.iter_mut().enumerate() {
                for (c, cell) in dst.iter_mut().enumerate() {
                    *cell = Complex64::new(view[[r, c]], 0.0);
                }
            }
        }
        return Ok(mat);
    }

    let rows: Vec<Vec<Complex64>> = obj.extract().map_err(|_| {
        invalid(format!(
            "expected a {N}x{N} complex matrix (nested sequence or ndarray)"
        ))
    })?;
    if rows.len() != N || rows.iter().any(|r| r.len() != N) {
        return Err(invalid(format!(
            "matrix must be {N}x{N}, got {} rows",
            rows.len()
        )));
    }
    let mut mat = [[Complex64::new(0.0, 0.0); N]; N];
    for (dst, src) in mat.iter_mut().zip(&rows) {
        dst.copy_from_slice(src);
    }
    Ok(mat)
}

/// Extract a 2x2 complex matrix from a nested Python sequence or NumPy array.
pub fn extract_2x2(obj: &Bound<'_, PyAny>) -> PyPrismResult<[[Complex64; 2]; 2]> {
    extract_fixed_complex_matrix(obj)
}

/// Extract a 4x4 complex matrix from a nested Python sequence or NumPy array.
pub fn extract_4x4(obj: &Bound<'_, PyAny>) -> PyPrismResult<[[Complex64; 4]; 4]> {
    extract_fixed_complex_matrix(obj)
}

fn check_angle(name: &str, theta: f64) -> PyPrismResult<f64> {
    if theta.is_finite() {
        Ok(theta)
    } else {
        Err(invalid(format!(
            "gate `{name}` angle must be finite, got {theta}"
        )))
    }
}

fn extract_unitary_2x2(obj: &Bound<'_, PyAny>) -> PyPrismResult<[[Complex64; 2]; 2]> {
    let mat = extract_2x2(obj)?;
    let flat = vec![mat[0][0], mat[0][1], mat[1][0], mat[1][1]];
    let _ = Gate::unitary(flat, 1)?;
    Ok(mat)
}

#[pymethods]
impl PyGate {
    #[staticmethod]
    fn id() -> Self {
        Self(Gate::Id)
    }
    #[staticmethod]
    fn x() -> Self {
        Self(Gate::X)
    }
    #[staticmethod]
    fn y() -> Self {
        Self(Gate::Y)
    }
    #[staticmethod]
    fn z() -> Self {
        Self(Gate::Z)
    }
    #[staticmethod]
    fn h() -> Self {
        Self(Gate::H)
    }
    #[staticmethod]
    fn s() -> Self {
        Self(Gate::S)
    }
    #[staticmethod]
    fn sdg() -> Self {
        Self(Gate::Sdg)
    }
    #[staticmethod]
    fn t() -> Self {
        Self(Gate::T)
    }
    #[staticmethod]
    fn tdg() -> Self {
        Self(Gate::Tdg)
    }
    #[staticmethod]
    fn sx() -> Self {
        Self(Gate::SX)
    }
    #[staticmethod]
    fn sxdg() -> Self {
        Self(Gate::SXdg)
    }
    #[staticmethod]
    fn cx() -> Self {
        Self(Gate::Cx)
    }
    #[staticmethod]
    fn cz() -> Self {
        Self(Gate::Cz)
    }
    #[staticmethod]
    fn swap() -> Self {
        Self(Gate::Swap)
    }

    #[staticmethod]
    fn rx(theta: f64) -> PyPrismResult<Self> {
        Ok(Self(Gate::Rx(check_angle("rx", theta)?)))
    }
    #[staticmethod]
    fn ry(theta: f64) -> PyPrismResult<Self> {
        Ok(Self(Gate::Ry(check_angle("ry", theta)?)))
    }
    #[staticmethod]
    fn rz(theta: f64) -> PyPrismResult<Self> {
        Ok(Self(Gate::Rz(check_angle("rz", theta)?)))
    }
    #[staticmethod]
    fn p(theta: f64) -> PyPrismResult<Self> {
        Ok(Self(Gate::P(check_angle("p", theta)?)))
    }
    #[staticmethod]
    fn rzz(theta: f64) -> PyPrismResult<Self> {
        Ok(Self(Gate::Rzz(check_angle("rzz", theta)?)))
    }

    /// Controlled phase `diag(1, e^{i*theta})` on [control, target].
    #[staticmethod]
    fn cphase(theta: f64) -> PyPrismResult<Self> {
        Ok(Self(Gate::cphase(check_angle("cphase", theta)?)))
    }

    /// Controlled-unitary with a 2x2 target matrix on [control, target].
    #[staticmethod]
    fn cu(matrix: &Bound<'_, PyAny>) -> PyPrismResult<Self> {
        Ok(Self(Gate::cu(extract_unitary_2x2(matrix)?)))
    }

    /// Multi-controlled unitary: 2x2 target matrix gated on `num_controls` controls.
    #[staticmethod]
    fn mcu(matrix: &Bound<'_, PyAny>, num_controls: u8) -> PyPrismResult<Self> {
        if num_controls < 1 {
            return Err(invalid("mcu requires at least one control qubit"));
        }
        Ok(Self(Gate::mcu(extract_unitary_2x2(matrix)?, num_controls)))
    }

    /// Dense unitary from a `2^k x 2^k` complex matrix, the first target qubit
    /// indexing the most significant bit of both matrix indices.
    ///
    /// The matrix is checked unitary and comes back as whichever gate carries
    /// it: a named gate or a one-qubit matrix at `k = 1`, a named two-qubit
    /// gate or a 4x4 matrix at `k = 2`, `mcu` when it is the identity outside
    /// its trailing 2x2 block, and a dense `k`-qubit gate otherwise.
    #[staticmethod]
    fn unitary(matrix: &Bound<'_, PyAny>) -> PyPrismResult<Self> {
        let (flat, num_qubits) = extract_square_complex_matrix(matrix)?;
        Ok(Self(Gate::unitary(flat, num_qubits)?))
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    /// Canonical gate name.
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let mut r = Reader::new(data, Kind::Gate)?;
        let gate = codec::read_lone_gate(&mut r)?;
        r.finish()?;
        Ok(Self(gate))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let mut w = Writer::new(Kind::Gate);
        codec::write_gate(&mut w, &slf.get().0)?;
        reduce(slf.as_any(), w.finish())
    }

    fn __repr__(&self) -> String {
        format!("Gate.{}", self.0.name())
    }
}

impl PyGate {
    pub fn inner(&self) -> &Gate {
        &self.0
    }
}

/// Extract a row-major `2^k x 2^k` complex matrix from a 2-D NumPy array
/// (`complex128` or `float64`) or nested Python sequence.
pub(crate) fn extract_square_complex_matrix(
    matrix: &Bound<'_, PyAny>,
) -> PyPrismResult<(Vec<Complex64>, usize)> {
    if let Ok(arr) = matrix.extract::<PyReadonlyArray2<'_, Complex64>>() {
        let view = arr.as_array();
        let shape = view.shape();
        let dim = shape[0];
        if shape[1] != dim || !dim.is_power_of_two() {
            return Err(invalid(format!(
                "matrix must be square with a power of two side, got {}x{}",
                shape[0], shape[1]
            )));
        }
        let flat = if let Some(slice) = view.as_slice() {
            // `ArrayView::as_slice` returns `Some` only for standard (C/row-major) layout.
            slice.to_vec()
        } else {
            let mut out = Vec::with_capacity(dim * dim);
            for r in 0..dim {
                for c in 0..dim {
                    out.push(view[[r, c]]);
                }
            }
            out
        };
        return Ok((flat, dim.trailing_zeros() as usize));
    }
    if let Ok(arr) = matrix.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr.as_array();
        let shape = view.shape();
        let dim = shape[0];
        if shape[1] != dim || !dim.is_power_of_two() {
            return Err(invalid(format!(
                "matrix must be square with a power of two side, got {}x{}",
                shape[0], shape[1]
            )));
        }
        let flat = if let Some(slice) = view.as_slice() {
            slice.iter().map(|&re| Complex64::new(re, 0.0)).collect()
        } else {
            let mut out = Vec::with_capacity(dim * dim);
            for r in 0..dim {
                for c in 0..dim {
                    out.push(Complex64::new(view[[r, c]], 0.0));
                }
            }
            out
        };
        return Ok((flat, dim.trailing_zeros() as usize));
    }

    let rows: Vec<Vec<Complex64>> = matrix
        .extract()
        .map_err(|_| invalid("expected a square complex matrix (nested sequence or ndarray)"))?;
    let dim = rows.len();
    if !dim.is_power_of_two() || rows.iter().any(|row| row.len() != dim) {
        return Err(invalid(format!(
            "matrix must be square with a power of two side, got {dim} rows"
        )));
    }
    let flat: Vec<Complex64> = rows.into_iter().flatten().collect();
    Ok((flat, dim.trailing_zeros() as usize))
}
