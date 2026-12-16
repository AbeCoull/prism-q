//! Python bindings for classical shadows (shadow tomography) and stabilizer overlap.

use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::{
    ClassicalShadow, ReadoutError, RobustShadowCalibration, ShadowEnsemble, ShadowEstimate,
};
use pyo3::prelude::*;

use crate::backend::PyStabilizerBackend;
use crate::error::{PyPrismResult, invalid};
use crate::noise::PyNoiseBuilder;
use crate::sim::{
    DEFAULT_SEED, PauliString, PyPauliObservable, PyReducedDensityMatrix, PyRunMetadata,
    parse_observables,
};

/// Measurement unitary ensemble for classical shadow acquisition.
#[pyclass(name = "ShadowEnsemble", module = "prism_q", from_py_object)]
#[derive(Clone)]
pub struct PyShadowEnsemble(pub(crate) ShadowEnsemble);

#[pymethods]
impl PyShadowEnsemble {
    #[staticmethod]
    fn local_pauli() -> Self {
        Self(ShadowEnsemble::LocalPauli)
    }

    #[staticmethod]
    fn global_clifford() -> Self {
        Self(ShadowEnsemble::GlobalClifford)
    }

    #[staticmethod]
    #[pyo3(signature = (observable, eta = 0.9))]
    fn derandomized_pauli(observable: &PyPauliObservable, eta: f64) -> Self {
        Self(ShadowEnsemble::DerandomizedPauli {
            observable: observable.inner().clone(),
            eta,
        })
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            ShadowEnsemble::LocalPauli => "ShadowEnsemble.local_pauli()".to_string(),
            ShadowEnsemble::GlobalClifford => "ShadowEnsemble.global_clifford()".to_string(),
            ShadowEnsemble::DerandomizedPauli { eta, .. } => {
                format!("ShadowEnsemble.derandomized_pauli(eta={eta})")
            }
            _ => format!("ShadowEnsemble({:?})", self.0),
        }
    }
}

/// Statistical summary returned by a classical shadow estimator.
#[pyclass(name = "ShadowEstimate", module = "prism_q")]
#[derive(Clone)]
pub struct PyShadowEstimate(pub(crate) ShadowEstimate);

#[pymethods]
impl PyShadowEstimate {
    #[getter]
    fn mean(&self) -> f64 {
        self.0.mean
    }

    #[getter]
    fn median_of_means(&self) -> f64 {
        self.0.median_of_means
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.0.std_error
    }

    #[getter]
    fn batch_spread(&self) -> f64 {
        self.0.batch_spread
    }

    #[getter]
    fn shadow_norm_bound(&self) -> f64 {
        self.0.shadow_norm_bound
    }

    #[getter]
    fn num_batches(&self) -> usize {
        self.0.num_batches
    }

    fn __repr__(&self) -> String {
        format!(
            "ShadowEstimate(mean={:.6}, median_of_means={:.6}, std_error={:.6}, num_batches={})",
            self.0.mean, self.0.median_of_means, self.0.std_error, self.0.num_batches
        )
    }
}

/// Estimated noise attenuation factors for robust classical shadow mitigation.
#[pyclass(name = "RobustShadowCalibration", module = "prism_q")]
#[derive(Clone)]
pub struct PyRobustShadowCalibration(pub(crate) RobustShadowCalibration);

#[pymethods]
impl PyRobustShadowCalibration {
    /// Estimate attenuation factors from an existing `|0>^n` calibration shadow.
    #[staticmethod]
    fn from_calibration_shadow(
        py: Python<'_>,
        shadow: &PyClassicalShadow,
        max_weight: usize,
    ) -> PyPrismResult<Self> {
        let cal =
            py.detach(|| RobustShadowCalibration::from_calibration_shadow(&shadow.0, max_weight))?;
        Ok(Self(cal))
    }

    /// Run a `|0>^n` calibration experiment under a rule-based `NoiseBuilder`.
    #[staticmethod]
    #[pyo3(signature = (num_qubits, ensemble, noise_builder, num_snapshots, max_weight, seed = DEFAULT_SEED))]
    fn calibrate(
        py: Python<'_>,
        num_qubits: usize,
        ensemble: PyShadowEnsemble,
        noise_builder: &PyNoiseBuilder,
        num_snapshots: usize,
        max_weight: usize,
        seed: u64,
    ) -> PyPrismResult<Self> {
        let builder = noise_builder.0.clone();
        let cal = py.detach(|| {
            RobustShadowCalibration::calibrate(
                num_qubits,
                ensemble.0,
                &builder,
                num_snapshots,
                seed,
                max_weight,
            )
        })?;
        Ok(Self(cal))
    }

    /// Run a `|0>^n` calibration experiment under per-qubit `(p01, p10)` readout error.
    #[staticmethod]
    #[pyo3(signature = (num_qubits, ensemble, readout, num_snapshots, max_weight, seed = DEFAULT_SEED))]
    fn calibrate_with_readout(
        py: Python<'_>,
        num_qubits: usize,
        ensemble: PyShadowEnsemble,
        readout: Vec<Option<(f64, f64)>>,
        num_snapshots: usize,
        max_weight: usize,
        seed: u64,
    ) -> PyPrismResult<Self> {
        let ro: Vec<Option<ReadoutError>> = readout
            .into_iter()
            .map(|item| item.map(|(p01, p10)| ReadoutError { p01, p10 }))
            .collect();
        let cal = py.detach(|| {
            RobustShadowCalibration::calibrate_with_readout(
                num_qubits,
                ensemble.0,
                ro,
                num_snapshots,
                seed,
                max_weight,
            )
        })?;
        Ok(Self(cal))
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    #[getter]
    fn weight_factors(&self) -> Vec<f64> {
        self.0.weight_factors.clone()
    }

    #[getter]
    fn weight_std_errors(&self) -> Vec<f64> {
        self.0.weight_std_errors.clone()
    }

    #[getter]
    fn global_factor(&self) -> Option<f64> {
        self.0.global_factor
    }

    #[getter]
    fn global_std_error(&self) -> Option<f64> {
        self.0.global_std_error
    }

    #[getter]
    fn num_snapshots(&self) -> usize {
        self.0.num_snapshots
    }

    fn factor_for_weight(&self, weight: usize) -> PyPrismResult<f64> {
        Ok(self.0.factor_for_weight(weight)?)
    }

    fn global_factor_checked(&self) -> PyPrismResult<f64> {
        Ok(self.0.global_factor_checked()?)
    }

    fn __repr__(&self) -> String {
        format!(
            "RobustShadowCalibration(num_qubits={}, num_snapshots={}, global_factor={:?})",
            self.0.num_qubits(),
            self.0.num_snapshots,
            self.0.global_factor
        )
    }
}

/// Compact bit-packed collection of classical shadow snapshots.
#[pyclass(name = "ClassicalShadow", module = "prism_q")]
pub struct PyClassicalShadow(pub(crate) ClassicalShadow);

#[pymethods]
impl PyClassicalShadow {
    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    #[getter]
    fn num_snapshots(&self) -> usize {
        self.0.num_snapshots()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.0.seed()
    }

    #[getter]
    fn ensemble_name(&self) -> &'static str {
        self.0.ensemble_name()
    }

    #[getter]
    fn metadata(&self) -> PyRunMetadata {
        PyRunMetadata::new(self.0.metadata.clone())
    }

    fn prepare_tableaux(&self, py: Python<'_>) {
        py.detach(|| self.0.prepare_tableaux());
    }

    #[pyo3(signature = (observable, num_batches = 9))]
    fn estimate_pauli(
        &self,
        py: Python<'_>,
        observable: PauliString,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let mut parsed = parse_observables(vec![observable])?;
        let terms = parsed.pop().expect("single observable");
        let est = py.detach(|| self.0.estimate_pauli(&terms, num_batches))?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (observables, num_batches = 9))]
    fn estimate_paulis(
        &self,
        py: Python<'_>,
        observables: Vec<PauliString>,
        num_batches: usize,
    ) -> PyPrismResult<Vec<PyShadowEstimate>> {
        let parsed = parse_observables(observables)?;
        let ests = py.detach(|| self.0.estimate_paulis(&parsed, num_batches))?;
        Ok(ests.into_iter().map(PyShadowEstimate).collect())
    }

    #[pyo3(signature = (observable, num_batches = 9))]
    fn estimate_observable(
        &self,
        py: Python<'_>,
        observable: &PyPauliObservable,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let obs = observable.inner().clone();
        let est = py.detach(|| self.0.estimate_observable(&obs, num_batches))?;
        Ok(PyShadowEstimate(est))
    }

    fn estimate_reduced_density_matrix(
        &self,
        py: Python<'_>,
        qubits: Vec<usize>,
    ) -> PyPrismResult<PyReducedDensityMatrix> {
        let rdm = py.detach(|| self.0.estimate_reduced_density_matrix(&qubits))?;
        Ok(PyReducedDensityMatrix::from_core(rdm))
    }

    #[pyo3(signature = (target, num_batches = 9))]
    fn estimate_fidelity_stabilizer(
        &self,
        py: Python<'_>,
        target: &PyStabilizerBackend,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let t = target.inner().clone();
        let est = py.detach(|| self.0.estimate_fidelity_stabilizer(&t, num_batches))?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (targets, num_batches = 9))]
    fn estimate_fidelity_stabilizers(
        &self,
        py: Python<'_>,
        targets: Vec<PyRef<'_, PyStabilizerBackend>>,
        num_batches: usize,
    ) -> PyPrismResult<Vec<PyShadowEstimate>> {
        let owned: Vec<prism_q::StabilizerBackend> =
            targets.iter().map(|t| t.inner().clone()).collect();
        let ests = py.detach(|| {
            let refs: Vec<&prism_q::StabilizerBackend> = owned.iter().collect();
            self.0.estimate_fidelity_stabilizers(&refs, num_batches)
        })?;
        Ok(ests.into_iter().map(PyShadowEstimate).collect())
    }

    #[pyo3(signature = (target, num_batches = 9))]
    fn estimate_fidelity_statevector(
        &self,
        py: Python<'_>,
        target: Vec<Complex64>,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let est = py.detach(|| self.0.estimate_fidelity_statevector(&target, num_batches))?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (subsystem, num_batches = 9))]
    fn estimate_purity(
        &self,
        py: Python<'_>,
        subsystem: Vec<usize>,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let est = py.detach(|| self.0.estimate_purity(&subsystem, num_batches))?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (subsystem, num_batches = 9))]
    fn estimate_renyi2_entropy(
        &self,
        py: Python<'_>,
        subsystem: Vec<usize>,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let est = py.detach(|| self.0.estimate_renyi2_entropy(&subsystem, num_batches))?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (other, subsystem = None, num_batches = 9))]
    fn estimate_overlap(
        &self,
        py: Python<'_>,
        other: &PyClassicalShadow,
        subsystem: Option<Vec<usize>>,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let est = py.detach(|| {
            self.0
                .estimate_overlap(&other.0, subsystem.as_deref(), num_batches)
        })?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (observable, calibration, num_batches = 9))]
    fn estimate_pauli_mitigated(
        &self,
        py: Python<'_>,
        observable: PauliString,
        calibration: &PyRobustShadowCalibration,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let mut parsed = parse_observables(vec![observable])?;
        let terms = parsed.pop().expect("single observable");
        let cal = calibration.0.clone();
        let est = py.detach(|| self.0.estimate_pauli_mitigated(&terms, num_batches, &cal))?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (observables, calibration, num_batches = 9))]
    fn estimate_paulis_mitigated(
        &self,
        py: Python<'_>,
        observables: Vec<PauliString>,
        calibration: &PyRobustShadowCalibration,
        num_batches: usize,
    ) -> PyPrismResult<Vec<PyShadowEstimate>> {
        let parsed = parse_observables(observables)?;
        let cal = calibration.0.clone();
        let ests = py.detach(|| self.0.estimate_paulis_mitigated(&parsed, num_batches, &cal))?;
        Ok(ests.into_iter().map(PyShadowEstimate).collect())
    }

    #[pyo3(signature = (observable, calibration, num_batches = 9))]
    fn estimate_observable_mitigated(
        &self,
        py: Python<'_>,
        observable: &PyPauliObservable,
        calibration: &PyRobustShadowCalibration,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let obs = observable.inner().clone();
        let cal = calibration.0.clone();
        let est = py.detach(|| {
            self.0
                .estimate_observable_mitigated(&obs, num_batches, &cal)
        })?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (target, calibration, num_batches = 9))]
    fn estimate_fidelity_stabilizer_mitigated(
        &self,
        py: Python<'_>,
        target: &PyStabilizerBackend,
        calibration: &PyRobustShadowCalibration,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let t = target.inner().clone();
        let cal = calibration.0.clone();
        let est = py.detach(|| {
            self.0
                .estimate_fidelity_stabilizer_mitigated(&t, num_batches, &cal)
        })?;
        Ok(PyShadowEstimate(est))
    }

    #[pyo3(signature = (target, calibration, num_batches = 9))]
    fn estimate_fidelity_statevector_mitigated(
        &self,
        py: Python<'_>,
        target: Vec<Complex64>,
        calibration: &PyRobustShadowCalibration,
        num_batches: usize,
    ) -> PyPrismResult<PyShadowEstimate> {
        let cal = calibration.0.clone();
        let est = py.detach(|| {
            self.0
                .estimate_fidelity_statevector_mitigated(&target, num_batches, &cal)
        })?;
        Ok(PyShadowEstimate(est))
    }

    fn __repr__(&self) -> String {
        format!(
            "ClassicalShadow(num_qubits={}, num_snapshots={}, ensemble={:?})",
            self.0.num_qubits(),
            self.0.num_snapshots(),
            self.0.ensemble_name()
        )
    }
}

/// Squared overlap `|<phi_1 | phi_2>|^2` between two stabilizer tableaux of equal width.
#[pyfunction]
pub fn stabilizer_overlap_sq(
    left: &PyStabilizerBackend,
    right: &PyStabilizerBackend,
) -> PyPrismResult<f64> {
    let n = left.inner().num_qubits();
    if right.inner().num_qubits() != n {
        return Err(invalid(format!(
            "stabilizer width mismatch: left has {n} qubits, right has {}",
            right.inner().num_qubits()
        )));
    }
    Ok(prism_q::stabilizer_overlap_sq(
        left.inner(),
        right.inner(),
        n,
    ))
}
