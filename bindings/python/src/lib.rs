//! PyO3 bindings over the public `prism-q` API. The compiled module is
//! `prism_q._prism_q`, re-exported by the pure-Python `prism_q` package.

use pyo3::prelude::*;

mod analyze;
mod backend;
mod braket;
mod circuit;
mod codec;
mod dag_ad;
mod distributed;
mod error;
mod gate;
mod gpu;
mod graphs;
mod limits;
mod noise;
mod numpy_util;
mod optimization;
mod parameter;
mod pickle;
mod plan;
mod program;
mod pulse;
mod qec;
mod quotient;
mod sampler;
mod session;
mod shadow;
mod sim;
mod spectral_dm;
mod surrogate;
mod threading;

use backend::{PyBackendKind, PyStabilizerBackend};
use braket::PyBraketProgram;
use circuit::{PyCircuit, PyCircuitBuilder, PyClassicalCondition, PySaveSpec, PyZxTeleportReport};
use dag_ad::{PyPauliDagAd, PyPauliDagGradient, PyPauliDagOptions};
use error::PrismError;
use gate::PyGate;
use gpu::{PyGpuContext, PyGpuInfo};
use limits::PyLimits;
use noise::{
    PyDeviceCalibration, PyDriftDistribution, PyErrorChainComplex, PyGateCalibration, PyGateFilter,
    PyGateTimes, PyNoiseBuilder, PyNoiseChannel, PyNoiseModel, PyQubitCalibration,
};
use parameter::{PyParameters, PyPreparedAdjoint, PyPreparedCircuit};
use program::{PyDynamicProgram, PyDynamicProgramBuilder, PyProgramSimulation};
use qec::{
    PyBpOsdDecoder, PyDetectorErrorModel, PyEffectiveDistance, PyHeraldedDem, PyLeadingAsymptote,
    PyMatchingDecoder, PyQecBasis, PyQecCircuitNoise, PyQecCompiledSampler, PyQecNoise,
    PyQecObservableEstimate, PyQecProgram, PyQecSampleResult, PyQecTStrategy, PyRecordRef,
    PySplittingEstimate, PySplittingLevel, PySplittingOptions, PyTesseractDecodeReport,
    PyTesseractDecoder, PyUnionFindDecoder,
};
use quotient::{PyCompiledPauliQuotient, PyPauliQuotientReport};
use sampler::PyCompiledSampler;
use session::{PySession, PySessionCheckpoint};
use shadow::{PyClassicalShadow, PyRobustShadowCalibration, PyShadowEnsemble, PyShadowEstimate};
use sim::{
    PyBondReport, PyCountsResult, PyEntropyResult, PyExpectationGradient, PyExpectationJacobian,
    PyExpectationResult, PyExpectationVjp, PyMarginalsResult, PyObservableExpectation,
    PyObservableVariance, PyOverlapResult, PyPauliObservable, PyReducedDensityMatrix,
    PyRunMetadata, PyRunOutcome, PyShotsResult, PySimulation,
};
use spectral_dm::{
    PySpectralDmGradient, PySpectralDmOptions, PySpectralDmReport, PySpectralDmState,
};
use surrogate::{PySurrogateOptions, PySurrogateReport, PyTrigonometricSurrogate};
use threading::PyThreadPool;

#[pymodule]
fn _prism_q(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PrismError", m.py().get_type::<PrismError>())?;

    m.add_class::<PyGate>()?;
    m.add_class::<PyCircuit>()?;
    m.add_class::<PyCircuitBuilder>()?;
    m.add_class::<PySaveSpec>()?;
    m.add_class::<PyZxTeleportReport>()?;
    m.add_class::<PyClassicalCondition>()?;
    m.add_class::<PyBackendKind>()?;
    m.add_class::<PyStabilizerBackend>()?;
    m.add_class::<PyParameters>()?;
    m.add_class::<PyPreparedCircuit>()?;
    m.add_class::<PyPreparedAdjoint>()?;
    m.add_class::<PyGpuContext>()?;
    m.add_class::<PyGpuInfo>()?;
    m.add_class::<crate::distributed::PyDistributedContext>()?;
    m.add_class::<PyNoiseChannel>()?;
    m.add_class::<PyGateFilter>()?;
    m.add_class::<PyNoiseBuilder>()?;
    m.add_class::<PyNoiseModel>()?;
    m.add_class::<PyDeviceCalibration>()?;
    m.add_class::<PyQubitCalibration>()?;
    m.add_class::<PyGateCalibration>()?;
    m.add_class::<PyErrorChainComplex>()?;
    m.add_class::<PyGateTimes>()?;
    m.add_class::<PyDriftDistribution>()?;
    m.add_class::<PySimulation>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PySessionCheckpoint>()?;
    m.add_class::<PyRunOutcome>()?;
    m.add_class::<PyShotsResult>()?;
    m.add_class::<PyCountsResult>()?;
    m.add_class::<PyCompiledSampler>()?;
    m.add_class::<PyRunMetadata>()?;
    m.add_class::<PyBondReport>()?;
    m.add_class::<PyPauliObservable>()?;
    m.add_class::<PyObservableExpectation>()?;
    m.add_class::<PyObservableVariance>()?;
    m.add_class::<PyEntropyResult>()?;
    m.add_class::<PyExpectationGradient>()?;
    m.add_class::<PyExpectationVjp>()?;
    m.add_class::<PyExpectationJacobian>()?;
    m.add_class::<PySurrogateOptions>()?;
    m.add_class::<PySurrogateReport>()?;
    m.add_class::<PyTrigonometricSurrogate>()?;
    m.add_class::<PyCompiledPauliQuotient>()?;
    m.add_class::<PyPauliQuotientReport>()?;
    m.add_class::<PySpectralDmOptions>()?;
    m.add_class::<PySpectralDmReport>()?;
    m.add_class::<PySpectralDmGradient>()?;
    m.add_class::<PySpectralDmState>()?;
    m.add_class::<PyPauliDagOptions>()?;
    m.add_class::<PyPauliDagGradient>()?;
    m.add_class::<PyPauliDagAd>()?;
    m.add_class::<PyExpectationResult>()?;
    m.add_class::<PyMarginalsResult>()?;
    m.add_class::<PyOverlapResult>()?;
    m.add_class::<PyReducedDensityMatrix>()?;
    m.add_class::<PyQecBasis>()?;
    m.add_class::<PyRecordRef>()?;
    m.add_class::<PyQecNoise>()?;
    m.add_class::<PyQecProgram>()?;
    m.add_class::<PyQecSampleResult>()?;
    m.add_class::<PyQecTStrategy>()?;
    m.add_class::<PyQecCompiledSampler>()?;
    m.add_class::<PyQecObservableEstimate>()?;
    m.add_class::<PyDetectorErrorModel>()?;
    m.add_class::<PyEffectiveDistance>()?;
    m.add_class::<PyLeadingAsymptote>()?;
    m.add_class::<PyHeraldedDem>()?;
    m.add_class::<PyUnionFindDecoder>()?;
    m.add_class::<PyQecCircuitNoise>()?;
    m.add_class::<PyMatchingDecoder>()?;
    m.add_class::<PyBpOsdDecoder>()?;
    m.add_class::<PyTesseractDecoder>()?;
    m.add_class::<PyTesseractDecodeReport>()?;
    m.add_class::<PySplittingOptions>()?;
    m.add_class::<PySplittingLevel>()?;
    m.add_class::<PySplittingEstimate>()?;
    m.add_class::<PyBraketProgram>()?;
    m.add_class::<PyDynamicProgram>()?;
    m.add_class::<PyDynamicProgramBuilder>()?;
    m.add_class::<PyProgramSimulation>()?;
    m.add_class::<PyThreadPool>()?;
    m.add_class::<PyLimits>()?;
    m.add_class::<plan::PyPlan>()?;
    m.add_class::<plan::PyQuery>()?;
    m.add_class::<analyze::PyAnalysisReport>()?;
    m.add_class::<analyze::PyFeasibilityAssessment>()?;
    m.add_class::<analyze::PyCircuitStructure>()?;
    m.add_class::<analyze::PyResourceReport>()?;
    m.add_class::<analyze::PyBackendResourceEstimate>()?;
    m.add_class::<analyze::PyBackendCandidate>()?;
    m.add_class::<analyze::PyRecommendation>()?;
    m.add_class::<PyShadowEnsemble>()?;
    m.add_class::<PyShadowEstimate>()?;
    m.add_class::<PyRobustShadowCalibration>()?;
    m.add_class::<PyClassicalShadow>()?;

    m.add_function(wrap_pyfunction!(circuit::parse_qasm, m)?)?;
    m.add_function(wrap_pyfunction!(circuit::parse_qasm_parametric, m)?)?;
    m.add_function(wrap_pyfunction!(braket::parse_braket, m)?)?;
    m.add_function(wrap_pyfunction!(program::parse_qasm_dynamic, m)?)?;
    m.add_function(wrap_pyfunction!(program::run_qasm_dynamic, m)?)?;
    m.add_function(wrap_pyfunction!(program::simulate_program, m)?)?;
    m.add_function(wrap_pyfunction!(analyze::analyze, m)?)?;
    m.add_function(wrap_pyfunction!(sim::simulate, m)?)?;
    m.add_function(wrap_pyfunction!(sim::run_qasm, m)?)?;
    m.add_function(wrap_pyfunction!(sim::run_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::gpu_info, m)?)?;
    m.add_function(wrap_pyfunction!(limits::set_default_limits, m)?)?;
    m.add_function(wrap_pyfunction!(limits::default_limits, m)?)?;
    m.add_function(wrap_pyfunction!(noise::noisy_marginals_analytical, m)?)?;
    m.add_function(wrap_pyfunction!(dag_ad::run_noisy_expectation_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(shadow::stabilizer_overlap_sq, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_dm::run_spectral_dm_gradient, m)?)?;

    circuit::register_circuits(m)?;
    graphs::register_graphs(m)?;
    optimization::register_optimization(m)?;
    pulse::register_pulse(m)?;

    Ok(())
}
