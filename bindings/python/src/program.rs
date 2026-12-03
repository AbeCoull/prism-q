//! Dynamic programs: a control-flow graph of circuits with runtime classical
//! variables, built here or parsed from OpenQASM, and run once per shot.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use prism_q::circuit::dynamic::{ClassicalExpr, ClassicalType, ClassicalValue, RotationKind};
use prism_q::circuit::openqasm::{self, Externs};
use prism_q::{
    BackendKind, CountsResult, DynamicProgram, DynamicProgramBuilder, Limits, ShotsResult,
    simulate_program as core_simulate_program,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyString, PyTuple};

use crate::backend::PyBackendKind;
use crate::circuit::PyCircuit;
use crate::error::{PyPrismError, PyPrismResult, invalid};
use crate::gate::PyGate;
use crate::limits::PyLimits;
use crate::noise::PyNoiseBuilder;
use crate::sim::{DEFAULT_SEED, PyCountsResult, PyShotsResult};

/// A program whose instruction count can depend on measurement outcomes: basic
/// blocks of circuits joined by branches on classical expressions.
#[pyclass(
    name = "DynamicProgram",
    module = "prism_q",
    frozen,
    skip_from_py_object
)]
pub struct PyDynamicProgram(DynamicProgram, Raised);

#[pymethods]
impl PyDynamicProgram {
    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.0.num_classical_bits()
    }

    /// Bits a subroutine measures into for itself, which no shot reports.
    #[getter]
    fn num_private_bits(&self) -> usize {
        self.0.num_private_bits()
    }

    #[getter]
    fn num_blocks(&self) -> usize {
        self.0.blocks().len()
    }

    /// Runtime variable names in declaration order.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.0.variables().iter().map(|v| v.name.clone()).collect()
    }

    /// The circuit a program without runtime control flow runs, else `None`.
    fn static_circuit(&self) -> Option<PyCircuit> {
        self.0.static_circuit().cloned().map(PyCircuit)
    }

    fn __repr__(&self) -> String {
        format!(
            "DynamicProgram(num_qubits={}, num_classical_bits={}, blocks={}, variables={})",
            self.0.num_qubits(),
            self.0.num_classical_bits(),
            self.0.blocks().len(),
            self.0.variables().len()
        )
    }
}

/// Structured builder for a `DynamicProgram`. Conditions, assigned values and
/// rotation angles are OpenQASM expression strings over the declared variables
/// and the classical bits (`c[i]` for one bit, `c` for all of them as an
/// unsigned integer), or plain `bool`, `int` and `float` constants.
#[pyclass(name = "DynamicProgramBuilder", module = "prism_q")]
pub struct PyDynamicProgramBuilder {
    inner: Option<DynamicProgramBuilder>,
}

impl PyDynamicProgramBuilder {
    fn inner(&mut self) -> PyPrismResult<&mut DynamicProgramBuilder> {
        self.inner
            .as_mut()
            .ok_or_else(|| invalid("the builder has already built its program"))
    }

    fn expr(&mut self, value: &Bound<'_, PyAny>) -> PyPrismResult<ClassicalExpr> {
        let builder = self.inner()?;
        if let Ok(text) = value.cast::<PyString>() {
            let text = text.to_string();
            return Ok(builder.expr(&text)?);
        }
        Ok(ClassicalExpr::Const(constant(value)?))
    }
}

fn constant(value: &Bound<'_, PyAny>) -> PyPrismResult<ClassicalValue> {
    if let Ok(flag) = value.cast::<PyBool>() {
        return Ok(ClassicalValue::Bool(flag.is_true()));
    }
    if value.is_instance_of::<PyInt>() {
        let int: i64 = value
            .extract()
            .map_err(|_| invalid("integer constant does not fit in 64 bits"))?;
        return Ok(ClassicalValue::from(int));
    }
    if value.is_instance_of::<PyFloat>() {
        let float: f64 = value
            .extract()
            .map_err(|_| invalid("float constant could not be read"))?;
        return Ok(ClassicalValue::Float(float));
    }
    Err(invalid(
        "expected an expression string or a bool, int or float constant",
    ))
}

fn classical_type(text: &str) -> PyPrismResult<ClassicalType> {
    let text = text.trim();
    let (base, width) = match text.split_once('[') {
        Some((base, rest)) => {
            let width = rest
                .strip_suffix(']')
                .and_then(|w| w.trim().parse::<u32>().ok())
                .ok_or_else(|| invalid(format!("malformed type `{text}`")))?;
            (base.trim(), Some(width))
        }
        None => (text, None),
    };
    match (base, width) {
        ("bool", None) => Ok(ClassicalType::Bool),
        ("float", width) => Ok(ClassicalType::Float {
            width: width.unwrap_or(64),
        }),
        ("angle", None) => Ok(ClassicalType::Angle),
        ("int", width) => Ok(ClassicalType::Int {
            width: width.unwrap_or(64),
        }),
        ("uint", width) => Ok(ClassicalType::Uint {
            width: width.unwrap_or(64),
        }),
        _ => Err(invalid(format!(
            "unknown type `{text}`; expected bool, int[n], uint[n], float[n] or angle"
        ))),
    }
}

fn rotation_kind(name: &str) -> PyPrismResult<RotationKind> {
    match name {
        "rx" => Ok(RotationKind::Rx),
        "ry" => Ok(RotationKind::Ry),
        "rz" => Ok(RotationKind::Rz),
        "p" | "phase" => Ok(RotationKind::Phase),
        "rzz" => Ok(RotationKind::Rzz),
        _ => Err(invalid(format!(
            "unknown rotation `{name}`; expected rx, ry, rz, p or rzz"
        ))),
    }
}

#[pymethods]
impl PyDynamicProgramBuilder {
    #[new]
    #[pyo3(signature = (num_qubits, num_classical_bits = 0))]
    fn new(num_qubits: usize, num_classical_bits: usize) -> Self {
        Self {
            inner: Some(DynamicProgramBuilder::new(num_qubits, num_classical_bits)),
        }
    }

    /// Declare a runtime variable every shot starts at `initial`. `ty` is one of
    /// `"bool"`, `"int[n]"`, `"uint[n]"`, `"float[n]"` (64 bits without `[n]`)
    /// or `"angle"`.
    #[pyo3(signature = (name, ty, initial = None))]
    fn declare<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: String,
        ty: &str,
        initial: Option<&Bound<'_, PyAny>>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let ty = classical_type(ty)?;
        let initial = match initial {
            Some(value) => constant(value)?,
            None => match ty {
                ClassicalType::Bool => ClassicalValue::Bool(false),
                ClassicalType::Float { .. } | ClassicalType::Angle => ClassicalValue::Float(0.0),
                _ => ClassicalValue::from(0i64),
            },
        };
        slf.inner()?.declare(name, ty, initial);
        Ok(slf)
    }

    fn add_gate<'py>(
        mut slf: PyRefMut<'py, Self>,
        gate: &PyGate,
        targets: Vec<usize>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        slf.inner()?.add_gate(gate.inner().clone(), &targets);
        Ok(slf)
    }

    fn add_measure(
        mut slf: PyRefMut<'_, Self>,
        qubit: usize,
        classical_bit: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        slf.inner()?.add_measure(qubit, classical_bit);
        Ok(slf)
    }

    fn add_reset(mut slf: PyRefMut<'_, Self>, qubit: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        slf.inner()?.add_reset(qubit);
        Ok(slf)
    }

    /// Append every instruction of `circuit`.
    fn append<'py>(
        mut slf: PyRefMut<'py, Self>,
        circuit: &PyCircuit,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        slf.inner()?.append(circuit.inner());
        Ok(slf)
    }

    /// Apply `kind` (`"rx"`, `"ry"`, `"rz"`, `"p"` or `"rzz"`) at the angle
    /// `angle` evaluates to when the block runs.
    fn add_rotation<'py>(
        mut slf: PyRefMut<'py, Self>,
        kind: &str,
        targets: Vec<usize>,
        angle: &Bound<'_, PyAny>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let kind = rotation_kind(kind)?;
        let angle = slf.expr(angle)?;
        slf.inner()?.add_rotation(kind, &targets, angle);
        Ok(slf)
    }

    /// Store `value` into the variable `name`, converted to its declared type.
    fn assign<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let var = slf
            .inner()?
            .variable(name)
            .ok_or_else(|| invalid(format!("no variable named `{name}`")))?;
        let value = slf.expr(value)?;
        slf.inner()?.assign(var, value);
        Ok(slf)
    }

    /// Write the low bits of `value`, an integer or a bool, to the classical
    /// bits `bits`, least significant first.
    fn write_bits<'py>(
        mut slf: PyRefMut<'py, Self>,
        bits: Vec<usize>,
        value: &Bound<'_, PyAny>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let value = slf.expr(value)?;
        slf.inner()?.write_bits(&bits, value);
        Ok(slf)
    }

    /// Open a loop that runs while `condition` holds; `name` labels it in the
    /// step-limit error. Close it with `end()`.
    fn begin_while<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: String,
        condition: &Bound<'_, PyAny>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let condition = slf.expr(condition)?;
        slf.inner()?.begin_while(name, condition);
        Ok(slf)
    }

    /// Open a branch taken when `condition` holds. Close it with `end()`.
    fn begin_if<'py>(
        mut slf: PyRefMut<'py, Self>,
        condition: &Bound<'_, PyAny>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let condition = slf.expr(condition)?;
        slf.inner()?.begin_if(condition);
        Ok(slf)
    }

    /// Switch the open `if` to its other arm, or reopen the `if` `end()` just
    /// closed.
    fn begin_else(mut slf: PyRefMut<'_, Self>) -> PyPrismResult<PyRefMut<'_, Self>> {
        slf.inner()?.begin_else()?;
        Ok(slf)
    }

    fn end(mut slf: PyRefMut<'_, Self>) -> PyPrismResult<PyRefMut<'_, Self>> {
        slf.inner()?.end()?;
        Ok(slf)
    }

    fn break_loop(mut slf: PyRefMut<'_, Self>) -> PyPrismResult<PyRefMut<'_, Self>> {
        slf.inner()?.break_loop()?;
        Ok(slf)
    }

    fn continue_loop(mut slf: PyRefMut<'_, Self>) -> PyPrismResult<PyRefMut<'_, Self>> {
        slf.inner()?.continue_loop()?;
        Ok(slf)
    }

    /// Validate and return the program. The builder cannot be used afterwards.
    fn build(&mut self) -> PyPrismResult<PyDynamicProgram> {
        let builder = self
            .inner
            .take()
            .ok_or_else(|| invalid("the builder has already built its program"))?;
        Ok(PyDynamicProgram(builder.build()?, Raised::default()))
    }
}

/// A configured run of a `DynamicProgram`. Set options with `.seed()`,
/// `.backend()`, `.limits()`, `.max_steps()` and `.noise()`, then call
/// `shots` or `sample_counts`.
#[pyclass(name = "ProgramSimulation", module = "prism_q")]
pub struct PyProgramSimulation {
    program: Py<PyDynamicProgram>,
    seed: Option<u64>,
    kind: Option<BackendKind>,
    limits: Option<Limits>,
    max_steps: Option<u64>,
    noise: Option<Py<PyNoiseBuilder>>,
}

impl PyProgramSimulation {
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        terminal: impl FnOnce(prism_q::SimulateProgram<'_, prism_q::Seeded>) -> prism_q::Result<T>
        + Send,
    ) -> PyResult<T> {
        let program = self.program.get();
        let raised = &program.1;
        let program = &program.0;
        let seed = self.seed.unwrap_or(DEFAULT_SEED);
        let kind = self.kind.clone();
        let limits = self.limits;
        let max_steps = self.max_steps;
        let rules = self.noise.as_ref().map(|rules| rules.borrow(py).0.clone());
        py.detach(|| {
            let mut sim = core_simulate_program(program);
            if let Some(k) = kind {
                sim = sim.backend(k);
            }
            if let Some(limits) = limits {
                sim = sim.limits(limits);
            }
            if let Some(bound) = max_steps {
                sim = sim.max_steps(bound);
            }
            if let Some(rules) = &rules {
                sim = sim.noise(rules);
            }
            terminal(sim.seed(seed))
        })
        .map_err(|err| raised.chain(err.into()))
    }
}

#[pymethods]
impl PyProgramSimulation {
    /// Set the random seed (default 42). Shot `i` draws from the seed a circuit
    /// run gives shot `i`.
    fn seed(mut slf: PyRefMut<'_, Self>, seed: u64) -> PyRefMut<'_, Self> {
        slf.seed = Some(seed);
        slf
    }

    fn backend(mut slf: PyRefMut<'_, Self>, kind: PyBackendKind) -> PyRefMut<'_, Self> {
        slf.kind = Some(kind.0);
        slf
    }

    /// Run under `limits` instead of the process default.
    fn limits<'py>(mut slf: PyRefMut<'py, Self>, limits: &PyLimits) -> PyRefMut<'py, Self> {
        slf.limits = Some(limits.0);
        slf
    }

    /// Bound the blocks one shot may run (default 1,000,000). A shot past it
    /// raises `PrismError` with `kind == "step_limit"` naming the loop.
    fn max_steps(mut slf: PyRefMut<'_, Self>, max_steps: u64) -> PyRefMut<'_, Self> {
        slf.max_steps = Some(max_steps);
        slf
    }

    /// Sample one noisy trajectory per shot, `rules` compiled against each block
    /// and each runtime rotation. Readout error flips the returned record, not
    /// the bits a branch reads.
    fn noise(mut slf: PyRefMut<'_, Self>, rules: Py<PyNoiseBuilder>) -> PyRefMut<'_, Self> {
        slf.noise = Some(rules);
        slf
    }

    fn shots(&self, py: Python<'_>, num_shots: usize) -> PyResult<PyShotsResult> {
        let result: ShotsResult = self.run(py, |sim| sim.shots(num_shots))?;
        Ok(PyShotsResult::from_result(result))
    }

    fn sample_counts(&self, py: Python<'_>, num_shots: usize) -> PyResult<PyCountsResult> {
        let result: CountsResult = self.run(py, |sim| sim.sample_counts(num_shots))?;
        Ok(PyCountsResult::from_result(result))
    }
}

/// Parse OpenQASM 3.0 with `while`, `break`, `continue` and runtime classical
/// values into a `DynamicProgram`.
///
/// `inputs` maps `input` names to bool, int or float values. A program holds no
/// slot to bind, so every `input` it declares needs one. `externs` maps `extern`
/// names to callables; a call over a measured value runs once per evaluation in a
/// shot, taking the GIL each time.
#[pyfunction]
#[pyo3(signature = (source, inputs = None, externs = None))]
pub fn parse_qasm_dynamic(
    source: &str,
    inputs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
    externs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
) -> PyResult<PyDynamicProgram> {
    let inputs = input_values(inputs)?;
    let inputs: Vec<(&str, ClassicalValue)> = inputs
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let raised = Raised::default();
    let program = match extern_functions(externs, &raised)? {
        Some(externs) => openqasm::parse_dynamic_with_externs(source, &inputs, &externs),
        None => openqasm::parse_dynamic_with_inputs(source, &inputs),
    }
    .map_err(|err| raised.chain(err.into()))?;
    Ok(PyDynamicProgram(program, raised))
}

/// The exceptions `externs` callables raised, by the message of the
/// `PrismError` each became, so the error a caller sees can chain its cause.
#[derive(Clone, Default)]
pub(crate) struct Raised(Arc<Mutex<HashMap<String, PyErr>>>);

impl Raised {
    fn keep(&self, message: &str, err: PyErr) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(message.to_string())
            .or_insert(err);
    }

    /// `err` as a Python exception whose `__cause__` is the exception raised
    /// under its message, if any; the rest are dropped.
    pub(crate) fn chain(&self, err: PyPrismError) -> PyErr {
        let cause = {
            let mut raised = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let cause = match &err.0 {
                prism_q::PrismError::InvalidParameter { message } => raised.remove(message),
                _ => None,
            };
            raised.clear();
            cause
        };
        let chained: PyErr = err.into();
        if cause.is_some() {
            Python::attach(|py| chained.set_cause(py, cause));
        }
        chained
    }
}

/// The callables an OpenQASM `externs` mapping holds, each called with bool,
/// int or float arguments and expected to return one of those; `None` when no
/// mapping was passed. An exception a callable raises is kept in `raised`.
pub(crate) fn extern_functions(
    externs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
    raised: &Raised,
) -> PyPrismResult<Option<Externs>> {
    let Some(externs) = externs else {
        return Ok(None);
    };
    let mut functions = Externs::new();
    for (name, function) in externs {
        if !function.is_callable() {
            return Err(invalid(format!("extern `{name}` takes a callable")));
        }
        let function = function.unbind();
        let label = name.clone();
        let raised = raised.clone();
        functions.register(name, move |args| {
            Python::attach(|py| {
                let failed = |message: String| prism_q::PrismError::InvalidParameter { message };
                let args = args
                    .iter()
                    .map(|value| {
                        Ok(match *value {
                            ClassicalValue::Bool(flag) => {
                                PyBool::new(py, flag).to_owned().into_any()
                            }
                            ClassicalValue::Int(int) => int.into_pyobject(py)?.into_any(),
                            ClassicalValue::Float(float) => float.into_pyobject(py)?.into_any(),
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()
                    .and_then(|args| PyTuple::new(py, args))
                    .map_err(|err| failed(format!("extern `{label}`: {err}")))?;
                let value = function.bind(py).call1(args).map_err(|err| {
                    let message = format!("extern `{label}` raised {err}");
                    raised.keep(&message, err);
                    failed(message)
                })?;
                constant(&value).map_err(|_| {
                    failed(format!(
                        "extern `{label}` returned {value}, which is not a bool, int or float"
                    ))
                })
            })
        });
    }
    Ok(Some(functions))
}

/// The values an OpenQASM `inputs` mapping holds, in name order.
pub(crate) fn input_values(
    inputs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
) -> PyPrismResult<Vec<(String, ClassicalValue)>> {
    inputs
        .into_iter()
        .flatten()
        .map(|(name, value)| {
            let value = constant(&value)
                .map_err(|_| invalid(format!("input `{name}` takes a bool, int or float")))?;
            Ok((name, value))
        })
        .collect()
}

/// Start a `ProgramSimulation` for `program`.
#[pyfunction]
pub fn simulate_program(program: Py<PyDynamicProgram>) -> PyProgramSimulation {
    PyProgramSimulation {
        program,
        seed: None,
        kind: None,
        limits: None,
        max_steps: None,
        noise: None,
    }
}

/// Parse a dynamic OpenQASM 3.0 program and run `shots` shots with automatic
/// backend selection.
#[pyfunction]
#[pyo3(signature = (source, shots, seed = DEFAULT_SEED))]
pub fn run_qasm_dynamic(
    py: Python<'_>,
    source: &str,
    shots: usize,
    seed: u64,
) -> PyPrismResult<PyShotsResult> {
    let result = py.detach(|| prism_q::run_qasm_dynamic(source, shots, seed))?;
    Ok(PyShotsResult::from_result(result))
}
