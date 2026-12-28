//! OpenQASM parsers and `prism_q.circuits` generator submodule.

use std::collections::BTreeMap;

use prism_q::circuit::dynamic::ClassicalValue;
use prism_q::circuit::openqasm;
use prism_q::circuits;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::error::{PyPrismResult, invalid};
use crate::graphs::PyGraph;
use crate::numpy_util::F64Vec;
use crate::parameter::PyParameters;
use crate::program::Raised;

use super::*;

/// Parse an OpenQASM 3.0 (or 2.0-compatible) string into a [`Circuit`].
///
/// `externs` maps `extern` names to callables, each called at parse time with
/// the folded arguments.
#[pyfunction]
#[pyo3(signature = (source, externs = None))]
pub fn parse_qasm(
    source: &str,
    externs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
) -> PyResult<PyCircuit> {
    let raised = Raised::default();
    let circuit = match crate::program::extern_functions(externs, &raised)? {
        Some(externs) => openqasm::parse_with_externs(source, &externs),
        None => openqasm::parse(source),
    }
    .map_err(|err| raised.chain(err.into()))?;
    Ok(PyCircuit(circuit))
}

/// Return a circuit template and its named input slots in declaration order.
///
/// `inputs` maps `input` names to bool, int or float values, each folded as a
/// constant; an unsupplied `float` or `angle` input keeps its slot. `externs`
/// maps `extern` names to callables, as `parse_qasm` takes them.
#[pyfunction]
#[pyo3(signature = (source, inputs = None, externs = None))]
pub fn parse_qasm_parametric(
    source: &str,
    inputs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
    externs: Option<BTreeMap<String, Bound<'_, PyAny>>>,
) -> PyResult<(PyCircuit, PyParameters)> {
    let inputs = crate::program::input_values(inputs)?;
    let inputs: Vec<(&str, ClassicalValue)> = inputs
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let raised = Raised::default();
    let (circuit, parameters) = match crate::program::extern_functions(externs, &raised)? {
        Some(externs) => openqasm::parse_parametric_with_externs(source, &inputs, &externs),
        None => openqasm::parse_parametric_with_inputs(source, &inputs),
    }
    .map_err(|err| raised.chain(err.into()))?;
    let parameters = PyParameters::against(parameters, &circuit);
    Ok((PyCircuit(circuit), parameters))
}

macro_rules! circuit_fn {
    ($name:ident, $call:path, ($($arg:ident : $ty:ty),*), ($($sig:tt)*)) => {
        #[pyfunction]
        #[pyo3(signature = ($($sig)*))]
        fn $name($($arg : $ty),*) -> PyCircuit {
            PyCircuit($call($($arg),*))
        }
    };
}

#[pyfunction]
#[pyo3(signature = (n))]
fn qft(n: usize) -> PyPrismResult<PyCircuit> {
    if n == 0 || n > u8::MAX as usize {
        return Err(invalid(format!(
            "qft requires between 1 and {} qubits, got {n}",
            u8::MAX
        )));
    }
    Ok(PyCircuit(circuits::qft_circuit(n)))
}

#[pyfunction]
#[pyo3(signature = (n, depth, seed = 42))]
fn random(n: usize, depth: usize, seed: u64) -> PyPrismResult<PyCircuit> {
    Ok(PyCircuit(circuits::random_circuit(n, depth, seed)))
}

#[pyfunction]
#[pyo3(signature = (n, layers, seed = 42))]
fn hardware_efficient_ansatz(n: usize, layers: usize, seed: u64) -> PyPrismResult<PyCircuit> {
    Ok(PyCircuit(circuits::hardware_efficient_ansatz(
        n, layers, seed,
    )))
}

#[pyfunction]
#[pyo3(signature = (n, depth, seed = 42))]
fn clifford_heavy(n: usize, depth: usize, seed: u64) -> PyPrismResult<PyCircuit> {
    Ok(PyCircuit(circuits::clifford_heavy_circuit(n, depth, seed)))
}

circuit_fn!(clifford_random_pairs, circuits::clifford_random_pairs, (n: usize, depth: usize, seed: u64), (n, depth, seed = 42));

#[pyfunction]
#[pyo3(signature = (n, layers, seed = 42))]
fn qaoa(n: usize, layers: usize, seed: u64) -> PyPrismResult<PyCircuit> {
    Ok(PyCircuit(circuits::qaoa_circuit(n, layers, seed)))
}

circuit_fn!(single_qubit_rotation, circuits::single_qubit_rotation_circuit, (n: usize, depth: usize, seed: u64), (n, depth, seed = 42));
circuit_fn!(quantum_volume, circuits::quantum_volume_circuit, (n: usize, depth: usize, seed: u64), (n, depth, seed = 42));
circuit_fn!(cz_chain, circuits::cz_chain_circuit, (n: usize, depth: usize, seed: u64), (n, depth, seed = 42));

#[pyfunction]
#[pyo3(signature = (n))]
fn phase_estimation(n: usize) -> PyPrismResult<PyCircuit> {
    if n < 2 {
        return Err(invalid("phase_estimation requires at least 2 qubits"));
    }
    Ok(PyCircuit(circuits::phase_estimation_circuit(n)))
}

#[pyfunction]
#[pyo3(signature = (n_pairs))]
fn independent_bell_pairs(n_pairs: usize) -> PyPrismResult<PyCircuit> {
    n_pairs
        .checked_mul(2)
        .ok_or_else(|| invalid("independent_bell_pairs qubit count overflows usize"))?;
    Ok(PyCircuit(circuits::independent_bell_pairs(n_pairs)))
}

#[pyfunction]
#[pyo3(signature = (num_blocks, block_size, depth, seed = 42))]
fn independent_random_blocks(
    num_blocks: usize,
    block_size: usize,
    depth: usize,
    seed: u64,
) -> PyPrismResult<PyCircuit> {
    num_blocks
        .checked_mul(block_size)
        .ok_or_else(|| invalid("independent_random_blocks qubit count overflows usize"))?;
    Ok(PyCircuit(circuits::independent_random_blocks(
        num_blocks, block_size, depth, seed,
    )))
}

#[pyfunction]
#[pyo3(signature = (num_blocks, block_size, depth, seed = 42))]
fn local_clifford_blocks(
    num_blocks: usize,
    block_size: usize,
    depth: usize,
    seed: u64,
) -> PyPrismResult<PyCircuit> {
    num_blocks
        .checked_mul(block_size)
        .ok_or_else(|| invalid("local_clifford_blocks qubit count overflows usize"))?;
    Ok(PyCircuit(circuits::local_clifford_blocks(
        num_blocks, block_size, depth, seed,
    )))
}

#[pyfunction]
#[pyo3(signature = (n, depth, t_fraction = 0.1, seed = 42))]
fn clifford_t(n: usize, depth: usize, t_fraction: f64, seed: u64) -> PyPrismResult<PyCircuit> {
    if !t_fraction.is_finite() || !(0.0..=1.0).contains(&t_fraction) {
        return Err(invalid("t_fraction must be finite and in [0.0, 1.0]"));
    }
    Ok(PyCircuit(circuits::clifford_t_circuit(
        n, depth, t_fraction, seed,
    )))
}

#[pyfunction]
fn ghz(n: usize) -> PyPrismResult<PyCircuit> {
    if n == 0 {
        return Err(invalid("ghz requires at least one qubit"));
    }
    Ok(PyCircuit(circuits::ghz_circuit(n)))
}

#[pyfunction]
fn w_state(n: usize) -> PyPrismResult<PyCircuit> {
    if n == 0 {
        return Err(invalid("w_state requires at least one qubit"));
    }
    Ok(PyCircuit(circuits::w_state_circuit(n)))
}

#[pyfunction]
#[pyo3(signature = (n, seed = 42))]
fn random_clifford(n: usize, seed: u64) -> PyPrismResult<PyCircuit> {
    if n == 0 {
        return Err(invalid("random_clifford requires at least one qubit"));
    }
    Ok(PyCircuit(circuits::random_clifford_circuit(n, seed)))
}

/// MaxCut QAOA state of `graph`: `Rzz(-gamma w)` on every edge, then `Rx(2 beta)`, per layer.
#[pyfunction]
fn maxcut_qaoa(graph: &PyGraph, beta: F64Vec, gamma: F64Vec) -> PyPrismResult<PyCircuit> {
    if beta.len() != gamma.len() {
        return Err(invalid(format!(
            "expected one beta and one gamma per layer, got {} and {}",
            beta.len(),
            gamma.len()
        )));
    }
    Ok(PyCircuit(circuits::maxcut_qaoa_circuit(
        &graph.0, &beta, &gamma,
    )))
}

/// Build and register the `prism_q.circuits` submodule.
pub fn register_circuits(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "circuits")?;
    m.add_function(wrap_pyfunction!(qft, &m)?)?;
    m.add_function(wrap_pyfunction!(ghz, &m)?)?;
    m.add_function(wrap_pyfunction!(w_state, &m)?)?;
    m.add_function(wrap_pyfunction!(random, &m)?)?;
    m.add_function(wrap_pyfunction!(random_clifford, &m)?)?;
    m.add_function(wrap_pyfunction!(hardware_efficient_ansatz, &m)?)?;
    m.add_function(wrap_pyfunction!(clifford_heavy, &m)?)?;
    m.add_function(wrap_pyfunction!(clifford_random_pairs, &m)?)?;
    m.add_function(wrap_pyfunction!(qaoa, &m)?)?;
    m.add_function(wrap_pyfunction!(maxcut_qaoa, &m)?)?;
    m.add_function(wrap_pyfunction!(single_qubit_rotation, &m)?)?;
    m.add_function(wrap_pyfunction!(clifford_t, &m)?)?;
    m.add_function(wrap_pyfunction!(quantum_volume, &m)?)?;
    m.add_function(wrap_pyfunction!(cz_chain, &m)?)?;
    m.add_function(wrap_pyfunction!(phase_estimation, &m)?)?;
    m.add_function(wrap_pyfunction!(independent_bell_pairs, &m)?)?;
    m.add_function(wrap_pyfunction!(independent_random_blocks, &m)?)?;
    m.add_function(wrap_pyfunction!(local_clifford_blocks, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_q::{PauliAxis, PauliTerm};

    #[test]
    fn check_trotter_rejects_order_zero_and_accepts_valid_orders() {
        let h =
            PauliObservable::from_terms([(1.0, vec![PauliTerm::new(0, PauliAxis::Z)])]).unwrap();
        assert!(check_trotter(1, &h, 1, 0).is_err());
        assert!(check_trotter(1, &h, 1, 3).is_err());
        assert!(matches!(
            check_trotter(1, &h, 1, 1),
            Ok(TrotterOrder::First)
        ));
        assert!(matches!(
            check_trotter(1, &h, 1, 2),
            Ok(TrotterOrder::Second)
        ));
        assert!(matches!(
            check_trotter(1, &h, 1, 4),
            Ok(TrotterOrder::Suzuki(2))
        ));
    }
}
