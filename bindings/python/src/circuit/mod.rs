//! Circuit, builder, classical condition, OpenQASM parsing, and generator bindings.

mod builder;
mod circuit_type;
mod generators;

use prism_q::{Circuit, ClassicalCondition, Gate, PauliObservable, PauliTerm, TrotterOrder};
use pyo3::prelude::*;

use crate::codec::{self, Kind, Reader, Writer};
use crate::error::{PyPrismResult, invalid};
use crate::pickle::{Reduced, reduce};
use crate::sim::parse_pauli_string;

pub use builder::PyCircuitBuilder;
pub use circuit_type::{PySaveSpec, PyZxTeleportReport};
pub use generators::{parse_qasm, parse_qasm_parametric, register_circuits};

/// A quantum circuit. Construct via [`CircuitBuilder`], [`parse_qasm`], or one
/// of the reusable circuit generators under `prism_q.circuits`.
#[pyclass(name = "Circuit", module = "prism_q", from_py_object)]
#[derive(Clone)]
pub struct PyCircuit(pub Circuit);

pub(super) fn check_qubit(
    num_qubits: usize,
    qubit: usize,
    label: impl std::fmt::Display,
) -> PyPrismResult<()> {
    if qubit >= num_qubits {
        return Err(invalid(format!(
            "{label} {qubit} out of range (circuit has {num_qubits} qubits)"
        )));
    }
    Ok(())
}

pub(super) fn check_classical_bit(num_bits: usize, bit: usize) -> PyPrismResult<()> {
    if bit >= num_bits {
        return Err(invalid(format!(
            "classical bit {bit} out of range (circuit has {num_bits} classical bits)"
        )));
    }
    Ok(())
}

/// Parse `(qubit, axis)` factors and reject what `Circuit::add_pauli_rotation`
/// panics on, so bad input reaches Python as a `PrismError`.
pub(super) fn check_pauli_factors(
    num_qubits: usize,
    factors: Vec<(usize, String)>,
) -> PyPrismResult<Vec<PauliTerm>> {
    if factors.is_empty() {
        return Err(invalid("pauli rotation needs at least one factor"));
    }
    let terms = parse_pauli_string(&factors)?;
    for (idx, term) in terms.iter().enumerate() {
        check_qubit(num_qubits, term.qubit, format!("factor[{idx}] qubit"))?;
    }
    let mut seen: Vec<usize> = terms.iter().map(|t| t.qubit).collect();
    seen.sort_unstable();
    if let Some(pair) = seen.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(invalid(format!(
            "pauli rotation has duplicate factor on qubit {}",
            pair[0]
        )));
    }
    Ok(terms)
}

/// Bounds-check the Hamiltonian's qubits and read the integer `order` a Python
/// caller passes: 1, 2, or an even `2k` for the Suzuki formula of that order.
pub(super) fn check_trotter(
    num_qubits: usize,
    hamiltonian: &PauliObservable,
    steps: usize,
    order: usize,
) -> PyPrismResult<TrotterOrder> {
    if steps == 0 {
        return Err(invalid("trotter expansion needs at least one step"));
    }
    for (_, string) in hamiltonian.terms() {
        for term in string {
            check_qubit(num_qubits, term.qubit, "hamiltonian qubit")?;
        }
    }
    match order {
        1 => Ok(TrotterOrder::First),
        2 => Ok(TrotterOrder::Second),
        even if even > 0 && even & 1 == 0 => Ok(TrotterOrder::Suzuki(even / 2)),
        _ => Err(invalid(format!(
            "trotter order must be 1, 2, or a positive even number, got {order}"
        ))),
    }
}

pub(super) fn check_distinct(qubits: &[usize]) -> PyPrismResult<()> {
    for (idx, qubit) in qubits.iter().enumerate() {
        if qubits[..idx].contains(qubit) {
            return Err(invalid(format!("qubit {qubit} named twice")));
        }
    }
    Ok(())
}

pub(super) fn check_gate_qubits<const N: usize>(
    num_qubits: usize,
    args: [(usize, &str); N],
) -> PyPrismResult<()> {
    for (q, name) in args {
        check_qubit(num_qubits, q, name)?;
    }
    check_distinct(&args.map(|(q, _)| q))
}

pub(super) fn check_mcu_targets(
    num_qubits: usize,
    controls: &[usize],
    target: usize,
) -> PyPrismResult<()> {
    if controls.is_empty() {
        return Err(invalid("mcu requires at least one control qubit"));
    }
    if controls.len() > u8::MAX as usize {
        return Err(invalid(format!(
            "mcu supports at most {} control qubits, got {}",
            u8::MAX,
            controls.len()
        )));
    }
    for (idx, &control) in controls.iter().enumerate() {
        check_qubit(num_qubits, control, format!("control[{idx}]"))?;
    }
    check_qubit(num_qubits, target, "target")?;
    if controls.contains(&target) {
        return Err(invalid(format!("qubit {target} named twice")));
    }
    check_distinct(controls)
}

pub(super) const REPR_MAX_QUBITS: usize = 64;
pub(super) const REPR_MAX_MOMENTS: usize = 200;

/// A runtime test on measured classical bits that guards a gate or region.
#[pyclass(
    name = "ClassicalCondition",
    module = "prism_q",
    frozen,
    from_py_object
)]
#[derive(Clone)]
pub struct PyClassicalCondition(pub ClassicalCondition);

/// Classical bits `condition` reads.
pub(crate) fn condition_bits(condition: &ClassicalCondition) -> PyPrismResult<Vec<usize>> {
    Ok(match condition {
        ClassicalCondition::BitIsOne(bit) | ClassicalCondition::BitIsZero(bit) => vec![*bit],
        ClassicalCondition::Parity { bits, .. } => bits.to_vec(),
        ClassicalCondition::RegisterEquals { offset, size, .. }
        | ClassicalCondition::RegisterNotEquals { offset, size, .. } => {
            let end = offset
                .checked_add(*size)
                .ok_or_else(|| invalid("classical register range overflows"))?;
            (*offset..end).collect()
        }
        other => {
            return Err(invalid(format!(
                "condition {other:?} is newer than this binding"
            )));
        }
    })
}

pub(crate) fn check_condition(
    num_bits: usize,
    condition: &ClassicalCondition,
) -> PyPrismResult<()> {
    condition
        .validate_bits(num_bits)
        .map_err(|err| invalid(err.to_string()))
}

pub(crate) fn check_targets(
    num_qubits: usize,
    gate: &Gate,
    targets: &[usize],
) -> PyPrismResult<()> {
    gate.validate_targets(targets, num_qubits)
        .map_err(|err| match err {
            prism_q::PrismError::InvalidParameter { .. } => err.into(),
            other => invalid(other.to_string()),
        })
}

pub(super) fn check_register(size: usize, value: u64) -> PyPrismResult<()> {
    if size == 0 || size > 64 {
        return Err(invalid(format!(
            "register conditions span 1 to 64 bits, got {size}"
        )));
    }
    if size < 64 && value >> size != 0 {
        return Err(invalid(format!(
            "value {value} does not fit in a {size}-bit register"
        )));
    }
    Ok(())
}

#[pymethods]
impl PyClassicalCondition {
    /// Holds when classical bit `bit` reads `value`.
    #[staticmethod]
    #[pyo3(signature = (bit, value = true))]
    fn bit(bit: usize, value: bool) -> Self {
        Self(if value {
            ClassicalCondition::BitIsOne(bit)
        } else {
            ClassicalCondition::BitIsZero(bit)
        })
    }

    /// Holds when the XOR of `bits` equals `expected`.
    #[staticmethod]
    #[pyo3(signature = (bits, expected = true))]
    fn parity(bits: Vec<usize>, expected: bool) -> PyPrismResult<Self> {
        if bits.is_empty() {
            return Err(invalid("parity condition needs at least one bit"));
        }
        Ok(Self(ClassicalCondition::Parity {
            bits: bits.into_boxed_slice(),
            expected,
        }))
    }

    /// Holds when bits `offset .. offset + size`, read with `offset` as the
    /// least significant bit, equal `value`.
    #[staticmethod]
    fn register_equals(offset: usize, size: usize, value: u64) -> PyPrismResult<Self> {
        check_register(size, value)?;
        Ok(Self(ClassicalCondition::RegisterEquals {
            offset,
            size,
            value,
        }))
    }

    /// The negation of `register_equals` over the same bits.
    #[staticmethod]
    fn register_not_equals(offset: usize, size: usize, value: u64) -> PyPrismResult<Self> {
        check_register(size, value)?;
        Ok(Self(ClassicalCondition::RegisterNotEquals {
            offset,
            size,
            value,
        }))
    }

    /// The condition that holds exactly when this one does not.
    fn negate(&self) -> Self {
        Self(self.0.negate())
    }

    fn __invert__(&self) -> Self {
        self.negate()
    }

    /// Classical bits the condition reads.
    #[getter]
    fn bits(&self) -> PyPrismResult<Vec<usize>> {
        condition_bits(&self.0)
    }

    /// Evaluate against a classical record, bit `i` at index `i`.
    fn evaluate(&self, classical_bits: Vec<bool>) -> PyPrismResult<bool> {
        check_condition(classical_bits.len(), &self.0)?;
        Ok(self.0.evaluate(&classical_bits))
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        let mut r = Reader::new(data, Kind::Condition)?;
        let condition = codec::read_condition(&mut r)?;
        r.finish()?;
        Ok(Self(condition))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let mut w = Writer::new(Kind::Condition);
        codec::write_condition(&mut w, &slf.get().0)?;
        reduce(slf.as_any(), w.finish())
    }

    fn __repr__(&self) -> String {
        format!("ClassicalCondition({:?})", self.0)
    }
}
