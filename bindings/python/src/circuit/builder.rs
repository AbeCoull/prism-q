//! `CircuitBuilder` and guarded-region replay Python bindings.

use prism_q::{CircuitBuilder, Instruction};
use pyo3::prelude::*;

use crate::error::{PyPrismResult, invalid};
use crate::gate::PyGate;
use crate::parameter::PyParameters;
use crate::sim::{Hamiltonian, parse_axis};

use super::*;

/// Replay `instructions` onto `builder`, which has no generic append.
pub(super) fn replay(
    builder: &mut CircuitBuilder,
    instructions: Vec<Instruction>,
) -> PyPrismResult<()> {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                builder.gate(gate, &targets);
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                builder.measure(qubit, classical_bit);
            }
            Instruction::Reset { qubit } => {
                builder.reset(qubit);
            }
            Instruction::Barrier { qubits } => {
                builder.barrier(&qubits);
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                builder.conditional(condition, gate, &targets);
            }
            Instruction::Region(region) => {
                let body = region.body().to_vec();
                let mut nested = Ok(());
                builder.guarded(region.condition().clone(), |inner| {
                    nested = replay(inner, body);
                });
                nested?;
            }
            Instruction::Save { label, .. } => {
                return Err(invalid(format!(
                    "save point `{label}` cannot sit inside a guarded region"
                )));
            }
        }
    }
    Ok(())
}

/// Call `body` on a fresh builder of the given width and take what it appended.
pub(super) fn region_body(
    body: &Bound<'_, PyAny>,
    num_qubits: usize,
    num_bits: usize,
) -> PyResult<Vec<Instruction>> {
    let builder = Bound::new(
        body.py(),
        PyCircuitBuilder {
            inner: CircuitBuilder::new_with_classical(num_qubits, num_bits),
        },
    )?;
    body.call1((builder.clone(),))?;
    let builder = builder.borrow();
    let circuit = builder.inner.circuit();
    if circuit.num_qubits != num_qubits || circuit.num_classical_bits != num_bits {
        return Err(invalid(
            "a guarded body cannot widen the circuit (measure_pauli_product or measure_all)",
        )
        .into());
    }
    Ok(circuit.instructions.clone())
}

/// True when a measurement in `instructions` writes one of `bits`.
pub(super) fn writes_any(instructions: &[Instruction], bits: &[usize]) -> bool {
    instructions.iter().any(|inst| match inst {
        Instruction::Measure { classical_bit, .. } => bits.contains(classical_bit),
        Instruction::Region(region) => writes_any(region.body(), bits),
        _ => false,
    })
}

/// Circuit builder whose gate methods return the builder for chaining;
/// [`build`](Self::build) extracts the [`Circuit`].
#[pyclass(name = "CircuitBuilder", module = "prism_q")]
pub struct PyCircuitBuilder {
    inner: CircuitBuilder,
}

#[pymethods]
impl PyCircuitBuilder {
    #[new]
    #[pyo3(signature = (num_qubits, num_classical_bits = 0))]
    fn new(num_qubits: usize, num_classical_bits: usize) -> Self {
        Self {
            inner: CircuitBuilder::new_with_classical(num_qubits, num_classical_bits),
        }
    }

    fn id(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.id(q);
        Ok(slf)
    }
    fn x(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.x(q);
        Ok(slf)
    }
    fn y(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.y(q);
        Ok(slf)
    }
    fn z(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.z(q);
        Ok(slf)
    }
    fn h(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.h(q);
        Ok(slf)
    }
    fn s(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.s(q);
        Ok(slf)
    }
    fn sdg(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.sdg(q);
        Ok(slf)
    }
    fn t(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.t(q);
        Ok(slf)
    }
    fn tdg(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.tdg(q);
        Ok(slf)
    }
    fn sx(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.sx(q);
        Ok(slf)
    }
    fn sxdg(mut slf: PyRefMut<'_, Self>, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.sxdg(q);
        Ok(slf)
    }

    fn rx(mut slf: PyRefMut<'_, Self>, theta: f64, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "gate `rx` angle must be finite, got {theta}"
            )));
        }
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.rx(theta, q);
        Ok(slf)
    }
    fn ry(mut slf: PyRefMut<'_, Self>, theta: f64, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "gate `ry` angle must be finite, got {theta}"
            )));
        }
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.ry(theta, q);
        Ok(slf)
    }
    fn rz(mut slf: PyRefMut<'_, Self>, theta: f64, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "gate `rz` angle must be finite, got {theta}"
            )));
        }
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.rz(theta, q);
        Ok(slf)
    }
    fn p(mut slf: PyRefMut<'_, Self>, theta: f64, q: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "gate `p` angle must be finite, got {theta}"
            )));
        }
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.p(theta, q);
        Ok(slf)
    }

    fn rzz(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        q0: usize,
        q1: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "gate `rzz` angle must be finite, got {theta}"
            )));
        }
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(q0, "q0"), (q1, "q1")])?;
        slf.inner.rzz(theta, q0, q1);
        Ok(slf)
    }

    /// Append the Pauli rotation `exp(-i * theta * P / 2)`, taking the
    /// `(qubit, axis)` factors `Circuit.add_pauli_rotation` takes and lowering
    /// the same way. Chain `.param(slot)` after it to make the angle bindable.
    fn pauli_rotation(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        factors: Vec<(usize, String)>,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "Pauli rotation angle must be finite, got {theta}"
            )));
        }
        let terms = check_pauli_factors(slf.inner.circuit().num_qubits, factors)?;
        slf.inner.pauli_rotation(theta, &terms);
        Ok(slf)
    }

    /// Append a product-formula approximation of `exp(-i H t)` as
    /// `Circuit.add_trotter` does, with the same `steps` and integer `order`.
    #[pyo3(signature = (hamiltonian, t, steps=1, order=2))]
    fn trotter<'py>(
        mut slf: PyRefMut<'py, Self>,
        hamiltonian: Hamiltonian<'py>,
        t: f64,
        steps: usize,
        order: usize,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        hamiltonian.check_width(slf.inner.circuit().num_qubits)?;
        let observable = hamiltonian.observable()?;
        let order = check_trotter(slf.inner.circuit().num_qubits, &observable, steps, order)?;
        slf.inner.trotter(&observable, t, steps, order);
        Ok(slf)
    }

    /// Bind the most recently appended gate to parameter `slot` for
    /// `Simulation.expectation_gradient` and `PreparedCircuit`. Several gates
    /// may share a slot (their gradients accumulate and binding writes one
    /// angle to each). Example: `builder.rz(theta, q).param(0)`.
    fn param(mut slf: PyRefMut<'_, Self>, slot: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        let bindable = matches!(
            slf.inner.circuit().instructions.last(),
            Some(Instruction::Gate { gate, .. }) if gate.pauli_generator().is_some()
        );
        if !bindable {
            return Err(invalid(
                "param() requires the last appended instruction to be a gate carrying an angle (rx, ry, rz, rzz, p, pauli_rot)",
            ));
        }
        slf.inner.param(slot);
        Ok(slf)
    }

    /// The `(instruction_index, parameter_slot)` links recorded by `param`, for
    /// passing to `Simulation.expectation_gradient`.
    fn parameter_links(&self) -> Vec<(usize, usize)> {
        self.inner
            .parameters()
            .links()
            .iter()
            .map(|l| (l.instruction, l.slot))
            .collect()
    }

    /// The parameter set recorded by `param`, for `PreparedCircuit` and
    /// `Parameters.bind`. Pinned to the circuit as it stands, so binding after
    /// further edits fails rather than writing the wrong gates.
    fn parameters(&self) -> PyParameters {
        let circuit = self.inner.circuit();
        PyParameters::against(self.inner.parameters().clone().pinned_to(circuit), circuit)
    }

    fn cx(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.cx(control, target);
        Ok(slf)
    }

    fn cz(mut slf: PyRefMut<'_, Self>, q0: usize, q1: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(q0, "q0"), (q1, "q1")])?;
        slf.inner.cz(q0, q1);
        Ok(slf)
    }

    fn swap(
        mut slf: PyRefMut<'_, Self>,
        q0: usize,
        q1: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(q0, "q0"), (q1, "q1")])?;
        slf.inner.swap(q0, q1);
        Ok(slf)
    }

    fn cphase(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.cphase(theta, control, target);
        Ok(slf)
    }

    fn cu<'py>(
        mut slf: PyRefMut<'py, Self>,
        matrix: &Bound<'_, PyAny>,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        let mat = crate::gate::extract_2x2(matrix)?;
        slf.inner.cu(mat, control, target);
        Ok(slf)
    }

    fn mcu<'py>(
        mut slf: PyRefMut<'py, Self>,
        matrix: &Bound<'_, PyAny>,
        controls: Vec<usize>,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        check_mcu_targets(slf.inner.circuit().num_qubits, &controls, target)?;
        let mat = crate::gate::extract_2x2(matrix)?;
        slf.inner.mcu(mat, &controls, target);
        Ok(slf)
    }

    /// Append a `2^k x 2^k` complex unitary matrix on `targets`.
    fn unitary<'py>(
        mut slf: PyRefMut<'py, Self>,
        matrix: &Bound<'_, PyAny>,
        targets: Vec<usize>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let (flat, num_qubits) = crate::gate::extract_square_complex_matrix(matrix)?;
        if targets.len() != num_qubits {
            return Err(crate::error::PyPrismError(prism_q::PrismError::GateArity {
                gate: "unitary".into(),
                expected: num_qubits,
                got: targets.len(),
            }));
        }
        let mut tmp = prism_q::Circuit::new(slf.inner.circuit().num_qubits, 0);
        tmp.add_unitary(flat, &targets)?;
        slf.inner.compose(&tmp);
        Ok(slf)
    }

    /// Append a controlled `2^k x 2^k` unitary matrix on `targets`.
    #[pyo3(signature = (matrix, controls, targets, control_values = None))]
    fn controlled_unitary<'py>(
        mut slf: PyRefMut<'py, Self>,
        matrix: &Bound<'_, PyAny>,
        controls: Vec<usize>,
        targets: Vec<usize>,
        control_values: Option<Vec<bool>>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let (flat, num_qubits) = crate::gate::extract_square_complex_matrix(matrix)?;
        if targets.len() != num_qubits {
            return Err(crate::error::PyPrismError(prism_q::PrismError::GateArity {
                gate: "unitary".into(),
                expected: num_qubits,
                got: targets.len(),
            }));
        }
        let values = control_values.unwrap_or_else(|| vec![true; controls.len()]);
        let mut tmp = prism_q::Circuit::new(slf.inner.circuit().num_qubits, 0);
        tmp.add_controlled_unitary(flat, &controls, &values, &targets)?;
        slf.inner.compose(&tmp);
        Ok(slf)
    }

    /// Append the general rotation `U(theta, phi, lam)` of OpenQASM's `u` and
    /// `u3`, as one fused matrix.
    fn u(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        phi: f64,
        lam: f64,
        q: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, q, "qubit")?;
        slf.inner.u(theta, phi, lam, q);
        Ok(slf)
    }

    /// Append `exp(-i * theta * XX / 2)`; `.param(slot)` may follow.
    fn rxx(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        q0: usize,
        q1: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(q0, "q0"), (q1, "q1")])?;
        slf.inner.rxx(theta, q0, q1);
        Ok(slf)
    }

    /// Append `exp(-i * theta * YY / 2)`; `.param(slot)` may follow.
    fn ryy(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        q0: usize,
        q1: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(q0, "q0"), (q1, "q1")])?;
        slf.inner.ryy(theta, q0, q1);
        Ok(slf)
    }

    fn cy(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.cy(control, target);
        Ok(slf)
    }

    fn ch(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.ch(control, target);
        Ok(slf)
    }

    fn crx(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.crx(theta, control, target);
        Ok(slf)
    }

    fn cry(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.cry(theta, control, target);
        Ok(slf)
    }

    fn crz(
        mut slf: PyRefMut<'_, Self>,
        theta: f64,
        control: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (target, "target")])?;
        slf.inner.crz(theta, control, target);
        Ok(slf)
    }

    /// Append iSWAP, lowered to the six Clifford gates the QASM parser emits.
    fn iswap(
        mut slf: PyRefMut<'_, Self>,
        q0: usize,
        q1: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(q0, "q0"), (q1, "q1")])?;
        slf.inner.iswap(q0, q1);
        Ok(slf)
    }

    /// Append a Toffoli flipping `target` when both controls are |1>.
    fn ccx(
        mut slf: PyRefMut<'_, Self>,
        control0: usize,
        control1: usize,
        target: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(
            num_qubits,
            [
                (control0, "control0"),
                (control1, "control1"),
                (target, "target"),
            ],
        )?;
        slf.inner.ccx(control0, control1, target);
        Ok(slf)
    }

    /// Append a controlled swap of `q0` and `q1`.
    fn cswap(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        q0: usize,
        q1: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        check_gate_qubits(num_qubits, [(control, "control"), (q0, "q0"), (q1, "q1")])?;
        slf.inner.cswap(control, q0, q1);
        Ok(slf)
    }

    fn measure(
        mut slf: PyRefMut<'_, Self>,
        qubit: usize,
        classical_bit: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let circuit = slf.inner.circuit();
        check_qubit(circuit.num_qubits, qubit, "qubit")?;
        check_classical_bit(circuit.num_classical_bits, classical_bit)?;
        slf.inner.measure(qubit, classical_bit);
        Ok(slf)
    }

    fn measure_all(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.inner.measure_all();
        slf
    }

    /// Measure `qubit` along `axis` (`"X"`, `"Y"` or `"Z"`) into
    /// `classical_bit`, `+1` reading False. The qubit is left in the Z
    /// eigenstate, not the `axis` one.
    fn measure_in_basis<'py>(
        mut slf: PyRefMut<'py, Self>,
        qubit: usize,
        axis: &str,
        classical_bit: usize,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let circuit = slf.inner.circuit();
        check_qubit(circuit.num_qubits, qubit, "qubit")?;
        check_classical_bit(circuit.num_classical_bits, classical_bit)?;
        let axis = parse_axis(axis)?;
        slf.inner.measure_in_basis(qubit, axis, classical_bit);
        Ok(slf)
    }

    /// Measure the Pauli product over `(qubit, axis)` factors into
    /// `classical_bit`, `+1` reading False, leaving the named qubits in the
    /// post-measurement eigenstate.
    ///
    /// The parity collects on one extra qubit appended past the register on the
    /// first call, so the built circuit is one qubit wider. Later calls reset
    /// that qubit, which takes the circuit off the compiled sampling route.
    fn measure_pauli_product(
        mut slf: PyRefMut<'_, Self>,
        factors: Vec<(usize, String)>,
        classical_bit: usize,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let circuit = slf.inner.circuit();
        let terms = check_pauli_factors(circuit.num_qubits, factors)?;
        check_classical_bit(circuit.num_classical_bits, classical_bit)?;
        slf.inner.measure_pauli_product(&terms, classical_bit);
        Ok(slf)
    }

    fn reset(mut slf: PyRefMut<'_, Self>, qubit: usize) -> PyPrismResult<PyRefMut<'_, Self>> {
        check_qubit(slf.inner.circuit().num_qubits, qubit, "qubit")?;
        slf.inner.reset(qubit);
        Ok(slf)
    }

    /// Append `gate` on `targets`, applied only when `condition` holds.
    fn conditional<'py>(
        mut slf: PyRefMut<'py, Self>,
        condition: PyClassicalCondition,
        gate: &PyGate,
        targets: Vec<usize>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let circuit = slf.inner.circuit();
        check_targets(circuit.num_qubits, gate.inner(), &targets)?;
        check_condition(circuit.num_classical_bits, &condition.0)?;
        slf.inner
            .conditional(condition.0, gate.inner().clone(), &targets);
        Ok(slf)
    }

    /// Append a region that runs only when `condition` holds, and with
    /// `else_body` one that runs only when it does not.
    ///
    /// Each body is called with a fresh `CircuitBuilder` of the same width,
    /// whose indices are this circuit's; whatever it appends, measurement and
    /// reset included, becomes the region. An `else_body` needs a `body` that
    /// does not measure into a bit the condition reads.
    #[pyo3(signature = (condition, body, else_body = None))]
    fn guarded<'py>(
        slf: Bound<'py, Self>,
        condition: PyClassicalCondition,
        body: Bound<'py, PyAny>,
        else_body: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let (num_qubits, num_bits) = {
            let builder = slf.borrow();
            let circuit = builder.inner.circuit();
            (circuit.num_qubits, circuit.num_classical_bits)
        };
        check_condition(num_bits, &condition.0)?;
        let then_body = region_body(&body, num_qubits, num_bits)?;
        let else_body = else_body
            .map(|body| region_body(&body, num_qubits, num_bits))
            .transpose()?;
        if else_body.is_some() && writes_any(&then_body, &condition_bits(&condition.0)?) {
            return Err(invalid(
                "an else branch needs a body that does not measure into a bit the condition reads",
            )
            .into());
        }
        {
            let mut builder = slf.borrow_mut();
            let mut replayed = Ok(());
            builder.inner.guarded(condition.0.clone(), |inner| {
                replayed = replay(inner, then_body);
            });
            replayed?;
            if let Some(else_body) = else_body {
                let mut replayed = Ok(());
                builder.inner.guarded(condition.0.negate(), |inner| {
                    replayed = replay(inner, else_body);
                });
                replayed?;
            }
        }
        Ok(slf)
    }

    fn barrier(
        mut slf: PyRefMut<'_, Self>,
        qubits: Vec<usize>,
    ) -> PyPrismResult<PyRefMut<'_, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        for (idx, &qubit) in qubits.iter().enumerate() {
            check_qubit(num_qubits, qubit, format!("qubits[{idx}]"))?;
        }
        slf.inner.barrier(&qubits);
        Ok(slf)
    }

    fn gate<'py>(
        mut slf: PyRefMut<'py, Self>,
        gate: &PyGate,
        targets: Vec<usize>,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        check_targets(slf.inner.circuit().num_qubits, gate.inner(), &targets)?;
        slf.inner.gate(gate.inner().clone(), &targets);
        Ok(slf)
    }

    /// Append every instruction of `other` onto this builder.
    fn compose<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyCircuit,
    ) -> PyPrismResult<PyRefMut<'py, Self>> {
        let num_qubits = slf.inner.circuit().num_qubits;
        let num_clbits = slf.inner.circuit().num_classical_bits;
        if other.0.num_qubits > num_qubits {
            return Err(invalid(format!(
                "cannot compose circuit with {} qubits onto builder with {num_qubits} qubits",
                other.0.num_qubits
            )));
        }
        if other.0.num_classical_bits > num_clbits {
            return Err(invalid(format!(
                "cannot compose circuit with {} classical bits onto builder with {num_clbits} classical bits",
                other.0.num_classical_bits
            )));
        }
        slf.inner.compose(&other.0);
        Ok(slf)
    }

    /// Return a copy of the circuit so far. The builder stays usable afterward.
    fn build(&self) -> PyCircuit {
        PyCircuit(self.inner.circuit().clone())
    }

    /// `build()` and `parameters()` in one call, as `parse_qasm_parametric` returns
    /// them. The builder stays usable afterward.
    fn build_parametric(&self) -> (PyCircuit, PyParameters) {
        (self.build(), self.parameters())
    }
}
