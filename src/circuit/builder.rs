//! Fluent circuit builder with method chaining.
//!
//! ```
//! use prism_q::CircuitBuilder;
//!
//! let result = CircuitBuilder::new(2)
//!     .h(0).cx(0, 1)
//!     .run(42)
//!     .expect("simulation failed");
//! let probs = result.probabilities.expect("no probabilities").to_vec();
//! assert!((probs[0] - 0.5).abs() < 1e-10);
//! assert!((probs[3] - 0.5).abs() < 1e-10);
//! ```

use num_complex::Complex64;

use super::gate_library;
use super::parameter::Parameters;
use super::{
    Circuit, ClassicalCondition, Instruction, SmallVec, TrotterOrder, append_axis_to_z_rotation,
    append_parity_rotations, guarded,
};
use crate::gates::Gate;
use crate::observable::PauliObservable;
use crate::pauli::{PauliAxis, PauliTerm};

/// Fluent builder for quantum circuits.
///
/// Call [`build`](Self::build) to extract the finished [`Circuit`], or
/// use [`run`](Self::run) / [`run_with`](Self::run_with) for direct execution.
///
/// [`param`](Self::param) binds the most recently appended gate to a parameter
/// slot. Retrieve the recorded set with [`parameters`](Self::parameters) or
/// [`build_parametric`](Self::build_parametric).
///
/// Gate and measurement methods panic when a qubit or classical bit index is
/// out of bounds or a gate names the same qubit twice.
///
/// # Examples
///
/// ```
/// use prism_q::{CircuitBuilder, simulate};
///
/// let circuit = CircuitBuilder::new(2).h(0).cx(0, 1).build();
/// let result = simulate(&circuit).seed(42).run().expect("simulation failed");
/// let probs = result.probabilities.expect("no probabilities").to_vec();
/// assert!((probs[0] - 0.5).abs() < 1e-10);
/// assert!((probs[3] - 0.5).abs() < 1e-10);
/// ```
pub struct CircuitBuilder {
    circuit: Circuit,
    params: Parameters,
    parity_scratch: Option<usize>,
    in_guarded: bool,
}

macro_rules! gate_1q {
    ($name:ident, $variant:ident) => {
        pub fn $name(&mut self, q: usize) -> &mut Self {
            self.circuit.add_gate(Gate::$variant, &[q]);
            self
        }
    };
}

macro_rules! gate_1q_param {
    ($name:ident, $variant:ident) => {
        pub fn $name(&mut self, theta: f64, q: usize) -> &mut Self {
            self.circuit.add_gate(Gate::$variant(theta), &[q]);
            self
        }
    };
}

macro_rules! gate_2q {
    ($name:ident, $variant:ident, $a:ident, $b:ident) => {
        pub fn $name(&mut self, $a: usize, $b: usize) -> &mut Self {
            self.circuit.add_gate(Gate::$variant, &[$a, $b]);
            self
        }
    };
}

impl CircuitBuilder {
    /// Create a builder for a circuit with `num_qubits` qubits and no classical bits.
    pub fn new(num_qubits: usize) -> Self {
        Self::new_with_classical(num_qubits, 0)
    }

    pub fn new_with_classical(num_qubits: usize, num_classical_bits: usize) -> Self {
        Self {
            circuit: Circuit::new(num_qubits, num_classical_bits),
            params: Parameters::new(0),
            parity_scratch: None,
            in_guarded: false,
        }
    }

    gate_1q!(id, Id);
    gate_1q!(x, X);
    gate_1q!(y, Y);
    gate_1q!(z, Z);
    gate_1q!(h, H);
    gate_1q!(s, S);
    gate_1q!(sdg, Sdg);
    gate_1q!(t, T);
    gate_1q!(tdg, Tdg);
    gate_1q!(sx, SX);
    gate_1q!(sxdg, SXdg);

    gate_1q_param!(rx, Rx);
    gate_1q_param!(ry, Ry);
    gate_1q_param!(rz, Rz);
    gate_1q_param!(p, P);

    pub fn rzz(&mut self, theta: f64, q0: usize, q1: usize) -> &mut Self {
        self.circuit.add_gate(Gate::Rzz(theta), &[q0, q1]);
        self
    }

    /// Append the Pauli rotation `exp(-i θ P / 2)` for the Pauli string given
    /// as one factor per qubit, lowering as
    /// [`Circuit::add_pauli_rotation`] does.
    ///
    /// # Panics
    /// Panics if `factors` is empty or names a qubit twice.
    pub fn pauli_rotation(&mut self, theta: f64, factors: &[PauliTerm]) -> &mut Self {
        self.circuit.add_pauli_rotation(theta, factors);
        self
    }

    /// Append a product-formula approximation of `exp(-i H t)` as
    /// [`Circuit::add_trotter`] does.
    ///
    /// # Panics
    /// Panics if `steps` is zero, if `order` is `Suzuki(0)`, or if a term names
    /// a qubit out of bounds.
    pub fn trotter(
        &mut self,
        hamiltonian: &PauliObservable,
        t: f64,
        steps: usize,
        order: TrotterOrder,
    ) -> &mut Self {
        self.circuit.add_trotter(hamiltonian, t, steps, order);
        self
    }

    /// Bind the most recently appended gate to parameter `slot`. Several gates
    /// may share a slot: binding writes one angle to each and the adjoint
    /// gradient accumulates them. Example: `builder.rz(theta, q).param(0)`.
    ///
    /// The declared slot count grows to cover the highest slot named here.
    ///
    /// # Panics
    /// Panics if called inside a [`guarded`](Self::guarded) region, if no gate
    /// has been appended yet, or if the last instruction is not a gate carrying
    /// an angle (`Rx`, `Ry`, `Rz`, `Rzz`, `P`).
    pub fn param(&mut self, slot: usize) -> &mut Self {
        assert!(
            !self.in_guarded,
            "param() is not supported inside a guarded region"
        );
        let last = self
            .circuit
            .instructions
            .len()
            .checked_sub(1)
            .expect("param() called before any gate was appended");
        match &self.circuit.instructions[last] {
            Instruction::Gate { gate, .. } if gate.pauli_generator().is_some() => {}
            other => panic!(
                "param() requires the last instruction to be a gate carrying an angle \
                 (rx, ry, rz, rzz, p), got {other:?}"
            ),
        }
        self.params.link_growing(last, slot);
        self
    }

    gate_2q!(cx, Cx, control, target);
    gate_2q!(cz, Cz, q0, q1);
    gate_2q!(swap, Swap, q0, q1);

    /// Append the general single-qubit rotation `U(theta, phi, lambda)` of OpenQASM's
    /// `u`/`u3`, as one fused matrix.
    pub fn u(&mut self, theta: f64, phi: f64, lambda: f64, q: usize) -> &mut Self {
        let mat = gate_library::u_matrix(theta, phi, lambda);
        self.circuit.add_gate(Gate::Fused(Box::new(mat)), &[q]);
        self
    }

    /// Append `exp(-i theta X⊗X / 2)` on `q0` and `q1`.
    pub fn rxx(&mut self, theta: f64, q0: usize, q1: usize) -> &mut Self {
        self.pauli_rotation(theta, &[PauliTerm::x(q0), PauliTerm::x(q1)])
    }

    /// Append `exp(-i theta Y⊗Y / 2)` on `q0` and `q1`.
    pub fn ryy(&mut self, theta: f64, q0: usize, q1: usize) -> &mut Self {
        self.pauli_rotation(theta, &[PauliTerm::y(q0), PauliTerm::y(q1)])
    }

    /// Append a controlled Y as one [`Gate::Cu`], as OpenQASM `cy` parses.
    pub fn cy(&mut self, control: usize, target: usize) -> &mut Self {
        self.cu(Gate::Y.matrix_2x2(), control, target)
    }

    /// Append a controlled Hadamard as one [`Gate::Cu`], as OpenQASM `ch` parses.
    pub fn ch(&mut self, control: usize, target: usize) -> &mut Self {
        self.cu(Gate::H.matrix_2x2(), control, target)
    }

    /// Append a controlled `rx(theta)` as one [`Gate::Cu`], as OpenQASM `crx` parses.
    pub fn crx(&mut self, theta: f64, control: usize, target: usize) -> &mut Self {
        self.cu(Gate::Rx(theta).matrix_2x2(), control, target)
    }

    /// Append a controlled `ry(theta)` as one [`Gate::Cu`], as OpenQASM `cry` parses.
    pub fn cry(&mut self, theta: f64, control: usize, target: usize) -> &mut Self {
        self.cu(Gate::Ry(theta).matrix_2x2(), control, target)
    }

    /// Append a controlled `rz(theta)` as one [`Gate::Cu`], as OpenQASM `crz` parses.
    pub fn crz(&mut self, theta: f64, control: usize, target: usize) -> &mut Self {
        self.cu(Gate::Rz(theta).matrix_2x2(), control, target)
    }

    /// Append a Toffoli flipping `target` when both controls are |1⟩.
    pub fn ccx(&mut self, control0: usize, control1: usize, target: usize) -> &mut Self {
        self.circuit.add_gate(
            Gate::mcu(Gate::X.matrix_2x2(), 2),
            &[control0, control1, target],
        );
        self
    }

    /// Append iSWAP, lowered to the six Clifford gates the OpenQASM parser emits.
    pub fn iswap(&mut self, q0: usize, q1: usize) -> &mut Self {
        self.push_expansion(gate_library::iswap_expansion(q0, q1))
    }

    /// Append a controlled swap of `q0` and `q1`, lowered to a Toffoli between two
    /// CNOTs as the OpenQASM parser does.
    pub fn cswap(&mut self, control: usize, q0: usize, q1: usize) -> &mut Self {
        self.push_expansion(gate_library::cswap_expansion(control, q0, q1))
    }

    /// Append a controlled unitary applying `mat` to `target` when `control` is |1⟩.
    pub fn cu(&mut self, mat: [[Complex64; 2]; 2], control: usize, target: usize) -> &mut Self {
        self.circuit.add_gate(Gate::cu(mat), &[control, target]);
        self
    }

    /// Append a controlled-phase gate applying phase `e^{i theta}` to |11⟩.
    pub fn cphase(&mut self, theta: f64, control: usize, target: usize) -> &mut Self {
        self.circuit
            .add_gate(Gate::cphase(theta), &[control, target]);
        self
    }

    /// Append a multi-controlled unitary applying `mat` to `target` when every
    /// qubit in `controls` is |1⟩.
    ///
    /// # Panics
    /// Panics if `controls` holds more than `u8::MAX` entries, the width
    /// [`McuData::num_controls`](crate::gates::McuData::num_controls) can carry.
    pub fn mcu(
        &mut self,
        mat: [[Complex64; 2]; 2],
        controls: &[usize],
        target: usize,
    ) -> &mut Self {
        let num_controls =
            u8::try_from(controls.len()).expect("mcu supports at most u8::MAX control qubits");
        let mut targets: SmallVec<[usize; 4]> = controls.into();
        targets.push(target);
        let gate = Gate::mcu(mat, num_controls);
        gate.validate_targets(&targets, self.circuit.num_qubits)
            .unwrap_or_else(|err| panic!("{err}"));
        self.circuit
            .instructions
            .push(Instruction::Gate { gate, targets });
        self
    }

    /// Append a dense `2^k x 2^k` unitary matrix on `targets`.
    ///
    /// # Panics
    /// Panics if `mat` fails unitary validation or any target is invalid.
    pub fn unitary(&mut self, mat: Vec<Complex64>, targets: &[usize]) -> &mut Self {
        self.circuit
            .add_unitary(mat, targets)
            .unwrap_or_else(|err| panic!("{err}"));
        self
    }

    /// Append a controlled `2^k x 2^k` unitary matrix on `targets` gated on
    /// `controls` matching `control_values`.
    ///
    /// # Panics
    /// Panics if the matrix, controls, or targets fail validation.
    pub fn controlled_unitary(
        &mut self,
        mat: Vec<Complex64>,
        controls: &[usize],
        control_values: &[bool],
        targets: &[usize],
    ) -> &mut Self {
        self.circuit
            .add_controlled_unitary(mat, controls, control_values, targets)
            .unwrap_or_else(|err| panic!("{err}"));
        self
    }

    pub fn measure(&mut self, qubit: usize, classical_bit: usize) -> &mut Self {
        self.circuit.add_measure(qubit, classical_bit);
        self
    }

    /// Measure `qubit` along `axis`, recording the eigenvalue as a bit (`+1`
    /// reads false, `-1` reads true).
    ///
    /// Lowers to the rotation onto Z and a Z measurement, with no rotation back: the qubit
    /// is left in the Z eigenstate, not the `axis` one. Appending the inverse rotation
    /// restores it, but then the circuit no longer ends in measurements.
    pub fn measure_in_basis(
        &mut self,
        qubit: usize,
        axis: PauliAxis,
        classical_bit: usize,
    ) -> &mut Self {
        append_axis_to_z_rotation(&mut self.circuit, axis, qubit);
        self.circuit.add_measure(qubit, classical_bit);
        self
    }

    /// Measure the Pauli product over `terms`, recording its eigenvalue as a
    /// bit (`+1` reads false, `-1` reads true) and leaving every named qubit in
    /// the post-measurement eigenstate.
    ///
    /// The parity is accumulated on one extra qubit, allocated on the first call
    /// and appended past the declared register, so the built circuit has one
    /// more qubit than the builder was created with. A second call resets that
    /// qubit first, which moves the circuit off the compiled sampling route.
    ///
    /// # Panics
    /// Panics if `terms` is empty or names a qubit twice.
    pub fn measure_pauli_product(
        &mut self,
        terms: &[PauliTerm],
        classical_bit: usize,
    ) -> &mut Self {
        assert!(!terms.is_empty(), "Pauli product needs at least one term");
        for (i, a) in terms.iter().enumerate() {
            for b in &terms[i + 1..] {
                assert_ne!(
                    a.qubit, b.qubit,
                    "Pauli product has duplicate term on qubit {}",
                    a.qubit
                );
            }
        }
        let scratch = match self.parity_scratch {
            Some(scratch) => {
                self.circuit.add_reset(scratch);
                scratch
            }
            None => {
                let scratch = self.circuit.num_qubits;
                self.circuit.num_qubits += 1;
                self.parity_scratch = Some(scratch);
                scratch
            }
        };
        append_parity_rotations(&mut self.circuit, terms, scratch);
        self.circuit.add_measure(scratch, classical_bit);
        self
    }

    pub fn reset(&mut self, qubit: usize) -> &mut Self {
        self.circuit.add_reset(qubit);
        self
    }

    /// Measure qubit `i` into classical bit `i`, growing `num_classical_bits` to cover
    /// every qubit.
    pub fn measure_all(&mut self) -> &mut Self {
        self.circuit.measure_all();
        self
    }

    /// Append a barrier over `qubits` (scheduling hint, no physical operation).
    pub fn barrier(&mut self, qubits: &[usize]) -> &mut Self {
        self.circuit.add_barrier(qubits);
        self
    }

    /// Append `gate` on `targets`, executed only when `condition` holds at runtime.
    pub fn conditional(
        &mut self,
        condition: ClassicalCondition,
        gate: Gate,
        targets: &[usize],
    ) -> &mut Self {
        condition
            .validate_bits(self.circuit.num_classical_bits)
            .unwrap_or_else(|err| panic!("{err}"));
        gate.validate_targets(targets, self.circuit.num_qubits)
            .unwrap_or_else(|err| panic!("{err}"));
        self.circuit.instructions.push(Instruction::Conditional {
            condition,
            gate,
            targets: targets.into(),
        });
        self
    }

    /// Append a guarded region: everything `body` appends runs only when
    /// `condition` holds at runtime, measurement and reset included.
    ///
    /// The body builder starts empty and shares this circuit's dimensions, so
    /// its qubit and classical-bit indices are the enclosing circuit's. Nesting
    /// is allowed to [`MAX_REGION_DEPTH`]; an empty body appends nothing.
    ///
    /// [`MAX_REGION_DEPTH`]: crate::circuit::MAX_REGION_DEPTH
    pub fn guarded(
        &mut self,
        condition: ClassicalCondition,
        body: impl FnOnce(&mut CircuitBuilder),
    ) -> &mut Self {
        condition
            .validate_bits(self.circuit.num_classical_bits)
            .unwrap_or_else(|err| panic!("{err}"));
        let mut inner = CircuitBuilder::new(self.circuit.num_qubits);
        inner.circuit.num_classical_bits = self.circuit.num_classical_bits;
        inner.parity_scratch = self.parity_scratch;
        inner.in_guarded = true;
        body(&mut inner);
        self.circuit.num_qubits = self.circuit.num_qubits.max(inner.circuit.num_qubits);
        self.circuit.num_classical_bits = self
            .circuit
            .num_classical_bits
            .max(inner.circuit.num_classical_bits);
        self.parity_scratch = inner.parity_scratch.or(self.parity_scratch);
        if let Some(inst) = guarded(condition, inner.circuit.instructions) {
            self.circuit.instructions.push(inst);
        }
        self
    }

    /// Append an arbitrary [`Gate`]; panics if the gate's arity does not
    /// match `targets.len()`.
    pub fn gate(&mut self, gate: Gate, targets: &[usize]) -> &mut Self {
        self.circuit.add_gate(gate, targets);
        self
    }

    /// Append every instruction of `other` onto this builder.
    ///
    /// # Panics
    /// Panics if `other` uses more qubits or classical bits than this builder,
    /// or if `other` contains save points while building a guarded region.
    pub fn compose(&mut self, other: &Circuit) -> &mut Self {
        assert!(
            other.num_qubits <= self.circuit.num_qubits,
            "cannot compose circuit with {} qubits onto builder with {} qubits",
            other.num_qubits,
            self.circuit.num_qubits
        );
        assert!(
            other.num_classical_bits <= self.circuit.num_classical_bits,
            "cannot compose circuit with {} classical bits onto builder with {} classical bits",
            other.num_classical_bits,
            self.circuit.num_classical_bits
        );
        assert!(
            !(self.in_guarded && other.save_count() > 0),
            "save points are not supported inside a guarded region"
        );
        super::extend_composed_instructions(
            &mut self.circuit.instructions,
            self.circuit.num_qubits,
            &other.instructions,
        );
        self
    }

    fn push_expansion<const N: usize>(&mut self, expansion: [Instruction; N]) -> &mut Self {
        for instruction in &expansion {
            let Instruction::Gate { gate, targets } = instruction else {
                unreachable!("a gate expansion holds gates only");
            };
            gate.validate_targets(targets, self.circuit.num_qubits)
                .unwrap_or_else(|err| panic!("{err}"));
        }
        self.circuit.instructions.extend(expansion);
        self
    }

    /// Extract the finished circuit and reset the builder, discarding recorded parameters.
    pub fn build(&mut self) -> Circuit {
        self.params = Parameters::new(0);
        self.parity_scratch = None;
        std::mem::replace(&mut self.circuit, Circuit::new(0, 0))
    }

    /// Extract the finished circuit together with the recorded parameters,
    /// resetting the builder.
    pub fn build_parametric(&mut self) -> (Circuit, Parameters) {
        self.parity_scratch = None;
        let circuit = std::mem::replace(&mut self.circuit, Circuit::new(0, 0));
        let params = std::mem::replace(&mut self.params, Parameters::new(0)).pinned_to(&circuit);
        (circuit, params)
    }

    pub fn circuit(&self) -> &Circuit {
        &self.circuit
    }

    /// The parameters recorded by [`param`](Self::param). Not yet pinned to the
    /// circuit; [`build_parametric`](Self::build_parametric) pins on the way out.
    pub fn parameters(&self) -> &Parameters {
        &self.params
    }
}

#[cfg(test)]
#[path = "builder_tests.rs"]
mod tests;
