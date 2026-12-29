//! Circuit as signed Pauli rotations on `|0^n>` followed by one Clifford.

use smallvec::SmallVec as SmallVecArray;

use super::gf2::{Echelon, dot};
use crate::backend::camps::prefix::{SignedCliffordPrefix, SignedPauli};
use crate::circuit::clifford_t::eighth_turns;
use crate::circuit::parameter::{ParamLink, Parameters, angle_of};
use crate::circuit::{Circuit, Instruction, SmallVec};
use crate::engines::unified_pauli::{is_spd_native, lower::lower_gate_for_pauli};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, GeneratorKind};
use crate::pauli::{PauliAxis, PauliTerm};

const BACKEND: &str = "PauliQuotient";

/// Words of an X or Z mask.
pub(in crate::engines::unified_pauli) type WordVec = SmallVec<[u64; 2]>;

/// Where a rotation reads its angle.
#[derive(Clone, Debug)]
pub(in crate::engines::unified_pauli) enum Angle {
    Constant(f64),
    Trainable {
        links: SmallVecArray<[ParamLink; 1]>,
        template: f64,
    },
}

impl Angle {
    /// The angle of the circuit the frame was built from.
    pub(super) fn template(&self) -> f64 {
        match self {
            Angle::Constant(angle)
            | Angle::Trainable {
                template: angle, ..
            } => *angle,
        }
    }
}

/// `exp(-i angle P / 2)` with `P` the Hermitian string `(x, z)`, negated when `negate`.
#[derive(Clone, Debug)]
pub(super) struct Rotation {
    pub(super) x: WordVec,
    pub(super) z: WordVec,
    pub(super) negate: bool,
    pub(super) angle: Angle,
}

impl Rotation {
    pub(super) fn anticommutes(&self, x: &[u64], z: &[u64]) -> bool {
        dot(&self.x, z) ^ dot(&self.z, x)
    }
}

/// `C R_m ... R_1` equal to a circuit up to global phase. The Clifford sits against the
/// observable, so the rotations still act on `|0^n>`.
pub(super) struct Frame {
    pub(super) num_qubits: usize,
    /// In circuit order.
    pub(super) rotations: Vec<Rotation>,
    clifford: SignedCliffordPrefix,
}

impl Frame {
    /// Normalize a unitary circuit. A linked gate stays a rotation whatever its template
    /// angle, while an unlinked one at a Clifford angle joins the Clifford.
    ///
    /// # Errors
    /// Rejects anything but gates and barriers, and gates with no Pauli rotation form.
    pub(super) fn new(circuit: &Circuit, params: &Parameters) -> Result<Self> {
        let mut links_at: Vec<SmallVecArray<[ParamLink; 1]>> =
            vec![SmallVecArray::new(); circuit.instructions.len()];
        for &link in params.links() {
            links_at[link.instruction].push(link);
        }
        let mut frame = Self {
            num_qubits: circuit.num_qubits,
            rotations: Vec::new(),
            clifford: SignedCliffordPrefix::identity(circuit.num_qubits),
        };
        for (inst, links) in circuit.instructions.iter().zip(links_at) {
            match inst {
                Instruction::Gate { gate, targets } if !links.is_empty() => {
                    let kind = gate
                        .pauli_generator()
                        .expect("a validated link names a gate with a generator");
                    let angle = Angle::Trainable {
                        links,
                        template: angle_of(inst),
                    };
                    let pauli = frame.conjugate(kind, targets);
                    frame.push(pauli, angle);
                }
                Instruction::Gate { gate, targets } => {
                    lower_gate_for_pauli(gate, targets, is_spd_native, &mut |gate, targets| {
                        frame.absorb(&gate, targets);
                    })
                    .map_err(|operation| PrismError::BackendUnsupported {
                        backend: BACKEND.into(),
                        operation,
                    })?;
                }
                Instruction::Barrier { .. } => {}
                Instruction::Save { .. }
                | Instruction::Measure { .. }
                | Instruction::Reset { .. }
                | Instruction::Conditional { .. }
                | Instruction::Region(_) => {
                    return Err(PrismError::IncompatibleBackend {
                        backend: BACKEND.into(),
                        reason: "Pauli quotient propagation requires a unitary circuit without \
                                 measurements, resets, or conditionals"
                            .into(),
                    });
                }
            }
        }
        Ok(frame)
    }

    /// Frame of the given rotations with an identity Clifford.
    #[cfg(test)]
    pub(super) fn from_rotations(
        num_qubits: usize,
        rotations: impl IntoIterator<Item = (SignedPauli, Angle)>,
    ) -> Self {
        let mut frame = Self {
            num_qubits,
            rotations: Vec::new(),
            clifford: SignedCliffordPrefix::identity(num_qubits),
        };
        for (pauli, angle) in rotations {
            frame.push(pauli, angle);
        }
        frame
    }

    /// The Pauli string an observable becomes once the Clifford moves onto it.
    pub(super) fn observable(&self, factors: &[PauliTerm]) -> SignedPauli {
        self.clifford.conjugate_pauli(factors)
    }

    fn conjugate(&self, kind: GeneratorKind<'_>, targets: &[usize]) -> SignedPauli {
        use PauliAxis::{X, Y, Z};
        let axes: &[PauliAxis] = match kind {
            GeneratorKind::RotX => &[X],
            GeneratorKind::RotY => &[Y],
            GeneratorKind::RotZ | GeneratorKind::Phase => &[Z],
            GeneratorKind::RotZz => &[Z, Z],
            GeneratorKind::RotPauli(axes) => axes,
        };
        self.clifford.conjugate_pauli_axes(targets, axes)
    }

    fn absorb(&mut self, gate: &Gate, targets: &[usize]) {
        use std::f64::consts::FRAC_PI_4;
        let rotation = if matches!(gate, Gate::T) {
            Some((GeneratorKind::RotZ, FRAC_PI_4))
        } else if matches!(gate, Gate::Tdg) {
            Some((GeneratorKind::RotZ, -FRAC_PI_4))
        } else {
            gate.pauli_generator().zip(gate.angle())
        };
        let Some((kind, angle)) = rotation else {
            return self
                .clifford
                .apply_state_gate(gate, targets)
                .expect("lowering leaves only Cliffords and Pauli rotations");
        };
        let pauli = self.conjugate(kind, targets);
        self.push_constant(pauli, angle);
    }

    /// Append a rotation by a fixed angle, merging it into an equal generator it can reach
    /// past commuting rotations and moving a Clifford angle into the frame.
    fn push_constant(&mut self, mut pauli: SignedPauli, mut angle: f64) {
        /// Angles past it lose the digits that tell a Clifford angle from its neighbours.
        const LARGEST_RAW_ANGLE: f64 = 1024.0;
        if angle.abs() > LARGEST_RAW_ANGLE {
            let (sin, cos) = angle.sin_cos();
            angle = sin.atan2(cos);
        }
        if pauli.phase4 == 2 {
            angle = -angle;
            pauli.phase4 = 0;
        }
        for i in (0..self.rotations.len()).rev() {
            let earlier = &self.rotations[i];
            if let Angle::Constant(other) = earlier.angle
                && earlier.x[..] == pauli.x[..]
                && earlier.z[..] == pauli.z[..]
            {
                angle += if earlier.negate { -other } else { other };
                self.rotations.remove(i);
                break;
            }
            if earlier.anticommutes(&pauli.x, &pauli.z) {
                break;
            }
        }
        match eighth_turns(angle) {
            Some(0) => {}
            Some(k @ (2 | 4 | 6)) => self.clifford.fold_right_pauli_clifford(&pauli, k / 2),
            _ => self.push(pauli, Angle::Constant(angle)),
        }
    }

    fn push(&mut self, pauli: SignedPauli, angle: Angle) {
        debug_assert_eq!(pauli.phase4 & 1, 0, "a generator is Hermitian");
        if pauli.is_identity() {
            return;
        }
        self.rotations.push(Rotation {
            x: WordVec::from_slice(&pauli.x),
            z: WordVec::from_slice(&pauli.z),
            negate: pauli.phase4 == 2,
            angle,
        });
    }

    /// Rotations that can change `observable`, last first.
    ///
    /// The strings an observable spreads to are products of it with kept generators, so a
    /// rotation commuting with all of those conjugates every one of them to itself. An
    /// independent subset of the kept generators decides that.
    pub(super) fn cone(&self, observable: &SignedPauli) -> Vec<usize> {
        let words = observable.x.len();
        let mut span = Echelon::new(128 * words);
        let mut label = vec![0u64; 2 * words];
        let mut witnesses: Vec<(&[u64], &[u64])> = vec![(&observable.x, &observable.z)];
        let mut kept = Vec::new();
        for (i, rotation) in self.rotations.iter().enumerate().rev() {
            if witnesses
                .iter()
                .rev()
                .any(|(x, z)| rotation.anticommutes(x, z))
            {
                kept.push(i);
                label[..words].copy_from_slice(&rotation.x);
                label[words..].copy_from_slice(&rotation.z);
                if span.insert(&label) {
                    witnesses.push((&rotation.x, &rotation.z));
                }
            }
        }
        kept
    }
}
