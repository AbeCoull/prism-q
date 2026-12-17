//! Gate, classical condition, instruction, and circuit pickle codecs.

use prism_q::circuit::GuardedRegion;
use prism_q::{
    Circuit, ClassicalCondition, Gate, Instruction, McuData, PauliAxis, PauliTerm, SaveSpec,
};
use smallvec::SmallVec;

use crate::error::{PyPrismResult, invalid};

use super::*;

pub(crate) fn write_gate(w: &mut Writer, gate: &Gate) -> PyPrismResult<()> {
    let simple = match gate {
        Gate::Id => Some(0),
        Gate::X => Some(1),
        Gate::Y => Some(2),
        Gate::Z => Some(3),
        Gate::H => Some(4),
        Gate::S => Some(5),
        Gate::Sdg => Some(6),
        Gate::T => Some(7),
        Gate::Tdg => Some(8),
        Gate::SX => Some(9),
        Gate::SXdg => Some(10),
        Gate::Cx => Some(16),
        Gate::Cz => Some(17),
        Gate::Swap => Some(18),
        _ => None,
    };
    if let Some(tag) = simple {
        w.u8(tag);
        return Ok(());
    }
    match gate {
        Gate::Rx(theta) | Gate::Ry(theta) | Gate::Rz(theta) | Gate::P(theta) | Gate::Rzz(theta) => {
            w.u8(match gate {
                Gate::Rx(_) => 11,
                Gate::Ry(_) => 12,
                Gate::Rz(_) => 13,
                Gate::P(_) => 14,
                _ => 15,
            });
            w.f64(*theta);
        }
        Gate::Cu(mat) => {
            w.u8(19);
            w.c64s(flat(mat));
        }
        Gate::Mcu(data) => {
            w.u8(20);
            w.c64s(flat(data.mat()));
            w.u8(data.num_controls());
        }
        Gate::Fused(mat) => {
            w.u8(21);
            w.c64s(flat(mat));
        }
        Gate::Fused2q(mat) => {
            w.u8(22);
            w.c64s(flat(mat));
        }
        Gate::QftBlock {
            start,
            num,
            inverse: false,
            swaps: true,
            big_endian: false,
        } => {
            w.u8(23);
            w.u8(*start);
            w.u8(*num);
        }
        Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } => {
            w.u8(26);
            w.u8(*start);
            w.u8(*num);
            w.bool(*inverse);
            w.bool(*swaps);
            w.bool(*big_endian);
        }
        Gate::PauliRot(data) => {
            w.u8(24);
            w.f64(data.theta());
            w.usize(data.axes().len());
            for &axis in data.axes() {
                w.u8(axis_tag(axis));
            }
        }
        Gate::Unitary(data) => {
            w.u8(25);
            w.usize(data.num_qubits());
            w.c64s(data.matrix().iter().copied());
        }
        other => {
            return Err(invalid(format!(
                "gate `{}` is a fused form with no pickle encoding; pickle the unfused circuit",
                other.name()
            )));
        }
    }
    Ok(())
}

/// Decode a gate. A Pauli rotation needs its targets, so it is returned
/// through the lowering that built it, which fixes the target order.
pub(super) fn read_gate(r: &mut Reader<'_>, targets: &[usize]) -> PyPrismResult<Gate> {
    let tag = r.u8()?;
    Ok(match tag {
        0 => Gate::Id,
        1 => Gate::X,
        2 => Gate::Y,
        3 => Gate::Z,
        4 => Gate::H,
        5 => Gate::S,
        6 => Gate::Sdg,
        7 => Gate::T,
        8 => Gate::Tdg,
        9 => Gate::SX,
        10 => Gate::SXdg,
        11 => Gate::Rx(r.f64()?),
        12 => Gate::Ry(r.f64()?),
        13 => Gate::Rz(r.f64()?),
        14 => Gate::P(r.f64()?),
        15 => Gate::Rzz(r.f64()?),
        16 => Gate::Cx,
        17 => Gate::Cz,
        18 => Gate::Swap,
        19 => Gate::Cu(Box::new(r.matrix::<2>()?)),
        20 => {
            let mat = r.matrix::<2>()?;
            let num_controls = r.u8()?;
            if num_controls < 2 {
                return Err(invalid(
                    "pickle payload holds an mcu with fewer than 2 controls",
                ));
            }
            Gate::Mcu(Box::new(McuData::new(mat, num_controls)))
        }
        21 => Gate::Fused(Box::new(r.matrix::<2>()?)),
        22 => Gate::Fused2q(Box::new(r.matrix::<4>()?)),
        23 => Gate::QftBlock {
            start: r.u8()?,
            num: r.u8()?,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        24 => {
            let theta = r.f64()?;
            let len = r.len(1)?;
            let axes: Vec<PauliAxis> = (0..len)
                .map(|_| axis_of(r.u8()?))
                .collect::<PyPrismResult<_>>()?;
            if axes.len() != targets.len() || axes.len() < 2 {
                return Err(invalid("pickle payload holds a malformed Pauli rotation"));
            }
            let terms: Vec<PauliTerm> = targets
                .iter()
                .zip(&axes)
                .map(|(&qubit, &axis)| PauliTerm::new(qubit, axis))
                .collect();
            let width = targets.iter().max().map_or(0, |&q| q + 1);
            let mut scratch = Circuit::new(width, 0);
            scratch.add_pauli_rotation(theta, &terms);
            match scratch.instructions.pop() {
                Some(Instruction::Gate {
                    gate,
                    targets: lowered,
                }) if lowered.as_slice() == targets => gate,
                _ => {
                    return Err(invalid(
                        "pickle payload holds a Pauli rotation that does not lower to itself",
                    ));
                }
            }
        }
        25 => {
            let num_qubits = r.usize()?;
            Gate::unitary(r.c64s()?, num_qubits)?
        }
        26 => Gate::QftBlock {
            start: r.u8()?,
            num: r.u8()?,
            inverse: r.bool()?,
            swaps: r.bool()?,
            big_endian: r.bool()?,
        },
        other => return Err(bad_tag("gate", other)),
    })
}

/// A gate with no targets of its own, as `Gate` pickles; a Pauli rotation
/// never reaches here because Python cannot hold one outside a circuit.
pub(crate) fn read_lone_gate(r: &mut Reader<'_>) -> PyPrismResult<Gate> {
    read_gate(r, &[])
}

pub(crate) fn write_condition(w: &mut Writer, condition: &ClassicalCondition) -> PyPrismResult<()> {
    match condition {
        ClassicalCondition::BitIsOne(bit) => {
            w.u8(0);
            w.usize(*bit);
        }
        ClassicalCondition::BitIsZero(bit) => {
            w.u8(1);
            w.usize(*bit);
        }
        ClassicalCondition::Parity { bits, expected } => {
            w.u8(2);
            w.usizes(bits);
            w.bool(*expected);
        }
        ClassicalCondition::RegisterEquals {
            offset,
            size,
            value,
        } => {
            w.u8(3);
            w.usize(*offset);
            w.usize(*size);
            w.u64(*value);
        }
        ClassicalCondition::RegisterNotEquals {
            offset,
            size,
            value,
        } => {
            w.u8(4);
            w.usize(*offset);
            w.usize(*size);
            w.u64(*value);
        }
        other => {
            return Err(invalid(format!(
                "condition {other:?} has no pickle encoding"
            )));
        }
    }
    Ok(())
}

pub(crate) fn read_condition(r: &mut Reader<'_>) -> PyPrismResult<ClassicalCondition> {
    Ok(match r.u8()? {
        0 => ClassicalCondition::BitIsOne(r.usize()?),
        1 => ClassicalCondition::BitIsZero(r.usize()?),
        2 => ClassicalCondition::Parity {
            bits: r.usizes()?.into_boxed_slice(),
            expected: r.bool()?,
        },
        tag @ (3 | 4) => {
            let (offset, size, value) = (r.usize()?, r.usize()?, r.u64()?);
            if tag == 3 {
                ClassicalCondition::RegisterEquals {
                    offset,
                    size,
                    value,
                }
            } else {
                ClassicalCondition::RegisterNotEquals {
                    offset,
                    size,
                    value,
                }
            }
        }
        other => return Err(bad_tag("condition", other)),
    })
}

pub(super) fn write_instructions(
    w: &mut Writer,
    instructions: &[Instruction],
) -> PyPrismResult<()> {
    w.usize(instructions.len());
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                w.u8(0);
                w.usizes(targets);
                write_gate(w, gate)?;
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                w.u8(1);
                w.usize(*qubit);
                w.usize(*classical_bit);
            }
            Instruction::Reset { qubit } => {
                w.u8(2);
                w.usize(*qubit);
            }
            Instruction::Barrier { qubits } => {
                w.u8(3);
                w.usizes(qubits);
            }
            Instruction::Save {
                spec,
                label,
                qubits,
            } => {
                w.u8(4);
                w.u8(match spec {
                    SaveSpec::StateVector => 0,
                    SaveSpec::Probabilities => 1,
                    SaveSpec::DensityMatrix => 2,
                    other => {
                        return Err(invalid(format!(
                            "save spec {other:?} has no pickle encoding"
                        )));
                    }
                });
                w.str(label);
                w.usizes(qubits);
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                w.u8(5);
                write_condition(w, condition)?;
                w.usizes(targets);
                write_gate(w, gate)?;
            }
            Instruction::Region(region) => {
                w.u8(6);
                write_condition(w, region.condition())?;
                write_instructions(w, region.body())?;
            }
        }
    }
    Ok(())
}

pub(super) fn read_instructions(r: &mut Reader<'_>) -> PyPrismResult<Vec<Instruction>> {
    let len = r.len(1)?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(match r.u8()? {
            0 => {
                let targets = r.usizes()?;
                let gate = read_gate(r, &targets)?;
                Instruction::Gate {
                    gate,
                    targets: SmallVec::from_vec(targets),
                }
            }
            1 => Instruction::Measure {
                qubit: r.usize()?,
                classical_bit: r.usize()?,
            },
            2 => Instruction::Reset { qubit: r.usize()? },
            3 => Instruction::Barrier {
                qubits: SmallVec::from_vec(r.usizes()?),
            },
            4 => {
                let spec = match r.u8()? {
                    0 => SaveSpec::StateVector,
                    1 => SaveSpec::Probabilities,
                    2 => SaveSpec::DensityMatrix,
                    other => return Err(bad_tag("save spec", other)),
                };
                Instruction::Save {
                    spec,
                    label: r.str()?,
                    qubits: SmallVec::from_vec(r.usizes()?),
                }
            }
            5 => {
                let condition = read_condition(r)?;
                let targets = r.usizes()?;
                let gate = read_gate(r, &targets)?;
                Instruction::Conditional {
                    condition,
                    gate,
                    targets: SmallVec::from_vec(targets),
                }
            }
            6 => {
                let condition = read_condition(r)?;
                let body = read_instructions(r)?;
                if body
                    .iter()
                    .any(|inst| matches!(inst, Instruction::Save { .. }))
                {
                    return Err(invalid(
                        "save points are not supported inside a guarded region",
                    ));
                }
                Instruction::Region(Box::new(GuardedRegion::new(condition, body)))
            }
            other => return Err(bad_tag("instruction", other)),
        });
    }
    Ok(out)
}

/// Check every index an instruction names against the register, so a corrupt
/// payload raises here rather than panicking inside a kernel.
pub(super) fn check_instructions(
    circuit: &Circuit,
    instructions: &[Instruction],
) -> PyPrismResult<()> {
    use crate::circuit::{check_condition, check_targets};
    let qubit = |q: usize| {
        if q < circuit.num_qubits {
            Ok(())
        } else {
            Err(invalid(format!("pickle payload names qubit {q}")))
        }
    };
    let bit = |b: usize| {
        if b < circuit.num_classical_bits {
            Ok(())
        } else {
            Err(invalid(format!("pickle payload names classical bit {b}")))
        }
    };
    for inst in instructions {
        match inst {
            Instruction::Gate { gate: g, targets } => {
                check_targets(circuit.num_qubits, g, targets)?
            }
            Instruction::Measure {
                qubit: q,
                classical_bit,
            } => {
                qubit(*q)?;
                bit(*classical_bit)?;
            }
            Instruction::Reset { qubit: q } => qubit(*q)?,
            Instruction::Barrier { qubits } | Instruction::Save { qubits, .. } => {
                qubits.iter().try_for_each(|&q| qubit(q))?;
            }
            Instruction::Conditional {
                condition: c,
                gate: g,
                targets,
            } => {
                check_condition(circuit.num_classical_bits, c)?;
                check_targets(circuit.num_qubits, g, targets)?;
            }
            Instruction::Region(region) => {
                check_condition(circuit.num_classical_bits, region.condition())?;
                check_instructions(circuit, region.body())?;
            }
        }
    }
    Ok(())
}

pub(crate) fn encode_circuit(circuit: &Circuit) -> PyPrismResult<Vec<u8>> {
    let mut w = Writer::new(Kind::Circuit);
    w.usize(circuit.num_qubits);
    w.usize(circuit.num_classical_bits);
    write_instructions(&mut w, &circuit.instructions)?;
    Ok(w.finish())
}

pub(crate) fn decode_circuit(data: &[u8]) -> PyPrismResult<Circuit> {
    let mut r = Reader::new(data, Kind::Circuit)?;
    let mut circuit = Circuit::new(r.usize()?, r.usize()?);
    circuit.instructions = read_instructions(&mut r)?;
    r.finish()?;
    check_instructions(&circuit, &circuit.instructions)?;
    Ok(circuit)
}
