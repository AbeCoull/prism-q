//! QEC record, noise, op, and program pickle codecs.

use prism_q::{
    QecBasis, QecCorrelatedBranch, QecDetectorReference, QecNoise, QecOp, QecOptions, QecPauli,
    QecProgram, QecRecordRef,
};

use crate::error::{PyPrismResult, invalid};

use super::*;

pub(super) fn write_records(w: &mut Writer, records: &[QecRecordRef]) -> PyPrismResult<()> {
    w.usize(records.len());
    for record in records {
        write_record(w, record)?;
    }
    Ok(())
}

pub(crate) fn write_record(w: &mut Writer, record: &QecRecordRef) -> PyPrismResult<()> {
    match record {
        QecRecordRef::Absolute(index) => {
            w.u8(0);
            w.usize(*index);
        }
        QecRecordRef::Lookback(distance) => {
            w.u8(1);
            w.usize(*distance);
        }
        other => {
            return Err(invalid(format!(
                "record reference {other:?} has no pickle encoding"
            )));
        }
    }
    Ok(())
}

pub(crate) fn read_record(r: &mut Reader<'_>) -> PyPrismResult<QecRecordRef> {
    Ok(match r.u8()? {
        0 => QecRecordRef::Absolute(r.usize()?),
        1 => QecRecordRef::lookback(r.usize()?)?,
        other => return Err(bad_tag("record reference", other)),
    })
}

pub(super) fn read_records(r: &mut Reader<'_>) -> PyPrismResult<Vec<QecRecordRef>> {
    let len = r.len(9)?;
    (0..len).map(|_| read_record(r)).collect()
}

pub(super) fn basis_tag(basis: QecBasis) -> u8 {
    match basis {
        QecBasis::X => 0,
        QecBasis::Y => 1,
        QecBasis::Z => 2,
    }
}

pub(super) fn basis_of(tag: u8) -> PyPrismResult<QecBasis> {
    match tag {
        0 => Ok(QecBasis::X),
        1 => Ok(QecBasis::Y),
        2 => Ok(QecBasis::Z),
        other => Err(bad_tag("basis", other)),
    }
}

pub(super) fn write_paulis(w: &mut Writer, terms: &[QecPauli]) {
    w.usize(terms.len());
    for term in terms {
        w.u8(basis_tag(term.basis));
        w.usize(term.qubit);
    }
}

pub(super) fn read_paulis(r: &mut Reader<'_>) -> PyPrismResult<Vec<QecPauli>> {
    let len = r.len(9)?;
    (0..len)
        .map(|_| Ok(QecPauli::new(basis_of(r.u8()?)?, r.usize()?)))
        .collect()
}

pub(crate) fn write_qec_noise(w: &mut Writer, channel: &QecNoise) -> PyPrismResult<()> {
    let (tag, rates): (u8, &[f64]) = match channel {
        QecNoise::XError(p) => (0, std::slice::from_ref(p)),
        QecNoise::ZError(p) => (1, std::slice::from_ref(p)),
        QecNoise::Depolarize1(p) => (2, std::slice::from_ref(p)),
        QecNoise::Depolarize2(p) => (3, std::slice::from_ref(p)),
        QecNoise::YError(p) => (4, std::slice::from_ref(p)),
        QecNoise::PauliChannel1(rates) => (5, rates),
        QecNoise::PauliChannel2(rates) => (6, rates.as_slice()),
        QecNoise::Leak(p) => (7, std::slice::from_ref(p)),
        QecNoise::Seep(p) => (8, std::slice::from_ref(p)),
        QecNoise::LeakTransport(p) => (9, std::slice::from_ref(p)),
        other => {
            return Err(invalid(format!(
                "QEC noise {other:?} has no pickle encoding"
            )));
        }
    };
    w.u8(tag);
    for &rate in rates {
        w.f64(rate);
    }
    Ok(())
}

pub(super) fn read_rates<const N: usize>(r: &mut Reader<'_>) -> PyPrismResult<[f64; N]> {
    let mut rates = [0.0; N];
    for rate in &mut rates {
        *rate = r.f64()?;
    }
    Ok(rates)
}

pub(crate) fn read_qec_noise(r: &mut Reader<'_>) -> PyPrismResult<QecNoise> {
    Ok(match r.u8()? {
        0 => QecNoise::XError(r.f64()?),
        1 => QecNoise::ZError(r.f64()?),
        2 => QecNoise::Depolarize1(r.f64()?),
        3 => QecNoise::Depolarize2(r.f64()?),
        4 => QecNoise::YError(r.f64()?),
        5 => QecNoise::PauliChannel1(read_rates(r)?),
        6 => QecNoise::PauliChannel2(Box::new(read_rates(r)?)),
        7 => QecNoise::Leak(r.f64()?),
        8 => QecNoise::Seep(r.f64()?),
        9 => QecNoise::LeakTransport(r.f64()?),
        other => return Err(bad_tag("QEC noise", other)),
    })
}

pub(super) fn write_ops(w: &mut Writer, ops: &[QecOp]) -> PyPrismResult<()> {
    w.usize(ops.len());
    for op in ops {
        match op {
            QecOp::Gate { gate, targets } => {
                w.u8(0);
                w.usizes(targets);
                write_gate(w, gate)?;
            }
            QecOp::Measure { basis, qubit } => {
                w.u8(1);
                w.u8(basis_tag(*basis));
                w.usize(*qubit);
            }
            QecOp::MeasurePauliProduct { terms } => {
                w.u8(2);
                write_paulis(w, terms);
            }
            QecOp::Reset { basis, qubit } => {
                w.u8(3);
                w.u8(basis_tag(*basis));
                w.usize(*qubit);
            }
            QecOp::Detector { records, coords } => {
                w.u8(4);
                write_records(w, records)?;
                w.f64s(coords);
            }
            QecOp::ObservableInclude {
                observable,
                records,
            } => {
                w.u8(5);
                w.usize(*observable);
                write_records(w, records)?;
            }
            QecOp::ExpectationValue { terms, coefficient } => {
                w.u8(6);
                write_paulis(w, terms);
                w.f64(*coefficient);
            }
            QecOp::Postselect { records, expected } => {
                w.u8(7);
                write_records(w, records)?;
                w.bool(*expected);
            }
            QecOp::Feedforward {
                records,
                expected,
                body,
            } => {
                w.u8(8);
                write_records(w, records)?;
                w.bool(*expected);
                write_ops(w, body)?;
            }
            QecOp::Noise { channel, targets } => {
                w.u8(9);
                write_qec_noise(w, channel)?;
                w.usizes(targets);
            }
            QecOp::Tick => w.u8(10),
            QecOp::CorrelatedError { branches } => {
                w.u8(11);
                w.usize(branches.len());
                for branch in branches {
                    w.f64(branch.probability);
                    write_paulis(w, &branch.terms);
                }
            }
            QecOp::HeraldedErase { probability, qubit } => {
                w.u8(12);
                w.f64(*probability);
                w.usize(*qubit);
            }
            QecOp::Pad { value } => {
                w.u8(13);
                w.bool(*value);
            }
            QecOp::RecordFlip { probability } => {
                w.u8(14);
                w.f64(*probability);
            }
            QecOp::HeraldedPauliChannel1 {
                probabilities,
                qubit,
            } => {
                w.u8(15);
                for &p in probabilities {
                    w.f64(p);
                }
                w.usize(*qubit);
            }
            other => {
                return Err(invalid(format!("QEC op {other:?} has no pickle encoding")));
            }
        }
    }
    Ok(())
}

pub(super) fn read_ops(r: &mut Reader<'_>) -> PyPrismResult<Vec<QecOp>> {
    let len = r.len(1)?;
    let mut ops = Vec::with_capacity(len);
    for _ in 0..len {
        ops.push(match r.u8()? {
            0 => {
                let targets = r.usizes()?;
                let gate = read_gate(r, &targets)?;
                QecOp::Gate { gate, targets }
            }
            1 => QecOp::Measure {
                basis: basis_of(r.u8()?)?,
                qubit: r.usize()?,
            },
            2 => QecOp::MeasurePauliProduct {
                terms: read_paulis(r)?,
            },
            3 => QecOp::Reset {
                basis: basis_of(r.u8()?)?,
                qubit: r.usize()?,
            },
            4 => QecOp::Detector {
                records: read_records(r)?,
                coords: r.f64s()?,
            },
            5 => QecOp::ObservableInclude {
                observable: r.usize()?,
                records: read_records(r)?,
            },
            6 => QecOp::ExpectationValue {
                terms: read_paulis(r)?,
                coefficient: r.f64()?,
            },
            7 => QecOp::Postselect {
                records: read_records(r)?,
                expected: r.bool()?,
            },
            8 => QecOp::Feedforward {
                records: read_records(r)?,
                expected: r.bool()?,
                body: read_ops(r)?,
            },
            9 => QecOp::Noise {
                channel: read_qec_noise(r)?,
                targets: r.usizes()?,
            },
            10 => QecOp::Tick,
            11 => {
                let len = r.len(1)?;
                let mut branches = Vec::with_capacity(len);
                for _ in 0..len {
                    branches.push(QecCorrelatedBranch {
                        probability: r.f64()?,
                        terms: read_paulis(r)?,
                    });
                }
                QecOp::CorrelatedError { branches }
            }
            12 => QecOp::HeraldedErase {
                probability: r.f64()?,
                qubit: r.usize()?,
            },
            13 => QecOp::Pad { value: r.bool()? },
            14 => QecOp::RecordFlip {
                probability: r.f64()?,
            },
            15 => QecOp::HeraldedPauliChannel1 {
                probabilities: [r.f64()?, r.f64()?, r.f64()?, r.f64()?],
                qubit: r.usize()?,
            },
            other => return Err(bad_tag("QEC op", other)),
        });
    }
    Ok(ops)
}

pub(crate) fn encode_qec_program(program: &QecProgram) -> PyPrismResult<Vec<u8>> {
    let mut w = Writer::new(Kind::QecProgram);
    w.usize(program.num_qubits());
    let options = program.options();
    w.usize(options.shots);
    w.u64(options.seed);
    match options.chunk_size {
        Some(size) => {
            w.bool(true);
            w.usize(size);
        }
        None => w.bool(false),
    }
    w.bool(options.keep_measurements);
    write_ops(&mut w, program.ops())?;
    w.bool(options.detector_reference == QecDetectorReference::Raw);
    Ok(w.finish())
}

pub(crate) fn decode_qec_program(data: &[u8]) -> PyPrismResult<QecProgram> {
    let mut r = Reader::new(data, Kind::QecProgram)?;
    let num_qubits = r.usize()?;
    let shots = r.usize()?;
    let seed = r.u64()?;
    let chunk_size = if r.bool()? { Some(r.usize()?) } else { None };
    let keep_measurements = r.bool()?;
    let ops = read_ops(&mut r)?;
    // Payloads written before the reference option existed end after the ops.
    let detector_reference = if !r.at_end() && r.bool()? {
        QecDetectorReference::Raw
    } else {
        QecDetectorReference::Noiseless
    };
    r.finish()?;
    let options = QecOptions {
        shots,
        seed,
        chunk_size,
        keep_measurements,
        detector_reference,
    };
    Ok(QecProgram::from_ops(num_qubits, options, ops)?)
}
