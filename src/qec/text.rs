//! Text export for native QEC programs, the inverse of [`super::parse_qec_program`].

use std::fmt::Write;

use super::{QecBasis, QecOp, QecPauli, QecProgram, QecRecordRef};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

/// Instructions that merge consecutive ops into one line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Line {
    Gate(&'static str),
    Measure(QecBasis),
    Reset(QecBasis),
    Mpp,
}

impl Line {
    fn name(self) -> &'static str {
        match self {
            Self::Gate(name) => name,
            Self::Measure(QecBasis::Z) => "M",
            Self::Measure(QecBasis::X) => "MX",
            Self::Measure(QecBasis::Y) => "MY",
            Self::Reset(QecBasis::Z) => "R",
            Self::Reset(QecBasis::X) => "RX",
            Self::Reset(QecBasis::Y) => "RY",
            Self::Mpp => "MPP",
        }
    }
}

impl QecProgram {
    /// Render the program in the native QEC text format, which
    /// [`parse_qec_program`](super::parse_qec_program) reads back to the same ops.
    ///
    /// Consecutive gates, measurements, resets, and `MPP` products of one kind share a
    /// line. Record references print as `rec[-k]` and parse back as absolute indices.
    /// A `QUBIT_COORDS` line keeps the qubit count when the highest qubit is unused.
    /// [`QecOptions`](super::QecOptions) are not part of the text, and the parser drops
    /// zero-probability Pauli noise but keeps a zero-rate leakage annotation, since
    /// `LEAK(0)` still reads herald columns.
    ///
    /// # Errors
    ///
    /// A gate outside the parser's gate set, or a `FEEDFORWARD` op, which the text
    /// format does not spell.
    pub fn to_text(&self) -> Result<String> {
        let mut out = String::with_capacity(16 * self.ops().len());
        let used = self.ops().iter().filter_map(max_qubit).max();
        if self.num_qubits() > 0 && used.is_none_or(|q| q + 1 < self.num_qubits()) {
            writeln!(out, "QUBIT_COORDS {}", self.num_qubits() - 1).expect("String write");
        }
        let mut open: Option<Line> = None;
        let mut records = 0usize;
        for op in self.ops() {
            let line = match op {
                QecOp::Gate { gate, .. } => Some(Line::Gate(gate_name(gate)?)),
                QecOp::Measure { basis, .. } => Some(Line::Measure(*basis)),
                QecOp::Reset { basis, .. } => Some(Line::Reset(*basis)),
                QecOp::MeasurePauliProduct { .. } => Some(Line::Mpp),
                _ => None,
            };
            if line != open {
                if open.is_some() {
                    out.push('\n');
                }
                if let Some(line) = line {
                    out.push_str(line.name());
                }
                open = line;
            }
            let w = &mut out;
            match op {
                QecOp::Gate { targets, .. } => {
                    for target in targets {
                        write!(w, " {target}").expect("String write");
                    }
                }
                QecOp::Measure { qubit, .. } => {
                    write!(w, " {qubit}").expect("String write");
                    records += 1;
                }
                QecOp::Reset { qubit, .. } => write!(w, " {qubit}").expect("String write"),
                QecOp::MeasurePauliProduct { terms } => {
                    w.push(' ');
                    write_product(w, terms);
                    records += 1;
                }
                QecOp::Detector {
                    records: refs,
                    coords,
                } => {
                    w.push_str("DETECTOR");
                    write_args(w, coords);
                    write_records(w, refs, records);
                    w.push('\n');
                }
                QecOp::ObservableInclude {
                    observable,
                    records: refs,
                } => {
                    write!(w, "OBSERVABLE_INCLUDE({observable})").expect("String write");
                    write_records(w, refs, records);
                    w.push('\n');
                }
                QecOp::Postselect {
                    records: refs,
                    expected,
                } => {
                    w.push_str(if *expected {
                        "POSTSELECT(1)"
                    } else {
                        "POSTSELECT"
                    });
                    write_records(w, refs, records);
                    w.push('\n');
                }
                QecOp::ExpectationValue { terms, coefficient } => {
                    write!(w, "EXP_VAL({coefficient}) ").expect("String write");
                    write_product(w, terms);
                    w.push('\n');
                }
                QecOp::Noise { channel, targets } => {
                    w.push_str(channel.name());
                    write_args(w, &channel.args());
                    for target in targets {
                        write!(w, " {target}").expect("String write");
                    }
                    w.push('\n');
                }
                QecOp::CorrelatedError { branches } => {
                    for (i, branch) in branches.iter().enumerate() {
                        let name = if i == 0 { "E" } else { "ELSE_CORRELATED_ERROR" };
                        write!(w, "{name}({})", branch.probability).expect("String write");
                        for term in &branch.terms {
                            w.push(' ');
                            write_product(w, std::slice::from_ref(term));
                        }
                        w.push('\n');
                    }
                }
                QecOp::HeraldedErase { probability, qubit } => {
                    writeln!(w, "HERALDED_ERASE({probability}) {qubit}").expect("String write");
                    records += 1;
                }
                QecOp::HeraldedPauliChannel1 {
                    probabilities,
                    qubit,
                } => {
                    w.push_str("HERALDED_PAULI_CHANNEL_1");
                    write_args(w, probabilities);
                    writeln!(w, " {qubit}").expect("String write");
                    records += 1;
                }
                QecOp::Pad { value } => {
                    writeln!(w, "MPAD {}", u8::from(*value)).expect("String write");
                    records += 1;
                }
                QecOp::RecordFlip { probability } => {
                    writeln!(w, "RECORD_FLIP({probability})").expect("String write");
                }
                QecOp::Tick => w.push_str("TICK\n"),
                QecOp::Feedforward { .. } => {
                    return Err(PrismError::InvalidParameter {
                        message: "the QEC text format has no spelling for `FEEDFORWARD`"
                            .to_string(),
                    });
                }
            }
        }
        if open.is_some() {
            out.push('\n');
        }
        Ok(out)
    }

    /// Render the program in the Stim circuit file format, which
    /// [`parse_stim_circuit`](super::parse_stim_circuit) reads back to the same ops.
    ///
    /// Trailing `RecordFlip` ops fold into Stim's measurement flip arguments (`M(p)`,
    /// `MX(p)`, `MY(p)`, `MPP(p)`, `MPAD(p)`). Single-record Pauli `Feedforward` ops
    /// with `expected == true` lower to record-controlled gates (`CX rec[-k] q`,
    /// `CY rec[-k] q`, `CZ rec[-k] q`).
    ///
    /// # Errors
    ///
    /// Non-Clifford gates, leakage channels, `EXP_VAL`, `POSTSELECT`, `FEEDFORWARD`
    /// forms that cannot be spelled as `CX`/`CY`/`CZ rec[-k] q`, or a nonzero
    /// `RecordFlip` attached to a heralded channel.
    pub fn to_stim(&self) -> Result<String> {
        let mut out = String::with_capacity(16 * self.ops().len());
        let used = self.ops().iter().filter_map(max_qubit).max();
        if self.num_qubits() > 0 && used.is_none_or(|q| q + 1 < self.num_qubits()) {
            writeln!(out, "QUBIT_COORDS {}", self.num_qubits() - 1).expect("String write");
        }
        let mut open: Option<StimLine> = None;
        let mut records = 0usize;
        let ops = self.ops();
        let mut i = 0usize;
        while i < ops.len() {
            let op = &ops[i];
            let mut flip_prob = 0.0f64;
            let mut consumed = 1usize;
            if op.produces_record() {
                while let Some(QecOp::RecordFlip { probability }) = ops.get(i + consumed) {
                    flip_prob = flip_prob * (1.0 - probability) + probability * (1.0 - flip_prob);
                    consumed += 1;
                }
            }
            let prob_bits = if flip_prob > 0.0 {
                flip_prob.to_bits()
            } else {
                0.0f64.to_bits()
            };
            let line = match op {
                QecOp::Gate { gate, .. } => Some(StimLine::Gate(stim_gate_name(gate)?)),
                QecOp::Measure { basis, .. } => Some(StimLine::Measure(*basis, prob_bits)),
                QecOp::Reset { basis, .. } => Some(StimLine::Reset(*basis)),
                QecOp::MeasurePauliProduct { .. } => Some(StimLine::Mpp(prob_bits)),
                QecOp::Pad { .. } => Some(StimLine::Pad(prob_bits)),
                _ => None,
            };
            if line != open {
                if open.is_some() {
                    out.push('\n');
                }
                if let Some(line) = line {
                    line.write_header(&mut out);
                }
                open = line;
            }
            let w = &mut out;
            match op {
                QecOp::Gate { targets, .. } => {
                    for target in targets {
                        write!(w, " {target}").expect("String write");
                    }
                }
                QecOp::Measure { qubit, .. } => {
                    write!(w, " {qubit}").expect("String write");
                    records += 1;
                }
                QecOp::Reset { qubit, .. } => write!(w, " {qubit}").expect("String write"),
                QecOp::MeasurePauliProduct { terms } => {
                    w.push(' ');
                    write_product(w, terms);
                    records += 1;
                }
                QecOp::Pad { value } => {
                    write!(w, " {}", u8::from(*value)).expect("String write");
                    records += 1;
                }
                QecOp::Detector {
                    records: refs,
                    coords,
                } => {
                    w.push_str("DETECTOR");
                    write_args(w, coords);
                    write_records(w, refs, records);
                    w.push('\n');
                }
                QecOp::ObservableInclude {
                    observable,
                    records: refs,
                } => {
                    write!(w, "OBSERVABLE_INCLUDE({observable})").expect("String write");
                    write_records(w, refs, records);
                    w.push('\n');
                }
                QecOp::Noise { channel, targets } => {
                    if channel.is_leakage() {
                        return Err(PrismError::InvalidParameter {
                            message: format!(
                                "Stim format has no spelling for leakage channel `{}`",
                                channel.name()
                            ),
                        });
                    }
                    w.push_str(channel.name());
                    write_args(w, &channel.args());
                    for target in targets {
                        write!(w, " {target}").expect("String write");
                    }
                    w.push('\n');
                }
                QecOp::CorrelatedError { branches } => {
                    for (idx, branch) in branches.iter().enumerate() {
                        let name = if idx == 0 {
                            "E"
                        } else {
                            "ELSE_CORRELATED_ERROR"
                        };
                        write!(w, "{name}({})", branch.probability).expect("String write");
                        for term in &branch.terms {
                            w.push(' ');
                            write_product(w, std::slice::from_ref(term));
                        }
                        w.push('\n');
                    }
                }
                QecOp::HeraldedErase { probability, qubit } => {
                    if flip_prob > 0.0 {
                        return Err(PrismError::InvalidParameter {
                            message: "Stim format cannot attach a readout flip to `HERALDED_ERASE`"
                                .to_string(),
                        });
                    }
                    writeln!(w, "HERALDED_ERASE({probability}) {qubit}").expect("String write");
                    records += 1;
                }
                QecOp::HeraldedPauliChannel1 {
                    probabilities,
                    qubit,
                } => {
                    if flip_prob > 0.0 {
                        return Err(PrismError::InvalidParameter {
                            message: "Stim format cannot attach a readout flip to \
                                      `HERALDED_PAULI_CHANNEL_1`"
                                .to_string(),
                        });
                    }
                    w.push_str("HERALDED_PAULI_CHANNEL_1");
                    write_args(w, probabilities);
                    writeln!(w, " {qubit}").expect("String write");
                    records += 1;
                }
                QecOp::Feedforward {
                    records: refs,
                    expected,
                    body,
                } => {
                    if refs.len() != 1 || !*expected {
                        return Err(PrismError::InvalidParameter {
                            message: "Stim format only spells single-record `FEEDFORWARD` with \
                                      `expected == true`"
                                .to_string(),
                        });
                    }
                    let distance = match refs[0] {
                        QecRecordRef::Absolute(index) => records - index,
                        QecRecordRef::Lookback(distance) => distance,
                    };
                    for inner in body {
                        let QecOp::Gate { gate, targets } = inner else {
                            return Err(PrismError::InvalidParameter {
                                message: "Stim format only spells Pauli gates in `FEEDFORWARD`"
                                    .to_string(),
                            });
                        };
                        let name = match gate {
                            Gate::Id => continue,
                            Gate::X => "CX",
                            Gate::Y => "CY",
                            Gate::Z => "CZ",
                            _ => {
                                return Err(PrismError::InvalidParameter {
                                    message: format!(
                                        "Stim format cannot spell `FEEDFORWARD` gate `{}`",
                                        gate.name()
                                    ),
                                });
                            }
                        };
                        for &target in targets {
                            writeln!(w, "{name} rec[-{distance}] {target}").expect("String write");
                        }
                    }
                }
                QecOp::Tick => w.push_str("TICK\n"),
                QecOp::Postselect { .. } => {
                    return Err(PrismError::InvalidParameter {
                        message: "Stim format has no spelling for `POSTSELECT`".to_string(),
                    });
                }
                QecOp::ExpectationValue { .. } => {
                    return Err(PrismError::InvalidParameter {
                        message: "Stim format has no spelling for `EXP_VAL`".to_string(),
                    });
                }
                QecOp::RecordFlip { .. } => {
                    return Err(PrismError::InvalidParameter {
                        message: "unattached `RECORD_FLIP` has no spelling in Stim format"
                            .to_string(),
                    });
                }
            }
            i += consumed;
        }
        if open.is_some() {
            out.push('\n');
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StimLine {
    Gate(&'static str),
    Measure(QecBasis, u64),
    Reset(QecBasis),
    Mpp(u64),
    Pad(u64),
}

impl StimLine {
    fn write_header(self, out: &mut String) {
        let (name, prob_bits) = match self {
            Self::Gate(name) => (name, 0.0f64.to_bits()),
            Self::Measure(QecBasis::Z, p) => ("M", p),
            Self::Measure(QecBasis::X, p) => ("MX", p),
            Self::Measure(QecBasis::Y, p) => ("MY", p),
            Self::Reset(QecBasis::Z) => ("R", 0.0f64.to_bits()),
            Self::Reset(QecBasis::X) => ("RX", 0.0f64.to_bits()),
            Self::Reset(QecBasis::Y) => ("RY", 0.0f64.to_bits()),
            Self::Mpp(p) => ("MPP", p),
            Self::Pad(p) => ("MPAD", p),
        };
        out.push_str(name);
        let prob = f64::from_bits(prob_bits);
        if prob > 0.0 {
            write!(out, "({prob})").expect("String write");
        }
    }
}

fn stim_gate_name(gate: &Gate) -> Result<&'static str> {
    match gate {
        Gate::T | Gate::Tdg => Err(PrismError::InvalidParameter {
            message: format!("gate `{}` has no spelling in Stim format", gate.name()),
        }),
        _ => gate_name(gate),
    }
}

fn gate_name(gate: &Gate) -> Result<&'static str> {
    Ok(match gate {
        Gate::Id => "I",
        Gate::X => "X",
        Gate::Y => "Y",
        Gate::Z => "Z",
        Gate::H => "H",
        Gate::S => "S",
        Gate::Sdg => "S_DAG",
        Gate::T => "T",
        Gate::Tdg => "T_DAG",
        Gate::SX => "SQRT_X",
        Gate::SXdg => "SQRT_X_DAG",
        Gate::Cx => "CX",
        Gate::Cz => "CZ",
        _ => {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "gate `{}` has no spelling in the QEC text format",
                    gate.name()
                ),
            });
        }
    })
}

fn max_qubit(op: &QecOp) -> Option<usize> {
    match op {
        QecOp::Gate { targets, .. } | QecOp::Noise { targets, .. } => targets.iter().copied().max(),
        QecOp::Measure { qubit, .. } | QecOp::Reset { qubit, .. } => Some(*qubit),
        QecOp::MeasurePauliProduct { terms } | QecOp::ExpectationValue { terms, .. } => {
            terms.iter().map(|term| term.qubit).max()
        }
        QecOp::CorrelatedError { branches } => branches
            .iter()
            .flat_map(|branch| branch.terms.iter().map(|term| term.qubit))
            .max(),
        QecOp::HeraldedErase { qubit, .. } | QecOp::HeraldedPauliChannel1 { qubit, .. } => {
            Some(*qubit)
        }
        QecOp::Feedforward { body, .. } => body.iter().filter_map(max_qubit).max(),
        _ => None,
    }
}

fn write_args(out: &mut String, args: &[f64]) {
    if args.is_empty() {
        return;
    }
    out.push('(');
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "{arg}").expect("String write");
    }
    out.push(')');
}

fn write_records(out: &mut String, refs: &[QecRecordRef], records: usize) {
    for record in refs {
        let distance = match *record {
            QecRecordRef::Absolute(index) => records - index,
            QecRecordRef::Lookback(distance) => distance,
        };
        write!(out, " rec[-{distance}]").expect("String write");
    }
}

fn write_product(out: &mut String, terms: &[QecPauli]) {
    for (i, term) in terms.iter().enumerate() {
        if i > 0 {
            out.push('*');
        }
        let letter = match term.basis {
            QecBasis::X => 'X',
            QecBasis::Y => 'Y',
            QecBasis::Z => 'Z',
        };
        write!(out, "{letter}{}", term.qubit).expect("String write");
    }
}
