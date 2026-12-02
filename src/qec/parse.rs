//! Text parser for the native measurement-record QEC format: line-oriented
//! instructions, `rec[-k]` record references, and flattened `REPEAT` blocks.

use super::{
    QEC_MAX_INDEX, QEC_PROBABILITY_SUM_TOLERANCE, QecBasis, QecCorrelatedBranch, QecNoise, QecOp,
    QecOptions, QecPauli, QecProgram, QecRecordRef,
};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

const MAX_QEC_EXPANDED_LINES: usize = 1_000_000;

/// Parse a native measurement-record QEC program from text.
///
/// Recognized instructions: `I`, `X`, `Y`, `Z`, `H`, `S`, `S_DAG`, `T`, `T_DAG`,
/// `SQRT_X`, `SQRT_X_DAG`, `SQRT_Y`, `SQRT_Y_DAG`, `SQRT_Z`, `SQRT_Z_DAG`, `C_XYZ`,
/// `C_ZYX`, `CX`, `CY`, `CZ`, `SWAP`, `ISWAP`, `ISWAP_DAG`, `CXSWAP`, `SWAPCX`,
/// `R`/`RX`/`RY`, `M`/`MX`/`MY`, `MR`/`MRX`/`MRY`, `MPP`, `MXX`/`MYY`/`MZZ`, `MPAD`,
/// `DETECTOR`, `OBSERVABLE_INCLUDE`, `POSTSELECT`, `EXP_VAL`, `X_ERROR`, `Y_ERROR`,
/// `Z_ERROR`, `DEPOLARIZE1`, `DEPOLARIZE2`, `PAULI_CHANNEL_1`, `PAULI_CHANNEL_2`,
/// `E`/`CORRELATED_ERROR`, `ELSE_CORRELATED_ERROR`, `HERALDED_ERASE`, `TICK`,
/// `QUBIT_COORDS`, `SHIFT_COORDS` (ignored), flattened `REPEAT` blocks, the leakage
/// annotations `LEAK(p)`, `SEEP(p)`, and `LEAK_TRANSPORT(p)` (pairs) described on
/// [`QecNoise`], and `RECORD_FLIP(p)`, a [`QecOp::RecordFlip`] of the record just
/// produced. Comments use `#`. Qubit and observable indices must be below `2^24`, and a
/// two-qubit gate pair must name two distinct qubits.
///
/// `M(p)` and `MR(p)` lower `p` into a Pauli flip before the measurement; `MPP`, the
/// pair measurements and `MPAD` take no argument, and a `RECORD_FLIP` line flips their
/// record instead. The square-root, axis-cycling, `CY`, and swap-family gates lower to
/// `H`, `S`, `SQRT_X`, `CX`, and `CZ` sequences, so a `SQRT_Y` reads back as `S_DAG`,
/// `SQRT_X`, `S` and a `SWAP` as three `CX`.
pub fn parse_qec_program(input: &str) -> Result<QecProgram> {
    parse_program(input, Dialect::Native)
}

/// Parse a circuit in the Stim circuit file format (`.stim` text) into a QEC program.
///
/// Reads the instructions [`parse_qec_program`] lists except the native extensions
/// (`T`, `T_DAG`, `LEAK`, `SEEP`, `LEAK_TRANSPORT`, `POSTSELECT`, `EXP_VAL`,
/// `RECORD_FLIP`), and adds the Stim semantics native text lacks: inverted measurement
/// targets (`M !0`, `MPP !X0*Z1`), record-controlled Paulis (`CX rec[-1] 2`, `CY`,
/// `CZ`), and `SHIFT_COORDS` offsets on `DETECTOR` coordinates. Any other instruction
/// and `sweep[k]` targets are a [`PrismError::Parse`] naming the line.
///
/// `M(p)`, `MR(p)`, `MPP(p)`, `MXX(p)`/`MYY(p)`/`MZZ(p)`, `MPAD(p)` and their basis
/// variants flip each record they produce independently with probability `p`, through a
/// [`QecOp::RecordFlip`] after the op that produced it, and leave the qubits alone.
pub fn parse_stim_circuit(input: &str) -> Result<QecProgram> {
    parse_program(input, Dialect::Stim)
}

fn parse_program(input: &str, dialect: Dialect) -> Result<QecProgram> {
    let lines = instruction_lines(input)?;
    check_repeats(&lines)?;
    let mut parser = QecTextParser {
        dialect,
        ..QecTextParser::default()
    };
    parser.parse_block(&lines, &mut 0)?;
    let num_qubits = parser.max_qubit.map_or(0, |qubit| qubit + 1);
    QecProgram::from_ops(num_qubits, QecOptions::default(), parser.ops)
}

const NATIVE_ONLY_INSTRUCTIONS: [&str; 10] = [
    "T",
    "T_DAG",
    "TDG",
    "SDAG",
    "LEAK",
    "SEEP",
    "LEAK_TRANSPORT",
    "POSTSELECT",
    "EXP_VAL",
    "RECORD_FLIP",
];

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Dialect {
    #[default]
    Native,
    Stim,
}

#[derive(Default)]
struct QecTextParser {
    ops: Vec<QecOp>,
    measurement_count: usize,
    max_qubit: Option<usize>,
    dialect: Dialect,
    coord_shift: Vec<f64>,
    pending_flips: Vec<Option<Gate>>,
    applied_flips: usize,
}

impl QecTextParser {
    /// Parse `lines` from `index` through the `}` closing the enclosing block, or to the
    /// end. Expects nesting already checked by [`check_repeats`].
    fn parse_block(&mut self, lines: &[(usize, String)], index: &mut usize) -> Result<()> {
        while let Some((line_num, line)) = lines.get(*index) {
            *index += 1;
            if line == "}" {
                return Ok(());
            }
            if is_repeat_header(line) {
                let count = parse_repeat_header(line, *line_num)?;
                self.parse_repeat(lines, index, count)?;
            } else {
                self.parse_line(*line_num, line)?;
            }
        }
        Ok(())
    }

    /// Parse a `REPEAT` body once and append `count - 1` copies of its ops with record
    /// references shifted. A body whose first op joins the op before the block
    /// (`ELSE_CORRELATED_ERROR`), moves the coordinate shift, or touches a deferred
    /// result flip is parsed again per copy, since copies then differ.
    fn parse_repeat(
        &mut self,
        lines: &[(usize, String)],
        index: &mut usize,
        count: usize,
    ) -> Result<()> {
        let body_start = *index;
        if count == 0 {
            skip_block(lines, index);
            return Ok(());
        }
        let start = self.ops.len();
        let joined_branches = |ops: &[QecOp]| match start.checked_sub(1).map(|at| &ops[at]) {
            Some(QecOp::CorrelatedError { branches }) => branches.len(),
            _ => 0,
        };
        let branches_before = joined_branches(&self.ops);
        let shift_before = self.coord_shift.clone();
        let flips_before = self.applied_flips;
        let records_before = self.measurement_count;
        self.parse_block(lines, index)?;
        if joined_branches(&self.ops) != branches_before
            || self.coord_shift != shift_before
            || self.applied_flips != flips_before
            || self.pending_flips.iter().any(Option::is_some)
        {
            for _ in 1..count {
                *index = body_start;
                self.parse_block(lines, index)?;
            }
            return Ok(());
        }
        let end = self.ops.len();
        if end == start {
            return Ok(());
        }
        let records_per_copy = self.measurement_count - records_before;
        for _ in 1..count {
            let shift = self.measurement_count - records_before;
            let copy = self.ops.len();
            self.ops.extend_from_within(start..end);
            if records_per_copy > 0 {
                for op in &mut self.ops[copy..] {
                    shift_records(op, shift);
                }
            }
            self.measurement_count += records_per_copy;
        }
        Ok(())
    }

    fn parse_line(&mut self, line_num: usize, line: &str) -> Result<()> {
        let (name, args, targets) = split_instruction(line, line_num)?;
        if self.dialect == Dialect::Stim && NATIVE_ONLY_INSTRUCTIONS.contains(&name.as_str()) {
            return Err(qec_parse_error(
                line_num,
                format!("`{name}` is a native QEC extension, not a Stim circuit instruction"),
            ));
        }
        match name.as_str() {
            "I" | "X" | "Y" | "Z" | "H" | "S" | "S_DAG" | "SDAG" | "T" | "T_DAG" | "TDG"
            | "SQRT_X" | "SQRT_X_DAG" | "SQRT_Y" | "SQRT_Y_DAG" | "SQRT_Z" | "SQRT_Z_DAG"
            | "C_XYZ" | "C_ZYX" => self.parse_single_qubit_gate(&name, &targets, line_num),
            "CX" | "CNOT" | "CZ" | "CY" | "SWAP" | "ISWAP" | "ISWAP_DAG" | "CXSWAP" | "SWAPCX" => {
                self.parse_two_qubit_gate(&name, &targets, line_num)
            }
            "MXX" | "MYY" | "MZZ" => {
                self.parse_pair_measurement(&name, args.as_deref(), &targets, line_num)
            }
            "MPAD" => self.parse_pad(args.as_deref(), &targets, line_num),
            "E" | "CORRELATED_ERROR" => {
                self.parse_correlated_error(&name, args.as_deref(), &targets, line_num, false)
            }
            "ELSE_CORRELATED_ERROR" => {
                self.parse_correlated_error(&name, args.as_deref(), &targets, line_num, true)
            }
            "HERALDED_ERASE" => self.parse_heralded_erase(args.as_deref(), &targets, line_num),
            "HERALDED_PAULI_CHANNEL_1" => {
                self.parse_heralded_pauli_channel_1(args.as_deref(), &targets, line_num)
            }
            "RECORD_FLIP" => self.parse_record_flip(args.as_deref(), &targets, line_num),
            "R" | "RZ" | "RX" | "RY" => {
                self.parse_reset(measurement_basis(&name), &targets, line_num)
            }
            "M" | "MZ" | "MX" | "MY" => self.parse_measurement(
                measurement_basis(&name),
                args.as_deref(),
                &targets,
                line_num,
            ),
            "MR" | "MRZ" | "MRX" | "MRY" => self.parse_measure_reset(
                measurement_basis(&name),
                args.as_deref(),
                &targets,
                line_num,
            ),
            "MPP" => self.parse_mpp(args.as_deref(), &targets, line_num),
            "DETECTOR" => self.parse_detector(args.as_deref(), &targets, line_num),
            "OBSERVABLE_INCLUDE" => {
                self.parse_observable_include(args.as_deref(), &targets, line_num)
            }
            "POSTSELECT" => self.parse_postselect(args.as_deref(), &targets, line_num),
            "EXP_VAL" => self.parse_exp_val(args.as_deref(), &targets, line_num),
            "X_ERROR" | "Z_ERROR" | "DEPOLARIZE1" | "DEPOLARIZE2" | "Y_ERROR"
            | "PAULI_CHANNEL_1" | "PAULI_CHANNEL_2" | "LEAK" | "SEEP" | "LEAK_TRANSPORT" => {
                self.parse_noise(&name, args.as_deref(), &targets, line_num)
            }
            "QUBIT_COORDS" => self.parse_qubit_coords(&targets, line_num),
            "SHIFT_COORDS" => self.parse_shift_coords(args.as_deref(), line_num),
            "TICK" => {
                self.ops.push(QecOp::Tick);
                Ok(())
            }
            _ => Err(qec_parse_error(
                line_num,
                match self.dialect {
                    Dialect::Native => format!("unsupported QEC instruction `{name}`"),
                    Dialect::Stim => format!("unsupported Stim instruction `{name}`"),
                },
            )),
        }
    }

    fn parse_single_qubit_gate(
        &mut self,
        name: &str,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let gates: &[Gate] = match name {
            "I" => &[Gate::Id],
            "X" => &[Gate::X],
            "Y" => &[Gate::Y],
            "Z" => &[Gate::Z],
            "H" => &[Gate::H],
            "S" | "SQRT_Z" => &[Gate::S],
            "S_DAG" | "SDAG" | "SQRT_Z_DAG" => &[Gate::Sdg],
            "T" => &[Gate::T],
            "T_DAG" | "TDG" => &[Gate::Tdg],
            "SQRT_X" => &[Gate::SX],
            "SQRT_X_DAG" => &[Gate::SXdg],
            "SQRT_Y" => &[Gate::Sdg, Gate::SX, Gate::S],
            "SQRT_Y_DAG" => &[Gate::Sdg, Gate::SXdg, Gate::S],
            "C_XYZ" => &[Gate::Sdg, Gate::H],
            "C_ZYX" => &[Gate::H, Gate::S],
            _ => unreachable!(),
        };
        let qubits = parse_qubit_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, name, line_num)?;
        for qubit in qubits {
            self.use_qubit(qubit);
            for gate in gates {
                self.ops.push(QecOp::Gate {
                    gate: gate.clone(),
                    targets: vec![qubit],
                });
            }
        }
        Ok(())
    }

    fn parse_two_qubit_gate(
        &mut self,
        name: &str,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        if self.dialect == Dialect::Stim && targets.iter().any(|t| is_classical_target(t)) {
            return self.parse_controlled_paulis(name, targets, line_num);
        }
        let qubits = parse_qubit_pairs(targets, name, line_num)?;
        for pair in qubits.as_chunks::<2>().0 {
            let (a, b) = (pair[0], pair[1]);
            if a == b {
                return Err(qec_parse_error(
                    line_num,
                    format!("`{name}` names qubit {a} twice"),
                ));
            }
            self.use_qubit(a);
            self.use_qubit(b);
            let ops = &mut self.ops;
            let mut push = |gate: Gate, targets: &[usize]| {
                ops.push(QecOp::Gate {
                    gate,
                    targets: targets.to_vec(),
                });
            };
            match name {
                "CX" | "CNOT" => push(Gate::Cx, &[a, b]),
                "CZ" => push(Gate::Cz, &[a, b]),
                "CY" => {
                    push(Gate::Sdg, &[b]);
                    push(Gate::Cx, &[a, b]);
                    push(Gate::S, &[b]);
                }
                "SWAP" => {
                    push(Gate::Cx, &[a, b]);
                    push(Gate::Cx, &[b, a]);
                    push(Gate::Cx, &[a, b]);
                }
                "ISWAP" | "ISWAP_DAG" => {
                    let phase = if name == "ISWAP" { Gate::S } else { Gate::Sdg };
                    push(phase.clone(), &[a]);
                    push(phase, &[b]);
                    push(Gate::Cz, &[a, b]);
                    push(Gate::Cx, &[a, b]);
                    push(Gate::Cx, &[b, a]);
                    push(Gate::Cx, &[a, b]);
                }
                "CXSWAP" => {
                    push(Gate::Cx, &[b, a]);
                    push(Gate::Cx, &[a, b]);
                }
                "SWAPCX" => {
                    push(Gate::Cx, &[a, b]);
                    push(Gate::Cx, &[b, a]);
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    /// Lower record-controlled `CX`/`CY`/`CZ` pairs into feed-forward Paulis, leaving
    /// qubit pairs on the same line as gates.
    fn parse_controlled_paulis(
        &mut self,
        name: &str,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        if !targets.len().is_multiple_of(2) {
            return Err(qec_parse_error(
                line_num,
                format!("`{name}` requires an even number of qubit targets"),
            ));
        }
        for pair in targets.as_chunks::<2>().0 {
            if let Some(sweep) = pair.iter().find(|t| t.starts_with("sweep[")) {
                return Err(qec_parse_error(
                    line_num,
                    format!("sweep target `{sweep}` is not supported"),
                ));
            }
            let control_first = matches!(name, "CX" | "CNOT" | "CY" | "CZ");
            let (record, qubit) =
                match (is_classical_target(&pair[0]), is_classical_target(&pair[1])) {
                    (false, false) => {
                        self.parse_two_qubit_gate(name, pair, line_num)?;
                        continue;
                    }
                    (true, false) if control_first => (&pair[0], &pair[1]),
                    (false, true) if name == "CZ" => (&pair[1], &pair[0]),
                    _ => {
                        return Err(qec_parse_error(
                            line_num,
                            format!(
                                "`{name}` does not support the record-controlled pair `{} {}`",
                                pair[0], pair[1]
                            ),
                        ));
                    }
                };
            let record = parse_record_ref(record, self.measurement_count, line_num)?;
            let qubit = parse_qubit_target(qubit, line_num)?;
            self.use_qubit(qubit);
            let gate = match name {
                "CY" => Gate::Y,
                "CZ" => Gate::Z,
                _ => Gate::X,
            };
            self.ops.push(QecOp::Feedforward {
                records: vec![record],
                expected: true,
                body: vec![QecOp::Gate {
                    gate,
                    targets: vec![qubit],
                }],
            });
        }
        Ok(())
    }

    fn parse_pair_measurement(
        &mut self,
        name: &str,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let flip = self.parse_record_flip_arg(name, args, line_num)?;
        let basis = measurement_basis(name);
        let qubits = self.parse_measured_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, name, line_num)?;
        if !qubits.len().is_multiple_of(2) {
            return Err(qec_parse_error(
                line_num,
                format!("`{name}` requires an even number of qubit targets"),
            ));
        }
        for pair in qubits.as_chunks::<2>().0 {
            let ((a, invert_a), (b, invert_b)) = (pair[0], pair[1]);
            self.use_qubit(a);
            self.use_qubit(b);
            let inverted = invert_a != invert_b;
            if inverted {
                self.push_result_flip(basis, a);
            }
            self.ops.push(QecOp::MeasurePauliProduct {
                terms: vec![QecPauli::new(basis, a), QecPauli::new(basis, b)],
            });
            self.measurement_count += 1;
            self.push_record_flip(flip);
            if inverted {
                self.defer_result_flip(basis, a);
            }
        }
        Ok(())
    }

    fn parse_pad(&mut self, args: Option<&str>, targets: &[String], line_num: usize) -> Result<()> {
        let flip = self.parse_record_flip_arg("MPAD", args, line_num)?;
        if targets.is_empty() {
            return Err(qec_parse_error(
                line_num,
                "`MPAD` requires at least one record value",
            ));
        }
        for target in targets {
            let value = match target.as_str() {
                "0" => false,
                "1" => true,
                _ => {
                    return Err(qec_parse_error(
                        line_num,
                        format!("`MPAD` record values must be 0 or 1, got `{target}`"),
                    ));
                }
            };
            self.ops.push(QecOp::Pad { value });
            self.measurement_count += 1;
            self.push_record_flip(flip);
        }
        Ok(())
    }

    fn parse_correlated_error(
        &mut self,
        name: &str,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
        else_branch: bool,
    ) -> Result<()> {
        let probability = parse_probability_arg(args, name, line_num)?;
        if targets.is_empty() {
            return Err(qec_parse_error(
                line_num,
                format!("`{name}` requires at least one Pauli target"),
            ));
        }
        let mut terms = Vec::with_capacity(targets.len());
        for target in targets {
            terms.append(&mut parse_pauli_product(target, line_num)?);
        }
        for term in &terms {
            self.note_qubit(term.qubit);
        }
        let branch = QecCorrelatedBranch { probability, terms };
        if else_branch {
            let Some(QecOp::CorrelatedError { branches }) = self.ops.last_mut() else {
                return Err(qec_parse_error(
                    line_num,
                    "`ELSE_CORRELATED_ERROR` must directly follow `CORRELATED_ERROR` or \
                     another `ELSE_CORRELATED_ERROR`",
                ));
            };
            branches.push(branch);
        } else {
            self.ops.push(QecOp::CorrelatedError {
                branches: vec![branch],
            });
        }
        Ok(())
    }

    fn parse_heralded_erase(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let probability = parse_probability_arg(args, "HERALDED_ERASE", line_num)?;
        let qubits = parse_qubit_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, "HERALDED_ERASE", line_num)?;
        for qubit in qubits {
            self.note_qubit(qubit);
            self.ops.push(QecOp::HeraldedErase { probability, qubit });
            self.measurement_count += 1;
        }
        Ok(())
    }

    fn parse_heralded_pauli_channel_1(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let probabilities = parse_f64_array_arg::<4>(args, "HERALDED_PAULI_CHANNEL_1", line_num)?;
        let mut sum = 0.0;
        for &p in &probabilities {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(qec_parse_error(
                    line_num,
                    format!(
                        "`HERALDED_PAULI_CHANNEL_1` probability {p} must be finite and in [0, 1]"
                    ),
                ));
            }
            sum += p;
        }
        if sum > 1.0 + QEC_PROBABILITY_SUM_TOLERANCE {
            return Err(qec_parse_error(
                line_num,
                format!("`HERALDED_PAULI_CHANNEL_1` probabilities sum to {sum}, exceeding 1.0"),
            ));
        }
        let qubits = parse_qubit_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, "HERALDED_PAULI_CHANNEL_1", line_num)?;
        for qubit in qubits {
            self.note_qubit(qubit);
            self.ops.push(QecOp::HeraldedPauliChannel1 {
                probabilities,
                qubit,
            });
            self.measurement_count += 1;
        }
        Ok(())
    }

    fn parse_record_flip(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let probability = parse_probability_arg(args, "RECORD_FLIP", line_num)?;
        if !targets.is_empty() {
            return Err(qec_parse_error(
                line_num,
                "`RECORD_FLIP` takes no targets: it flips the record just produced",
            ));
        }
        let follows_record = self
            .ops
            .last()
            .is_some_and(|last| last.produces_record() || matches!(last, QecOp::RecordFlip { .. }));
        if !follows_record {
            return Err(qec_parse_error(
                line_num,
                "`RECORD_FLIP` must directly follow a measurement or another `RECORD_FLIP`",
            ));
        }
        self.push_record_flip(Some(probability));
        Ok(())
    }

    /// Read the record-flip probability of `MPP`, a pair measurement, or `MPAD`, an
    /// argument only a Stim circuit carries.
    fn parse_record_flip_arg(
        &self,
        name: &str,
        args: Option<&str>,
        line_num: usize,
    ) -> Result<Option<f64>> {
        if self.dialect == Dialect::Native && !parse_f64_args(args, line_num)?.is_empty() {
            return Err(qec_parse_error(
                line_num,
                format!(
                    "`{name}` takes no flip-probability argument; follow it with `RECORD_FLIP`"
                ),
            ));
        }
        parse_optional_probability_arg(args, name, line_num)
    }

    /// Flip the record just produced with probability `p`; zero or `None` adds nothing.
    fn push_record_flip(&mut self, p: Option<f64>) {
        if let Some(probability) = p.filter(|&p| p > 0.0) {
            self.ops.push(QecOp::RecordFlip { probability });
        }
    }

    fn parse_reset(&mut self, basis: QecBasis, targets: &[String], line_num: usize) -> Result<()> {
        let qubits = parse_qubit_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, "reset", line_num)?;
        for qubit in qubits {
            self.note_qubit(qubit);
            if let Some(flip) = self.pending_flips.get_mut(qubit) {
                *flip = None;
            }
            self.ops.push(QecOp::Reset { basis, qubit });
        }
        Ok(())
    }

    fn parse_measurement(
        &mut self,
        basis: QecBasis,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let measurement_error = parse_optional_probability_arg(args, "measurement", line_num)?;
        let qubits = self.parse_measured_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, "measurement", line_num)?;
        for (qubit, inverted) in qubits {
            self.use_qubit(qubit);
            if inverted {
                self.push_result_flip(basis, qubit);
            }
            self.push_measurement(basis, qubit, measurement_error);
            if inverted {
                self.defer_result_flip(basis, qubit);
            }
        }
        Ok(())
    }

    /// Measure `qubit`, with measurement error `p` as a Pauli flip before the measurement
    /// in native text and as a flip of the record alone in a Stim circuit.
    fn push_measurement(&mut self, basis: QecBasis, qubit: usize, p: Option<f64>) {
        let native_error = p.filter(|&p| p > 0.0 && self.dialect == Dialect::Native);
        if let Some(p) = native_error {
            self.ops.push(QecOp::Noise {
                channel: measurement_error_channel(basis, p),
                targets: vec![qubit],
            });
        }
        self.ops.push(QecOp::Measure { basis, qubit });
        self.measurement_count += 1;
        if self.dialect == Dialect::Stim {
            self.push_record_flip(p);
        }
    }

    fn parse_measure_reset(
        &mut self,
        basis: QecBasis,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let measurement_error = parse_optional_probability_arg(args, "measure-reset", line_num)?;
        let qubits = self.parse_measured_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, "measure-reset", line_num)?;
        for (qubit, inverted) in qubits {
            self.use_qubit(qubit);
            if inverted {
                self.push_result_flip(basis, qubit);
            }
            self.push_measurement(basis, qubit, measurement_error);
            self.ops.push(QecOp::Reset { basis, qubit });
        }
        Ok(())
    }

    fn parse_mpp(&mut self, args: Option<&str>, targets: &[String], line_num: usize) -> Result<()> {
        let record_flip = self.parse_record_flip_arg("MPP", args, line_num)?;
        if targets.is_empty() {
            return Err(qec_parse_error(
                line_num,
                "`MPP` requires at least one Pauli product",
            ));
        }
        for target in targets {
            let (terms, inverted) = self.parse_measured_product(target, line_num)?;
            for term in &terms {
                self.use_qubit(term.qubit);
            }
            let flip = inverted.then(|| terms[0]);
            if let Some(term) = flip {
                self.push_result_flip(term.basis, term.qubit);
            }
            self.ops.push(QecOp::MeasurePauliProduct { terms });
            self.measurement_count += 1;
            self.push_record_flip(record_flip);
            if let Some(term) = flip {
                self.defer_result_flip(term.basis, term.qubit);
            }
        }
        Ok(())
    }

    fn parse_detector(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let mut coords = parse_f64_args(args, line_num)?;
        for (coord, shift) in coords.iter_mut().zip(&self.coord_shift) {
            *coord += shift;
        }
        let records = self.parse_record_targets(targets, line_num)?;
        self.ops.push(QecOp::Detector { records, coords });
        Ok(())
    }

    /// Accumulate a Stim `SHIFT_COORDS` offset; native text ignores the instruction.
    fn parse_shift_coords(&mut self, args: Option<&str>, line_num: usize) -> Result<()> {
        let shift = parse_f64_args(args, line_num)?;
        if self.dialect == Dialect::Native {
            return Ok(());
        }
        if self.coord_shift.len() < shift.len() {
            self.coord_shift.resize(shift.len(), 0.0);
        }
        for (total, delta) in self.coord_shift.iter_mut().zip(shift) {
            *total += delta;
        }
        Ok(())
    }

    fn parse_observable_include(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let observable = check_text_index(
            parse_single_usize_arg(args, "OBSERVABLE_INCLUDE", line_num)?,
            "`OBSERVABLE_INCLUDE` index",
            line_num,
        )?;
        let records = self.parse_record_targets(targets, line_num)?;
        self.ops.push(QecOp::ObservableInclude {
            observable,
            records,
        });
        Ok(())
    }

    fn parse_postselect(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let expected = parse_optional_bool_arg(args, "POSTSELECT", line_num)?;
        let records = self.parse_record_targets(targets, line_num)?;
        self.ops.push(QecOp::Postselect { records, expected });
        Ok(())
    }

    fn parse_exp_val(
        &mut self,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let coefficient = parse_optional_coefficient(args, line_num)?;
        if targets.is_empty() {
            return Err(qec_parse_error(
                line_num,
                "`EXP_VAL` requires at least one Pauli target",
            ));
        }
        let mut terms = Vec::new();
        for target in targets {
            let mut product = parse_pauli_product(target, line_num)?;
            terms.append(&mut product);
        }
        for term in &terms {
            self.note_qubit(term.qubit);
        }
        self.ops
            .push(QecOp::ExpectationValue { terms, coefficient });
        Ok(())
    }

    fn parse_noise(
        &mut self,
        name: &str,
        args: Option<&str>,
        targets: &[String],
        line_num: usize,
    ) -> Result<()> {
        let channel = match name {
            "PAULI_CHANNEL_1" => {
                QecNoise::PauliChannel1(parse_f64_array_arg::<3>(args, name, line_num)?)
            }
            "PAULI_CHANNEL_2" => {
                QecNoise::PauliChannel2(Box::new(parse_f64_array_arg::<15>(args, name, line_num)?))
            }
            _ => {
                let p = parse_single_f64_arg(args, name, line_num)?;
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(qec_parse_error(
                        line_num,
                        format!("`{name}` probability must be finite and in [0, 1]"),
                    ));
                }
                match name {
                    "X_ERROR" => QecNoise::XError(p),
                    "Y_ERROR" => QecNoise::YError(p),
                    "Z_ERROR" => QecNoise::ZError(p),
                    "DEPOLARIZE1" => QecNoise::Depolarize1(p),
                    "DEPOLARIZE2" => QecNoise::Depolarize2(p),
                    "LEAK" => QecNoise::Leak(p),
                    "SEEP" => QecNoise::Seep(p),
                    "LEAK_TRANSPORT" => QecNoise::LeakTransport(p),
                    _ => unreachable!(),
                }
            }
        };
        if channel.probability() > 1.0 + QEC_PROBABILITY_SUM_TOLERANCE {
            return Err(qec_parse_error(
                line_num,
                format!("`{name}` probabilities must sum to at most 1"),
            ));
        }
        let qubits = parse_qubit_targets(targets, line_num)?;
        require_non_empty_targets(&qubits, name, line_num)?;
        for &qubit in &qubits {
            self.note_qubit(qubit);
        }
        if channel.probability() > 0.0 || channel.is_leakage() {
            self.ops.push(QecOp::Noise {
                channel,
                targets: qubits,
            });
        }
        Ok(())
    }

    fn parse_qubit_coords(&mut self, targets: &[String], line_num: usize) -> Result<()> {
        let qubits = parse_qubit_targets(targets, line_num)?;
        for qubit in qubits {
            self.note_qubit(qubit);
        }
        Ok(())
    }

    fn parse_record_targets(
        &self,
        targets: &[String],
        line_num: usize,
    ) -> Result<Vec<QecRecordRef>> {
        targets
            .iter()
            .map(|target| parse_record_ref(target, self.measurement_count, line_num))
            .collect()
    }

    /// Measurement qubit targets, each with whether Stim's `!` inverts its result.
    fn parse_measured_targets(
        &self,
        targets: &[String],
        line_num: usize,
    ) -> Result<Vec<(usize, bool)>> {
        targets
            .iter()
            .map(|target| match target.strip_prefix('!') {
                Some(qubit) if self.dialect == Dialect::Stim => {
                    Ok((parse_qubit_target(qubit, line_num)?, true))
                }
                _ => Ok((parse_qubit_target(target, line_num)?, false)),
            })
            .collect()
    }

    /// An `MPP` product and whether an odd number of its terms carry Stim's `!`.
    fn parse_measured_product(
        &self,
        target: &str,
        line_num: usize,
    ) -> Result<(Vec<QecPauli>, bool)> {
        if self.dialect == Dialect::Native {
            return Ok((parse_pauli_product(target, line_num)?, false));
        }
        let mut inverted = false;
        let terms = target
            .split('*')
            .map(|term| {
                let term = term.strip_prefix('!').map_or(term, |rest| {
                    inverted = !inverted;
                    rest
                });
                parse_pauli_term(term, line_num)
            })
            .collect::<Result<_>>()?;
        Ok((terms, inverted))
    }

    /// Apply a Pauli that anticommutes with `basis` on `qubit`, so the measurement after
    /// it records the inverted result.
    fn push_result_flip(&mut self, basis: QecBasis, qubit: usize) {
        self.ops.push(QecOp::Gate {
            gate: result_flip_gate(basis),
            targets: vec![qubit],
        });
    }

    /// Hold the flip that undoes [`Self::push_result_flip`] until `qubit` is next used.
    /// A reset drops it, as does the end of the program, so a qubit measured once and
    /// never reused stays valid for the compiled runner. Pauli noise in between commutes
    /// with the flip up to phase.
    fn defer_result_flip(&mut self, basis: QecBasis, qubit: usize) {
        if self.pending_flips.len() <= qubit {
            self.pending_flips.resize(qubit + 1, None);
        }
        self.pending_flips[qubit] = Some(result_flip_gate(basis));
    }

    /// Note `qubit` for an op that acts on its state, first applying any deferred flip.
    fn use_qubit(&mut self, qubit: usize) {
        self.note_qubit(qubit);
        if let Some(gate) = self.pending_flips.get_mut(qubit).and_then(Option::take) {
            self.ops.push(QecOp::Gate {
                gate,
                targets: vec![qubit],
            });
            self.applied_flips += 1;
        }
    }

    fn note_qubit(&mut self, qubit: usize) {
        self.max_qubit = Some(self.max_qubit.map_or(qubit, |max| max.max(qubit)));
    }
}

fn result_flip_gate(basis: QecBasis) -> Gate {
    if basis == QecBasis::X {
        Gate::Z
    } else {
        Gate::X
    }
}

fn is_classical_target(target: &str) -> bool {
    target.starts_with("rec[") || target.starts_with("sweep[")
}

fn measurement_basis(name: &str) -> QecBasis {
    if name.ends_with('X') {
        QecBasis::X
    } else if name.ends_with('Y') {
        QecBasis::Y
    } else {
        QecBasis::Z
    }
}

fn instruction_lines(input: &str) -> Result<Vec<(usize, String)>> {
    let mut lines = Vec::new();
    for (idx, raw) in input.lines().enumerate() {
        let line = strip_qec_comment(raw).trim();
        if !line.is_empty() {
            lines.push((idx + 1, strip_instruction_tag(line, idx + 1)?));
        }
    }
    Ok(lines)
}

/// Check `REPEAT` nesting and the expanded instruction count before any instruction is
/// parsed, so these errors take precedence over a malformed instruction anywhere.
fn check_repeats(lines: &[(usize, String)]) -> Result<()> {
    let mut index = 0;
    check_repeat_block(lines, &mut index, false)?;
    if index != lines.len() {
        let (line_num, _) = &lines[index];
        return Err(qec_parse_error(
            *line_num,
            "unexpected trailing repeat block",
        ));
    }
    Ok(())
}

fn check_repeat_block(
    lines: &[(usize, String)],
    index: &mut usize,
    in_repeat: bool,
) -> Result<usize> {
    let mut expanded = 0usize;
    while *index < lines.len() {
        let (line_num, line) = &lines[*index];
        if line == "}" {
            if !in_repeat {
                return Err(qec_parse_error(*line_num, "unmatched `}`"));
            }
            *index += 1;
            return Ok(expanded);
        }

        if is_repeat_header(line) {
            let count = parse_repeat_header(line, *line_num)?;
            *index += 1;
            let body = check_repeat_block(lines, index, true)?;
            if body == 0 {
                continue;
            }
            let repeated_len = body.checked_mul(count).ok_or_else(|| {
                qec_parse_error(
                    *line_num,
                    format!("`REPEAT` expansion exceeds {MAX_QEC_EXPANDED_LINES} instructions"),
                )
            })?;
            if expanded.saturating_add(repeated_len) > MAX_QEC_EXPANDED_LINES {
                return Err(qec_parse_error(
                    *line_num,
                    format!("`REPEAT` expansion exceeds {MAX_QEC_EXPANDED_LINES} instructions"),
                ));
            }
            expanded += repeated_len;
            continue;
        }

        if line == "{" || line.contains('{') {
            return Err(qec_parse_error(*line_num, "unexpected `{`"));
        }

        if expanded == MAX_QEC_EXPANDED_LINES {
            return Err(qec_parse_error(
                *line_num,
                format!("QEC text exceeds {MAX_QEC_EXPANDED_LINES} instructions"),
            ));
        }
        expanded += 1;
        *index += 1;
    }

    if in_repeat {
        return Err(PrismError::Parse {
            line: lines.last().map_or(1, |(line_num, _)| *line_num),
            message: "unterminated `REPEAT` block".to_string(),
        });
    }
    Ok(expanded)
}

fn is_repeat_header(line: &str) -> bool {
    line.get(..7)
        .is_some_and(|head| head.eq_ignore_ascii_case("REPEAT "))
}

fn skip_block(lines: &[(usize, String)], index: &mut usize) {
    let mut depth = 1usize;
    while depth > 0 {
        let line = &lines[*index].1;
        *index += 1;
        if line == "}" {
            depth -= 1;
        } else if is_repeat_header(line) {
            depth += 1;
        }
    }
}

fn shift_records(op: &mut QecOp, by: usize) {
    let records = match op {
        QecOp::Detector { records, .. }
        | QecOp::ObservableInclude { records, .. }
        | QecOp::Postselect { records, .. } => records,
        QecOp::Feedforward { records, body, .. } => {
            for op in body {
                shift_records(op, by);
            }
            records
        }
        QecOp::Gate { .. }
        | QecOp::Measure { .. }
        | QecOp::MeasurePauliProduct { .. }
        | QecOp::Reset { .. }
        | QecOp::ExpectationValue { .. }
        | QecOp::Noise { .. }
        | QecOp::Tick
        | QecOp::CorrelatedError { .. }
        | QecOp::HeraldedErase { .. }
        | QecOp::HeraldedPauliChannel1 { .. }
        | QecOp::Pad { .. }
        | QecOp::RecordFlip { .. } => return,
    };
    for record in records {
        if let QecRecordRef::Absolute(index) = record {
            *index += by;
        }
    }
}

fn parse_repeat_header(line: &str, line_num: usize) -> Result<usize> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 3 || !parts[0].eq_ignore_ascii_case("REPEAT") || parts[2] != "{" {
        return Err(qec_parse_error(
            line_num,
            "`REPEAT` must have form `REPEAT count {`",
        ));
    }
    parts[1]
        .parse::<usize>()
        .map_err(|_| qec_parse_error(line_num, "`REPEAT` count must be an unsigned integer"))
}

fn strip_qec_comment(line: &str) -> &str {
    line.split_once('#').map_or(line, |(before, _)| before)
}

fn strip_instruction_tag(line: &str, line_num: usize) -> Result<String> {
    let name_end = line
        .find(|c: char| c == '(' || c == '[' || c.is_whitespace())
        .unwrap_or(line.len());
    let Some(tagged) = line[name_end..].strip_prefix('[').filter(|_| name_end > 0) else {
        return Ok(line.to_string());
    };
    let close = tagged
        .find(']')
        .ok_or_else(|| qec_parse_error(line_num, "unterminated instruction tag"))?;
    Ok(format!("{}{}", &line[..name_end], &tagged[close + 1..]))
}

fn split_instruction(line: &str, line_num: usize) -> Result<(String, Option<String>, Vec<String>)> {
    let line = line.trim();
    let (head, rest) = if let Some(open) = line.find('(') {
        let first_ws = line.find(char::is_whitespace);
        if first_ws.is_none_or(|ws| open < ws) {
            let close = line[open..]
                .find(')')
                .map(|offset| open + offset)
                .ok_or_else(|| qec_parse_error(line_num, "unterminated instruction arguments"))?;
            (&line[..=close], line[close + 1..].trim())
        } else {
            split_head_word(line)
        }
    } else {
        split_head_word(line)
    };

    let (name, args) = if let Some(open) = head.find('(') {
        if !head.ends_with(')') {
            return Err(qec_parse_error(line_num, "malformed instruction arguments"));
        }
        (
            head[..open].to_ascii_uppercase(),
            Some(head[open + 1..head.len() - 1].trim().to_string()),
        )
    } else {
        (head.to_ascii_uppercase(), None)
    };
    let targets = rest.split_whitespace().map(ToString::to_string).collect();
    Ok((name, args, targets))
}

fn split_head_word(line: &str) -> (&str, &str) {
    match line.find(char::is_whitespace) {
        Some(idx) => (&line[..idx], line[idx..].trim()),
        None => (line, ""),
    }
}

fn parse_f64_args(args: Option<&str>, line_num: usize) -> Result<Vec<f64>> {
    let Some(args) = args else {
        return Ok(Vec::new());
    };
    if args.trim().is_empty() {
        return Ok(Vec::new());
    }
    args.split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .map_err(|_| qec_parse_error(line_num, "expected numeric argument"))
        })
        .collect()
}

fn parse_single_f64_arg(args: Option<&str>, name: &str, line_num: usize) -> Result<f64> {
    let values = parse_f64_args(args, line_num)?;
    if values.len() != 1 {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` requires one numeric argument"),
        ));
    }
    Ok(values[0])
}

fn parse_probability_arg(args: Option<&str>, name: &str, line_num: usize) -> Result<f64> {
    let p = parse_single_f64_arg(args, name, line_num)?;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` probability must be finite and in [0, 1]"),
        ));
    }
    Ok(p)
}

fn parse_f64_array_arg<const N: usize>(
    args: Option<&str>,
    name: &str,
    line_num: usize,
) -> Result<[f64; N]> {
    let values = parse_f64_args(args, line_num)?;
    let values: [f64; N] = values.try_into().map_err(|_| {
        qec_parse_error(line_num, format!("`{name}` requires {N} numeric arguments"))
    })?;
    if values
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` probabilities must be finite and in [0, 1]"),
        ));
    }
    Ok(values)
}

fn parse_optional_coefficient(args: Option<&str>, line_num: usize) -> Result<f64> {
    let values = parse_f64_args(args, line_num)?;
    match values.as_slice() {
        [] => Ok(1.0),
        [coefficient] => Ok(*coefficient),
        _ => Err(qec_parse_error(
            line_num,
            "`EXP_VAL` accepts zero or one numeric argument",
        )),
    }
}

fn parse_optional_probability_arg(
    args: Option<&str>,
    name: &str,
    line_num: usize,
) -> Result<Option<f64>> {
    let values = parse_f64_args(args, line_num)?;
    match values.as_slice() {
        [] => Ok(None),
        [p] if p.is_finite() && (0.0..=1.0).contains(p) => Ok(Some(*p)),
        [_] => Err(qec_parse_error(
            line_num,
            format!("`{name}` probability must be finite and in [0, 1]"),
        )),
        _ => Err(qec_parse_error(
            line_num,
            format!("`{name}` accepts zero or one numeric argument"),
        )),
    }
}

fn measurement_error_channel(basis: QecBasis, p: f64) -> QecNoise {
    match basis {
        QecBasis::X | QecBasis::Y => QecNoise::ZError(p),
        QecBasis::Z => QecNoise::XError(p),
    }
}

fn parse_optional_bool_arg(args: Option<&str>, name: &str, line_num: usize) -> Result<bool> {
    let values = parse_f64_args(args, line_num)?;
    match values.as_slice() {
        [] => Ok(false),
        [v] if *v == 0.0 => Ok(false),
        [v] if *v == 1.0 => Ok(true),
        [_] => Err(qec_parse_error(
            line_num,
            format!("`{name}` expected value must be 0 or 1"),
        )),
        _ => Err(qec_parse_error(
            line_num,
            format!("`{name}` accepts zero or one expected-value argument"),
        )),
    }
}

fn parse_single_usize_arg(args: Option<&str>, name: &str, line_num: usize) -> Result<usize> {
    let Some(args) = args else {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` requires one integer argument"),
        ));
    };
    if args.split(',').count() != 1 {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` requires one integer argument"),
        ));
    }
    args.trim()
        .parse::<usize>()
        .map_err(|_| qec_parse_error(line_num, format!("`{name}` argument must be an integer")))
}

fn parse_qubit_targets(targets: &[String], line_num: usize) -> Result<Vec<usize>> {
    targets
        .iter()
        .map(|target| parse_qubit_target(target, line_num))
        .collect()
}

fn parse_qubit_pairs(targets: &[String], name: &str, line_num: usize) -> Result<Vec<usize>> {
    let qubits = parse_qubit_targets(targets, line_num)?;
    require_non_empty_targets(&qubits, name, line_num)?;
    if qubits.len() % 2 != 0 {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` requires an even number of qubit targets"),
        ));
    }
    Ok(qubits)
}

fn parse_qubit_target(target: &str, line_num: usize) -> Result<usize> {
    reject_inverted_target(target, line_num)?;
    let qubit = target
        .parse::<usize>()
        .map_err(|_| qec_parse_error(line_num, format!("expected qubit target, got `{target}`")))?;
    check_text_index(qubit, "qubit index", line_num)
}

fn check_text_index(index: usize, what: &str, line_num: usize) -> Result<usize> {
    if index >= QEC_MAX_INDEX {
        return Err(qec_parse_error(
            line_num,
            format!("{what} must be below {QEC_MAX_INDEX}, got {index}"),
        ));
    }
    Ok(index)
}

fn parse_pauli_product(target: &str, line_num: usize) -> Result<Vec<QecPauli>> {
    reject_inverted_target(target, line_num)?;
    if target.is_empty() {
        return Err(qec_parse_error(line_num, "empty Pauli product"));
    }
    target
        .split('*')
        .map(|term| parse_pauli_term(term, line_num))
        .collect()
}

fn parse_pauli_term(term: &str, line_num: usize) -> Result<QecPauli> {
    reject_inverted_target(term, line_num)?;
    let mut chars = term.chars();
    let basis = match chars.next() {
        Some('X' | 'x') => QecBasis::X,
        Some('Y' | 'y') => QecBasis::Y,
        Some('Z' | 'z') => QecBasis::Z,
        _ => {
            return Err(qec_parse_error(
                line_num,
                format!("expected Pauli target, got `{term}`"),
            ));
        }
    };
    let qubit_text = chars.as_str();
    if qubit_text.is_empty() {
        return Err(qec_parse_error(
            line_num,
            format!("Pauli target `{term}` is missing a qubit index"),
        ));
    }
    let qubit = qubit_text.parse::<usize>().map_err(|_| {
        qec_parse_error(
            line_num,
            format!("Pauli target `{term}` has an invalid qubit index"),
        )
    })?;
    Ok(QecPauli::new(
        basis,
        check_text_index(qubit, "qubit index", line_num)?,
    ))
}

fn parse_record_ref(
    target: &str,
    measurement_count: usize,
    line_num: usize,
) -> Result<QecRecordRef> {
    reject_inverted_target(target, line_num)?;
    if !target.starts_with("rec[") || !target.ends_with(']') {
        return Err(qec_parse_error(
            line_num,
            format!("expected measurement record target, got `{target}`"),
        ));
    }
    let offset = target[4..target.len() - 1].parse::<isize>().map_err(|_| {
        qec_parse_error(
            line_num,
            format!("measurement record target `{target}` has invalid offset"),
        )
    })?;
    if offset >= 0 {
        return Err(qec_parse_error(
            line_num,
            "measurement record offsets must be negative",
        ));
    }
    let distance = offset.unsigned_abs();
    if distance == 0 || distance > measurement_count {
        return Err(qec_parse_error(
            line_num,
            format!("measurement record `{target}` out of bounds for {measurement_count} records"),
        ));
    }
    Ok(QecRecordRef::Absolute(measurement_count - distance))
}

fn reject_inverted_target(target: &str, line_num: usize) -> Result<()> {
    if target.starts_with('!') {
        return Err(qec_parse_error(
            line_num,
            format!("inverted target `{target}` is not supported on this instruction"),
        ));
    }
    Ok(())
}

fn require_non_empty_targets<T>(targets: &[T], name: &str, line_num: usize) -> Result<()> {
    if targets.is_empty() {
        return Err(qec_parse_error(
            line_num,
            format!("`{name}` requires at least one target"),
        ));
    }
    Ok(())
}

fn qec_parse_error(line: usize, message: impl Into<String>) -> PrismError {
    PrismError::Parse {
        line,
        message: message.into(),
    }
}

#[cfg(test)]
#[path = "parse_tests.rs"]
mod tests;
