//! Stage 4 OpenQASM 3.0 differential checks:
//! - Custom `gate` definitions (including names that shadow standard gates, parameter
//!   lists, modifiers, and parametric inputs) compared against inlining the body.
//! - Export round trips (`Circuit` -> `qasm_export::to_qasm3` -> `openqasm::parse`)
//!   compared against direct statevector simulation.

use std::fmt::Write as _;

use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::{Circuit, SmallVec, expand_pauli_rotations, openqasm, qasm_export};
use prism_q::gates::Gate;
use prism_q::{ClassicalCondition, Instruction, PauliAxis, PauliTerm, run_on};

use super::{Bytes, FUSION_EPS, one_qubit_named, u3};

/// Standard-library and builtin gate names that a user `gate` declaration may shadow,
/// alongside fresh user identifiers.
const GATE_NAMES: &[&str] = &[
    "my_gate", "custom_u", "g_ref", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx",
    "ry", "rz", "p", "u", "u1", "u2", "u3", "cx", "cy", "cz", "ch", "swap", "iswap", "crx", "cry",
    "crz", "cp", "cu", "rxx", "ryy", "rzz", "ccx", "cswap", "ecr",
];

/// Primitive 1-qubit gates used inside generated gate bodies.
const PRIM_1Q_NO_PARAM: &[&str] = &["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"];
const PRIM_1Q_PARAM: &[&str] = &["rx", "ry", "rz", "p"];
/// Primitive 2-qubit gates used inside generated gate bodies.
const PRIM_2Q_NO_PARAM: &[&str] = &["cx", "cy", "cz", "ch", "swap"];
const PRIM_2Q_PARAM: &[&str] = &["rzz", "cp", "crx", "cry", "crz"];

const REF_GATE_NAME: &str = "prism_ref_gate";

#[derive(Clone)]
struct BodyStmt {
    op: &'static str,
    param_expr: Option<String>,
    /// Indices into the formal qubit list (`0` or `1`).
    qubits: Vec<usize>,
}

impl BodyStmt {
    fn render(&self, formal_qubits: &[&str], prefix: &str) -> String {
        let args = self
            .qubits
            .iter()
            .map(|&idx| formal_qubits[idx])
            .collect::<Vec<_>>()
            .join(", ");
        match &self.param_expr {
            Some(expr) => format!("{prefix}{}({expr}) {args};", self.op),
            None => format!("{prefix}{} {args};", self.op),
        }
    }

    fn render_inlined(
        &self,
        actual_qubits: &[String],
        param_values: &[String],
        prefix: &str,
    ) -> String {
        let args = self
            .qubits
            .iter()
            .map(|&idx| actual_qubits[idx].as_str())
            .collect::<Vec<_>>()
            .join(", ");
        match &self.param_expr {
            Some(expr) => {
                let mut subst = expr.clone();
                for (i, val) in param_values.iter().enumerate() {
                    subst = subst.replace(&format!("p{i}"), val);
                }
                format!("{prefix}{}({subst}) {args};", self.op)
            }
            None => format!("{prefix}{} {args};", self.op),
        }
    }
}

fn fmt_angle(a: f64) -> String {
    format!("{a:.12}")
}

fn pick_excluding(b: &mut Bytes<'_>, list: &[&'static str], exclude: &str) -> &'static str {
    let start = b.below(list.len());
    for offset in 0..list.len() {
        let candidate = list[(start + offset) % list.len()];
        if candidate != exclude {
            return candidate;
        }
    }
    list[0]
}

fn build_body(
    b: &mut Bytes<'_>,
    arity: usize,
    n_params: usize,
    exclude_name: &str,
) -> Vec<BodyStmt> {
    let count = 1 + b.below(4);
    let mut body = Vec::with_capacity(count);
    for _ in 0..count {
        let use_2q = arity == 2 && b.below(3) == 0;
        let use_param = b.below(2) == 0;
        let (op, param_expr, qubits) = if use_2q {
            let order = if b.below(2) == 0 {
                vec![0, 1]
            } else {
                vec![1, 0]
            };
            if use_param {
                let op = pick_excluding(b, PRIM_2Q_PARAM, exclude_name);
                (op, Some(build_param_expr(b, n_params)), order)
            } else {
                let op = pick_excluding(b, PRIM_2Q_NO_PARAM, exclude_name);
                (op, None, order)
            }
        } else {
            let q = b.below(arity);
            if use_param {
                let op = pick_excluding(b, PRIM_1Q_PARAM, exclude_name);
                (op, Some(build_param_expr(b, n_params)), vec![q])
            } else {
                let op = pick_excluding(b, PRIM_1Q_NO_PARAM, exclude_name);
                (op, None, vec![q])
            }
        };
        body.push(BodyStmt {
            op,
            param_expr,
            qubits,
        });
    }
    body
}

fn build_param_expr(b: &mut Bytes<'_>, n_params: usize) -> String {
    let c = fmt_angle(b.angle());
    if n_params == 0 {
        return c;
    }
    let idx = b.below(n_params);
    match b.below(4) {
        0 => format!("p{idx}"),
        1 => format!("-(p{idx})"),
        2 => format!("(0.5 * (p{idx}) + ({c}))"),
        _ => {
            if n_params >= 2 {
                format!("((p0) - (p1) + ({c}))")
            } else {
                format!("((p0) + ({c}))")
            }
        }
    }
}

fn emit_random_prelude_and_suffix(
    b: &mut Bytes<'_>,
    n: usize,
    exclude_in_suffix: &str,
) -> (String, String) {
    let mut pre = String::new();
    let mut post = String::new();
    let pre_ops = 2 + b.below(5);
    for _ in 0..pre_ops {
        emit_simple_qasm_op(b, n, "", &mut pre);
    }
    let post_ops = 1 + b.below(3);
    for _ in 0..post_ops {
        emit_simple_qasm_op(b, n, exclude_in_suffix, &mut post);
    }
    (pre, post)
}

fn emit_simple_qasm_op(b: &mut Bytes<'_>, n: usize, exclude: &str, out: &mut String) {
    if n >= 2 && b.below(3) == 0 {
        let pair = b.distinct(n, 2);
        let op = pick_excluding(b, &["cx", "cz", "swap"], exclude);
        let _ = writeln!(out, "{op} q[{}], q[{}];", pair[0], pair[1]);
    } else {
        let q = b.below(n);
        let op = pick_excluding(b, &["h", "rx", "ry", "rz", "s"], exclude);
        match op {
            "h" | "s" => {
                let _ = writeln!(out, "{op} q[{q}];");
            }
            _ => {
                let _ = writeln!(out, "{op}({}) q[{q}];", fmt_angle(b.angle()));
            }
        }
    }
}

fn statevector_of(circuit: &Circuit) -> Vec<Complex64> {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .expect("sv init");
    sv.apply_instructions(&circuit.instructions)
        .expect("sv apply");
    sv.state_vector().to_vec()
}

fn assert_states_close(lhs: &[Complex64], rhs: &[Complex64], context: &str) {
    assert_eq!(lhs.len(), rhs.len(), "{context}: state length mismatch");
    for (i, (a, b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        assert!(
            (*a - *b).norm() <= FUSION_EPS,
            "{context}: amplitude[{i}] mismatch: {a} vs {b} (diff {})",
            (*a - *b).norm()
        );
    }
}

/// Oracle (m): `gate NAME { body }` followed by `NAME` equals the body inline, across
/// fresh names, shadowed standard-library names, modifiers, and parametric inputs.
pub fn check_qasm_gate_inline(data: &[u8]) {
    let mut b = Bytes::new(data);
    let mode = b.below(6);
    let include_std = b.below(2) == 0;
    let name = GATE_NAMES[b.below(GATE_NAMES.len())];
    let arity = 1 + b.below(2);
    let n_params = if mode == 5 {
        1 + b.below(2)
    } else {
        b.below(3)
    };
    let extra_ctrls = match mode {
        3 => 1,
        4 => 2,
        _ => 0,
    };
    let min_n = (arity + extra_ctrls).max(2);
    let n = min_n + b.below(6 - min_n);

    let formal_qubits: &[&str] = if arity == 1 { &["a"] } else { &["a", "b"] };
    let body = build_body(&mut b, arity, n_params, name);
    let (pre, post) = emit_random_prelude_and_suffix(&mut b, n, name);

    let mut header = String::from("OPENQASM 3.0;\n");
    if include_std {
        header.push_str("include \"stdgates.inc\";\n");
    }
    if mode == 5 {
        header.push_str("input float[64] theta;\n");
    }
    let _ = writeln!(header, "qubit[{n}] q;");

    let param_decl = if n_params == 0 {
        String::new()
    } else {
        let names = (0..n_params)
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("({names})")
    };
    let formal_decl = formal_qubits.join(", ");
    let mut body_text = String::new();
    for stmt in &body {
        body_text.push_str("  ");
        body_text.push_str(&stmt.render(formal_qubits, ""));
        body_text.push('\n');
    }

    let picked = b.distinct(n, arity + extra_ctrls);
    let ctrl_qubits: Vec<String> = picked[..extra_ctrls]
        .iter()
        .map(|&q| format!("q[{q}]"))
        .collect();
    let target_qubits: Vec<String> = picked[extra_ctrls..]
        .iter()
        .map(|&q| format!("q[{q}]"))
        .collect();

    let call_params: Vec<String> = (0..n_params)
        .map(|i| {
            let val = fmt_angle(b.angle());
            if mode == 5 && i == 0 {
                format!("(theta * 0.5 + ({val}))")
            } else {
                format!("({val})")
            }
        })
        .collect();
    let call_param_str = if call_params.is_empty() {
        String::new()
    } else {
        format!("({})", call_params.join(", "))
    };
    let all_call_qubits = ctrl_qubits
        .iter()
        .chain(target_qubits.iter())
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");

    let gate_def = format!("gate {name}{param_decl} {formal_decl} {{\n{body_text}}}\n");

    let (lhs_qasm, rhs_qasm) = match mode {
        0 => {
            // Bare call vs literal inlined body.
            let mut inlined = String::new();
            for stmt in &body {
                inlined.push_str(&stmt.render_inlined(&target_qubits, &call_params, ""));
                inlined.push('\n');
            }
            (
                format!("{header}{pre}{gate_def}{name}{call_param_str} {all_call_qubits};\n{post}"),
                format!("{header}{pre}{inlined}{post}"),
            )
        }
        1 => {
            // `inv @ NAME` vs reversed `inv @` over each statement in the body.
            let mut inlined = String::new();
            for stmt in body.iter().rev() {
                inlined.push_str(&stmt.render_inlined(&target_qubits, &call_params, "inv @ "));
                inlined.push('\n');
            }
            (
                format!(
                    "{header}{pre}{gate_def}inv @ {name}{call_param_str} {all_call_qubits};\n{post}"
                ),
                format!("{header}{pre}{inlined}{post}"),
            )
        }
        2 => {
            // `pow(k) @ NAME` vs explicit expansion for k in {0, 1, 2, -1}.
            let k = [0i32, 1, 2, -1][b.below(4)];
            let mut inlined = String::new();
            match k {
                0 => {}
                1 | 2 => {
                    for _ in 0..k {
                        for stmt in &body {
                            inlined.push_str(&stmt.render_inlined(
                                &target_qubits,
                                &call_params,
                                "",
                            ));
                            inlined.push('\n');
                        }
                    }
                }
                _ => {
                    for stmt in body.iter().rev() {
                        inlined.push_str(&stmt.render_inlined(
                            &target_qubits,
                            &call_params,
                            "inv @ ",
                        ));
                        inlined.push('\n');
                    }
                }
            }
            (
                format!(
                    "{header}{pre}{gate_def}pow({k}) @ {name}{call_param_str} {all_call_qubits};\n{post}"
                ),
                format!("{header}{pre}{inlined}{post}"),
            )
        }
        3 => {
            // `ctrl @ NAME` vs `ctrl @` distributed over each body statement.
            let mut inlined = String::new();
            for stmt in &body {
                let mut controlled_targets = Vec::with_capacity(1 + stmt.qubits.len());
                controlled_targets.push(ctrl_qubits[0].clone());
                for &idx in &stmt.qubits {
                    controlled_targets.push(target_qubits[idx].clone());
                }
                let args = controlled_targets.join(", ");
                let line = match &stmt.param_expr {
                    Some(expr) => {
                        let mut subst = expr.clone();
                        for (i, val) in call_params.iter().enumerate() {
                            subst = subst.replace(&format!("p{i}"), val);
                        }
                        format!("ctrl @ {}({subst}) {args};\n", stmt.op)
                    }
                    None => format!("ctrl @ {} {args};\n", stmt.op),
                };
                inlined.push_str(&line);
            }
            (
                format!(
                    "{header}{pre}{gate_def}ctrl @ {name}{call_param_str} {all_call_qubits};\n{post}"
                ),
                format!("{header}{pre}{inlined}{post}"),
            )
        }
        4 => {
            // Chained modifiers on a potentially shadowed stdlib name vs fresh reference gate.
            let mods = [
                "ctrl @ negctrl @ ",
                "negctrl @ ctrl @ ",
                "inv @ ctrl @ negctrl @ ",
                "ctrl @ inv @ negctrl @ ",
                "pow(2) @ ctrl @ negctrl @ ",
            ][b.below(5)];
            let ref_def =
                format!("gate {REF_GATE_NAME}{param_decl} {formal_decl} {{\n{body_text}}}\n");
            (
                format!(
                    "{header}{pre}{gate_def}{mods}{name}{call_param_str} {all_call_qubits};\n{post}"
                ),
                format!(
                    "{header}{pre}{ref_def}{mods}{REF_GATE_NAME}{call_param_str} {all_call_qubits};\n{post}"
                ),
            )
        }
        _ => {
            // Parametric input passed through a custom gate vs inlined body.
            let mut inlined = String::new();
            for stmt in &body {
                inlined.push_str(&stmt.render_inlined(&target_qubits, &call_params, ""));
                inlined.push('\n');
            }
            let lhs =
                format!("{header}{pre}{gate_def}{name}{call_param_str} {all_call_qubits};\n{post}");
            let rhs = format!("{header}{pre}{inlined}{post}");
            let bind_angle = b.angle();
            let (lhs_tmpl, lhs_params) = openqasm::parse_parametric(&lhs)
                .unwrap_or_else(|e| panic!("parse parametric lhs failed: {e}\n{lhs}"));
            let (rhs_tmpl, rhs_params) = openqasm::parse_parametric(&rhs)
                .unwrap_or_else(|e| panic!("parse parametric rhs failed: {e}\n{rhs}"));
            let lhs_bound = if lhs_params.num_slots() > 0 {
                lhs_params.bind(&lhs_tmpl, &[bind_angle]).expect("bind lhs")
            } else {
                lhs_tmpl
            };
            let rhs_bound = if rhs_params.num_slots() > 0 {
                rhs_params.bind(&rhs_tmpl, &[bind_angle]).expect("bind rhs")
            } else {
                rhs_tmpl
            };
            assert_states_close(
                &statevector_of(&lhs_bound),
                &statevector_of(&rhs_bound),
                &format!("parametric gate inline ({name})\nlhs:\n{lhs}\nrhs:\n{rhs}"),
            );
            return;
        }
    };

    let lhs_circ = openqasm::parse(&lhs_qasm)
        .unwrap_or_else(|e| panic!("parse lhs failed (mode {mode}): {e}\n{lhs_qasm}"));
    let rhs_circ = openqasm::parse(&rhs_qasm)
        .unwrap_or_else(|e| panic!("parse rhs failed (mode {mode}): {e}\n{rhs_qasm}"));
    assert_states_close(
        &statevector_of(&lhs_circ),
        &statevector_of(&rhs_circ),
        &format!("gate inline mode {mode} ({name})\nlhs:\n{lhs_qasm}\nrhs:\n{rhs_qasm}"),
    );
}

fn exportable_circuit_from_bytes(b: &mut Bytes<'_>) -> (Circuit, bool, bool) {
    let flags = b.byte();
    let n = 1 + b.below(5);
    let dynamic = (flags & 0x01) != 0 && n >= 2;
    let cbits = if dynamic { 2 + b.below(3) } else { 0 };
    let mut circuit = Circuit::new(n, cbits);
    let op_count = 1 + b.below(18);
    let mut has_pauli_rot = false;

    for _ in 0..op_count {
        if b.exhausted() {
            break;
        }
        let kind = b.below(15);
        match kind {
            0..=3 => {
                let q = b.below(n);
                circuit.add_gate(one_qubit_named(b.below(11)), &[q]);
            }
            4..=6 => {
                let q = b.below(n);
                let a = b.angle();
                // Skip decomposed matrix gates in dynamic circuits so probabilities
                // before measurement match bit for bit under the fixed PRNG seed.
                let g = match b.below(if dynamic { 4 } else { 5 }) {
                    0 => Gate::Rx(a),
                    1 => Gate::Ry(a),
                    2 => Gate::Rz(a),
                    3 => Gate::P(a),
                    _ => Gate::Fused(Box::new(u3(a, b.angle(), b.angle()))),
                };
                circuit.add_gate(g, &[q]);
            }
            7..=9 if n >= 2 => {
                let pair = b.distinct(n, 2);
                let g = match b.below(if dynamic { 4 } else { 5 }) {
                    0 => Gate::Cx,
                    1 => Gate::Cz,
                    2 => Gate::Swap,
                    3 => Gate::Rzz(b.angle()),
                    _ => Gate::cu(u3(b.angle(), b.angle(), b.angle())),
                };
                circuit.add_gate(g, &pair);
            }
            10 if n >= 3 => {
                let targets = b.distinct(n, 3);
                let g = if dynamic || b.below(2) == 0 {
                    Gate::mcu(Gate::X.matrix_2x2(), 2)
                } else {
                    Gate::mcu(u3(b.angle(), b.angle(), b.angle()), 2)
                };
                circuit.add_gate(g, &targets);
            }
            11 if n >= 2 => {
                let w = 2 + b.below((n - 1).min(3));
                let targets = b.distinct(n, w);
                let terms: Vec<PauliTerm> = targets
                    .into_iter()
                    .map(|q| {
                        let axis = match b.below(3) {
                            0 => PauliAxis::X,
                            1 => PauliAxis::Y,
                            _ => PauliAxis::Z,
                        };
                        PauliTerm::new(q, axis)
                    })
                    .collect();
                circuit.add_pauli_rotation(b.angle(), &terms);
                has_pauli_rot = true;
            }
            12 if n >= 2 && !dynamic => {
                let num = 2 + b.below((n - 1).min(3));
                let start = b.below(n - num + 1);
                let inverse = b.below(2) == 0;
                let swaps = b.below(2) == 0;
                let big_endian = b.below(2) == 0;
                let targets: Vec<usize> = (start..start + num).collect();
                circuit.add_gate(
                    Gate::QftBlock {
                        start: start as u8,
                        num: num as u8,
                        inverse,
                        swaps,
                        big_endian,
                    },
                    &targets,
                );
            }
            13 => {
                let count = 1 + b.below(n);
                let targets = b.distinct(n, count);
                circuit.add_barrier(&targets);
            }
            _ => {
                let q = b.below(n);
                circuit.add_gate(Gate::H, &[q]);
            }
        }
    }

    if dynamic {
        let q_meas = b.below(n);
        let c0 = 0;
        circuit.add_measure(q_meas, c0);
        if cbits >= 2 {
            let q_meas2 = (q_meas + 1) % n;
            circuit.add_measure(q_meas2, 1);
        }
        let target_q = (q_meas + 1) % n;
        let condition = match b.below(4) {
            0 => ClassicalCondition::BitIsOne(c0),
            1 => ClassicalCondition::BitIsZero(c0),
            2 if cbits >= 2 => ClassicalCondition::Parity {
                bits: vec![0, 1].into_boxed_slice(),
                expected: b.below(2) == 0,
            },
            _ => ClassicalCondition::RegisterEquals {
                offset: 0,
                size: cbits,
                value: b.below(1 << cbits) as u64,
            },
        };
        circuit.instructions.push(Instruction::Conditional {
            condition,
            gate: Gate::Rx(b.angle()),
            targets: SmallVec::from_slice(&[target_q]),
        });
        if b.below(2) == 0 {
            circuit.add_reset(q_meas);
            circuit.add_gate(Gate::Ry(b.angle()), &[q_meas]);
        }
    }

    (circuit, dynamic, has_pauli_rot)
}

/// Export `circuit` to OpenQASM 3.0, re-parse it, and verify statevector or dynamic
/// execution equivalence.
pub fn check_qasm_export_roundtrip(data: &[u8]) {
    let mut b = Bytes::new(data);
    let (circuit, dynamic, has_pauli_rot) = exportable_circuit_from_bytes(&mut b);

    let qasm = qasm_export::to_qasm3(&circuit)
        .unwrap_or_else(|e| panic!("to_qasm3 failed on exportable circuit: {e}\n{circuit:#?}"));
    let reparsed =
        openqasm::parse(&qasm).unwrap_or_else(|e| panic!("reparse failed: {e}\nqasm:\n{qasm}"));

    assert_eq!(
        circuit.num_qubits, reparsed.num_qubits,
        "qubit count\n{qasm}"
    );
    assert_eq!(
        circuit.num_classical_bits, reparsed.num_classical_bits,
        "classical bit count\n{qasm}"
    );

    if dynamic {
        let mut ref_sv = StatevectorBackend::new(42);
        let mut rep_sv = StatevectorBackend::new(42);
        let ref_out = run_on(&mut ref_sv, &circuit).expect("run original");
        let rep_out = run_on(&mut rep_sv, &reparsed).expect("run reparsed");
        assert_eq!(
            ref_out.classical_bits, rep_out.classical_bits,
            "classical bits mismatch\n{qasm}"
        );
        let ref_probs = ref_out.probabilities.expect("ref probs").to_vec();
        let rep_probs = rep_out.probabilities.expect("rep probs").to_vec();
        assert_eq!(ref_probs.len(), rep_probs.len());
        for (i, (a, b)) in ref_probs.iter().zip(rep_probs.iter()).enumerate() {
            assert!(
                (a - b).abs() <= FUSION_EPS,
                "prob[{i}] mismatch: {a} vs {b}\n{qasm}"
            );
        }
    } else {
        let ref_state = statevector_of(&circuit);
        let rep_state = statevector_of(&reparsed);
        assert_states_close(
            &ref_state,
            &rep_state,
            &format!("qasm export roundtrip\n{qasm}"),
        );
        if has_pauli_rot {
            let expanded = expand_pauli_rotations(&circuit);
            let exp_qasm = qasm_export::to_qasm3(&expanded).expect("export expanded");
            let exp_reparsed = openqasm::parse(&exp_qasm)
                .unwrap_or_else(|e| panic!("reparse expanded failed: {e}\n{exp_qasm}"));
            assert_states_close(
                &ref_state,
                &statevector_of(&exp_reparsed),
                &format!("expanded pauli_rot export roundtrip\n{exp_qasm}"),
            );
        }
    }
}

/// Entry point for the `qasm_roundtrip` fuzz target: dispatches between Oracle (m)
/// custom-gate inlining and QASM 3.0 export round-trip checks.
pub fn check_qasm_roundtrip(data: &[u8]) {
    if data.first().copied().unwrap_or(0) & 1 == 0 {
        check_qasm_gate_inline(data.get(1..).unwrap_or(&[]));
    } else {
        check_qasm_export_roundtrip(data.get(1..).unwrap_or(&[]));
    }
}
